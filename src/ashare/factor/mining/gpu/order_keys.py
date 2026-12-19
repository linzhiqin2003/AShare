"""在 GPU 上保留排序与门槛判定需要的低位信息，输出仍为 float32。"""

from __future__ import annotations

import math
from collections import OrderedDict

import numpy as np

from .kernels import source

# 金额均值的序键。非负金额按最大阶码对齐成定点数，至多 32 项。
# 保留 53+6 位，合计不会溢出。异常输入保持缺失。
_AMOUNT = """
    int i=COL_INDEX;
    int n=shape_in[1], w=shape_in[2];
    if (i>=shape_in[0]) return;
    U64 one=1, hidden=one<<52;
    if (i<(w-1)*n) { result[i]=0;return; }
    int e=0;
    for(int j=0;j<w;++j) {
        int k=(int)(price[i-j*n]>>52);
        if (k>=2047) { result[i]=0; return; }
        if(k>e) e=k;
    }
    U64 total=0;
    for(int j=0;j<w;++j) {
        U64 raw=price[i-j*n];
        int d=e-(int)(raw>>52);
        if (raw && d<=58) total+=(((raw&(hidden-1))|hidden)<<6)>>d;
    }
    if (!total) {result[i]=0;return;}
    int shift=6;
    while ((total>>shift)>=(hidden<<1)) ++shift;
    U64 q=total>>shift, tail=total&((one<<shift)-1), h=one<<(shift-1);
    if(tail>h || (tail==h && (q&one))) ++q;
    result[i]=((U64)(e+shift-7)<<52)+q;
"""


# 对有限正常数，解出符号、阶码和 53 位有效数。乘法按 27 位分段得到完整
# 106 位积；除法保留余数。只用整数比较和最近偶数舍入，不创建 GPU double。
_ARITH = """
    int i = COL_INDEX;
    if (i >= size_in[0]) return;
    U64 a = lhs[i], b = rhs[i];
    U64 one = 1, sign = one << 63, hidden = one << 52;
    U64 frac = hidden - 1, invalid = (U64)2047 << 52;
    U64 sa = a & ~sign, sb = b & ~sign, ss = (a ^ b) & sign;
    if (sa >= invalid || sb >= invalid || (DIV && sb == 0)) {
        result[i] = invalid;
        return;
    }
    if (ADD) {
        if (SUB) b ^= sign;
        if (sa<sb) {
            U64 tmp=a; a=b; b=tmp;
            tmp=sa; sa=sb; sb=tmp;
        }
        if (sb==0) {result[i]=sa==0 ? 0 : a; return;}
        int ea=(int)(sa>>52), diff=ea-(int)(sb>>52);
        if (diff>55) {result[i]=a;return;}
        // 大数保留三位用于舍入，小数右移时将丢弃的位合并到最低位。
        U64 x=((sa&frac)|hidden)<<3, y=((sb&frac)|hidden)<<3;
        y=(y>>diff) | ((y&((one<<diff)-1))!=0 ? one : (U64)0);
        U64 t=((a^b)&sign) ? x-y : x+y;
        if (!t) {result[i]=0;return;}
        if (t>=(hidden<<4)) {
            t=(t>>1)|(t&one); ++ea;
        } else {
            while(t<(hidden<<3)) {t<<=1; --ea;}
        }
        U64 v=t>>3, tail=t&7;
        if(tail>4 || (tail==4 && (v&one))) ++v;
        if(v==(hidden<<1)){v=hidden;++ea;}
        result[i]=ea<=0 || ea>=2047 ? invalid : (a&sign)|((U64)ea<<52)|(v&frac);
        return;
    }
    if (sa == 0 || sb == 0) {result[i] = 0;return;}
    int ea = (int)(sa >> 52), eb = (int)(sb >> 52);
    U64 x = (sa & frac) | hidden, y = (sb & frac) | hidden;
    U64 q = 0;
    int exponent;
    if (DIV) {
        exponent = ea - eb + 1023;
        if (x < y) {x <<= 1; --exponent;}
        U64 r = x - y;
        q = one;
        for (int j=0; j<52; ++j) {
            r <<= 1;
            q <<= 1;
            if (r >= y) { r-=y; ++q; }
        }
        q += ((r<<1) > y || ((r<<1)==y && (q&one))) ? 1 : 0;
    } else {
        U64 mask = (one << 27) - 1;
        U64 bot = (x & mask) * (y & mask);
        U64 mid = (x>>27) * (y&mask) + (y>>27) * (x&mask) + (bot>>27);
        U64 high = (x>>27) * (y>>27) + (mid>>27);
        U64 low = ((mid & mask)<<27) | (bot & mask);
        int carry = (int)(high>>51);
        exponent = ea + eb - 1023 + carry;
        int shift = 52 + carry;
        q = (high << (54-shift)) | (low >> shift);
        U64 tail = low & ((one << shift)-1), half_bit = one << (shift-1);
        q += (tail > half_bit || (tail == half_bit && (q&one))) ? 1 : 0;
    }
    if (q == (hidden<<1)) {q=hidden; ++exponent;}
    result[i] = exponent <= 0 || exponent >= 2047 ? invalid :
                    ss | ((U64)exponent << 52) | (q & frac);
"""


def _const(expr, value):
    return expr.op == "constant" and dict(expr.params)["value"] == value


def _ratio(node):
    """识别收益的 (价格比 - 1) / 有效日标志，保留原有上市日与停牌掩码。"""
    if node.op != "divide":
        return None
    delta, valid = node.args
    if delta.op != "subtract" or not _const(delta.args[1], 1) or valid.op != "ne":
        return None
    q = delta.args[0]
    return q if q.op == "divide" else None


_MASK_OPS = frozenset({"eq", "ne", "lt", "le", "gt", "ge", "and_", "or_", "not_"})


def _is_nan_const(node):
    return node.op == "constant" and math.isnan(float(dict(node.params)["value"]))


def _unmask(node):
    """剥离 keep_where (x / bool_mask) 或单边 NaN 的 where；有效掩码已由 values 的 isfinite 保留。"""
    while True:
        if node.op == "divide" and node.args[1].op in _MASK_OPS:
            node = node.args[0]
        elif node.op == "where" and _is_nan_const(node.args[2]):
            node = node.args[1]
        elif node.op == "where" and _is_nan_const(node.args[1]):
            node = node.args[2]
        else:
            return node


def _eligible(node, depth=0):
    if node.op == "field":
        return True
    return (
        depth < 2
        and node.op in ("multiply", "divide")
        and all(_eligible(c, depth + 1) for c in node.args)
    )


def _relative(node):
    if node.op != "subtract":
        return False
    a, b = node.args
    div = a if _const(b, 1) else (b if _const(a, 1) else None)
    return div is not None and div.op == "divide" and _eligible(div)


def _threshold(node):
    if node.op not in ("gt", "lt", "le", "ge") or node.args[1].op != "constant":
        return False
    q = _ratio(node.args[0])
    return (
        q is not None
        and _eligible(q)
        and -0.5 <= dict(node.args[1].params)["value"] <= 1.0
    )


class OrderKeys:
    """为单个求值窗口生成整数键。只在离散决策处使用，避免扩大常规面板。"""

    def __init__(self, backend, cut, offset):
        self.mx = mx = backend.mx
        self.stream = backend.stream
        self.cut, self.offset = cut, offset
        self.cache = OrderedDict()
        self.rank_keys = {}
        self.capacity = (
            max(
                1,
                min(
                    7, backend.memory_budget() // (16 * 8 * max(1, np.prod(cut.shape)))
                ),
            )
            if hasattr(cut, "shape")
            else 1
        )
        cuda = backend.platform == "cuda"
        make = mx.fast.cuda_kernel if cuda else mx.fast.metal_kernel
        self.sum_keys = make(
            name="ash_amount_keys",
            input_names=["price", "shape_in"],
            output_names=["result"],
            source=source(
                _AMOUNT.replace("U64", "unsigned long long" if cuda else "ulong"),
                backend.platform,
            ),
        )
        self.op = make(
            name="ash_order_bits",
            input_names=["lhs", "rhs", "size_in"],
            output_names=["result"],
            source=source(
                _ARITH.replace("U64", "unsigned long long" if cuda else "ulong"),
                backend.platform,
            ),
        )

    def amount_mean(self, node):
        mx = self.mx
        x = self.bits(node.args[0])
        w = dict(node.params)["window"]
        total = self.sum_keys(
            inputs=[x, mx.array([x.size, x.shape[1], w])],
            grid=(x.size, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[x.shape],
            output_dtypes=[mx.uint64],
            stream=self.stream,
        )[0]
        denominator = mx.full(
            x.shape,
            mx.array(np.float64(w).view(np.uint64)),
            dtype=mx.uint64,
            stream=self.stream,
        )
        return self.arithmetic("divide", total, denominator)

    def percentile_bits(self, values):
        mx, s = self.mx, self.stream
        valid = mx.isfinite(values, stream=s)
        count = mx.sum(valid, axis=1, keepdims=True, stream=s).astype(mx.float32) * 2.0
        num = mx.round(mx.where(valid, values * count, 0.0, stream=s), stream=s)

        # 两倍秩和两倍样本数均为可精确表示的正整数。
        def encoded(x):
            u = x.view(mx.uint32).astype(mx.uint64)
            shift = mx.array(np.uint64(29))
            return mx.where(
                x > 0,
                (u << shift) + mx.array(np.uint64(896 << 52)),
                mx.array(np.uint64(0)),
                stream=s,
            )

        return self.arithmetic(
            "divide", encoded(num), encoded(mx.broadcast_to(count, num.shape, stream=s))
        )

    def bits(self, node):
        name = getattr(node, "digest", None)
        if name is None:
            return self._raw(node)
        if name in self.rank_keys:
            return self.rank_keys[name]
        if name not in self.cache:
            self.cache[name] = self._raw(node)
            if len(self.cache) > self.capacity:
                self.cache.popitem(last=False)
        self.cache.move_to_end(name)
        return self.cache[name]

    def _raw(self, node):
        mx = self.mx
        if node.op == "constant":
            return mx.full(
                (self.cut.shape[0] - self.offset, self.cut.shape[1]),
                mx.array(np.float64(dict(node.params)["value"]).view(np.uint64)),
                dtype=mx.uint64,
                stream=self.stream,
            )
        if node.op == "abs":
            # 绝对值只需清除符号位，避免给近乎相等的条件量提前舍入。
            return self.bits(node.args[0]) & mx.array(np.uint64((1 << 63) - 1))
        if node.op == "ts_delay":
            x = self.bits(node.args[0])
            d = min(dict(node.params)["periods"], x.shape[0])
            if not d:
                return x
            return mx.concatenate(
                [mx.zeros_like(x[:d], stream=self.stream), x[:-d]],
                axis=0,
                stream=self.stream,
            )
        if node.op == "ts_mean":
            return self.amount_mean(node)
        if _ratio(node) is not None:
            return self.bits(node.args[0])
        if node.op == "field":
            raw = np.ascontiguousarray(
                self.cut[dict(node.params)["value"]][self.offset :], dtype=np.float64
            )
            return mx.array(raw.view(np.uint64))
        return self.arithmetic(node.op, *map(self.bits, node.args))

    def arithmetic(self, op, a, b):
        mx = self.mx
        return self.op(
            inputs=[a, b, mx.array([a.size])],
            template=[
                ("DIV", int(op == "divide")),
                ("ADD", int(op in ("add", "subtract"))),
                ("SUB", int(op == "subtract")),
            ],
            grid=(a.size, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[a.shape],
            output_dtypes=[mx.uint64],
            stream=self.stream,
        )[0]

    def ordered(self, bits):
        mx, s = self.mx, self.stream
        sign = mx.array(np.uint64(1 << 63))
        mag = bits & (sign - mx.array(np.uint64(1)))
        return mx.where((bits >= sign) & (mag != 0), ~bits, mag | sign, stream=s)

    def rank(self, bits, values, *, pct, normalize):
        mx, s = self.mx, self.stream
        valid = mx.isfinite(values, stream=s)
        keys = mx.where(
            valid, self.ordered(bits), mx.array(np.uint64(2**64 - 1)), stream=s
        )
        idx = mx.argsort(keys, axis=-1, stream=s)
        ordered = mx.take_along_axis(keys, idx, axis=-1, stream=s)
        different = ordered[:, 1:] != ordered[:, :-1]
        edge = mx.ones((values.shape[0], 1), dtype=mx.bool_, stream=s)
        col = mx.arange(1, values.shape[1] + 1, dtype=mx.float32, stream=s)
        start = mx.cummax(
            mx.where(
                mx.concatenate([edge, different], axis=1, stream=s), col, 0.0, stream=s
            ),
            axis=1,
            stream=s,
        )
        end = mx.cummin(
            mx.where(
                mx.concatenate([different, edge], axis=1, stream=s),
                col,
                float(values.shape[1]),
                stream=s,
            ),
            axis=1,
            reverse=True,
            stream=s,
        )
        rank = mx.put_along_axis(
            mx.zeros_like(values, stream=s), idx, (start + end) * 0.5, axis=1, stream=s
        )
        if pct or normalize:
            count = mx.sum(valid, axis=1, keepdims=True, stream=s).astype(mx.float32)
            rank = (
                rank / count
                if pct
                else mx.where(count == 1, 0.5, (rank - 1) / (count - 1), stream=s)
            )
        return mx.where(valid, rank, np.nan, stream=s)

    def apply(self, node, values):
        mx, s = self.mx, self.stream
        x = node.args[0]
        if _relative(node):
            # 价格比接近 1 时先对尾数做整数差，再将差值转为 float32。
            # [0.5, 1) 和 [1, 2) 两段的单位分别为 2^-53 与 2^-52。
            left = x.op == "divide"
            raw = self.bits(x if left else node.args[1])
            one = mx.array(np.uint64(1023 << 52))
            half = mx.array(np.uint64(1022 << 52))
            two = mx.array(np.uint64(1024 << 52))
            signed = mx.where(raw >= one, raw - one, one - raw, stream=s).astype(
                mx.float32
            )
            delta = mx.where(
                raw >= one, signed * 2.0**-52, -signed * 2.0**-53, stream=s
            )
            return mx.where(
                (raw >= half) & (raw < two), delta if left else -delta, values, stream=s
            )
        if _threshold(node):
            # 对 q ∈ [0.5,2]，q - 1 精确。将常量移到商这一边时必须修正开闭区间。
            threshold = float(dict(node.args[1].params)["value"])
            edge = 1.0 + threshold
            limit = self.ordered(mx.array(np.float64(edge).view(np.uint64)))
            keys = self.ordered(self.bits(_ratio(x)))
            if node.op == "gt":
                cond = keys >= limit if edge - 1 > threshold else keys > limit
            elif node.op == "ge":
                cond = keys >= limit if edge - 1 >= threshold else keys > limit
            elif node.op == "lt":
                cond = keys <= limit if edge - 1 < threshold else keys < limit
            else:
                cond = keys <= limit if edge - 1 <= threshold else keys < limit
            return mx.where(
                mx.isfinite(values, stream=s), cond.astype(mx.float32), np.nan, stream=s
            )
        if node.op in ("gpu_cs_pct_rank", "cs_rank"):
            src = _ratio(x) or _unmask(x)
            if _eligible(src):
                return self.rank(
                    self.bits(src),
                    values,
                    pct=node.op == "gpu_cs_pct_rank",
                    normalize=dict(node.params).get("normalize", False),
                )
        return None
