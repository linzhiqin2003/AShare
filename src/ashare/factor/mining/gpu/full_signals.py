"""全量回测表达式求值。短窗相关和离散比较在设备上单独处理消减误差。"""

from __future__ import annotations

from collections import Counter

from ...engine import _schedule, _split
from .kernels import source
from .key_windows import KeyWindows, rank_difference, short_ir
from .order_keys import OrderKeys, _relative, _threshold
from .sweep import _FAILED, SweepScreener, _const_range_bad

# 短窗滑动更新可能使移出窗口的大值掩盖剩余微小方差。相对首值平移后
# 重新求均值和离差，常数输入给出严格零协方差、未定义的相关系数。
_PAIR = """
    int i=COL_INDEX;
    int n=shape_in[1], w=shape_in[2];
    if (i>=shape_in[0]) return;
    if (i < (w-1)*n || w < 2) { out[i]=NAN_F;return; }
    float x0=x[i], y0=y[i], sx=0.0f, sy=0.0f;
    if (!IS_FINITE(x0) || !IS_FINITE(y0)) {out[i]=NAN_F;return;}
    int row=i/n;
    int n0x=RX?count_x[row]:1, n0y=RY?count_y[row]:1;
    int r0x=RX?(int)(x0*(float)(2*n0x)+0.5f):0;
    int r0y=RY?(int)(y0*(float)(2*n0y)+0.5f):0;
    float dx[12],dy[12];
    dx[0]=0.0f;dy[0]=0.0f;
    for (int k=1; k<w; ++k) {
        float u=x[i-k*n], v=y[i-k*n];
        if (!IS_FINITE(u) || !IS_FINITE(v)) {out[i]=NAN_F;return;}
        if (RX) {
            int a=count_x[row-k];
            int r=(int)(u*(float)(2*a)+0.5f);
            dx[k]=(float)(r*n0x-r0x*a)/(float)(2*a*n0x);
        } else dx[k]=u-x0;
        if (RY) {
            int a=count_y[row-k];
            int r=(int)(v*(float)(2*a)+0.5f);
            dy[k]=(float)(r*n0y-r0y*a)/(float)(2*a*n0y);
        } else dy[k]=v-y0;
        sx += dx[k]; sy += dy[k];
    }
    sx /= (float)w; sy /= (float)w;
    float xy=0.0f, xx=0.0f, yy=0.0f, mag=0.0f;
    for (int k=0;k<w;++k) {
        float a=dx[k]-sx, b=dy[k]-sy;
        mag += (a*b<0.0f ? -a*b : a*b);
        xy += a*b;
        xx += a*a;
        yy += b*b;
    }
    float v = COV ? xy / (float)(w-1) :
        ((xx>0 && yy>0) ? xy/SQRT(xx)/SQRT(yy) : NAN_F);
    if (COV && v<1e-15f && v>-1e-15f && (xy<0.0f?-xy:xy)<=mag*1e-6f) v=0.0f;
    out[i]=IS_FINITE(v)?v:NAN_F;
"""

# float32 字段和其自身滑动均值相比较时，先对齐二进制阶码。
# 24 位有效数 + 30 位保护区 + 至多 128 项相加，连同差值均不超出 int64。
_MEAN_CMP = """
    int i=COL_INDEX;
    int n=shape_in[1], w=shape_in[2];
    if (i>=shape_in[0]) return;
    float current=x[i], mean=y[i];
    if (i<(w-1)*n || !IS_FINITE(current) || !IS_FINITE(mean)) {out[i]=NAN_F;return;}
    int exp_max=1;
    for (int k=0;k<w;++k) {
        unsigned int u=AS_UINT(x[i-k*n]);
        int e=(u>>23)&255;
        if (e>exp_max) exp_max=e;
    }
    I64 delta=0;
    for (int k=0;k<w;++k) {
        unsigned int u=AS_UINT(x[i-k*n]);
        int e=(u>>23)&255;
        I64 m = (u & 8388607u) | (e ? 8388608u : 0u);
        int shift=30-exp_max+(e ? e : 1);
        I64 term=shift>=0 ? m<<shift : (shift < -23 ? 0 : m>>(-shift));
        if (u>>31) term=-term;
        delta += k ? -term : term*(w-1);
    }
    out[i] = GREATER ? (float)(delta>0) : (float)(delta<0);
"""


def _mean_cmp(node):
    if node.op not in ("gt", "lt"):
        return False
    x, y = node.args
    if x.op != "field" or y.op != "ts_mean" or y.args[0].digest != x.digest:
        return False
    params = dict(y.params)
    w = params["window"]
    return 0 < w <= 128 and params.get("min_periods", w) == w


class FullSignals(SweepScreener):
    """只服务于全量账本，粗筛的内核和缓存身份保持不变。"""

    def _numeric_kernel(self, name, body, args, x, y, w):
        mx = self.mx
        cuda = self.backend.platform == "cuda"
        if name not in self._numeric:
            make = mx.fast.cuda_kernel if cuda else mx.fast.metal_kernel
            code = body.replace(
                "AS_UINT", "__float_as_uint" if cuda else "as_type<unsigned int>"
            ).replace("I64", "long long" if cuda else "long")
            self._numeric[name] = make(
                name=name,
                input_names=["x", "y", "shape_in"]
                + (["count_x", "count_y"] if body == _PAIR else []),
                output_names=["out"],
                source=source(code, self.backend.platform),
            )
        dims = mx.array([x.size, x.shape[1], w])
        counts = []
        if body == _PAIR:
            # 百分位秩为半整数秩除以当日个数。先交叉相乘再相减，避免高位秩相消。
            counts = [
                mx.sum(
                    mx.isfinite(z, stream=self.stream), axis=1, stream=self.stream
                ).astype(mx.int32)
                if flag
                else dims
                for z, (_, flag) in zip([x, y], args[1:], strict=True)
            ]
        return self._numeric[name](
            inputs=[x, y, dims, *counts],
            template=args,
            grid=(x.size, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[x.shape],
            output_dtypes=[mx.float32],
            stream=self.stream,
        )[0]

    def _accurate(self, node, inputs, windows):
        keys = windows.keys
        if node.digest in windows.rank_inputs:
            keys.rank_keys[node.digest] = keys.arithmetic(
                "subtract",
                keys.percentile_bits(inputs[0][0]),
                keys.percentile_bits(inputs[-1][0]),
            )
        v = windows.apply(node, inputs)
        if v is not None:
            flag = None
            if node.op == "gpu_signal_ir":
                # 独立信号经截面归一化，不再作为其他表达式的输入。
                # 窗内极值可达到 10^16，按 256 个标准差为单位验证上界。
                check = self.mx.where(
                    self.mx.abs(v, stream=self.stream) > 1.0,
                    v / 256.0,
                    v,
                    stream=self.stream,
                )
                flag = self.backend.range_flag(check)
            return v, self._combine_flags(flag, *(x[1] for x in inputs))
        p = dict(node.params)
        if node.op in ("ts_corr", "ts_cov") and p["window"] <= 12:
            if len(inputs) == 2:
                a, b = inputs
            else:
                a = b = inputs[0]
            v = self._numeric_kernel(
                "ash_direct_pair",
                _PAIR,
                [
                    ("COV", int(node.op == "ts_cov")),
                    ("RX", int(node.args[0].op == "gpu_cs_pct_rank")),
                    ("RY", int(node.args[1].op == "gpu_cs_pct_rank")),
                ],
                a[0],
                b[0],
                p["window"],
            )
            # 协方差为两种单位之积，低量级按二的幂转换后做边界检查。
            flag = None
            if node.op == "ts_cov":
                scaled = self.mx.where(
                    self.mx.abs(v, stream=self.stream) < 1.0,
                    v * 2.0**32,
                    v,
                    stream=self.stream,
                )
                flag = self.backend.range_flag(scaled)
            return v, self._combine_flags(a[1], b[1], flag)
        if _mean_cmp(node):
            x, y = inputs
            v = self._numeric_kernel(
                "ash_mean_cmp",
                _MEAN_CMP,
                [("GREATER", int(node.op == "gt"))],
                x[0],
                y[0],
                dict(node.args[1].params)["window"],
            )
            return v, self._combine_flags(x[1], y[1])
        if node.op in ("gpu_cs_pct_rank", "cs_rank") or _threshold(node):
            v = keys.apply(node, inputs[0][0])
            if v is not None:
                return v, inputs[0][1]
        return None

    def _compute_rescaled(self, node, params, inline, deps, inputs):
        # 差价比可小至 2^-53。对其一次齐次的算子在更大单位下计算并检查，
        # 再按二的幂精确还原。中间值仍须通过相同的范围保护。
        scaled = (
            node.op in ("ts_std", "ts_delta", "ts_sumif", "ts_cov", "multiply")
            and _relative(node.args[0])
            and (len(node.args) == 1 or node.args[1].digest in deps[1:])
        )
        if scaled:
            x, flag = inputs[0]
            x = x * 2.0**32
            inputs = [
                (x, self._combine_flags(flag, self.backend.range_flag(x))),
                *inputs[1:],
            ]
        v, flag = self._compute_node(node, params, inline, deps, inputs)
        return (v * 2.0**-32 if scaled else v), flag

    def _signals(self, variants):
        """按输入顺序求值，共享子树只计算一次。消费后释放引用。"""
        keys_order = OrderKeys(self.backend, self.cut, self.eval_start)
        self._numeric = {}
        windows = KeyWindows(self.backend, keys_order)
        roots = []
        fields = []
        for key in variants:
            expr = variants[key].expression
            why, names = self._check_syntax(expr)
            if why:
                raise ValueError(f"全量 GPU 不支持 {why}，请改用 CPU")
            fields.extend(names)
            roots.append(short_ir(self._lower(expr), self._lowerer))
        self._preload_fields(fields)
        if any(self._fields.get(name) is _FAILED for name in fields):
            raise ValueError("全量 GPU 字段不可用")
        panels = max(
            1,
            self.memory_limit // (4 * self.shape[0] * self.shape[1])
            - len(self._fields)
            - 16,
        )
        for batch in _split(roots, panels):
            keys_order.rank_keys.clear()
            order, uses = _schedule(batch)
            want = Counter(node.digest for node in batch)
            uses.update(want)
            protect = want.copy()
            windows.rank_inputs = {
                a.digest
                for current in order
                if current.op in ("ts_rank", "ts_corr", "gpu_signal_ir")
                for a in current.args
                if rank_difference(a)
            }
            for current in order:
                if current.op == "constant" and _const_range_bad(
                    dict(current.params)["value"]
                ):
                    raise ValueError("常量超出 float32 安全范围")
                if _relative(current) or current.digest in windows.rank_inputs:
                    protect.update([current.digest])
                if current.op == "multiply" and _relative(current.args[0]):
                    protect.update([current.args[1].digest])
                if _threshold(current) or _mean_cmp(current):
                    protect.update([current.digest, current.args[0].digest])
            inline, refs = self._plan(order, uses, protect)
            live = want.copy()
            for deps in refs.values():
                live.update(deps)
            memo = {}
            emitted = 0
            for node in order:
                digest = node.digest
                if digest in inline or node.op == "constant":
                    continue
                params = dict(node.params)
                if node.op == "field":
                    value = self._fields[params["value"]]
                else:
                    deps = refs[digest]
                    inputs = [memo[x] for x in deps]
                    value = self._accurate(node, inputs, windows)
                    if value is None:
                        value = self._compute_rescaled(
                            node, params, inline, deps, inputs
                        )
                        if _relative(node):
                            value = (keys_order.apply(node, value[0]), value[1])
                    for key in deps:
                        live[key] -= 1
                        if not live[key]:
                            del memo[key]
                            keys_order.rank_keys.pop(key, None)
                memo[digest] = value
                while emitted < len(batch) and batch[emitted].digest in memo:
                    key = batch[emitted].digest
                    signal, flag = memo[key]
                    yield signal[self.is_offset :], flag
                    emitted += 1
                    live[key] -= 1
                    if not live[key]:
                        del memo[key]
                        keys_order.rank_keys.pop(key, None)
