"""MLX 上的连续权重账本。输入按成交日对齐，权重、收益、换手均为 float32。"""

from __future__ import annotations

import hashlib
from operator import index

import numpy as np

from .kernels import CUDA_HEADER, source


def _reduce(names):
    """每个线程束先规约，组内广播。第二道栅栏防止下一轮提前覆盖共享区。"""
    names = names.split()
    write, read = [], []
    for k, name in enumerate(names):
        write.append(f"""
        float part_{name} = SIMD_SUM({name});
        if (lane == 0) buf[{k} * NSG + warp] = part_{name};""")
        read.append(f"""
        {name} = SIMD_SUM(lane < NSG ? buf[{k} * NSG + lane] : 0.0f);""")
    return "".join(write) + "\n BARRIER;\n" + "".join(read) + "\n BARRIER;\n"


# 每个线程持有若干只证券。冻结集合只有新增，每次重算都至少多固定一只。
# 可执行权重必须重新判断方向，不能对受限的目标直接置零，也不能丢弃离池持仓。
_BODY = """
    TG_SHARED float buf[7 * NSG];
    int book = GROUP_ID;
    int tid = TID, lane = tid % 32, warp = tid / 32;
    int T = dims[0], M = dims[1], K = dims[2], first = dims[3];
    int d = cfg[2 * (book % K)], rb = cfg[2 * (book % K) + 1];
    long base = (long)(book / K) * T * M;
    float prev[WIDTH], want[WIDTH];
    for (int i = 0; i < WIDTH; ++i) prev[i] = 0.0f;

    int left = 0;
    for (int t = 0; t < T; ++t) {
        long row = (long)t * M;
        float pnl = 0.0f, turnover = 0.0f;
        if (left == 0) {
            left = rb;
            int span = d < t + 1 ? d : t + 1;
            int count = d < first + t + 1 ? d : first + t + 1;
            float den = (float)count * ((float)d - (float)(count - 1) * 0.5f);
            unsigned int no_buy = 0, no_sell = 0, frozen = 0;
            float long_side = 0.0f, short_side = 0.0f;
            for (int i = 0; i < WIDTH; ++i) {
                int j = tid + TG * i;
                float w = 0.0f;
                if (j < M) {
                    long pos = base + row + j;
                    float v = weights[pos];
                    if (IS_FINITE(v)) {
                        w = v;
                        if (d > 1) {
                            w *= (float)d;
                            for (int lag = 1; lag < span; ++lag) {
                                float h = weights[pos - (long)lag * M];
                                w += IS_FINITE(h) ? (float)(d - lag) * h : 0.0f;
                            }
                            w /= den;
                        }
                    }
                    int perm = permissions[row + j];
                    if (!(perm & 1)) no_buy |= 1u << i;
                    if (!(perm & 2)) no_sell |= 1u << i;
                }
                want[i] = w;
                long_side += w > 0.0f ? w : 0.0f;
                short_side += w < 0.0f ? -w : 0.0f;
            }

            float sl = 1.0f, ss = 1.0f;
            for (;;) {
                float changed = 0.0f;
                float ul = 0.0f, us = 0.0f, fl = 0.0f, fs = 0.0f;
                for (int i = 0; i < WIDTH; ++i) {
                    unsigned int bit = 1u << i;
                    float x = want[i], p = prev[i];
                    float z = x * (x > 0.0f ? sl : ss);
                    if (!(frozen & bit) && (((no_buy & bit) && z > p + 1e-12f)
                            || ((no_sell & bit) && z < p - 1e-12f))) {
                        frozen |= bit;
                        changed = 1.0f;
                    }
                    if (frozen & bit) {
                        ul += p > 0.0f ? p : 0.0f;
                        us += p < 0.0f ? -p : 0.0f;
                    } else {
                        fl += x > 0.0f ? x : 0.0f;
                        fs += x < 0.0f ? -x : 0.0f;
                    }
                }
                float bl = long_side, bs = short_side;
                REDUCE_SIDES
                if (changed == 0.0f) break;
                sl = fl > 0.0f && bl > ul ? (bl - ul) / fl : 0.0f;
                ss = fs > 0.0f && bs > us ? (bs - us) / fs : 0.0f;
            }
            for (int i = 0; i < WIDTH; ++i) {
                float w = want[i];
                float now = (frozen & (1u << i)) ? prev[i] : w * (w > 0.0f ? sl : ss);
                float delta = now - prev[i];
                turnover += delta < 0.0f ? -delta : delta;
                prev[i] = now;
            }
        }
        --left;
        for (int i = 0; i < WIDTH; ++i) {
            int j = tid + i * TG;
            if (j < M) {
                float r = ret[row + j];
                pnl += prev[i] * (IS_FINITE(r) ? r : 0.0f);
                if (RECORD) held[((long)book * T + t) * M + j] = prev[i];
            }
        }
        pnl = SIMD_SUM(pnl);
        turnover = SIMD_SUM(turnover);
        if (lane == 0) {
            long idx = ((long)book * T + t) * NSG + warp;
            pieces[2 * idx] = pnl;
            pieces[2 * idx + 1] = turnover;
        }
    }
""".replace("REDUCE_SIDES", _reduce("bl bs ul us fl fs changed"))

LEDGER_ID = hashlib.sha256(_BODY.encode()).hexdigest()[:16]


class WeightLedger:
    """共用行情的多账本 GPU 内核。每个配置为 (衰减天数, 调仓间隔)。"""

    def __init__(self, backend):
        self.mx = mx = backend.mx
        self.stream = backend.stream
        cuda = backend.platform == "cuda"
        make = mx.fast.cuda_kernel if cuda else mx.fast.metal_kernel
        self.kernel = make(
            name="ash_weight_ledger",
            input_names=["weights", "ret", "permissions", "cfg", "dims"],
            output_names=["pieces", "held"],
            source=source(_BODY, backend.platform),
            **({"header": CUDA_HEADER} if cuda else {}),
        )
        self._params = {}

    def _ints(self, values):
        if values not in self._params:
            self._params[values] = self.mx.array(np.array(values, dtype=np.int32))
        return self._params[values]

    def run(self, weights, returns, permissions, configs, *, first=0, record=False):
        """批量按日记账。输入 (B,T,M) 每行含未衰减权重，NaN 表示不持有。

        共享收益和 uint8 权限 (T,M) 的位 0/1 为可买/可卖。first 为信号窗口之前
        的行数，只影响衰减分母。返回 (B,K,T,2) 的日损益和换手，可选 (B,K,T,M)
        的实际持仓。调用方负责按首次可交易日掩码和清洗原始行情。
        """
        mx = self.mx
        if weights.ndim != 3 or weights.dtype != mx.float32:
            raise ValueError("权重必须为 float32 三维数组")
        b, t, m = weights.shape
        if returns.shape != (t, m) or returns.dtype != mx.float32:
            raise ValueError("收益的形状或精度不匹配")
        if permissions.shape != (t, m) or permissions.dtype != mx.uint8:
            raise ValueError("权限须为与收益同形的 uint8")
        cfg = tuple((index(d), index(r)) for d, r in configs)
        first = index(first)
        if not cfg or any(d < 0 or r < 1 or max(d, r) > 2**31 - 1 for d, r in cfg):
            raise ValueError("衰减须非负且调仓间隔须为正")
        if min(t, b, m) < 1 or m > 8192 or first < 0 or first + t >= 2**31:
            raise ValueError("账本需非空、非负起点及不超过 8192 列")
        tg = 512 if m > 1024 else 128
        width = (m + tg - 1) // tg
        k = len(cfg)
        partial, held = self.kernel(
            inputs=[
                weights,
                returns,
                permissions,
                self._ints(cfg),
                self._ints((t, m, k, first)),
            ],
            template=[
                ("TG", tg),
                ("WIDTH", width),
                ("NSG", tg // 32),
                ("RECORD", int(record)),
            ],
            grid=(b * k * tg, 1, 1),
            threadgroup=(tg, 1, 1),
            output_shapes=[(b, k, t, tg // 32, 2), (b, k, t, m) if record else (1,)],
            output_dtypes=[mx.float32, mx.float32],
            stream=self.stream,
        )
        return mx.sum(partial, axis=3, stream=self.stream), held if record else None
