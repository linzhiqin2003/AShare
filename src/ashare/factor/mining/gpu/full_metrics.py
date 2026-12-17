"""全量权重回测的 GPU 起算日、统计与逐对相关性。"""

from __future__ import annotations

import numpy as np

from .kernels import CUDA_HEADER
from .sweep_kernels import sweep_source

# 初次多空交易只需判定最高可买和最低可卖列能否进入极端组。
# 前缀压缩可能改变池内列序，分数相同时始终使用原市场列号。
_OPEN = """
    int day = GROUP_ID, lane = TID;
    int n = dims[0], m = dims[1], t = dims[2];
    long mask_row = (long)(day % t) * m;
    long base = (long)day * n;
    int hi = -2147483647, lo = 2147483647;
    int high_col = 2147483647, low_col = -1;
    float count = 0.0f;
    for (int j = lane; j < m; j += 32) {
        int col = cols[j];
        float x = scores[base + col];
        if (!mask[mask_row+j] || !IS_FINITE(x)) continue;
        count += 1;
        int key = (int)AS_UINT(x);
        if (key < 0) key = -(key & 2147483647);
        int p = perm[mask_row+j];
        if ((p&1) && (key>hi || (key==hi && col<high_col))) { hi=key; high_col=col; }
        if ((p&2) && (key<lo || (key==lo && col>low_col))) { lo=key; low_col=col; }
    }
    int best = SIMD_IMAX(hi), worst = SIMD_IMIN(lo);
    int col_a = SIMD_IMIN(hi == best ? high_col : 2147483647);
    int col_b = SIMD_IMAX(lo == worst ? low_col : -1);
    int size = (int)SIMD_SUM(count);
    float above=0.0f, below=0.0f;
    for (int j = lane; j < m; j += 32) {
        int col = cols[j];
        float x = scores[base+col];
        if (!mask[mask_row+j] || !IS_FINITE(x)) continue;
        int key = (int)AS_UINT(x);
        if (key < 0) key = -(key & 2147483647);
        above += (key>best || (key==best && col<col_a)) ? 1.0f : 0.0f;
        below += (key<worst || (key==worst && col>col_b)) ? 1.0f : 0.0f;
    }
    int a = (int)SIMD_SUM(above), b = (int)SIMD_SUM(below);
    if (!lane) valid[day] = (a < (size + 9) / 10 || b < size / 10);
"""

KEYS = (
    "return",
    "sharpe",
    "turnover",
    "maxdrawdown",
    "margin",
    "fitness",
    "n_years",
    "pos_years",
)


# 每个线程束独立处理一对。只读两次，先求共同样本均值，再算中心积。
# 参考值取第一对有限观测，常数序列平移后严格为零。
_CORRELATION = """
    int pair=GROUP_ID, lane=TID, days=dims[0];
    long left=(long)peers[pair]*days, right=(long)dims[1]*days;
    int first=days;
    for(int j=lane;j<days;j+=32) {
        if(IS_FINITE(pnl[left+j]) && IS_FINITE(pnl[right+j])) {first=j; break;}
    }
    first=SIMD_IMIN(first);
    if(first>=days-2) { if(!lane) out[pair]=NAN_F;return; }
    float x0=pnl[left+first], y0=pnl[right+first];
    float sx=0.0f,sy=0.0f,n=0.0f;
    for(int j=lane+first;j<days;j+=32) {
        float x=pnl[left+j],y=pnl[right+j];
        if(IS_FINITE(x)&&IS_FINITE(y)){sx+=x-x0;sy+=y-y0;n+=1.0f;}
    }
    n=SIMD_SUM(n);
    sx=SIMD_SUM(sx)/n;
    sy=SIMD_SUM(sy)/n;
    float xx=0.0f,yy=0.0f,xy=0.0f;
    for(int j=lane+first;j<days;j+=32) {
        float x=pnl[left+j],y=pnl[right+j];
        if(IS_FINITE(x)&&IS_FINITE(y)){
            float a=(x-x0)-sx,b=(y-y0)-sy;
            xx+=a*a;yy+=b*b;xy+=a*b;
        }
    }
    xx=SIMD_SUM(xx); yy=SIMD_SUM(yy); xy=SIMD_SUM(xy);
    if (!lane) {
        float r=xy/SQRT(xx)/SQRT(yy);
        if(r<0.0f) r=-r;
        out[pair]=n>=3.0f && xx>0.0f && yy>0.0f ? (r>1.0f ? 1.0f : r) : NAN_F;
    }
"""


def opening_kernel(backend):
    cuda = backend.platform == "cuda"
    make = backend.mx.fast.cuda_kernel if cuda else backend.mx.fast.metal_kernel
    return make(
        name="ash_full_open",
        input_names=["scores", "mask", "perm", "cols", "dims"],
        output_names=["valid"],
        source=sweep_source(_OPEN, backend.platform),
        **({"header": CUDA_HEADER} if cuda else {}),
    )


class Statistics:
    """只在样本内计算，输入日期即有下一期价格的成交日。"""

    def __init__(self, backend, dates, configs):
        self.mx = mx = backend.mx
        self.stream = s = backend.stream
        days = mx.arange(len(dates), stream=s)
        self.days = days
        self.scheduled = days[None, :] % mx.array([r for _, r in configs])[:, None] == 0
        years = np.asarray(dates).astype("U4")
        self.years = [
            slice(int(x[0]), int(x[-1]) + 1)
            for y in np.unique(years)
            if (x := np.flatnonzero(years == y)).size
        ]
        self.kernel = opening_kernel(backend)
        cuda = backend.platform == "cuda"
        make = mx.fast.cuda_kernel if cuda else mx.fast.metal_kernel
        self.correlation = make(
            name="ash_full_corr",
            input_names=["pnl", "peers", "dims"],
            output_names=["out"],
            source=sweep_source(_CORRELATION, backend.platform),
            **({"header": CUDA_HEADER} if cuda else {}),
        )

    def correlations(self, pnl, chosen, peers):
        """GPU 上仅计算未被淘汰者与本次入选行的绝对相关。"""
        mx = self.mx
        values = self.correlation(
            inputs=[
                pnl,
                mx.array(peers, dtype=mx.int32),
                mx.array([pnl.shape[1], chosen]),
            ],
            grid=(32 * len(peers), 1, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(len(peers),)],
            output_dtypes=[mx.float32],
            stream=self.stream,
        )[0]
        return np.asarray(values)

    def start(self, scores, mask, perm, cols):
        mx, s = self.mx, self.stream
        b, t, n = scores.shape
        m = cols.size
        active = self.kernel(
            inputs=[scores, mask, perm, cols, mx.array([n, m, t])],
            grid=(b * t * 32, 1, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(b, t)],
            output_dtypes=[mx.bool_],
            stream=s,
        )[0]
        return mx.min(
            mx.where(active[:, None, :] & self.scheduled, self.days, t, stream=s),
            axis=-1,
            stream=s,
        )

    def compute(self, series, start, *, sub=False):
        mx, s = self.mx, self.stream
        t = series.shape[-2]
        ok = self.days >= start[..., None]
        n = (t - start).astype(mx.float32)
        p = mx.where(ok, series[..., 0], 0.0, stream=s)
        total = mx.sum(p, axis=-1, stream=s)
        avg = total / mx.maximum(n, 1.0, stream=s)
        dev = mx.where(ok, p - avg[..., None], 0.0, stream=s)
        sd = mx.sqrt(
            mx.sum(dev * dev, axis=-1, stream=s) / mx.maximum(n - 1, 1.0, stream=s),
            stream=s,
        )
        sharpe = mx.where(
            (n > 1) & (sd > 0), avg / sd * float(np.sqrt(240)), np.nan, stream=s
        )
        live = mx.where(ok, p, np.nan, stream=s)
        turn = mx.where(ok, series[..., 1], np.nan, stream=s)
        if sub:
            return sharpe, live, turn
        ret = avg * 240
        traded = mx.sum(mx.where(ok, turn, 0.0, stream=s), axis=-1, stream=s)
        turnover = traded / mx.maximum(n, 1.0, stream=s)
        margin = mx.where(traded > 0, total / traded * 10000, np.nan, stream=s)
        fitness = sharpe * mx.sqrt(
            mx.abs(ret, stream=s) / mx.maximum(turnover, 0.125, stream=s), stream=s
        )
        cumulative = mx.cumsum(p, axis=-1, stream=s)
        peak = mx.maximum(mx.cummax(cumulative, axis=-1, stream=s), 0.0, stream=s)
        drawdown = mx.max(peak - cumulative, axis=-1, stream=s)
        years = mx.stack(
            [mx.sum(p[..., sl], axis=-1, stream=s) for sl in self.years],
            axis=-1,
            stream=s,
        )
        count = mx.sum(
            start[..., None] < mx.array([sl.stop for sl in self.years]),
            axis=-1,
            stream=s,
        )
        pos = mx.sum(years > 0.0, axis=-1, stream=s)
        values = mx.stack(
            [
                mx.where(n > 0, x, np.nan, stream=s)
                for x in (ret, sharpe, turnover, drawdown, margin, fitness)
            ]
            + [count, pos],
            axis=-1,
            stream=s,
        )
        return values, live, turn
