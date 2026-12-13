"""分组回测的 RankIC 诊断序列：因子对下一期收益的逐日秩相关（并列取平均秩）。

口径与分组/多空回测一致：因子第 t-1 行（完整日期轴）用 t-1 日收盘及以前的数据，
第 t 个交易日成交，收益算到第 t+1 个交易日；前向收益复用 `api._adjusted` 与
`api._forward_return`，秩相关复用 `panelops.rank_ic`（并列取平均秩，常数截面为 NaN）。

`pool` 是参与横截面的股票池。两条序列：

- 全池 RankIC：池内所有有因子值且有未来收益的股票，因子与未来收益的 Spearman 相关；
- top 1/10 组内 RankIC：池内按因子从高到低排序（并列按面板列顺序）取前 1/10，
  组内再做 Spearman 相关，用来观察因子在多头端的判别力。
"""

from __future__ import annotations

import numpy as np
import panelops

MIN_POOL = 20  # 全池 RankIC 至少要有这么多只有效股票
MIN_TOP = 10  # top 1/10 组内 RankIC 至少要有这么多只有效股票
TOP_DIVISOR = 10  # top 组的大小：池内前 1/10


def series(
    factor,
    pool,
    forward,
    first,
    *,
    min_pool=MIN_POOL,
    min_top=MIN_TOP,
):
    """返回 (全池 RankIC, top 1/10 组内 RankIC)，长度都是完整日期轴 T。

    - `factor`：窗口内的因子矩阵，行对应完整日期轴的 `first..T-1`；
    - `pool`：同形状的布尔股票池；
    - `forward`：完整历史的前向收益面板（`api._forward_return(api._adjusted(...))`）；
    - `first`：窗口第一行在完整日期轴上的下标。

    第 t 行 RankIC 用因子第 t-1 行（信号日）与 t 成交行的下一行收益；最后一行没有
    未来收益、窗口第一行之前及窗口第一行本身没有前置信号行，均为 NaN。
    不修改输入数组。
    """
    factor = np.asarray(factor, dtype=np.float64)
    pool = np.asarray(pool, dtype=bool)
    forward = np.asarray(forward, dtype=np.float64)
    if forward.ndim != 2:
        raise ValueError("forward 必须是二维 (T, n) 矩阵")
    rows, columns = forward.shape
    if first < 0 or first > rows:
        raise ValueError(f"first={first} 超出日期轴范围 [0, {rows}]")
    if factor.shape != (rows - first, columns) or pool.shape != factor.shape:
        raise ValueError("factor / pool 必须是窗口内的 (T - first, n) 矩阵")
    out_pool = np.full(rows, np.nan, dtype=np.float64)
    out_top = np.full(rows, np.nan, dtype=np.float64)
    if rows - first < 2:
        return out_pool, out_top

    x = np.ascontiguousarray(factor[:-1])
    ret = np.ascontiguousarray(forward[first + 1 :])
    eligible = np.isfinite(x)
    eligible &= pool[:-1]
    pairs = np.isfinite(ret)
    pairs &= eligible

    pool_ic = panelops.rank_ic(x, ret, mask=pairs)
    out_pool[first + 1 :] = np.where(pairs.sum(axis=1) >= min_pool, pool_ic, np.nan)

    # 即使全体列都入池也达不到门槛时，无须再计算头部相关。
    if np.isscalar(min_top) and (columns + TOP_DIVISOR - 1) // TOP_DIVISOR < min_top:
        return out_pool, out_top

    # 先按信号日选股，不能因为某列缺少下一期收益而让后一列递补。
    # 只在临时分数中取分界值。分界并列时，从原列序的末端剔除多余名额。
    for row, selected in zip(x, eligible, strict=True):
        scores = row[selected]
        if not scores.size:
            continue
        size = (scores.size + TOP_DIVISOR - 1) // TOP_DIVISOR
        scores.partition(-size)
        cutoff = scores[-size]
        selected &= row >= cutoff
        extra = np.count_nonzero(selected) - size
        if extra:
            ties = np.flatnonzero(selected & (row == cutoff))
            selected[ties[-extra:]] = False
    pairs &= eligible
    top_ic = panelops.rank_ic(x, ret, mask=pairs)
    out_top[first + 1 :] = np.where(pairs.sum(axis=1) >= min_top, top_ic, np.nan)
    return out_pool, out_top


def cumulative(values):
    """累计 RankIC：NaN 当 0，和 `metrics.curves` 的 cumsum 口径一致。"""
    array = np.asarray(values, dtype=np.float64)
    return np.cumsum(np.where(np.isnan(array), 0.0, array))
