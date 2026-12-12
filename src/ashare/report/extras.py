"""报告的补充内容：对比指数、胜率、个股贡献、收益分布与尾部、集中度。

都由 `build_tearsheet` 调用、写进报告数据的新键（`benchmarks`、`win_rates`、`contributions`、
`tails`、`concentration`），不改动原有的键；页面暂不显示（`render.compact` 会去掉它们）。
口径见 `docs/REPORT_NOTES.md`「补充内容」。
"""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
from panelbt import SparsePositions, TradesTable

from . import metrics as m
from .metrics import rnd

TOP_N = 10
ROLLING_YEARS = (1, 3, 5)
VAR_LEVELS = (0.95, 0.99)
WORST_N = 5


# ====================================================================== 对比指数
def bench_stats(r, br, bnav, bstart, dates, P) -> dict:
    """策略相对一条指数的全区间指标（只在指数有数据的重叠区间上算，口径同 summary）。"""
    o = bstart
    ro, bo = r[o + 1 :], br[o + 1 :]
    out = {
        "start": dates[o],
        "cumulative_return": rnd(bnav[-1] - 1),
        "annual_return": None,
        "annual_volatility": None,
        "sharpe": None,
        "max_drawdown": None,
        "strategy_annual_return": None,
        "excess_annual_return": None,
        "tracking_error": None,
        "information_ratio": None,
        "beta": None,
    }
    if len(bo) < 2:
        return out
    sa, ba = m.annual_return(ro, P), m.annual_return(bo, P)
    active = ro - bo
    te = m.volatility(active, P)
    out.update(
        annual_return=rnd(ba),
        annual_volatility=rnd(m.volatility(bo, P)),
        sharpe=rnd(m.sharpe(bo, P), 4),
        max_drawdown=rnd(m.max_drawdown_of_returns(bo)),
        strategy_annual_return=rnd(sa),
        excess_annual_return=rnd(sa - ba),
        tracking_error=rnd(te),
        information_ratio=rnd(active.mean() * P / te, 4) if te else None,
        beta=rnd(m.beta(ro, bo), 4),
    )
    return out


# ====================================================================== 胜率
def year_rows(nav, bnav, bstart, dates, year_list, partial_flags):
    """每年策略与指数的收益（期末 ÷ 期初 − 1），指数缺期初时为 None。"""
    ykeys = np.array([d[:4] for d in dates])
    out = []
    for y, partial in zip(year_list, partial_flags, strict=True):
        idxs = np.flatnonzero(ykeys == y)
        idxs = idxs[idxs >= 1]
        prev, last = int(idxs[0]) - 1, int(idxs[-1])
        s = nav[last] / nav[prev] - 1
        b = bnav[last] / bnav[prev] - 1 if prev >= bstart else None
        out.append((int(y), s, b, bool(partial)))
    return out


def win_rate(nav, bnav, bstart, dates, year_list, partial_flags, points) -> dict:
    """按年胜率和按月滚动持有期胜率。

    points：月末行号（首月不完整时不含基准日、末月不完整时不含末日），相邻两个相差一个月。
    """
    rows = []
    won = counted = 0
    partial_years = []
    for y, s, b, partial in year_rows(
        nav, bnav, bstart, dates, year_list, partial_flags
    ):
        w = None if b is None else bool(s > b)
        if partial:
            partial_years.append(y)
        elif w is not None:
            counted += 1
            won += w
        rows.append(
            {
                "year": y,
                "strategy": rnd(s),
                "benchmark": rnd(b),
                "excess": rnd(None if b is None else s - b),
                "won": w,
                "partial": partial,
            }
        )
    roll = {}
    pts = [p for p in points if p >= bstart]
    for k in ROLLING_YEARS:
        span = 12 * k
        res = []
        for i in range(len(pts) - span):
            a, b = pts[i], pts[i + span]
            sr, brr = nav[b] / nav[a] - 1, bnav[b] / bnav[a] - 1
            res.append((sr - brr, a, b, sr, brr))
        if not res:
            roll[f"{k}y"] = None
            continue
        worst = min(res, key=lambda x: (x[0], x[1]))
        roll[f"{k}y"] = {
            "windows": len(res),
            "won": int(sum(x[0] > 0 for x in res)),
            "ratio": rnd(sum(x[0] > 0 for x in res) / len(res), 4),
            "worst": {
                "start": dates[worst[1]],
                "end": dates[worst[2]],
                "strategy": rnd(worst[3]),
                "benchmark": rnd(worst[4]),
                "excess": rnd(worst[0]),
            },
        }
    return {
        "years_won": won,
        "years_counted": counted,
        "years_ratio": rnd(won / counted, 4) if counted else None,
        "partial_years": partial_years,
        "yearly": rows,
        "rolling": roll,
    }


def month_points(dates, month_last: dict, first_partial: bool, last_partial: bool):
    pts = [] if first_partial else [0]
    pts += [month_last[mk] for mk in month_last]
    if last_partial:
        pts = pts[:-1]
    return pts


# ====================================================================== 个股贡献
def marks(market, T: int, N: int, *, columns=None) -> np.ndarray:
    """引擎的估值价：缺收盘价时沿用前值，并按当天分红和送转调整。

    columns 可选，指定要估值的原始证券列；默认返回完整的 (T, N)。
    """
    axis = slice(None) if columns is None else columns
    width = N if columns is None else len(columns)
    close = np.asarray(market.close)
    actions = getattr(market, "actions", None)
    if actions is None:
        div = getattr(market, "cash_div", None)
        split = getattr(market, "split", None)
        div = None if div is None else np.asarray(div)
        split = None if split is None else np.asarray(split)
    else:
        days, cols, div, split = (
            actions.days,
            actions.cols,
            actions.cash_div,
            actions.split,
        )
        if columns is not None:
            local = np.full(N, -1, dtype=np.intp)
            local[columns] = np.arange(width)
            cols = local[cols]
            keep = cols >= 0
            days, cols, div, split = days[keep], cols[keep], div[keep], split[keep]
        ptr = np.searchsorted(days, np.arange(T + 1))

    out = np.empty((T, width))
    last = np.full(width, np.nan)
    for t in range(T):
        if t and actions is None:
            if div is not None:
                cash_div = np.asarray(div[t, axis], dtype=float)
                last = np.where(last > 0, np.maximum(last - cash_div, 0.0), last)
            if split is not None:
                last = last / np.asarray(split[t, axis], dtype=float)
        elif t and ptr[t] < ptr[t + 1]:
            events = slice(ptr[t], ptr[t + 1])
            event_cols = cols[events]
            prev = last[event_cols]
            last[event_cols] = (
                np.where(prev > 0, np.maximum(prev - div[events], 0.0), prev)
                / split[events]
            )
        quote = np.asarray(close[t, axis], dtype=float)
        last = np.where(np.isfinite(quote), quote, last)
        out[t] = last
    return out


def dense_columns(pos, cols):
    """按给定列号取出 (T, len(cols)) 持仓子矩阵，稀疏持仓不展开全宽矩阵。"""
    if not isinstance(pos, SparsePositions):
        return pos[:, cols]
    t, n = pos.shape
    out = np.zeros((t, len(cols)), dtype=np.float64)
    if not len(cols) or not pos.nnz:
        return out
    remap = np.full(n, -1, dtype=np.intp)
    remap[cols] = np.arange(len(cols))
    local = remap[pos.cols]
    keep = local >= 0
    if keep.any():
        rows = np.repeat(np.arange(t), np.diff(pos.indptr))
        out[rows[keep], local[keep]] = pos.shares[keep]
    return out


def _lookup_shares(pos, prev_days, cols):
    if not isinstance(pos, SparsePositions):
        return np.asarray(pos)[prev_days, cols]
    out = np.zeros(len(prev_days), dtype=np.float64)
    ptr, pcols, pshares = pos.indptr, pos.cols, pos.shares
    for i, (d, c) in enumerate(zip(prev_days, cols, strict=True)):
        lo, hi = int(ptr[d]), int(ptr[d + 1])
        if lo < hi:
            idx = int(np.searchsorted(pcols[lo:hi], c))
            if idx < hi - lo and pcols[lo + idx] == c:
                out[i] = pshares[lo + idx]
    return out


def _dividend_flows(result, market, T):
    actions = getattr(market, "actions", None)
    if actions is not None:
        take = (actions.days > 0) & (actions.cash_div != 0)
        days, cols, cash_div = (
            actions.days[take],
            actions.cols[take],
            actions.cash_div[take],
        )
    else:
        cd = getattr(market, "cash_div", None)
        if cd is None:
            return np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0)
        cd = np.asarray(cd)
        days, cols = np.nonzero(cd[1:])
        days += 1
        cash_div = cd[days, cols]
    shares = _lookup_shares(result.positions, days - 1, cols)
    gross = np.asarray(shares, dtype=float) * np.asarray(cash_div, dtype=float)
    take = gross != 0
    days, cols, gross = days[take], cols[take], gross[take]
    dtax = result.dividend_tax if result.dividend_tax is not None else np.zeros(T)
    pos_sum = np.zeros(T)
    np.add.at(pos_sum, days, np.maximum(gross, 0.0))
    rate = np.divide(dtax, pos_sum, where=pos_sum > 0, out=np.zeros(T))
    return days, cols, gross - np.where(gross > 0, gross * rate[days], 0.0)


def security_flows(result, market, T: int, N: int):
    """逐笔现金流，按成交、退市、分红排列，col 始终使用原始证券轴。

    返回 day、col、trade（买入为负）、fees（费用为正）、dividend（税后分红）、
    delist（退市清算所得）。
    """
    trades = TradesTable.from_trades(result.trades or ())
    events = result.delist_events or ()
    days, cols, net = _dividend_flows(result, market, T)
    day = np.concatenate(
        (trades.day, np.fromiter((e.day for e in events), np.int64), days)
    )
    col = np.concatenate(
        (trades.col, np.fromiter((e.col for e in events), np.int64), cols)
    )
    n = len(trades)
    after_events = n + len(events)
    trade, fees, div, delist = (np.zeros(len(day)) for _ in range(4))
    amt = np.abs(trades.qty) * trades.price
    trade[:n] = np.where(trades.qty > 0, -amt, amt)
    fees[:n] = trades.commission + trades.tax + trades.other_fee
    delist[n:after_events] = [e.proceeds for e in events]
    div[after_events:] = net
    return {
        "day": day,
        "col": col,
        "trade": trade,
        "fees": fees,
        "dividend": div,
        "delist": delist,
    }


def window_pnl(flows, value_a, value_b, a: int, b: int, N: int) -> dict:
    """区间 (a, b] 上每只证券的盈亏分解（金额）。

    price = 期末市值 − 期初市值 + 买卖成交额 + 退市所得；contribution = price + dividend − fees。
    """
    sel = (flows["day"] > a) & (flows["day"] <= b)
    c = flows["col"][sel]

    def agg(k):
        return np.bincount(c, weights=flows[k][sel], minlength=N)

    price = value_b - value_a + agg("trade") + agg("delist")
    dividend, fees = agg("dividend"), agg("fees")
    return {
        "price": price,
        "dividend": dividend,
        "fees": fees,
        "contribution": price + dividend - fees,
    }


def contributions(
    result, market, pos, equity, dates, symbols, names, windows, interest
) -> dict:
    """windows：[(键, a, b, partial)]，a 是期初行（基准日）、b 是期末行。"""
    T, N = pos.shape
    flows = security_flows(result, market, T, N)
    if isinstance(pos, SparsePositions):
        active = np.zeros(N, dtype=bool)
        active[pos.active_columns()] = True
    else:
        active = pos.any(axis=0)
    active[flows["col"]] = True
    cols = np.flatnonzero(active)
    columns = None if len(cols) == N else cols
    if isinstance(pos, SparsePositions):
        pos_sub = dense_columns(pos, cols)
    else:
        pos_sub = pos if columns is None else pos[:, cols]
    value = marks(market, T, N, columns=columns)
    np.nan_to_num(value, copy=False)
    np.multiply(pos_sub, value, out=value)
    value[pos_sub == 0] = 0.0
    cum_held = np.empty((T + 1, len(cols)), dtype=np.int64)
    cum_held[0] = 0
    np.cumsum(pos_sub > 0, axis=0, out=cum_held[1:])

    # 区间端点才恢复原证券轴，保留 NumPy 对全宽向量的浮点求和顺序。
    value_a, value_b = np.zeros(N), np.zeros(N)
    days = np.zeros(N, dtype=np.int64)
    out = []
    for key, a, b, partial in windows:
        value_a[cols], value_b[cols] = value[a], value[b]
        p = window_pnl(flows, value_a, value_b, a, b, N)
        days[cols] = cum_held[b + 1] - cum_held[a + 1]
        e0 = equity[a]
        touched = np.flatnonzero((days > 0) | (p["contribution"] != 0))
        order = sorted(touched, key=lambda i: (-p["contribution"][i], symbols[i]))

        def item(i, p=p, days=days, e0=e0):
            return {
                "symbol": symbols[i],
                "name": names.get(symbols[i]),
                "contribution": rnd(p["contribution"][i] / e0) if e0 > 0 else None,
                "pnl": rnd(p["contribution"][i], 2),
                "price": rnd(p["price"][i], 2),
                "dividend": rnd(p["dividend"][i], 2),
                "fees": rnd(p["fees"][i], 2),
                "holding_days": int(days[i]),
            }

        top = order[:TOP_N]
        bottom = [i for i in reversed(order) if i not in set(top)][:TOP_N]
        tot = float(p["contribution"].sum())
        out.append(
            {
                "period": key,
                "start": dates[a],
                "end": dates[b],
                "partial": partial,
                "securities": len(touched),
                "top": [item(i) for i in top],
                "bottom": [item(i) for i in bottom],
                "total_pnl": rnd(tot, 2),
                "total_price": rnd(p["price"].sum(), 2),
                "total_dividend": rnd(p["dividend"].sum(), 2),
                "total_fees": rnd(p["fees"].sum(), 2),
                "cash_interest": rnd(float(interest[a + 1 : b + 1].sum()), 2),
                "equity_change": rnd(equity[b] - e0, 2),
            }
        )
    return {"total": out[0], "yearly": out[1:]}


# ====================================================================== 尾部
def moments(x: np.ndarray):
    """总体偏度 m3 / m2^1.5 与超额峰度 m4 / m2² − 3；样本少于 3 个或方差为 0 时为 None。"""
    if len(x) < 3:
        return None, None
    d = x - x.mean()
    m2 = np.mean(d**2)
    if not m2 > 0:
        return None, None
    return float(np.mean(d**3) / m2**1.5), float(np.mean(d**4) / m2**2 - 3)


def var_cvar(x: np.ndarray, level: float):
    """历史法：VaR 为日收益的 (1 − level) 分位数（取不小于该概率的最小样本值，即经验分布的
    左逆），CVaR 为不高于它的样本均值；都是收益（亏损为负）。"""
    if len(x) == 0:
        return None, None
    s = np.sort(x)
    # 用十进制精确值算 ⌈n·(1 − level)⌉：浮点下 100 × (1 − 0.95) = 5.0000000000000044
    k = math.ceil(len(s) * (1 - Fraction(str(level)))) - 1
    q = s[max(k, 0)]
    return float(q), float(s[s <= q].mean())


def tails(r, br, dates, months, month_r, bmonth) -> dict:
    rr = r[1:]
    sk, ku = moments(rr)
    msk, mku = moments(np.asarray(month_r, dtype=float))
    order = sorted(range(1, len(r)), key=lambda i: (r[i], dates[i]))[:WORST_N]
    worst_days = [
        {
            "date": dates[i],
            "return": rnd(r[i], 6),
            "benchmark_return": None if br is None else rnd(br[i], 6),
        }
        for i in order
    ]
    morder = sorted(range(len(months)), key=lambda i: (month_r[i], months[i]))[:WORST_N]
    worst_months = [
        {
            "month": months[i],
            "return": rnd(month_r[i]),
            "benchmark_return": None if bmonth is None else rnd(bmonth[i]),
        }
        for i in morder
    ]
    var = {}
    for lv in VAR_LEVELS:
        v, c = var_cvar(rr, lv)
        tag = f"{round(lv * 100)}"
        var[f"var_{tag}"] = rnd(v)
        var[f"cvar_{tag}"] = rnd(c)
    best = (0, None, None)
    run, run_start = 0, None
    for i, x in enumerate(month_r):
        if x < 0:
            run_start = i if run == 0 else run_start
            run += 1
            if run > best[0]:
                best = (run, run_start, i)
        else:
            run = 0
    return {
        "daily_skew": rnd(sk, 4),
        "daily_kurtosis": rnd(ku, 4),
        "monthly_skew": rnd(msk, 4),
        "monthly_kurtosis": rnd(mku, 4),
        **var,
        "worst_days": worst_days,
        "worst_months": worst_months,
        "longest_losing_months": best[0],
        "longest_losing_start": None if best[1] is None else months[best[1]],
        "longest_losing_end": None if best[2] is None else months[best[2]],
    }


# ====================================================================== 集中度
def industry_ids(industry, label):
    """把行业矩阵的每格映射成整数编号（标签相同的编号相同）；返回 (编号矩阵, 标签列表)。"""
    ind = np.asarray(industry)
    flat = ind.ravel()
    cache: dict = {}
    labels: list[str] = []
    lab_id: dict[str, int] = {}
    try:
        uniq, inv = np.unique(flat, return_inverse=True)
        keys = list(uniq)
    except TypeError:  # 混合类型的对象数组
        keys, inv_l = [], []
        for x in flat:
            k = (type(x), x) if not isinstance(x, float) or x == x else ("nan",)
            if k not in cache:
                cache[k] = len(keys)
                keys.append(x)
            inv_l.append(cache[k])
        inv = np.asarray(inv_l)
    kid = []
    for k in keys:
        lab = label(k)
        if lab not in lab_id:
            lab_id[lab] = len(labels)
            labels.append(lab)
        kid.append(lab_id[lab])
    return np.asarray(kid, dtype=np.int64)[np.asarray(inv).ravel()].reshape(
        ind.shape
    ), labels


def concentration(pos, mark, long_value, equity, dates, ind_ids, n_labels) -> dict:
    """逐日：前十大持仓权重之和、有效持仓数 1 / Σ(wᵢ / Σw)²、第一大行业权重。

    权重口径与 `holdings_latest`、`industry_weights` 相同：持股数 × 估值价，按引擎的 long_value
    缩放后除以权益。pos、mark、ind_ids 使用同一证券轴，可以只传曾持仓的列。
    """
    T, _ = pos.shape
    top10 = np.full(T, np.nan)
    eff = np.full(T, np.nan)
    topind = np.full(T, np.nan)
    for d in range(T):
        held = np.flatnonzero(pos[d] > 0)
        if len(held) == 0:
            continue
        val = pos[d, held] * mark[d, held]
        val = np.where(np.isfinite(val), val, 0.0)
        total = val.sum()
        lv = long_value[d] if long_value is not None else total
        scale = lv / total if total > 0 else 0.0
        if not equity[d] > 0:
            continue
        w = val * scale / equity[d]
        s = w.sum()
        if not s > 0:
            continue
        k = min(TOP_N, len(w))
        top10[d] = np.sort(w)[::-1][:k].sum()
        eff[d] = 1.0 / np.sum((w / s) ** 2)
        if ind_ids is not None:
            topind[d] = np.bincount(
                ind_ids[d, held], weights=w, minlength=n_labels
            ).max()

    def stats(x):
        ok = np.flatnonzero(np.isfinite(x))
        if len(ok) == 0:
            return {"mean": None, "max": None, "max_date": None, "latest": None}
        j = ok[np.argmax(x[ok])]
        return {
            "mean": rnd(x[ok].mean()),
            "max": rnd(x[j]),
            "max_date": dates[j],
            "latest": rnd(x[-1]),
        }

    return {
        "days": int(np.isfinite(top10).sum()),
        "top10_weight": stats(top10),
        "effective_holdings": {
            k: (rnd(v, 2) if isinstance(v, float) else v) for k, v in stats(eff).items()
        },
        "top_industry_weight": stats(topind) if ind_ids is not None else None,
        "daily": {
            "top10_weight": [rnd(x, 5) for x in top10],
            "effective_holdings": [rnd(x, 3) for x in eff],
            "top_industry_weight": None
            if ind_ids is None
            else [rnd(x, 5) for x in topind],
        },
    }
