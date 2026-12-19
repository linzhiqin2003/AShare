"""以转债交易日为轴的含息收益。交易日开盘前派息，随后撮合。"""

from dataclasses import dataclass

import numpy as np

from ashare.data.cb_rules import CBMarket


@dataclass(frozen=True)
class ForwardReturns:
    """行号指信号日。end 是实际退出行，−1 表示没有可用标签。"""

    values: np.ndarray
    end: np.ndarray
    counts: dict[str, int]


def forward_returns(
    cm: CBMarket, universe, horizon: int, *, max_carry=5, tax=0.20
) -> ForwardReturns:
    """T+1 买，计划持有 h 个交易日。被动退出后持现金，等待卖出最多至计划日后 max_carry 天。"""
    if type(horizon) is not int or horizon < 1:
        raise ValueError("持有期应为正整数")
    if type(max_carry) is not int or max_carry < 0 or not 0 <= tax <= 1:
        raise ValueError("顺延天数或票息税率无效")
    if cm.coupons is None:
        raise ValueError("须用 include_coupons=True 创建转债行情")
    eligible = np.asarray(universe, dtype=bool)
    t, n = cm.shape
    if eligible.shape != cm.shape:
        raise ValueError("券池和行情形状不一致")
    result = np.full(cm.shape, np.nan)
    end = np.full(cm.shape, -1, np.int32)
    span = 1 + horizon
    m = max(t - span, 0)
    counts = dict(
        truncated=int(eligible[m:].sum()),
        blocked_buy=0,
        unresolved=0,
        sold=0,
        redeemed=0,
        delayed=0,
        early=0,
    )
    if m == 0:
        return ForwardReturns(result, end, counts)
    market = cm.market
    buyable = eligible[:m] & market.can_buy[1 : m + 1]
    counts["blocked_buy"] = int(eligible[:m].sum() - buyable.sum())
    signal, col = np.nonzero(buyable)
    buy = signal + 1
    due = buy + horizon
    day = np.minimum(due, cm.exit_rows[col])
    # 同一只债所有起点共享下一可卖日。首次摘牌后禁止跨越摘牌寻找成交。
    rows = np.arange(t, dtype=np.int32)[:, None]
    sale = np.where(market.can_sell, rows, np.int32(t))
    np.minimum.accumulate(sale[::-1], axis=0, out=sale[::-1])
    sell = sale[day, col]
    stop = np.where(
        cm.panel["delist"].any(axis=0), cm.panel["delist"].argmax(axis=0), t
    )[col]
    actual = np.minimum(sell, stop)
    redeemed = stop <= sell
    ok = (actual < t) & (actual <= due + max_carry) & (actual > buy)
    ok &= ~redeemed | (np.isfinite(cm.redemption[col]) & (cm.exit_rows[col] <= stop))
    active = np.flatnonzero(ok)
    i, j = signal[active], col[active]
    lo, hi = buy[active], actual[active]
    cash = np.cumsum(cm.coupons, axis=0)
    coupons = (cash[hi, j] - cash[lo, j]) * (1 - tax)
    proceeds = np.where(redeemed[active], cm.redemption[j], market.exec_price[hi, j])
    result[i, j] = (proceeds + coupons) / market.exec_price[lo, j] - 1
    end[i, j] = hi
    counts.update(
        unresolved=int((~ok).sum()),
        sold=int((ok & ~redeemed).sum()),
        redeemed=int((ok & redeemed).sum()),
        delayed=int((ok & (actual > due)).sum()),
        early=int((ok & (actual < due)).sum()),
    )
    return ForwardReturns(result, end, counts)
