"""可转债（含可交换债）的回测规则：费用、交易单位、涨跌幅，以及「从可转债面板建 `panelbt.Market`」。

依据与未核实处（详见 docs/FUND_CB_DATA.md「回测规则」）：

- 印花税：债券交易不征。**已核实**。过户费：不收。按 0 处理。
- 佣金与经手费：默认含经手费、万 1、无最低收费。净佣金可另开 exchange_fees，费率见 docs/CB_BACKTEST.md。
- 交易单位：沪深两市都是 1 手 = 10 张（面值 1000 元），买入以 10 张为单位。**已核实**（沪市 2022 年
  起由「1 手 = 10 张」报价改为按张报价，最小单位仍为 10 张）。
- 交收：T+0（当日买入当日可卖）。日频回测里只是元数据。
- 涨跌幅（《可转换公司债券交易实施细则》，2022-08-01 起）：上市首日 +57.3% / −43.3%（相对发行价
  100 元），之后每天 ±20%（相对前收盘）。此前没有涨跌幅限制，只有盘中 20% / 30% 临时停牌——
  日线回测里按「无涨跌停」处理。**新规对存量债的生效日未逐只核实**（统一按 2022-08-01）。
- 强赎与到期（`cb_market` 默认就处理，不改 `panelbt`）：
  1. 过了最后交易日仍持有的，按赎回价了结：强赎用公告的赎回价（面值 + 当期应计利息，税前），到期用到期
     赎回价；数据里没有价格时按面值 100，诊断里计数。做法是在最后交易日之后、摘牌之前的行把估值价设为
     赎回价（这几行不能成交），`panelbt` 摘牌时按这个估值价了结；最后交易日与摘牌日相邻时，行情里的
     摘牌行往后挪一行。其他原因摘牌（违约、定向可转债等，没有赎回公告）的不知道兑付多少，仍按最后
     收盘了结（偏乐观），逐只列在诊断里。
  2. 强赎公告可知之后（`call_announced`）不再买入；到期的从清仓日起不再买入。
  3. `CBMarket.targets(weights)` 在最后交易日前 `exit_days` 个交易日（默认 1，0 为最后交易日当天）
     插入一次正常卖出：只对「最后交易日事先可知」的债（已公告实施强赎、到期赎回）做，按正常成交
     （佣金、滑点、交易单位、涨跌停都照常）。插入的那一行把其他持仓调回它们最近一次的目标权重。
  卖出（3）是默认用法，赎回价了结（1）是没卖掉时的兜底；两者的差别是最后几天的价格：转股溢价常常让
  最后收盘远高于赎回价（中位 1.42 倍），持有到摘牌的人只拿到赎回价。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date

import numpy as np
from panelbt.markets import FeeSchedule, MarketProfile

TICK = 0.001
LOT = 10.0
NEW_RULES = "20220801"

CB = MarketProfile(
    "China convertible bonds",
    "CNY",
    252,
    FeeSchedule((("1992-01-01", {}),)),
    lot_rule="direct",
    price_limits=True,
    sell_lock=0,
    regulatory_notes=(
        "no stamp duty or transfer fee on bonds",
        "T+0",
        "price limits from 2022-08-01",
    ),
)


def price_limits(dates, previous_close, first_day):
    """涨跌停价（T×N）。2022-08-01 前全为 NaN（无涨跌停）；之后首日按发行价 100 的 +57.3%/−43.3%，
    其余按前收盘 ±20%。first_day：T×N 布尔，上市首日。"""
    pc = np.asarray(previous_close, dtype=float)
    new = (np.asarray(dates) >= NEW_RULES)[:, None]
    up = np.where(first_day, 157.3, np.round(pc * 1.2 / TICK) * TICK)
    down = np.where(first_day, 56.7, np.round(pc * 0.8 / TICK) * TICK)
    return np.where(new, up, np.nan), np.where(new, down, np.nan)


@dataclass(frozen=True)
class PutEvent:
    """收盘申报回售，按每张回售价结算。默认仅在收盘低于回售价时行权。"""

    symbol: str
    put_date: str
    put_price: float
    only_if_below: bool = True

    def __post_init__(self):
        if (
            not _date(self.put_date)
            or not np.isfinite(self.put_price)
            or self.put_price <= 0
        ):
            raise ValueError("回售日期须为 YYYYMMDD，价格须为有限正数")


@dataclass(frozen=True)
class CBMarket:
    """可转债行情与规则。exit_rows：每列的清仓行（没有为 T）；redemption：每列的赎回价（没有为 NaN）。"""

    market: object
    dates: np.ndarray
    symbols: np.ndarray
    panel: object = field(repr=False)
    exit_rows: np.ndarray = field(default=None, repr=False)
    redemption: np.ndarray = field(default=None, repr=False)
    diagnostics: dict = field(default_factory=dict, repr=False)
    coupons: np.ndarray | None = field(default=None, repr=False)
    decision_rows: np.ndarray | None = field(default=None, repr=False)

    @property
    def shape(self):
        return self.market.shape

    def config(self, coupon_tax_rate=None, **overrides):
        """每只 10 张起、按 10 张递增。未指定票息税率时沿用引擎的税率（默认 0）。"""
        if coupon_tax_rate is not None:
            tax = overrides.setdefault("dividend_tax_rate", coupon_tax_rate)
            if not np.all(np.asarray(tax) == coupon_tax_rate):
                raise ValueError("coupon_tax_rate 与 dividend_tax_rate 冲突")
        return CB.config(lot_sizes=np.full(len(self.symbols), LOT), **overrides)

    def costs(
        self,
        *,
        commission_rate=1e-4,
        commission_min=0.0,
        slippage=5e-4,
        exchange_fees=False,
        **overrides,
    ):
        """免印花税、免过户费；佣金（含经手费）默认万 1、无最低收费，滑点默认万 5。"""
        days = np.asarray(
            [f"{d[:4]}-{d[4:6]}-{d[6:8]}" for d in self.dates], "datetime64[D]"
        )
        if exchange_fees:
            # 引擎只有逐日费率，旧制下沪深混合不能静默套用同一种费率。
            sh = np.char.endswith(self.symbols.astype(str), ".SH")
            sz = np.char.endswith(self.symbols.astype(str), ".SZ")
            old = self.dates < NEW_RULES
            if not (sh | sz).all() or (old.any() and sh.any() and sz.any()):
                raise ValueError("经手费需要沪深代码，20220801 前须按交易所分开回测")
            fee = np.where(old & sh.all(), 1e-6, 4e-5)
            overrides.setdefault("fee_rate_buy", fee)
            overrides.setdefault("fee_rate_sell", fee)
        return CB.costs(
            days,
            commission_rate=commission_rate,
            commission_min=commission_min,
            slippage=slippage,
            **overrides,
        )

    def apply_exit(self, weights):
        """稠密目标权重（T×N，全 NaN 行为不调仓）→ 加上清仓后的权重。

        对每个有清仓行的债：清仓行起它的目标一律为 0；若清仓行之前最近一次目标里它的权重大于 0 而清仓行
        本身不是调仓行，就在清仓行插入一行：其余列取最近一次目标权重，这只债为 0。
        """
        w = np.array(weights, dtype=float, copy=True)
        t, n = w.shape
        if (t, n) != self.shape:
            raise ValueError(f"weights 形状应为 {self.shape}")
        exits = self.exit_rows
        for row in sorted({int(r) for r in exits if r < t}):
            cols = np.flatnonzero(exits == row)
            active = np.flatnonzero(~np.all(np.isnan(w[: row + 1]), axis=1))
            if not len(active):
                continue
            last = active[-1]
            if last != row:
                intended = np.nan_to_num(w[last])
                if (intended[cols] > 0).any():
                    w[row] = intended
            later = ~np.all(np.isnan(w[row:]), axis=1)
            block = w[row:, :]
            block[np.ix_(later, cols)] = 0.0
        return w

    def targets(self, weights, *, exit=True, validate=True):
        """`panelbt.Targets`；exit=True（默认）时先 `apply_exit`。"""
        import panelbt as bt

        dense = self.apply_exit(weights) if exit else np.asarray(weights, dtype=float)
        return bt.Targets.from_dense(dense, validate=validate)


FIELDS = (
    "open",
    "high",
    "low",
    "close",
    "previous_close",
    "volume",
    "has_quote",
    "is_listed",
    "delist",
    "call_announced",
)
CALL_IMPLEMENTED = "公告实施强赎"
MATURITY = "公告到期赎回"


def _date(value):
    if isinstance(value, str) and len(value) == 8 and value.isdigit():
        try:
            return date.fromisoformat(value)
        except ValueError:
            pass
    return None


def _redemptions(calls, codes, *, before=None):
    """取第一次实施强赎公告，没有则取第一次到期赎回公告。"""
    if hasattr(calls, "collect"):
        calls = calls.collect()
    chosen = {}
    wanted = set(codes)
    for r in calls.iter_rows(named=True):
        code, status = r["symbol"], r["status"]
        if code not in wanted or status not in (MATURITY, CALL_IMPLEMENTED):
            continue
        key = (status == MATURITY, r.get("announcement_date") or "99991231")
        if before is not None:
            # 公告模式只能依第一次可知的退出通知行动，后来的公告不能替换旧决策。
            if key[1] >= before:
                continue
            key = (key[1], key[0])
        if code not in chosen or key < chosen[code][0]:
            chosen[code] = (key, r)
    return {code: row for code, (_, row) in chosen.items()}


def coupon_cashflows(
    funds, dates, symbols, *, delist=None, calls=None, exit_on_notice=False
):
    """按起息周年日生成税前每张票息。仅在请求窗口内找付息行和上一计息期利率。

    calls 接受公告表或按代码选出的公告字典；delist 可传入提前结算的摘牌掩码。
    """
    dates, symbols = np.asarray(dates), np.asarray(symbols)
    cash = np.zeros((len(dates), len(symbols)))
    diag = dict(coupon_payments=0, maturity_coupons_embedded=0, coupon_rate_missing=0)
    if not cash.size:
        return cash, diag
    if calls is None:
        calls = funds.table("cb", "calls")
    if not isinstance(calls, dict):
        calls = _redemptions(calls, symbols)
    fields = ["coupon_rate", "is_listed", "delist"]
    forced = any(
        r["status"] == CALL_IMPLEMENTED and "last_trade" not in r
        for r in calls.values()
    )
    if forced:
        fields.append("has_quote")
    p = funds.panel(
        "cb", fields, start=str(dates[0]), end=str(dates[-1]), symbols=list(symbols)
    )
    rows = np.searchsorted(p.dates, dates)
    if np.any(rows >= len(p.dates)) or not np.array_equal(p.dates[rows], dates):
        raise ValueError("付息日期轴与转债面板不一致")
    stops = np.asarray(p["delist"])[rows]
    if delist is not None:
        stops |= np.asarray(delist, dtype=bool)
    info = {
        r["symbol"]: r for r in funds.securities("cb").collect().iter_rows(named=True)
    }
    for j, code in enumerate(symbols):
        sec = info.get(code, {})
        start = _date(sec.get("value_date"))
        if start is None:
            continue
        maturity = _date(sec.get("maturity_date"))
        par = sec.get("par")
        if par is None or not np.isfinite(par) or par <= 0:
            par = 100.0
        call = calls.get(code, {})
        price = call.get("redemption_price")
        ended = np.flatnonzero(stops[:, j])
        stop = int(ended[0]) if len(ended) else len(dates)
        if call.get("status") == CALL_IMPLEMENTED:
            if "last_trade" in call:
                last = call["last_trade"]
                if last and exit_on_notice:
                    last = max(last, call["announcement_date"])
            else:
                q = np.flatnonzero(p["has_quote"][:, j])
                last = p.dates[q[-1]] if len(q) else None
                # 截短窗口末尾停牌不等于强赎。尚未公告时不能推断已经停止交易。
                if call.get("announcement_date", "99991231") >= dates[-1]:
                    last = None
                elif not len(q):
                    stop = 0
            if last:
                stop = min(stop, np.searchsorted(dates, last, side="right"))
        for year in range(
            max(start.year + 1, int(dates[0][:4])), int(dates[-1][:4]) + 1
        ):
            try:
                anniversary = start.replace(year=year)
            except ValueError:  # 闰日的平年周年日
                anniversary = date(year, 2, 28)
            pay = anniversary.strftime("%Y%m%d")
            if not dates[0] <= pay <= dates[-1]:
                continue
            i = int(np.searchsorted(dates, pay))
            if (
                maturity
                and abs((maturity - anniversary).days) <= 5
                and (
                    call.get("status") == MATURITY
                    and (not exit_on_notice or call["announcement_date"] < dates[i])
                    and price is not None
                    and np.isfinite(price)
                    and price > 0
                )
            ):
                diag["maturity_coupons_embedded"] += 1
                break
            if maturity and anniversary > maturity:
                break
            if i >= stop or not p["is_listed"][rows[i], j]:
                continue
            rate = p["coupon_rate"][rows[i - 1], j] if i else np.nan
            if not np.isfinite(rate) or rate < 0:
                rate = p["coupon_rate"][rows[i], j]
            if not np.isfinite(rate) or rate < 0:
                diag["coupon_rate_missing"] += 1
            elif rate > 0:
                cash[i, j] = par * rate
                diag["coupon_payments"] += 1
    return cash, diag


def _quote_end(funds, symbols):
    """完整面板上每只债的最后一个有行情日（YYYYMMDD；从没有行情为 None）。"""
    p = funds.panel("cb", ["has_quote"], symbols=symbols)
    has = np.asarray(p["has_quote"])
    dates = np.asarray(p.dates)
    out = []
    for j in range(has.shape[1]):
        q = np.flatnonzero(has[:, j])
        out.append(str(dates[q[-1]]) if len(q) else None)
    return out


def cb_market(
    funds,
    symbols=None,
    start=None,
    end=None,
    *,
    exec="open",
    exit_days=1,
    block_after_call=True,
    include_coupons: bool = False,
    put_events: Sequence[PutEvent] | None = None,
    mark_redemption_gap: bool = False,
    exit_on_notice: bool = False,
    validate=True,
):
    """从可转债面板建回测行情（`funds = ashare.data.open(root).funds()`）。

    可买卖：有成交（`has_quote`）、在上市期内、成交价不在涨跌停（2022-08-01 起）；强赎公告可知后不能买
    （block_after_call）。强赎与到期的处理见模块说明：没卖掉的按赎回价了结；`targets()` 默认在最后交易日前
    exit_days 个交易日清仓。默认不单独入账票息，include_coupons=True 时按周年日派息。
    mark_redemption_gap 为真时，窗口末尾未到摘牌日的停牌估值期也按赎回价估值。
    exit_on_notice 为真时，实施强赎或到期公告的下一交易日起清仓，不推断末次成交日。
    """
    import panelbt as bt
    from panelbt.markets.ashare import tradability

    if exec not in ("open", "close"):
        raise ValueError("exec: open 或 close")
    if not (isinstance(exit_days, int) and exit_days >= 0):
        raise ValueError("exit_days: 非负整数")
    p = funds.panel("cb", list(FIELDS), start=start, end=end, symbols=symbols)
    dates = np.asarray(p.dates)
    codes = np.asarray(p.symbols)
    t, n = len(dates), len(codes)
    if t == 0 or n == 0:
        raise ValueError("回测窗口必须包含交易日和转债")
    listed = np.asarray(p["is_listed"])
    first_day = listed & ~np.vstack([np.zeros((1, listed.shape[1]), bool), listed[:-1]])
    # 区间第一行不能凭「前一行不在上市期」判断首日：看完整面板的上市日。
    securities = funds.securities("cb").collect()
    listing = dict(
        zip(
            securities["symbol"].to_list(),
            securities["listing_date"].to_list(),
            strict=True,
        )
    )
    for j, s in enumerate(codes):
        first_day[0, j] = (
            listing.get(str(s)) is not None and dates[0] <= listing[str(s)] <= dates[0]
        )
    up, down = price_limits(dates, p["previous_close"], first_day)
    price = np.asarray(p[exec], dtype=float)
    ok = np.asarray(p["has_quote"]) & listed
    can_buy, can_sell = tradability(price, p["high"], p["low"], up, down, ~ok)
    close = np.where(np.isfinite(p["close"]), p["close"], np.nan)
    delist = np.asarray(p["delist"], dtype=bool).copy()

    # 赎回：每只债取第一次「实施强赎」公告，否则取「到期赎回」公告。
    chosen = _redemptions(
        funds.table("cb", "calls"), codes, before=dates[-1] if exit_on_notice else None
    )
    if not exit_on_notice:
        last_quote = _quote_end(funds, None if symbols is None else list(codes))
    redemption = np.full(n, np.nan)
    exit_rows = np.full(n, t, dtype=np.int64)
    decision_rows = np.full(n, t, dtype=np.int64)
    diag = dict(
        settled_at_redemption=0,
        redemption_price_missing=[],
        delisted_without_redemption=[],
        delist_row_moved=0,
        exits=0,
    )
    for j, code in enumerate(codes):
        code = str(code)
        stop = np.flatnonzero(delist[:, j])
        if code not in chosen:
            if len(stop):
                diag["delisted_without_redemption"].append(code)
            continue
        call = chosen[code]
        status, announced, value = (
            call["status"],
            call["announcement_date"],
            call["redemption_price"],
        )
        if exit_on_notice:
            row = int(np.searchsorted(dates, announced, side="right"))
            # 票息也不准从全段行情倒推交易截止日。缺公告价格时不假设面值兑付。
            call["last_trade"] = call.get("record_date")
            if len(stop) and stop[0] < row:
                diag["delisted_without_redemption"].append(code)
                continue
            exit_rows[j] = row
            can_buy[row:, j] = False
            diag["exits"] += 1
            if value is None or not np.isfinite(value) or value <= 0:
                diag["redemption_price_missing"].append(code)
                continue
            redemption[j] = value
            # 公告后有成交仍按市价，缺行情暂按已知兑付价估值。摘牌日才结算。
            end = int(stop[0]) if len(stop) else t
            gap = ~ok[row:end, j]
            close[row:end, j][gap] = value
            if len(stop):
                # 引擎按前一行估值变现。直接摘牌时先当日标价，下一行盘前到账。
                if end == row or ok[end - 1, j]:
                    close[end, j] = value
                    delist[end, j] = False
                    if end + 1 < t:
                        delist[end + 1, j] = True
                    diag["delist_row_moved"] += 1
                diag["settled_at_redemption"] += 1
            continue
        last = last_quote[j]
        call["last_trade"] = last
        if value is None or not np.isfinite(value):
            value = 100.0
            diag["redemption_price_missing"].append(code)
        redemption[j] = value
        if last is None:
            continue
        last_row = int(
            np.searchsorted(dates, last)
        )  # 区间内最后交易日所在行（可能为 T）
        if last_row >= t or dates[last_row] != last:
            last_row = t if last > dates[-1] else -1
        # 最后交易日之后、摘牌之前：估值价为赎回价，不能成交。
        if len(stop) and last_row >= 0:
            stop_row = int(stop[0])
            if stop_row <= last_row + 1 and last_row + 2 <= t:
                delist[stop_row:, j] = False
                if last_row + 2 < t:
                    delist[last_row + 2, j] = True
                stop_row = last_row + 2
                diag["delist_row_moved"] += 1
        elif (
            mark_redemption_gap
            and 0 <= last_row < t - 1
            and announced
            and announced < last
        ):
            # 窗口横跨停牌估值期、尚未包含摘牌日。
            stop_row = t
        else:
            stop_row = 0
        if 0 <= last_row and last_row + 1 < stop_row:
            close[last_row + 1 : stop_row, j] = value
            diag["settled_at_redemption"] += 1
        # 清仓行：最后交易日前 exit_days 个交易日；强赎的不早于公告可知那天（公告日的下一交易日），
        # 晚于最后交易日就不做（只能按赎回价了结）。
        if 0 <= last_row < t:
            if announced and announced < last:
                decision_rows[j] = last_row
            row = last_row - exit_days
            if status == CALL_IMPLEMENTED:
                row = max(row, int(np.searchsorted(dates, announced, side="right")))
            if 0 <= row <= last_row:
                exit_rows[j] = row
                can_buy[row:, j] = False
                diag["exits"] += 1
    if block_after_call:
        can_buy &= ~np.asarray(p["call_announced"], dtype=bool)
    if put_events:
        columns = {code: j for j, code in enumerate(codes)}
        diag["puts_exercised"] = []
        for event in sorted(put_events, key=lambda e: e.put_date):
            j = columns.get(event.symbol)
            i = np.searchsorted(dates, event.put_date)
            if j is None or i == t or dates[i] != event.put_date or not listed[i, j]:
                continue
            if delist[: i + 1, j].any() or (
                event.only_if_below and not (ok[i, j] and close[i, j] < event.put_price)
            ):
                continue
            # 当天正常撮合后行权。调整收盘估值，次日盘前兑付，不改当日开盘可买卖性。
            close[i, j] = event.put_price
            can_buy[i + 1 :, j] = can_sell[i + 1 :, j] = False
            delist[i + 1 :, j] = False
            if i + 1 < t:
                delist[i + 1, j] = True
            if decision_rows[j] >= i:
                decision_rows[j] = t
            diag["puts_exercised"].append((event.symbol, event.put_date))
    coupons = None
    if include_coupons:
        coupons, stats = coupon_cashflows(
            funds,
            dates,
            codes,
            delist=delist,
            calls=chosen,
            exit_on_notice=exit_on_notice,
        )
        diag.update(stats)
    market = bt.Market(
        np.where(ok, price, np.nan),
        close,
        can_buy,
        can_sell,
        volume=np.nan_to_num(np.asarray(p["volume"], dtype=float)),
        delist=delist,
        cash_div=coupons,
        validate=validate,
    )
    return CBMarket(
        market, dates, codes, p, exit_rows, redemption, diag, coupons, decision_rows
    )


__all__ = [
    "CB",
    "CBMarket",
    "PutEvent",
    "cb_market",
    "coupon_cashflows",
    "price_limits",
]
