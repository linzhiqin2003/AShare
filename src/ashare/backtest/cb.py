"""可转债与正股的联合行情、转股结算、双低轮动和负溢价套利。"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date
from decimal import Decimal

import numpy as np
import panelbt as bt
from panelbt.markets import ASHARE

from ashare.data import CB_LOT as LOT
from ashare.data import CBMarket, PutEvent, cb_market

from .market import boards, market_inputs, required_fields


def _securities(funds):
    return {
        r["symbol"]: r for r in funds.securities("cb").collect().iter_rows(named=True)
    }


def _window(funds, fields, dates, symbols):
    p = funds.panel(
        "cb", fields, start=str(dates[0]), end=str(dates[-1]), symbols=list(symbols)
    )
    rows = np.searchsorted(p.dates, dates)
    if np.any(rows >= len(p.dates)) or not np.array_equal(p.dates[rows], dates):
        raise ValueError("请求日期不在转债面板中")
    return {name: np.asarray(p[name])[rows] for name in fields}


def in_conversion_period(funds, dates, symbols, *, is_listed=None) -> np.ndarray:
    """转股起止日均含当天。缺任一端点、未上市或已摘牌均不允许转股。"""
    dates, symbols = np.asarray(dates), np.asarray(symbols)
    if not len(dates) or not len(symbols):
        return np.zeros((len(dates), len(symbols)), dtype=bool)
    if is_listed is None:
        is_listed = _window(funds, ["is_listed"], dates, symbols)["is_listed"]
    info = _securities(funds)
    out = np.zeros((len(dates), len(symbols)), dtype=bool)
    for j, code in enumerate(symbols):
        sec = info.get(code, {})
        first, last = sec.get("conversion_start"), sec.get("conversion_end")
        if first and last:
            out[
                np.searchsorted(dates, first) : np.searchsorted(
                    dates, last, side="right"
                ),
                j,
            ] = True
    return out & np.asarray(is_listed, dtype=bool)


def _stamp(day):
    return 1e-3 if str(day).replace("-", "") < "20230828" else 5e-4


def _exchange(qty, price, par=100.0):
    """十进制按整笔面额取整，防止浮点整除少一股。"""
    if not (
        np.isfinite(price)
        and price > 0
        and np.isfinite(par)
        and par > 0
        and qty > 0
        and int(qty) == qty
    ):
        raise ValueError("转股价和面值须为有限正数，张数须为正整数")
    shares, remainder = divmod(Decimal(str(par)) * int(qty), Decimal(str(price)))
    return int(shares), float(remainder)


def conversion_proceeds_per_bond(
    conversion_price,
    stock_exec_price,
    *,
    qty=1,
    par=100.0,
    stock_sell_commission=2.5e-4,
    stock_stamp_tax=5e-4,
    stock_transfer_fee=1e-5,
    sale_date=None,
) -> float:
    """按整笔 qty 张折股、退款后折算为每张净收入。传入卖出日时按该日确定印花税。"""
    shares, remainder = _exchange(qty, conversion_price, par)
    if sale_date is not None:
        stock_stamp_tax = _stamp(sale_date)
    if not np.isfinite(stock_exec_price) or stock_exec_price <= 0:
        raise ValueError("卖出价须为有限正数")
    gross = shares * stock_exec_price
    return (
        gross
        - gross * (stock_sell_commission + stock_stamp_tax + stock_transfer_fee)
        + remainder
    ) / qty


@dataclass(frozen=True)
class CBStockMarket:
    """转债在前，正股在后。映射值是联合行情的绝对列号。"""

    market: bt.Market
    dates: np.ndarray
    cb_symbols: np.ndarray
    stock_symbols: np.ndarray
    cb_to_stock_col: dict[int, int]
    conversion_price: np.ndarray
    in_conversion_period: np.ndarray
    stock_can_sell: np.ndarray
    board: np.ndarray
    cb: CBMarket
    cb_rows: np.ndarray

    @property
    def symbols(self):
        return np.concatenate((self.cb_symbols, self.stock_symbols))

    @property
    def shape(self):
        return self.market.shape

    def config(self, **overrides):
        """按列设置申报单位。转股直接交付整数股，不受正股买入起点限制。"""
        minimum, step = ASHARE.quantities(board=self.board)
        lots = np.full(len(self.cb_symbols), LOT)
        overrides.setdefault("min_qty", np.r_[lots, minimum])
        overrides.setdefault("qty_step", np.r_[lots, step])
        return bt.Config(**overrides)

    def costs(
        self, *, commission_rate=1e-4, commission_min=0.0, slippage=5e-4, **overrides
    ):
        """联合撮合的公共基准按债券收费。转股驱动另按正股实际卖出日结算。"""
        return replace(self.cb, dates=self.dates).costs(
            commission_rate=commission_rate,
            commission_min=commission_min,
            slippage=slippage,
            **overrides,
        )


def _joint(funds, cm, stock_data, exec, validate):
    info = _securities(funds)
    underlying = [info.get(s, {}).get("stock_symbol") for s in cm.symbols]
    axes = stock_data.panel([])
    available = set(axes.symbols)
    stocks = sorted({s for s in underlying if s and s in available})
    dates, rows, _ = np.intersect1d(cm.dates, axes.dates, return_indices=True)
    if not len(dates):
        raise ValueError("转债和股票面板没有共同交易日")
    m = len(cm.symbols)
    col = {s: m + k for k, s in enumerate(stocks)}
    mapping = {j: col[s] for j, s in enumerate(underlying) if s in col}
    # Data.panel 指定任意列会为每个字段落一个临时文件。直接切只读日期视图，
    # 在内存中按联合市场的列序抽取，避免同时产生十几份磁盘投影。
    window = dict(start=str(dates[0]), end=str(dates[-1]))
    fields = required_fields(exec)
    try:
        panel = stock_data.panel(list(fields), **window)
    except (FileNotFoundError, KeyError):
        if exec != "open":
            raise
        fields = required_fields(exec, masks=False)
        panel = stock_data.panel(list(fields), **window)
    columns = {s: j for j, s in enumerate(panel.symbols)}
    indices = np.searchsorted(panel.dates, dates)
    selection = np.ix_(indices, np.asarray([columns[s] for s in stocks], dtype=int))
    inputs = market_inputs({name: panel[name][selection] for name in fields}, exec)
    merged = {}
    for name, stock in inputs.items():
        bond = getattr(cm.market, name)
        if bond is None:
            bond = np.full(cm.shape, 1.0 if name == "split" else 0.0)
        merged[name] = np.concatenate((bond[rows], stock), axis=1)
    market = bt.Market(**merged, validate=validate)
    cp = _window(funds, ["conversion_price"], dates, cm.symbols)["conversion_price"]
    period = in_conversion_period(
        funds, dates, cm.symbols, is_listed=cm.panel["is_listed"][rows]
    )
    return CBStockMarket(
        market,
        dates,
        cm.symbols,
        np.asarray(stocks, dtype=str),
        mapping,
        cp,
        period,
        market.can_sell[:, m:],
        boards(stock_data.securities(), stocks),
        cm,
        rows,
    )


def cb_stock_market(
    funds,
    stock_data,
    symbols=None,
    start=None,
    end=None,
    *,
    exec="open",
    include_coupons=True,
    validate=True,
) -> CBStockMarket:
    """在共同交易日合并转债与去重正股。无正股映射的转债仍保留，但不可转股。"""
    cm = cb_market(
        funds,
        symbols,
        start,
        end,
        exec=exec,
        include_coupons=include_coupons,
        mark_redemption_gap=True,
        validate=validate,
    )
    return _joint(funds, cm, stock_data, exec, validate)


def _rebalance_rows(dates, rebalance):
    if rebalance == "day":
        return range(1, len(dates))
    if rebalance == "week":
        keys = [date.fromisoformat(str(d)).isocalendar()[:2] for d in dates]
    elif rebalance == "month":
        keys = [d[:6] for d in dates]
    else:
        raise ValueError("rebalance 应为 day、week 或 month")
    return [i for i in range(1, len(keys)) if keys[i] != keys[i - 1]]


def double_low_weights(
    funds,
    *,
    start=None,
    end=None,
    symbols=None,
    top_n=20,
    rebalance="week",
    max_price=130.0,
    max_premium=0.50,
    min_remaining_size=1e8,
    min_amount=1e6,
    exclude_call_announced=True,
    require_conversion_period=False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回成交日权重、日期、代码。每期首日用前一交易日收盘信号，整行 NaN 表示不调仓。"""
    if not isinstance(top_n, int) or top_n <= 0:
        raise ValueError("top_n 须为正整数")
    fields = [
        "is_listed",
        "has_quote",
        "close",
        "conversion_premium",
        "remaining_size",
        "amount",
        "call_announced",
        "days_to_maturity",
        "double_low",
    ]
    p = funds.panel("cb", fields, start=start, end=end, symbols=symbols)
    scores = np.asarray(p["double_low"])
    eligible = (
        p["is_listed"]
        & p["has_quote"]
        & (p["close"] <= max_price)
        & (p["conversion_premium"] <= max_premium)
        & (p["remaining_size"] >= min_remaining_size)
        & (p["amount"] >= min_amount)
        & (p["days_to_maturity"] > 30)
        & np.isfinite(scores)
    )
    if exclude_call_announced:
        eligible &= ~p["call_announced"]
    if require_conversion_period:
        eligible &= in_conversion_period(
            funds, p.dates, p.symbols, is_listed=p["is_listed"]
        )
    weights = np.full(scores.shape, np.nan)
    for i in _rebalance_rows(p.dates, rebalance):
        signal = i - 1
        candidates = np.flatnonzero(eligible[signal])
        chosen = candidates[
            np.argsort(scores[signal, candidates], kind="stable")[:top_n]
        ]
        weights[i] = 0.0
        if len(chosen):
            weights[i, chosen] = 1 / len(chosen)
            # 分散在不同列的等权求和可能多出一个浮点尾数。保持等权并守住现金上限。
            while weights[i].sum() > 1.0:
                weights[i, chosen] = np.nextafter(weights[i, chosen], 0.0)
    return weights, p.dates, p.symbols


@dataclass(frozen=True)
class ConversionEvent:
    """一笔已卖出的转股。原始折股数与送转后的卖出数量分列。"""

    symbol: str
    decision_date: str
    sale_date: str
    bond_qty: int
    conversion_price: float
    stock_shares: int
    cash_remainder: float
    stock_sale_price: float
    stock_fees: float
    net_proceeds: float
    redemption_alternative: float
    stock_symbol: str
    shares_sold: float
    stock_dividends: float
    stock_stamp_tax: float


@dataclass(frozen=True)
class DiscountTrade:
    """折价套利的一次完整往返。买价已含滑点，成本另含买入佣金。"""

    conversion: ConversionEvent
    buy_price: float
    buy_commission: float
    cost: float

    @property
    def pnl(self):
        return self.conversion.net_proceeds - self.cost

    @property
    def spread(self):
        return self.pnl / self.cost


@dataclass
class _Lot:
    day: int
    col: int
    stock: int
    qty: int
    price: float
    shares: int
    remainder: float
    mark: float
    alternative: float
    held: float
    dividends: float = 0.0
    buy_price: float = 0.0
    buy_commission: float = 0.0


class _StockBook:
    """两种策略共用的逐笔交收。只读当天行情；正股不足一手也一次卖清。"""

    def __init__(self, joint, commission, slippage, max_wait=None):
        self.joint = joint
        self.commission = commission
        self.slippage = slippage
        self.max_wait = max_wait
        self.pending: list[_Lot] = []
        self.events: list[ConversionEvent] = []
        self.trades: list[DiscountTrade] = []
        self.expired = []
        t = len(joint.cb.dates)
        self.positions = np.zeros((t, len(joint.stock_symbols)))
        self.value = np.zeros(t)
        self.cash = np.zeros(t)
        self.fees = np.zeros((t, 4))
        self.dividends = np.zeros(t)

    def convert(self, i, j, qty, *, alternative=0.0, buy_price=0.0, buy_commission=0.0):
        joint = self.joint
        stock = joint.cb_to_stock_col[j]
        price = joint.conversion_price[i, j]
        shares, remainder = _exchange(qty, price)
        mark = joint.market.close[i, stock]
        if not np.isfinite(mark) or mark <= 0:
            # 当日停牌时用折股成本暂估，不取未来的复牌价。
            mark = price
        self.pending.append(
            _Lot(
                joint.cb_rows[i],
                j,
                stock,
                int(qty),
                price,
                shares,
                remainder,
                mark,
                alternative,
                shares,
                buy_price=buy_price,
                buy_commission=buy_commission,
            )
        )

    def advance(self, day, i):
        """开盘处理昨日以前转入的正股。i 为空表示当天只有债券市场有数据。"""
        joint = self.joint
        market = joint.market
        date_code = str(joint.cb.dates[day])
        remaining = []
        for lot in self.pending:
            k = lot.stock
            if i is not None:
                div = market.cash_div[i, k] * lot.held
                self.cash[day] += div
                self.dividends[day] += div
                lot.dividends += div
                split = market.split[i, k]
                lot.held *= split
                close = market.close[i, k]
                lot.mark = (
                    close
                    if np.isfinite(close) and close > 0
                    else (lot.mark - market.cash_div[i, k]) / split
                )
                if (
                    market.can_sell[i, k]
                    and np.isfinite(market.exec_price[i, k])
                    and market.exec_price[i, k] > 0
                ):
                    self._sell(lot, day, date_code, market.exec_price[i, k])
                    continue
            if self.max_wait is not None and day - lot.day >= self.max_wait:
                # 整个等待期都无法卖出，至此才兑现约定的赎回兜底。
                self.cash[day] += lot.alternative - lot.dividends
                self.expired.append((str(joint.cb_symbols[lot.col]), date_code))
                continue
            remaining.append(lot)
        self.pending = remaining

    def mark(self, day):
        for lot in self.pending:
            self.positions[day, lot.stock - len(self.joint.cb_symbols)] += lot.held
            self.value[day] += lot.mark * lot.held + lot.remainder

    def _sell(self, lot, day, date_code, raw):
        joint = self.joint
        price = raw * (1 - self.slippage)
        gross = lot.held * price
        stamp = _stamp(date_code)
        fee = gross * (self.commission + stamp + 1e-5)
        self.fees[day] += (
            gross * self.commission,
            gross * stamp,
            gross * 1e-5,
            lot.held * (raw - price),
        )
        net = gross - fee + lot.remainder
        self.cash[day] += net
        event = ConversionEvent(
            str(joint.cb_symbols[lot.col]),
            str(joint.cb.dates[lot.day]),
            date_code,
            lot.qty,
            lot.price,
            lot.shares,
            lot.remainder,
            price,
            fee,
            net + lot.dividends,
            lot.alternative,
            str(joint.stock_symbols[lot.stock - len(joint.cb_symbols)]),
            lot.held,
            lot.dividends,
            gross * stamp,
        )
        self.events.append(event)
        if lot.buy_price:
            self.trades.append(
                DiscountTrade(
                    event,
                    lot.buy_price,
                    lot.buy_commission,
                    lot.qty * lot.buy_price + lot.buy_commission,
                )
            )


@dataclass(frozen=True)
class CBBacktestResult:
    """原生债券账户结果及转股明细。正股持仓按 stock_symbols 单独列示。"""

    result: bt.Result
    market: CBMarket
    redemption_mode: str
    conversions: list[ConversionEvent]
    summary: dict
    stock_symbols: np.ndarray
    stock_positions: np.ndarray
    diagnostics: dict

    @property
    def dates(self):
        return self.market.dates

    @property
    def symbols(self):
        return self.market.symbols

    @property
    def nav(self):
        return self.result.nav

    @property
    def cash(self):
        return self.result.cash

    @property
    def positions(self):
        return self.result.positions


def _decisions(joint, positions, commission, slippage):
    """只从决策行取实际持仓、转股价、正股收盘和当时已公告的赎回价。"""
    cm = joint.cb
    rows = {d: i for i, d in enumerate(joint.cb_rows)}
    decisions = {}
    for j, k in joint.cb_to_stock_col.items():
        day = cm.decision_rows[j]
        i = rows.get(day)
        if i is None or not joint.in_conversion_period[i, j]:
            continue
        cols, qty = positions.row(day)
        idx = np.searchsorted(cols, j)
        if idx == len(cols) or cols[idx] != j:
            continue
        q = int(qty[idx])
        cp = joint.conversion_price[i, j]
        close = joint.market.close[i, k]
        if not (
            q > 0 and np.isfinite(cp) and cp > 0 and np.isfinite(close) and close > 0
        ):
            continue
        estimate = conversion_proceeds_per_bond(
            cp,
            close * (1 - slippage),
            qty=q,
            stock_sell_commission=commission,
            sale_date=joint.dates[i],
        )
        if estimate > cm.redemption[j]:
            decisions[day, j] = q
    return decisions


def _settle(joint, decisions, weights, costs, config, commission, slippage, max_wait):
    """T+1 盘前摘除已转债券，同时冲掉引擎的退市回款。正股出售后现金才能再投资。"""
    cm = joint.cb
    t, _ = cm.shape
    book = _StockBook(joint, commission, slippage, max_wait)
    delist = cm.market.delist.copy()
    coupons = cm.coupons
    cancel = np.zeros(t)
    daily = {}
    for (day, j), qty in decisions.items():
        daily.setdefault(day, []).append((j, qty))
        if day + 1 < t:
            delist[day + 1 :, j] = False
            delist[day + 1, j] = True
            # 公司行为先于摘牌。已交付的债券不能再领次日票息。
            if coupons is not None and coupons[day + 1, j]:
                if coupons is cm.coupons:
                    coupons = coupons.copy()
                coupons[day + 1, j] = 0.0
            cancel[day + 1] += qty * cm.market.close[day, j] * config.delist_recovery
    market = replace(cm.market, delist=delist, cash_div=coupons)
    flows = np.broadcast_to(config.cash_flow, (t,))
    sim = bt.Simulator(market, costs, replace(config, cash_flow=0.0))
    rows = {d: i for i, d in enumerate(joint.cb_rows)}
    # 转股日收盘把债券换成股票和零头应收款；次日盘前实际移出引擎。
    for day in range(t):
        i = rows.get(day)
        book.advance(day, i)
        flow = flows[day] + book.cash[day] - cancel[day]
        sim.step(weights[day], flow=flow if flow else None)
        for j, qty in daily.get(day, ()):
            book.convert(i, j, qty, alternative=qty * cm.redemption[j])
        book.mark(day)
    return sim.result(), book


def _combine(result, cm, config, decisions, book):
    """还原合并账户，内部划转不作为外部申赎，不重复记录债券和正股市值。"""
    p = result.positions
    keep = np.ones(p.nnz, dtype=bool)
    extra = book.value.copy()
    for (day, j), qty in decisions.items():
        cols, _ = p.row(day)
        keep[p.indptr[day] + np.searchsorted(cols, j)] = False
        extra[day] -= qty * cm.market.close[day, j]
    result.positions = bt.SparsePositions(
        p.shape, np.r_[0, np.cumsum(keep)][p.indptr], p.cols[keep], p.shares[keep]
    )
    result.delist_events = [
        e for e in result.delist_events if (e.day - 1, e.col) not in decisions
    ]
    result.equity = result.equity + extra
    result.long_value = result.long_value + extra
    result.nav = result.equity / config.initial_cash
    result.cash_flow = (
        np.broadcast_to(config.cash_flow, result.nav.shape).copy()
        + result.withdrawal_shortfall
    )
    previous = np.r_[config.initial_cash, result.equity[:-1]] + result.cash_flow
    result.returns = (
        np.divide(
            result.equity, previous, out=np.ones_like(previous), where=previous > 0
        )
        - 1
    )
    result.unit_nav = np.cumprod(1 + result.returns)
    result.commission = result.commission + book.fees[:, 0]
    result.tax = result.tax + book.fees[:, 1]
    result.other_fee = result.other_fee + book.fees[:, 2]
    result.slippage_cost = result.slippage_cost + book.fees[:, 3]
    result.dividend_gross = result.dividend_gross + book.dividends


def _convert(joint, weights, costs, config, commission, slippage, max_wait):
    """用成交后的实际张数折股。前一笔卖款可能改变后来买入量，按时间先后校正至逐笔相符。"""
    cm = joint.cb
    sparse = replace(config, record_positions="sparse")
    result = bt.run(cm.market, cm.targets(weights, exit=False), costs, sparse)
    book = None
    decisions = {}
    # 每轮至少确定一个新的决策日。第 d 日的实际张数只受 d 以前的转股影响。
    for _ in range(len(set(cm.decision_rows)) + 1):
        updated = _decisions(joint, result.positions, commission, slippage)
        if updated == decisions:
            break
        decisions = updated
        result, book = _settle(
            joint, decisions, weights, costs, sparse, commission, slippage, max_wait
        )
    else:
        raise RuntimeError("转股交收未能与实际持仓对齐")
    if book is not None:
        _combine(result, cm, config, decisions, book)
    if not config.records_positions:
        result.positions = None
    elif config.record_positions != "sparse":
        result.positions = result.positions.todense()
    return result, book


def run_cb_backtest(
    funds,
    weights,
    *,
    stock_data=None,
    start=None,
    end=None,
    symbols=None,
    exec="open",
    redemption_mode="exit",
    exit_days=1,
    include_coupons=True,
    coupon_tax_rate=0.20,
    put_events=None,
    commission_rate=1e-4,
    slippage=5e-4,
    initial_cash=1e7,
    record_trades=True,
    record_positions="sparse",
    max_t1_wait=5,
    stock_commission=2.5e-4,
    exchange_fees=False,
    **config_overrides,
) -> CBBacktestResult:
    """按成交日目标回测。三种模式分别提前卖出、持有赎回、在最后交易日收盘择优转股。"""
    if redemption_mode not in ("exit", "redemption", "convert"):
        raise ValueError("redemption_mode 应为 exit、redemption 或 convert")
    if not isinstance(max_t1_wait, int) or max_t1_wait < 1:
        raise ValueError("max_t1_wait 须为正整数")
    if initial_cash <= 0 or not 0 <= slippage < 1 or stock_commission < 0:
        raise ValueError("初始资金须为正，滑点须在 [0,1) 内，佣金不能为负")
    cm = cb_market(
        funds,
        symbols,
        start,
        end,
        exec=exec,
        exit_days=exit_days,
        include_coupons=include_coupons,
        put_events=put_events,
        mark_redemption_gap=True,
    )
    weights = np.asarray(weights, dtype=float)
    if weights.shape != cm.shape:
        raise ValueError(f"weights 形状应为 {cm.shape}")
    config = cm.config(
        coupon_tax_rate=coupon_tax_rate,
        initial_cash=initial_cash,
        record_trades=record_trades,
        record_positions=record_positions,
        **config_overrides,
    )
    costs = cm.costs(
        commission_rate=commission_rate, slippage=slippage, exchange_fees=exchange_fees
    )
    diagnostics = cm.diagnostics.copy()
    stocks = np.array([], dtype=str)
    book = None
    if redemption_mode == "convert" and stock_data is not None:
        joint = _joint(funds, cm, stock_data, exec, True)
        stocks = joint.stock_symbols
        diagnostics["unmapped_bonds"] = len(cm.symbols) - len(joint.cb_to_stock_col)
        result, book = _convert(
            joint, weights, costs, config, stock_commission, slippage, max_t1_wait
        )
    else:
        if redemption_mode == "convert":
            diagnostics["unmapped_bonds"] = len(cm.symbols)
        result = bt.run(
            cm.market,
            cm.targets(weights, exit=redemption_mode == "exit"),
            costs,
            config,
        )
    conversions = book.events if book else []
    positions = book.positions if book else np.zeros((len(cm.dates), len(stocks)))
    coupons = result.dividend_gross - result.dividend_tax
    if book:
        coupons = coupons - book.dividends
        diagnostics.update(expired=book.expired, pending=len(book.pending))
    metrics = bt.metrics.summarize(result)
    summary = dict(
        total_return=metrics["cumulative_return"],
        cagr=metrics["annual_return"],
        max_drawdown=metrics["max_drawdown"],
        final_nav=float(result.nav[-1]),
        n_conversions=len(conversions),
        coupon_cash_total=float(coupons.sum()),
    )
    return CBBacktestResult(
        result,
        cm,
        redemption_mode,
        conversions,
        summary,
        stocks,
        positions,
        diagnostics,
    )


def compare_redemption_modes(funds, weights, **kwargs) -> dict[str, CBBacktestResult]:
    """复用同一组目标与参数；每个结果的 summary 含收益、回撤、净值、转股数和税后票息。"""
    return {
        mode: run_cb_backtest(funds, weights, redemption_mode=mode, **kwargs)
        for mode in ("exit", "redemption", "convert")
    }


@dataclass(frozen=True)
class DiscountArbResult:
    """逐日收盘账。买入即申请转股，收盘债券仓位为零，正股按实际可卖日出账。"""

    dates: np.ndarray
    cb_symbols: np.ndarray
    stock_symbols: np.ndarray
    nav: np.ndarray
    cash: np.ndarray
    equity: np.ndarray
    bond_positions: np.ndarray
    stock_positions: np.ndarray
    bond_purchases: np.ndarray
    trades: list[DiscountTrade]
    conversions: list[ConversionEvent]
    win_rate: float
    average_spread: float


def _buy_basket(joint, day, picks, cash, commission, slippage):
    """逐日子账户仅撮合买债。当天收盘全部交付，次日从上日余款和卖股净收款开始。"""
    price = joint.market.exec_price[day, picks][None, :]
    allowed = np.ones(price.shape, dtype=bool)
    market = bt.Market(price, price, allowed, allowed)
    config = bt.Config(initial_cash=cash, min_qty=LOT, qty_step=LOT, record_trades=True)
    costs = bt.Costs(
        commission_rate=commission,
        commission_min=0,
        fee_rate_buy=0,
        fee_rate_sell=0,
        tax_sell=0,
        slippage=slippage,
    )
    sim = bt.Simulator(market, costs, config)
    sim.step(np.full(len(picks), 1 / len(picks)))
    return sim.result()


def discount_arb_backtest(
    funds,
    stock_data,
    *,
    start=None,
    end=None,
    symbols=None,
    min_discount=0.015,
    max_positions=10,
    min_amount=5e6,
    initial_cash=1e7,
    cb_commission=1e-4,
    stock_commission=2.5e-4,
    slippage=5e-4,
) -> DiscountArbResult:
    """昨日收盘折价排序，今日开盘成交后转股，下一交易日起逐笔卖出。未售正股占用名额和资金。"""
    if not isinstance(max_positions, int) or max_positions < 1 or initial_cash <= 0:
        raise ValueError("持仓上限须为正整数，初始资金须为正")
    if (
        min_discount < 0
        or min_amount < 0
        or not 0 <= slippage < 1
        or min(cb_commission, stock_commission) < 0
    ):
        raise ValueError("折价、成交额、佣金不能为负，滑点须在 [0,1) 内")
    joint = cb_stock_market(
        funds, stock_data, symbols, start, end, include_coupons=False
    )
    dates, codes = joint.dates, joint.cb_symbols
    m, t = len(codes), len(dates)
    p = _window(
        funds,
        ["conversion_premium", "amount", "call_announced", "has_quote"],
        dates,
        codes,
    )
    premium = p["conversion_premium"]
    eligible = (
        joint.in_conversion_period
        & p["has_quote"]
        & ~p["call_announced"]
        & np.isfinite(premium)
        & (premium <= -min_discount)
        & (p["amount"] >= min_amount)
    )
    tradable = np.zeros_like(eligible)
    for j, k in joint.cb_to_stock_col.items():
        tradable[:, j] = joint.market.can_sell[:, k]
    eligible &= tradable
    cash = np.empty(t)
    purchases = np.zeros((t, m))
    book = _StockBook(joint, stock_commission, slippage)
    balance = initial_cash
    for i, day in enumerate(joint.cb_rows):
        book.advance(day, i)
        balance += book.cash[day]
        slots = max_positions - len(book.pending)
        if i and slots > 0 and balance > 0:
            candidates = np.flatnonzero(eligible[i - 1])
            picks = candidates[
                np.argsort(premium[i - 1, candidates], kind="stable")[:slots]
            ]
            # 今日只检查已知的转股资格和开盘能否成交，不用今日收盘溢价重新排序。
            cp = joint.conversion_price[i, picks]
            valid = (
                joint.market.can_buy[i, picks]
                & joint.in_conversion_period[i, picks]
                & np.isfinite(cp)
                & (cp > 0)
                & ~p["call_announced"][i, picks]
            )
            picks = picks[valid]
            if len(picks):
                fills = _buy_basket(joint, i, picks, balance, cb_commission, slippage)
                balance = fills.cash[0]
                for trade in fills.trades:
                    j = picks[trade.col]
                    purchases[i, j] = trade.qty
                    book.convert(
                        i,
                        j,
                        trade.qty,
                        buy_price=trade.price,
                        buy_commission=trade.commission,
                    )
        book.mark(day)
        cash[i] = balance
    equity = cash + book.value[joint.cb_rows]
    spreads = np.array([trade.spread for trade in book.trades])
    return DiscountArbResult(
        dates,
        codes,
        joint.stock_symbols,
        equity / initial_cash,
        cash,
        equity,
        np.zeros_like(purchases),
        book.positions[joint.cb_rows],
        purchases,
        book.trades,
        book.events,
        float(np.mean(spreads > 0)) if spreads.size else np.nan,
        float(spreads.mean()) if spreads.size else np.nan,
    )


__all__ = [
    "CBBacktestResult",
    "CBStockMarket",
    "ConversionEvent",
    "DiscountArbResult",
    "DiscountTrade",
    "PutEvent",
    "cb_stock_market",
    "compare_redemption_modes",
    "conversion_proceeds_per_bond",
    "discount_arb_backtest",
    "double_low_weights",
    "in_conversion_period",
    "run_cb_backtest",
]
