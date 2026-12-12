"""可转债全生命周期：手算、独立正股撮合对账和本地面板冒烟。"""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import panelbt as bt
import polars as pl
import pytest

import ashare.data as ad
from ashare.backtest import (
    PutEvent,
    cb_stock_market,
    compare_redemption_modes,
    conversion_proceeds_per_bond,
    discount_arb_backtest,
    double_low_weights,
    in_conversion_period,
    run_cb_backtest,
)
from ashare.data.cb_rules import CALL_IMPLEMENTED, MATURITY, cb_market, coupon_cashflows

DAYS = [
    "20230821",
    "20230822",
    "20230823",
    "20230824",
    "20230825",
    "20230828",
    "20230829",
    "20230830",
    "20230831",
    "20230901",
]
BOND = "113001.SH"
STOCK = "600001.SH"


class Fixture:
    """用与真实读者相同的列投影、闭区间切片和证券表接口。"""

    def __init__(self, dates=DAYS, *, stock=False, symbols=None):
        self.dates = np.array(dates)
        self.codes = list(symbols or ([STOCK] if stock else [BOND]))
        self.stock = stock
        self.sec = []
        self.calls = []
        self.requests = []
        for s in self.codes:
            self.sec.append(
                dict(
                    symbol=s,
                    board="科创板" if s.startswith("688") else "主板",
                    stock_symbol=STOCK,
                    listing_date="20190101",
                    value_date="20190101",
                    maturity_date="20260101",
                    conversion_start="20200101",
                    conversion_end="20260101",
                    par=100.0,
                )
            )
        price = 10.0 if stock else 100.0
        values = dict(
            open=price,
            close=price,
            high=price + 1,
            low=price - 1,
            previous_close=price,
            volume=1e6,
            amount=1e7,
            is_listed=True,
            delist=False,
            has_quote=True,
            call_announced=False,
            coupon_rate=0.01,
            conversion_price=10.0,
            conversion_premium=0.0,
            remaining_size=5e8,
            days_to_maturity=200.0,
            double_low=100.0,
            split=1.0,
            cash_dividend=0.0,
            can_buy_open=True,
            can_sell_open=True,
            upper_limit=price * 1.1,
            lower_limit=price * 0.9,
            is_suspended=False,
        )
        self.fields = {
            k: np.full((len(dates), len(self.codes)), v) for k, v in values.items()
        }

    def securities(self, *args):
        return pl.DataFrame(self.sec).lazy()

    def table(self, kind, name):
        return pl.DataFrame(
            self.calls,
            schema=dict(
                symbol=pl.String,
                status=pl.String,
                announcement_date=pl.String,
                redemption_price=pl.Float64,
            ),
        ).lazy()

    def panel(self, *args, start=None, end=None, symbols=None):
        fields = args[-1]
        self.requests.append((start, end, symbols, fields))
        rows = (self.dates >= (start or self.dates[0])) & (
            self.dates <= (end or self.dates[-1])
        )
        requested = list(symbols) if symbols is not None else self.codes
        cols = [self.codes.index(s) for s in requested]
        return ad.Panel(
            self.dates[rows],
            np.array(requested),
            {k: self.fields[k][rows][:, cols] for k in fields},
            "fixture",
        )

    def redeem(self, last=4, stop=7, j=0, status=CALL_IMPLEMENTED, price=101.0):
        self.calls.append(
            dict(
                symbol=self.codes[j],
                status=status,
                announcement_date=str(self.dates[1]),
                redemption_price=price,
            )
        )
        if status == CALL_IMPLEMENTED:
            self.fields["call_announced"][2:, j] = True
        self.fields["has_quote"][last + 1 :, j] = False
        self.fields["is_listed"][stop:, j] = False
        self.fields["delist"][stop, j] = True


def hold(funds):
    w = np.full(funds.fields["open"].shape, np.nan)
    w[0] = 1 / w.shape[1]
    return w


ZERO = dict(
    initial_cash=1000.0, commission_rate=0.0, slippage=0.0, record_positions=True
)


def test_coupon_schedule_leap_rate_tax_and_maturity():
    dates = [
        "20210226",
        "20210301",
        "20220225",
        "20220228",
        "20230227",
        "20230228",
        "20230301",
    ]
    f = Fixture(dates)
    f.sec[0].update(value_date="20200229", maturity_date="20230301")
    f.fields["coupon_rate"][:, 0] = [0.01, 0.02, 0.02, 0.03, 0.03, 0.04, 0.04]
    f.redeem(last=5, stop=6, status=MATURITY, price=108.0)
    div, diag = coupon_cashflows(f, f.dates, f.codes)
    np.testing.assert_array_equal(div[:, 0], [0, 1, 0, 2, 0, 0, 0])
    assert div.dtype == np.float64 and diag["maturity_coupons_embedded"] == 1
    for tax in (0.0, 0.2):
        r = run_cb_backtest(
            f, hold(f), redemption_mode="redemption", coupon_tax_rate=tax, **ZERO
        )
        np.testing.assert_allclose(r.result.dividend_gross, div[:, 0] * 10)
        np.testing.assert_allclose(r.result.dividend_tax, div[:, 0] * 10 * tax)
        assert r.summary["coupon_cash_total"] == 30 * (1 - tax)
        assert r.nav[-1] == pytest.approx((1080 + 30 * (1 - tax)) / 1000)
    f.calls[0]["redemption_price"] = None
    div, diag = coupon_cashflows(f, f.dates, f.codes)
    assert div[5, 0] == 3 and not diag["maturity_coupons_embedded"]


def test_coupon_window_previous_missing_and_post_delist():
    f = Fixture(
        ["20200102", "20210104", "20210105", "20220104", "20230104", "20240104"],
        symbols=[BOND, "123001.SZ"],
    )
    f.sec[1].update(value_date="20200105", par=200.0)
    f.fields["coupon_rate"][1, 1] = np.nan
    f.fields["delist"][3, 1] = True
    div, diag = coupon_cashflows(f, f.dates[1:], [f.codes[1]])
    np.testing.assert_array_equal(div[:, 0], [0.0, 2.0, 0.0, 0.0, 0.0])
    assert diag["coupon_payments"] == 1
    assert f.requests[-1][:3] == ("20210104", "20240104", [f.codes[1]])
    f.sec[1]["value_date"] = "invalid"
    assert not coupon_cashflows(f, f.dates, [f.codes[1]])[0].any()


def test_forced_call_stops_interest_before_delist():
    f = Fixture()
    f.sec[0]["value_date"] = "20220826"
    f.redeem()
    assert not coupon_cashflows(f, f.dates, f.codes)[0].any()
    assert not cb_market(f, include_coupons=True).coupons.any()


def test_conversion_period_and_listing():
    f = Fixture()
    f.sec[0].update(conversion_start=DAYS[1], conversion_end=DAYS[3])
    mask = in_conversion_period(f, f.dates[:5], f.codes)
    np.testing.assert_array_equal(mask[:, 0], [False, True, True, True, False])
    f.fields["is_listed"][1] = False
    assert not in_conversion_period(f, f.dates, f.codes)[1, 0]
    f.sec[0]["conversion_start"] = None
    assert not in_conversion_period(f, f.dates, f.codes).any()


def test_three_modes_and_stock_simulator_reconciliation():
    f, s = Fixture(), Fixture(stock=True)
    f.redeem()
    f.fields["open"][3, 0] = 106.0
    f.fields["conversion_price"][:] = 9.0
    s.fields["close"][4] = 11.0
    s.fields["open"][5] = 12.0
    w = hold(f)
    runs = compare_redemption_modes(f, w, stock_data=s, **ZERO)
    assert runs["exit"].cash[-1] == 1060
    assert runs["redemption"].cash[-1] == 1010
    r = runs["convert"]
    (e,) = r.conversions
    assert (e.decision_date, e.sale_date, e.stock_sale_price) == (DAYS[4], DAYS[5], 12)
    assert (e.bond_qty, e.stock_shares, e.cash_remainder, e.redemption_alternative) == (
        10,
        111,
        1,
        1010,
    )
    assert e.stock_fees == pytest.approx(111 * 12 * 0.00076)
    assert e.net_proceeds == pytest.approx(111 * 12 * (1 - 0.00076) + 1)
    assert r.cash[5] == pytest.approx(e.net_proceeds)
    assert r.cash[-1] == r.cash[5] and not r.result.cash_flow.any()
    assert r.positions[4, 0] == 0 and r.stock_positions[4, 0] == 111
    assert r.nav[4] == pytest.approx((111 * 11 + 1) / 1000)
    assert r.summary["n_conversions"] == 1 and not r.result.delist_events
    np.testing.assert_allclose(r.result.unit_nav, r.nav)
    # 独立按每股 9 元取得同样的 111 股和 1 元余款，再用正股引擎逐步卖出。
    prices = np.array([[9.0], [12.0]])
    masks = np.ones_like(prices, bool)
    stock_market = bt.Market(prices, prices, masks, masks)
    sim = bt.Simulator(
        stock_market,
        bt.Costs(
            commission_rate=0,
            commission_min=0,
            fee_rate_buy=0,
            fee_rate_sell=0.00026,
            tax_sell=0.0005,
            slippage=0,
        ),
        bt.Config(initial_cash=1000, min_qty=1, qty_step=1),
        kind="shares",
    )
    sim.step([111])
    sim.step([0])
    assert r.cash[5] == pytest.approx(sim.result().cash[-1], abs=1e-10)
    np.testing.assert_equal(w, hold(f))


@pytest.mark.parametrize(
    ("last", "delay", "stamp"),
    [(3, False, 0.001), (3, True, 0.0005), (4, False, 0.0005)],
)
def test_sale_delay_tax_and_gap_no_lookahead(last, delay, stamp):
    f, s = Fixture(), Fixture(stock=True)
    f.redeem(last=last)
    s.fields["close"][last] = 12
    sale = last + 1 + int(delay)
    if delay:
        s.fields["can_sell_open"][last + 1] = False
        s.fields["open"][last + 1] = 9
    s.fields["open"][sale] = 7.0
    r = run_cb_backtest(f, hold(f), stock_data=s, redemption_mode="convert", **ZERO)
    (event,) = r.conversions
    assert event.sale_date == DAYS[sale]
    assert event.stock_stamp_tax == pytest.approx(700 * stamp)
    assert event.net_proceeds == pytest.approx(700 * (1 - 0.00026 - stamp))
    assert r.cash[sale] == pytest.approx(event.net_proceeds)
    assert not r.cash[:sale].any()
    assert (r.stock_positions[last:sale] == 100).all()
    assert r.result.tax[sale] == pytest.approx(700 * stamp)
    assert conversion_proceeds_per_bond(
        10, 7, qty=10, sale_date=DAYS[sale]
    ) * 10 == pytest.approx(r.cash[-1])


@pytest.mark.parametrize("why", ["cheap", "outside", "fees", "late_notice", "blocked"])
def test_redemption_fallback(why):
    f, s = Fixture(), Fixture(stock=True)
    f.redeem()
    s.fields["close"][4] = 12
    if why == "cheap":
        s.fields["close"][4] = 9
    elif why == "fees":
        s.fields["close"][4] = 10.101
    elif why == "outside":
        f.sec[0]["conversion_end"] = DAYS[3]
    elif why == "late_notice":
        f.calls[0]["announcement_date"] = DAYS[5]
    else:
        s.fields["can_sell_open"][5:] = False
    result = run_cb_backtest(
        f, hold(f), stock_data=s, redemption_mode="convert", **ZERO
    )
    assert result.cash[-1] == 1010 and not result.conversions
    if why == "blocked":
        assert result.diagnostics["expired"] == [(BOND, DAYS[9])]
        assert result.cash[8] == 0


@pytest.mark.parametrize(
    ("close", "only", "trigger"),
    [
        (98.0, True, True),
        (101.0, True, False),
        (110.0, True, False),
        (110.0, False, True),
    ],
)
def test_put_settlement(close, only, trigger):
    f = Fixture()
    f.fields["close"][2] = close
    event = PutEvent(BOND, DAYS[2], 101.0, only)
    result = run_cb_backtest(f, hold(f), put_events=[event], **ZERO)
    assert result.cash[2] == 0
    assert result.cash[3] == (1010 if trigger else 0)
    assert result.positions[3, 0] == (0 if trigger else 10)
    assert result.cash[-1] == result.cash[3]


def test_joint_calendar_shared_underlying_lots_actions_and_limits():
    star = "688001.SH"
    f = Fixture(symbols=["123001.SZ", BOND, "113002.SH"])
    f.sec[0]["stock_symbol"] = star
    s = Fixture([DAYS[0], *DAYS[2:]], stock=True, symbols=[star, STOCK])
    s.fields["can_sell_open"][1, 1] = False
    s.fields["cash_dividend"][2, 0] = 0.30
    s.fields["split"][3, 1] = 1.5
    f.fields["open"][2, 0] = 120
    f.fields["open"][2, 2] = 80
    f.sec[1]["listing_date"] = DAYS[0]
    f.fields["open"][0, 1] = 157.3
    f.sec[0]["value_date"] = "20220824"
    f.fields["conversion_price"][2, 0] = 12.1
    j = cb_stock_market(f, s)
    assert j.symbols.tolist() == f.codes + [STOCK, star]
    assert j.dates.tolist() == s.dates.tolist()
    assert j.cb_to_stock_col == {0: 4, 1: 3, 2: 3}
    assert j.shape == (9, 5) and j.conversion_price[1, 0] == 12.1
    np.testing.assert_equal(j.config().min_qty, [10, 10, 10, 100, 200])
    np.testing.assert_equal(j.config().qty_step, [10, 10, 10, 100, 1])
    assert not j.market.can_buy[0, 1] and j.market.can_sell[0, 1]
    assert not j.market.can_buy[1, 0] and j.market.can_buy[1, 4]
    assert j.market.can_sell[1, 1] and not j.stock_can_sell[1, 0]
    assert not j.market.can_sell[1, 2]
    assert j.market.cash_div[2, 4] == 0.3 and j.market.split[3, 3] == 1.5
    assert j.market.cash_div[2, 0] == 1 and j.market.split[2, 0] == 1
    assert np.all(np.asarray(j.costs().tax_sell) == 0)


def test_joint_missing_mapping():
    f, s = Fixture(), Fixture(stock=True)
    f.sec[0]["stock_symbol"] = None
    joint = cb_stock_market(f, s)
    assert joint.shape == (10, 1) and not joint.cb_to_stock_col
    assert joint.stock_can_sell.shape == (10, 0)
    assert joint.config().min_qty.tolist() == [10.0]


def test_exchange_rates_before_change():
    f = Fixture(["20220729", "20220801"], symbols=[BOND, "123001.SZ"])
    for code, before in zip(f.codes, (1e-6, 4e-5), strict=True):
        fees = cb_market(f, [code]).costs(exchange_fees=True)
        np.testing.assert_equal(fees.fee_rate_buy, [before, 4e-5])
        np.testing.assert_equal(fees.fee_rate_sell, [before, 4e-5])
    with pytest.raises(ValueError, match="交易所"):
        cb_market(f).costs(exchange_fees=True)


def test_double_low_lag_ranking_and_all_filters():
    f = Fixture(symbols=[f"1130{j:02}.SH" for j in range(11)])
    f.fields["double_low"][:] = np.arange(11)
    for j, (field, value) in enumerate(
        [
            ("is_listed", False),
            ("has_quote", False),
            ("call_announced", True),
            ("close", 130.1),
            ("conversion_premium", 0.51),
            ("remaining_size", 1e7),
            ("amount", 1e5),
            ("days_to_maturity", 30.0),
        ]
    ):
        f.fields[field][0, j] = value
    f.sec[8]["conversion_start"] = DAYS[1]
    options = dict(rebalance="day", top_n=2, require_conversion_period=True)
    before, dates, symbols = double_low_weights(f, **options)
    assert dates.tolist() == DAYS and symbols.tolist() == f.codes
    assert np.isnan(before[0]).all()
    np.testing.assert_equal(before[1], [0.0] * 9 + [0.5, 0.5])
    np.testing.assert_equal(before[2, :2], [0.5, 0.5])
    assert (np.nansum(before, axis=1) <= 1).all()
    f.fields["double_low"][2:, 2:4] = -100
    after = double_low_weights(f, **options)[0]
    np.testing.assert_equal(before[:3], after[:3])
    assert after[3, 2:4].sum() == 1
    weekly = double_low_weights(f, top_n=1)[0]
    np.testing.assert_equal(np.flatnonzero(np.isfinite(weekly[:, 0])), [5])
    assert weekly[5, 2] == 1
    f.fields["amount"][:] = 0.0
    assert not double_low_weights(f, **options)[0][1:].any()


def test_twenty_equal_weights_never_exceed_cash():
    f = Fixture(symbols=[f"1130{j:02}.SH" for j in range(20)])
    weights, _, _ = double_low_weights(f, rebalance="day")
    assert (weights[1:].sum(axis=1) <= 1.0).all()
    np.testing.assert_allclose(weights[1:], 0.05, atol=1e-16, rtol=0)


def arbitrage_fixture():
    f, s = Fixture(), Fixture(stock=True)
    f.fields["conversion_premium"][0] = -0.05
    f.fields["open"][1] = 95
    f.fields["close"][0:2] = 95
    return f, s


def test_discount_conversion_cash_conservation_and_slippage():
    f, s = arbitrage_fixture()
    r = discount_arb_backtest(f, s, initial_cash=1000, slippage=0.001)
    price = 95 * 1.001
    cost = 10 * price * 1.0001
    gross = 100 * 10 * 0.999
    proceeds = gross * (1 - 0.00025 - 0.001 - 0.00001)
    (trade,) = r.trades
    assert trade.cost == pytest.approx(cost)
    assert trade.conversion.bond_qty == 10 and trade.conversion.stock_shares == 100
    assert trade.conversion.stock_stamp_tax == pytest.approx(gross * 0.001)
    assert trade.pnl == pytest.approx(proceeds - cost)
    assert r.average_spread == pytest.approx(proceeds / cost - 1) and r.win_rate == 1.0
    assert not r.bond_positions.any()
    np.testing.assert_equal(r.bond_purchases[:, 0], [0, 10] + [0] * 8)
    np.testing.assert_equal(r.stock_positions[:, 0], [0, 100] + [0] * 8)
    np.testing.assert_allclose(
        r.cash, [1000, 1000 - cost] + [1000 - cost + proceeds] * 8, atol=1e-10, rtol=0
    )
    np.testing.assert_allclose(1000 * r.nav, r.cash + r.stock_positions[:, 0] * 10)
    r = discount_arb_backtest(f, s, initial_cash=950, cb_commission=0.0, slippage=0.0)
    assert r.cash[1] == 0.0 and r.cash[-1] == pytest.approx(1000 * (1 - 0.00126))


def test_discount_delay_split_dividend_and_terminal_position():
    f, s = arbitrage_fixture()
    s.fields["can_sell_open"][2:5] = False
    s.fields["cash_dividend"][2] = 0.5
    s.fields["split"][2] = 2.0
    s.fields["close"][2:] = 4.75
    s.fields["open"][5] = 5.0
    f.fields["conversion_premium"][2] = -0.2
    r = discount_arb_backtest(
        f, s, max_positions=1, initial_cash=950.0, cb_commission=0, slippage=0.0
    )
    (e,) = r.conversions
    assert e.sale_date == DAYS[5] and e.stock_dividends == 50 and e.shares_sold == 200
    assert r.cash[2] == 50 and r.equity[2] == 1000
    assert r.cash[-1] == pytest.approx(50 + 1000 * (1 - 0.00076))
    assert r.bond_purchases.sum() == 10
    short = discount_arb_backtest(
        f,
        s,
        max_positions=1,
        end=DAYS[4],
        initial_cash=950.0,
        cb_commission=0,
        slippage=0.0,
    )
    np.testing.assert_equal(short.nav, r.nav[:5])
    assert not short.trades and short.stock_positions[-1, 0] == 200


@pytest.mark.parametrize(
    "reason", ["call", "illiquid", "outside", "stock", "limit", "no_price"]
)
def test_discount_does_not_buy_ineligible_bonds(reason):
    f, s = arbitrage_fixture()
    if reason == "call":
        f.fields["call_announced"][0] = True
    if reason == "illiquid":
        f.fields["amount"][0] = 1.0
    if reason == "outside":
        f.sec[0]["conversion_start"] = DAYS[1]
    if reason == "stock":
        s.fields["can_sell_open"][0] = False
    if reason == "limit":
        f.fields["open"][1] = 120.0
    if reason == "no_price":
        f.fields["conversion_price"][1] = np.nan
    r = discount_arb_backtest(f, s)
    assert not r.bond_purchases.any()
    np.testing.assert_equal(r.nav, 1.0)


def test_sale_proceeds_fund_next_conversion_and_pending_mark():
    f, s = Fixture(symbols=[BOND, "123001.SZ"]), Fixture(stock=True)
    f.redeem(last=3, stop=6)
    f.redeem(last=7, stop=9, j=1, status=MATURITY)
    f.calls[-1]["announcement_date"] = DAYS[5]
    s.fields["close"][:] = 12
    s.fields["open"][4] = 21
    s.fields["open"][8] = 13
    w = hold(f)
    w[0] = [1, 0]
    w[4] = [0, 1]
    result = run_cb_backtest(f, w, redemption_mode="convert", stock_data=s, **ZERO)
    first, second = result.conversions
    assert first.bond_qty == 10 and second.bond_qty == 20
    assert result.cash[4] == pytest.approx(2100 * (1 - 0.00126) - 2000)
    assert result.cash[-1] == pytest.approx(result.cash[4] + 2600 * (1 - 0.00076))
    short = run_cb_backtest(
        f, w[:8], end=DAYS[7], stock_data=s, redemption_mode="convert", **ZERO
    )
    assert short.diagnostics["pending"] == 1 and short.stock_positions[-1, 0] == 200
    np.testing.assert_allclose(result.nav[:8], short.nav, atol=1e-14, rtol=0)


def test_real_cb_modes(tmp_path):
    root = Path(__file__).resolve().parents[2]
    roots = [root / "data"]
    if root.parent.name == ".worktrees":
        roots.append(root.parent.parent / "data")
    path = next(
        (p for p in roots if (p / "cn/fund_panel/cb/current.json").is_file()), None
    )
    if path is None:
        pytest.skip("本地未构建 data/cn/fund_panel/cb 可转债面板")
    if not (path / "cn/panel/current.json").is_file():
        pytest.skip("本地未构建 data/cn/panel 正股面板")
    # 测试不能把真实目录交给 Store。只克隆当前代所需的面板文件到隔离目录，
    # 使用清单快照的写时复制工具，不复制原始库或重建面板。
    with TemporaryDirectory(dir=tmp_path) as directory:
        for folder in ("fund_panel/cb", "panel"):
            src = path / "cn" / folder
            dest = Path(directory) / "cn" / folder
            dest.mkdir(parents=True)
            os.symlink(src / "current.json", dest / "current.json")
            version = json.loads((dest / "current.json").read_text())["version"]
            (dest / version).mkdir()
            for file in (src / version).iterdir():
                if folder == "panel" and file.stem not in {
                    "metadata",
                    "securities",
                    "open",
                    "close",
                    "volume",
                    "split",
                    "cash_dividend",
                    "delist",
                    "can_buy_open",
                    "can_sell_open",
                    "high",
                    "low",
                    "upper_limit",
                    "lower_limit",
                    "is_suspended",
                    "has_quote",
                }:
                    continue
                os.symlink(file, dest / version / file.name)
        _check_real_modes(ad.open(directory))


def _check_real_modes(stocks):
    funds = stocks.funds()
    options = dict(start="20200102", end="20241231")
    weights, dates, codes = double_low_weights(funds, **options)
    assert (np.nansum(weights, axis=1) <= 1.0).all()
    runs = compare_redemption_modes(funds, weights, stock_data=stocks, **options)
    for run in runs.values():
        np.testing.assert_equal(run.dates, dates)
        np.testing.assert_equal(run.symbols, codes)
        assert (
            np.isfinite(run.nav).all() and run.nav.min() > 0 and run.cash.min() >= -1e-7
        )
        assert run.summary["coupon_cash_total"] > 0
        assert run.summary["total_return"] == pytest.approx(run.nav[-1] - 1, abs=1e-12)
        assert not run.result.cash_flow.any()
    assert runs["convert"].conversions
    for event in runs["convert"].conversions:
        assert event.decision_date < event.sale_date
        assert 0 <= event.cash_remainder < event.conversion_price
        assert (
            event.stock_shares * event.conversion_price + event.cash_remainder
            == pytest.approx(event.bond_qty * 100)
        )


def test_maturity_conversion_cancels_next_coupon_even_if_price_missing():
    f, s = Fixture(), Fixture(stock=True)
    f.redeem(last=4, stop=8, status=MATURITY, price=None)
    f.sec[0].update(value_date="20220828", maturity_date=DAYS[5])
    s.fields["close"][4] = 12
    r = run_cb_backtest(f, hold(f), stock_data=s, redemption_mode="convert", **ZERO)
    assert r.market.coupons[5, 0] == 1
    assert r.summary["coupon_cash_total"] == 0
    assert r.cash[5] == pytest.approx(1000 * (1 - 0.00076))
    assert not r.result.dividend_gross.any()


def test_gap_mark_does_not_depend_on_coupon_choice():
    f = Fixture()
    f.redeem(last=4, stop=8)
    w = hold(f)[:7]
    for enabled in (True, False):
        run = run_cb_backtest(
            f,
            w,
            end=DAYS[6],
            include_coupons=enabled,
            redemption_mode="redemption",
            **ZERO,
        )
        assert run.nav[-1] == pytest.approx(1.01)
        assert run.cash[-1] == 0
