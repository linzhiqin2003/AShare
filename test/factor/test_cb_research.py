"""转债检验回归。合成账户与可交易信号分开验证。"""

import json
from dataclasses import replace

import numpy as np
import pytest

from ashare.data import cb_market
from ashare.data.cb_rules import MATURITY
from ashare.factor.cb import (
    CBConfig,
    CBStudy,
    Clause,
    european_call,
    forward_returns,
)
from ashare.factor.cb.inputs import CBInputs
from ashare.factor.cb.study import _neutralize, expand
from test.backtest.test_cb_backtest import DAYS, Fixture


def test_notice_exit_does_not_use_last_trade(monkeypatch):
    # 旧策略根据全历史的最后行情推算清仓日，异常长停牌不能用于研究决策。
    f = Fixture()
    f.redeem()

    def forbidden(*args):
        pytest.fail("公告模式不得读取全历史末次成交日")

    monkeypatch.setattr("ashare.data.cb_rules._quote_end", forbidden)
    cm = cb_market(f, exit_on_notice=True, include_coupons=True)
    assert cm.exit_rows[0] == 2
    assert cm.market.can_buy[:, 0].tolist() == [True, True] + [False] * 8
    assert cm.market.close[4, 0] == 100
    assert cm.market.close[5, 0] == 101
    f.fields["has_quote"][3:, 0] = False
    revised = cb_market(f, exit_on_notice=True, include_coupons=True)
    np.testing.assert_array_equal(revised.exit_rows, cm.exit_rows)
    np.testing.assert_array_equal(revised.market.close[:3], cm.market.close[:3])
    np.testing.assert_array_equal(revised.market.can_buy[:3], cm.market.can_buy[:3])


def test_labels_include_only_owned_coupons_and_respect_delay():
    f = Fixture()
    # 第 1 天开盘买入，不享有当天票息。第 3 天开盘遇停牌，次日卖出。
    f.fields["has_quote"][3] = False
    f.fields["open"][4] = 110
    cm = cb_market(f, exit_on_notice=True, include_coupons=True)
    cash = np.zeros(cm.shape)
    cash[[1, 2, 4, 5], 0] = [20, 2, 3, 5]
    cm = replace(cm, coupons=cash)
    pool = np.ones(cm.shape, bool)
    r = forward_returns(cm, pool, 2, max_carry=1, tax=0.2)
    assert r.values[0, 0] == pytest.approx(0.14)
    assert r.end[0, 0] == 4
    assert r.end[2, 0] == -1
    assert np.isnan(r.values[2, 0])
    assert np.isnan(r.values[-3:]).all()
    assert np.isnan(forward_returns(cm, pool, 2, max_carry=0).values[0, 0])


def test_labels_early_exit_settlement_and_unknown_delisting():
    f = Fixture()
    f.redeem()
    f.fields["open"][2, 0] = 112
    pool = np.ones((len(DAYS), 1), bool)

    def label():
        return forward_returns(
            cb_market(f, exit_on_notice=True, include_coupons=True), pool, 6
        )

    r = label()
    assert r.values[0, 0] == pytest.approx(0.12) and r.end[0, 0] == 2
    assert np.isnan(r.values[1, 0])
    f.fields["has_quote"][2:, 0] = False
    r = label()
    assert r.values[0, 0] == pytest.approx(0.01) and r.end[0, 0] == 7
    f.calls.clear()
    assert np.isnan(label().values[0, 0])


def sample():
    f = Fixture(symbols=[f"11300{k}.SH" for k in range(1, 7)])
    for sec in f.sec:
        sec["kind"] = "CB"
    x = f.fields
    col = np.arange(1, 7)[None, :]
    x["open"] += 0.1 * np.arange(len(DAYS))[:, None] * col
    x["close"][:] = x["open"]
    x["previous_close"][1:] = x["open"][:-1]
    x["high"] = x["open"] + 1
    x["low"] = x["open"] - 1
    x["conversion_premium"][:] = col / 10
    x["conversion_value"] = x["close"] / (1 + x["conversion_premium"])
    x["stock_close"] = x["conversion_value"] / 10
    x["source_bond_value"] = np.full_like(x["open"], 95) - col
    f.version = "fixture"
    return f


CFG = CBConfig(start=DAYS[0], end=DAYS[-1], groups=2, rebalance="day", horizons=(1, 2))


def test_research_rank_ic_templates_actual_fees_and_benchmark():
    f = sample()
    s = CBStudy(f, CFG)
    r = s.research(
        [
            "conversion_premium",
            "-conversion_premium",
            "conversion_premium",
            "ts_mean(close,[2,3])",
        ],
        curves=True,
    )
    json.dumps(r, allow_nan=False)
    assert r["requested"] == 5 and r["trials"] == 4
    assert r["dates"] == DAYS and r["pool_median"] == 6
    results = {item["expression"]: item for item in r["items"]}
    plus = results["conversion_premium"]
    minus = results["-conversion_premium"]
    assert plus["ic"]["1"]["mean"] == pytest.approx(1)
    assert minus["ic"]["2"]["mean"] == pytest.approx(-1)
    assert plus["ic"]["1"]["observations"] == 48
    assert plus["ic"]["2"]["days"] == 7
    assert plus["ic"]["1"]["holm_p"] is None
    assert plus["ic"]["1"]["daily_rank_ic"][-2:] == [None, None]
    assert plus["group_days"] == 9
    high, low = plus["groups"]
    assert high["final_nav"] > plus["benchmark"]["final_nav"] > low["final_nav"]
    np.testing.assert_allclose(high["nav"], minus["groups"][1]["nav"])
    assert high["nav"][0] == 1 and high["nav"][1] < 1
    assert high["annual_cost_ratio"] > 0
    free = CBStudy(f, replace(CFG, commission=0, slippage=0))
    assert (
        free.evaluate(f.fields["conversion_premium"])["groups"][0]["final_nav"]
        > high["final_nav"]
    )
    assert free.labels[1].values[0, 0] == pytest.approx(100.2 / 100.1 - 1)


def test_pool_is_as_of_signal_and_blocked_buys_do_not_change_scores():
    f = sample()
    f.sec[0]["kind"] = "EB"
    f.sec[1]["conversion_start"] = DAYS[3]
    f.fields["days_to_maturity"][0, 2] = 30
    f.fields["remaining_size"][0, 3] = 1
    f.fields["amount"][0, 4] = 100
    f.fields["has_quote"][1, 5] = False
    s = CBStudy(f, replace(CFG, conversion_only=True))
    assert s.pool[0].tolist() == [False] * 5 + [True]
    assert np.isnan(s.labels[1].values[0, 5])
    assert s.labels[1].counts["blocked_buy"] == 1
    assert CBInputs(f, replace(CFG, include_eb=True)).pool[0, :2].all()
    one = s.evaluate(np.ones(s.pool.shape))
    assert one["warning"] and not one["groups"] and one["benchmark"] is None
    f = sample()
    before = CBStudy(f, CFG).research("conversion_premium", curves=True)
    f.fields["open"][6:] *= 1.1
    f.fields["has_quote"][6:, -1] = False
    after = CBStudy(f, CFG).research("conversion_premium", curves=True)
    for a, b in zip(
        before["items"][0]["groups"], after["items"][0]["groups"], strict=True
    ):
        np.testing.assert_array_equal(a["nav"][:6], b["nav"][:6])


def test_announcements_cannot_change_earlier_coupon():
    f = Fixture()
    f.sec[0].update(value_date="20210823", maturity_date="20230823")
    f.redeem(status=MATURITY)
    f.calls[0]["announcement_date"] = DAYS[4]
    earlier = cb_market(f, end=DAYS[3], exit_on_notice=True, include_coupons=True)
    full = cb_market(f, exit_on_notice=True, include_coupons=True)
    assert earlier.coupons[2, 0] == 1
    np.testing.assert_array_equal(earlier.coupons, full.coupons[:4])
    f.calls[0]["announcement_date"] = DAYS[1]
    assert cb_market(f, exit_on_notice=True, include_coupons=True).coupons[2, 0] == 0


def test_maturity_notice_removes_only_from_visible_date():
    f = sample()
    f.redeem(status=MATURITY, price=None)
    study = CBStudy(f, CFG)
    assert study.pool[:, 0].tolist() == [True, True] + [False] * 8
    assert study.cm.diagnostics["redemption_price_missing"] == [f.codes[0]]
    assert np.isnan(study.cm.redemption[0])
    assert any("1 只公告缺金额" in s for s in study.research("close")["warnings"])


def test_bond_to_stock_mapping_adjustment_and_missing_history():
    f = sample()
    f.sec[-1]["stock_symbol"] = "unknown"
    stocks = Fixture(dates=DAYS[1:], stock=True)
    stocks.fields["adj_factor"] = np.ones_like(stocks.fields["close"])
    stocks.fields["adj_factor"][1:] = 2
    stocks.fields["close"][1:, 0] = 5.5
    x = CBInputs(f, replace(CFG, vol_window=2), stocks)
    adjusted = x["stock_return"]
    assert np.isnan(adjusted[:2]).all() and np.isnan(adjusted[:, -1]).all()
    np.testing.assert_allclose(adjusted[2, :-1], 0.1)
    assert np.isfinite(x["model_gap"][3, 0]) and np.isnan(x["model_gap"][3, -1])
    assert np.isfinite(CBInputs(f, replace(CFG, volatility=0.3))["model_gap"]).all()


def test_risk_exposure_residuals_and_degenerate_sections():
    f = sample()
    x = CBInputs(
        f, replace(CFG, neutralize=("equity", "debt", "size", "term", "credit"))
    )
    equity, debt, size, term, credit = x.exposures()
    assert debt[0, 0] == pytest.approx(0.94)
    assert size[0, 0] == pytest.approx(np.log(5e8))
    assert term[0, 0] == pytest.approx(200 / 365)
    assert credit[0, 0] == pytest.approx((1 + 6 * 365 / 200) / 97 - 0.02)
    residual = _neutralize(x["conversion_premium"], x.pool, [equity])
    np.testing.assert_allclose((residual * equity).sum(axis=1), 0, atol=1e-12)
    np.testing.assert_allclose(residual.sum(axis=1), 0, atol=1e-12)
    assert np.isnan(_neutralize(3 * equity + 1, x.pool, [equity])).all()


def test_option_formula_and_limits():
    price, delta = european_call(
        [100, 115, 90, 0], 100, [1, 0, 1, 1], [0.2, 0.2, 0, 0.2], rate=0.05
    )
    np.testing.assert_allclose(price[:3], [10.45058357, 15, 0])
    np.testing.assert_allclose(delta[:3], [0.63683065, 1, 0])
    assert np.isnan(price[3]) and np.isnan(delta[3])
    value, _ = european_call(100, 100, 1, 0, rate=0.05)
    assert value == pytest.approx(100 - 100 * np.exp(-0.05))


def test_term_announcement_active_window_boundaries_and_missing_prices():
    f = sample()
    f.fields["conversion_value"][:, 0] = [
        140,
        140,
        130,
        129,
        131,
        np.nan,
        140,
        140,
        140,
        140,
    ]
    term = Clause(f.codes[0], "call", DAYS[1], DAYS[0], DAYS[8], 2, 2, 1.3)
    x = CBInputs(f, replace(CFG, clauses=(term,)))
    progress = x["call_progress"]
    np.testing.assert_allclose(
        progress[:, 0],
        [np.nan, np.nan, np.nan, 0.5, 0.5, np.nan, np.nan, 1, 1, np.nan],
        equal_nan=True,
    )
    assert np.isnan(progress[:, 1:]).all()
    assert np.isnan(x["put_progress"]).all()
    assert np.isnan(CBInputs(f, CFG)["call_progress"]).all()
    with pytest.raises(ValueError, match="重叠"):
        CBInputs(f, replace(CFG, clauses=(term, replace(term, ratio=1.25))))[
            "call_progress"
        ]
    for kind in ("reset", "put"):
        test = replace(term, kind=kind)
        assert (
            CBInputs(f, replace(CFG, clauses=(test,)))[kind + "_progress"][3, 0] == 0.5
        )


@pytest.mark.parametrize(
    "opts",
    [
        {"end": "20250101"},
        {"start": "2015-12-31"},
        {"groups": True},
        {"horizons": [1, 1]},
        {"neutralize": ["industry"]},
        {"tax": 1.1},
        {"commission": float("inf")},
        {"horizons": {}},
    ],
)
def test_config_rejects_incompatible_inputs(opts):
    with pytest.raises(ValueError):
        CBConfig(**opts)


def test_cannot_access_stock_library_or_future_fields_or_bypass_budget():
    for key in (
        "source_conversion_value",
        "returns",
        "delist",
        "ts_delay(close,-1)",
        "42",
    ):
        with pytest.raises(ValueError):
            expand(key)
    with pytest.raises(ValueError, match="最多"):
        expand("ts_mean(close,[2,3,4])", limit=2)
    with pytest.raises(ValueError):
        expand("close", limit=100)
