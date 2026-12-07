"""Tests for panelbt cash-flow & incremental order primitives (DESIGN 4.20).

Covers:
- Zero initial cash (initial_cash=0.0) across run, run_batch, run_batch_summary, Simulator, reference
- Incremental target kinds (delta_cash, delta_shares): omitted columns untouched, signed buys/sells,
  cash-account clamping, short cover/reversal, lot rounding, carry_blocked, Rules exits, rejections
- Dividend reinvestment (reinvest_dividends=True): exact conservation, split+div ordering, fallback on
  NaN/blocked/delist, Simulator zero-lookahead anti-leakage check, snapshot/restore & fingerprint mismatch
- Pure-NumPy XIRR, cumulative_invested, cashflow_summary, convert_home_flows, home_currency_ledger
- Randomized differential tests: Rust kernel vs pure-Python reference engines to machine precision
"""

from __future__ import annotations

import math

import numpy as np
import panelbt as bt
import pytest
from panelbt import markets, metrics, reference
from panelbt.markets import US, convert_home_flows, home_currency_ledger


def _assert_results_close(
    rust: bt.Result, ref: bt.Result, *, atol: float = 1e-10
) -> None:
    for field in (
        "nav",
        "unit_nav",
        "equity",
        "cash",
        "returns",
        "turnover",
        "commission",
        "tax",
        "other_fee",
        "slippage_cost",
        "impact_cost",
        "dividend_gross",
        "dividend_tax",
        "cash_flow",
        "withdrawal_shortfall",
        "cash_interest",
        "long_value",
        "short_value",
        "borrow_cost",
        "financing_interest",
        "contribution",
    ):
        a = np.asarray(getattr(rust, field), dtype=float)
        b = np.asarray(getattr(ref, field), dtype=float)
        np.testing.assert_allclose(
            a, b, rtol=1e-10, atol=atol, err_msg=f"mismatch in {field}"
        )
    if rust.positions is not None and ref.positions is not None:
        np.testing.assert_allclose(rust.positions, ref.positions, rtol=1e-10, atol=atol)


def _assert_conservation(res: bt.Result, initial_cash: float) -> None:
    lhs = (
        float(np.sum(res.contribution))
        + float(np.sum(res.cash_interest))
        - float(np.sum(res.financing_interest))
    )
    rhs = float(res.equity[-1]) - initial_cash - float(np.sum(res.cash_flow))
    assert math.isclose(lhs, rhs, rel_tol=1e-10, abs_tol=1e-8), f"{lhs} != {rhs}"


def test_zero_initial_cash_cashflow_and_no_false_bankruptcy():
    t, n = 6, 1
    px = np.array([[10.0], [10.0], [12.0], [11.0], [15.0], [18.0]])
    m = bt.Market(px, px, np.ones((t, n), bool), np.ones((t, n), bool))
    flows = np.array([0.0, 0.0, 1000.0, 0.0, 2000.0, 0.0])
    dense = np.full((t, n), np.nan)
    dense[2, 0] = 1000.0
    dense[4, 0] = 2000.0
    targets = bt.Targets.from_dense(dense, kind="delta_cash")
    costs = bt.Costs(
        commission_rate=0.0,
        commission_min=0.0,
        fee_rate_buy=0.0,
        fee_rate_sell=0.0,
        slippage=0.0,
    )
    cfg = bt.Config(
        initial_cash=0.0,
        min_qty=0.0,
        qty_step=0.0,
        cash_flow=flows,
        record_trades=True,
    )
    res = bt.run(m, targets, costs, cfg)
    ref = reference.run(m, targets, costs, cfg)
    _assert_results_close(res, ref)
    _assert_conservation(res, 0.0)

    assert res.initial_cash == 0.0
    assert not res.bankruptcy_events
    assert np.all(np.isfinite(res.nav))
    assert res.nav[0] == 1.0 and res.nav[1] == 1.0
    assert res.equity[0] == 0.0 and res.equity[1] == 0.0
    expected_shares = 1000.0 / 12.0 + 2000.0 / 15.0
    assert math.isclose(res.positions[-1, 0], expected_shares, rel_tol=1e-12)
    assert math.isclose(res.equity[-1], expected_shares * 18.0, rel_tol=1e-12)
    np.testing.assert_allclose(res.nav, res.unit_nav, rtol=1e-12, atol=1e-12)

    # Batch and summary batch parity with initial_cash=0
    batch = bt.run_batch(m, [targets, targets], costs, cfg)
    assert batch.initial_cash == 0.0
    np.testing.assert_allclose(batch.equity[0], res.equity)
    summary = bt.run_batch_summary(m, [targets], costs, cfg)
    assert math.isclose(summary.final_equity[0], res.equity[-1], rel_tol=1e-12)
    assert math.isclose(summary.final_nav[0], res.nav[-1], rel_tol=1e-12)


def test_delta_cash_and_delta_shares_leave_omitted_columns_untouched():
    t, n = 5, 2
    px = np.array(
        [
            [10.0, 20.0],
            [10.0, 20.0],
            [11.0, 25.0],
            [12.0, 25.0],
            [15.0, 30.0],
        ]
    )
    m = bt.Market(px, px, np.ones((t, n), bool), np.ones((t, n), bool))
    costs = bt.Costs(
        commission_rate=0.0,
        commission_min=0.0,
        fee_rate_buy=0.0,
        fee_rate_sell=0.0,
        slippage=0.0,
    )
    # Day 0: buy $1000 of col 0. Day 1: buy $2000 of col 1 (col 0 omitted -> MUST stay held!).
    # Day 2: empty row (no-op). Day 3: sell $99999 of col 0 (clamps cleanly to 0 in cash account).
    dense = np.full((t, n), np.nan)
    dense[0, 0] = 1000.0
    dense[1, 1] = 2000.0
    dense[2, :] = 0.0  # empty scheduled row -> no-op
    dense[3, 0] = -99999.0
    targets = bt.Targets.from_dense(dense, kind="delta_cash")
    cfg = bt.Config(initial_cash=5000.0, min_qty=1.0, qty_step=1.0, record_trades=True)
    res = bt.run(m, targets, costs, cfg)
    ref = reference.run(m, targets, costs, cfg)
    _assert_results_close(res, ref)
    _assert_conservation(res, 5000.0)

    assert res.positions[0, 0] == 100.0 and res.positions[0, 1] == 0.0
    assert res.positions[1, 0] == 100.0 and res.positions[1, 1] == 100.0
    assert res.positions[2, 0] == 100.0 and res.positions[2, 1] == 100.0
    assert res.positions[3, 0] == 0.0 and res.positions[3, 1] == 100.0
    assert res.positions[4, 0] == 0.0 and res.positions[4, 1] == 100.0

    # delta_shares parity with Simulator
    dsh = np.full((t, n), np.nan)
    dsh[0, 0] = 50.5
    dsh[1, 1] = 10.25
    dsh[3, 0] = -100.0  # clamps to 0 in cash account
    t_sh = bt.Targets.from_dense(dsh, kind="delta_shares")
    res_sh = bt.run(m, t_sh, costs, cfg)
    ref_sh = reference.run(m, t_sh, costs, cfg)
    _assert_results_close(res_sh, ref_sh)
    assert res_sh.positions[1, 0] == 50.5 and res_sh.positions[1, 1] == 10.25
    assert res_sh.positions[3, 0] == 0.0 and res_sh.positions[3, 1] == 10.25

    sim = bt.Simulator(m, costs, cfg, kind="delta_shares")
    for day in range(t):
        sim.step(dsh[day])
    _assert_results_close(sim.result(), res_sh)


def test_delta_cash_full_deposit_deployment_with_commission():
    """Depositing $X and ordering delta_cash=+$X deploys 100% of $X after fees."""
    t, n = 3, 1
    px = np.array([[50.0], [50.0], [55.0]])
    m = bt.Market(px, px, np.ones((t, n), bool), np.ones((t, n), bool))
    costs = US.costs(["2024-01-02", "2024-01-03", "2024-01-04"], slippage=0.0)
    cfg = US.config(
        n=1,
        fractional=True,
        initial_cash=0.0,
        cash_flow=[0.0, 2000.0, 0.0],
        record_trades=True,
    )
    dense = np.array([[np.nan], [2000.0], [np.nan]])
    targets = bt.Targets.from_dense(dense, kind="delta_cash")
    res = bt.run(m, targets, costs, cfg)
    ref = reference.run(m, targets, costs, cfg)
    _assert_results_close(res, ref)
    _assert_conservation(res, 0.0)
    # Commission is $1 min, leaving $1999 invested at $50 = 39.98 shares and ~$0 cash
    assert math.isclose(res.commission[1], 1.0, abs_tol=1e-9)
    assert math.isclose(res.cash[1], 0.0, abs_tol=1e-7)
    assert math.isclose(res.positions[1, 0], 1999.0 / 50.0, rel_tol=1e-9)


def test_drip_split_ordering_conservation_and_zero_lookahead():
    """DRIP applies pre-split dividend, executes split, reinvests at post-split exec price,
    falls back to cash when blocked/NaN/delisting, and NEVER leaks day's price into Simulator.state."""
    t, n = 5, 2
    # Col 0: day 1 pays $2/sh div (10% tax -> $1.80 net/sh) AND 2:1 split; exec_price=50 -> buys fractional shares
    # Col 1: day 1 pays $2/sh div, but can_buy[1, 1]=False -> falls back to cash!
    px = np.array(
        [
            [100.0, 100.0],
            [50.0, 98.0],
            [55.0, 100.0],
            [60.0, 105.0],
            [60.0, 110.0],
        ]
    )
    can_buy = np.ones((t, n), bool)
    can_buy[1, 1] = False
    split = np.ones((t, n), float)
    split[1, 0] = 2.0
    div = np.zeros((t, n), float)
    div[1, 0] = 2.0
    div[1, 1] = 2.0
    m = bt.Market(px, px, can_buy, np.ones((t, n), bool), split=split, cash_div=div)
    costs = bt.Costs(
        commission_rate=0.0,
        commission_min=0.0,
        fee_rate_buy=0.0,
        fee_rate_sell=0.0,
        slippage=0.0,
    )
    cfg = bt.Config(
        initial_cash=2000.0,
        min_qty=0.0,
        qty_step=0.0,
        dividend_tax_rate=0.10,
        reinvest_dividends=True,
        record_trades=True,
    )
    dense = np.full((t, n), np.nan)
    dense[0] = [1000.0, 1000.0]  # 10 shares each on day 0
    targets = bt.Targets.from_dense(dense, kind="delta_cash")

    res = bt.run(m, targets, costs, cfg)
    ref = reference.run(m, targets, costs, cfg)
    _assert_results_close(res, ref)
    _assert_conservation(res, 2000.0)

    # Col 0: 10 pre-split shares -> $20 gross, $2 tax, $18 net; 2:1 split -> 20 shares; + $18 / $50 = 20.36 shares!
    assert math.isclose(res.positions[1, 0], 20.0 + 18.0 / 50.0, rel_tol=1e-12)
    # Col 1: blocked buy -> stays 10 shares, $18 net stays in cash!
    assert math.isclose(res.positions[1, 1], 10.0, rel_tol=1e-12)
    assert math.isclose(res.cash[1], 18.0, rel_tol=1e-12)

    # Zero-lookahead test in Simulator: mutating day 1 exec_price MUST NOT affect state BEFORE step(1)!
    px_mut = px.copy()
    px_mut[1, 0] = 999.0
    m_mut = bt.Market(
        px_mut, px_mut, can_buy, np.ones((t, n), bool), split=split, cash_div=div
    )
    sim1 = bt.Simulator(m, costs, cfg, kind="delta_cash")
    sim2 = bt.Simulator(m_mut, costs, cfg, kind="delta_cash")
    sim1.step(dense[0])
    sim2.step(dense[0])
    # State right before step(1) must be BITWISE IDENTICAL despite different day 1 prices!
    assert sim1.state.cash == sim2.state.cash
    np.testing.assert_array_equal(sim1.state.shares, sim2.state.shares)
    np.testing.assert_array_equal(sim1.state.cost, sim2.state.cost)
    # Snapshot right on ex-dividend day before step(1) and restore must match uninterrupted run!
    snap = sim1.snapshot()
    sim_restored = bt.Simulator.restore(snap, m, costs, cfg, kind="delta_cash")
    for _day in range(1, t):
        sim1.step(None)
        sim_restored.step(None)
    _assert_results_close(sim1.result(), res)
    _assert_results_close(sim_restored.result(), res)

    # Fingerprint mismatch rejection on reinvest_dividends and kind
    with pytest.raises(ValueError):
        bt.Simulator.restore(
            snap,
            m,
            costs,
            bt.Config(
                initial_cash=2000.0,
                min_qty=0.0,
                qty_step=0.0,
                dividend_tax_rate=0.10,
                reinvest_dividends=False,
                record_trades=True,
            ),
            kind="delta_cash",
        )
    with pytest.raises(ValueError):
        bt.Simulator.restore(snap, m, costs, cfg, kind="weights")


def test_delta_short_cover_and_exit_rules_parity():
    """Verify DeltaCash short cover/reversal branch and Rules exit parity against reference."""
    t, n = 8, 2
    o = np.array(
        [
            [100.0, 50.0],
            [100.0, 50.0],
            [102.0, 48.0],
            [95.0, 46.0],
            [85.0, 45.0],
            [88.0, 42.0],
            [90.0, 40.0],
            [92.0, 38.0],
        ]
    )
    h = o * 1.03
    low = o * 0.92
    c = o * 0.99
    m = bt.Market(
        o,
        c,
        np.ones((t, n), bool),
        np.ones((t, n), bool),
        open=o,
        high=h,
        low=low,
    )
    costs = bt.Costs(commission_rate=1e-4, commission_min=1.0, slippage=2e-4)
    margin = bt.MarginModel(
        allow_short=True,
        long_initial=0.5,
        short_initial=0.5,
        long_maintenance=0.25,
        short_maintenance=0.30,
        allow_financing=True,
    )
    rules = bt.Rules(fill_time="open", stop_loss=0.10, sell_lock=False)
    cfg = bt.Config(
        initial_cash=50_000.0,
        min_qty=10.0,
        qty_step=10.0,
        margin=margin,
        rules=rules,
        record_trades=True,
    )
    dense = np.full((t, n), np.nan)
    dense[0] = [10_000.0, -5_000.0]  # long col 0, short col 1
    dense[2] = [np.nan, 2_500.0]  # partial cover short col 1 with cash
    dense[5] = [np.nan, 8_000.0]  # full cover + reverse to long on col 1
    targets = bt.Targets.from_dense(dense, kind="delta_cash")

    res = bt.run(m, targets, costs, cfg)
    ref = reference.run(m, targets, costs, cfg)
    _assert_results_close(res, ref)
    _assert_conservation(res, 50_000.0)


@pytest.mark.parametrize("kind", ["delta_cash", "delta_shares"])
@pytest.mark.parametrize("reinvest", [False, True])
@pytest.mark.parametrize("zero_init", [False, True])
def test_randomized_differential_rust_vs_reference(
    kind: str, reinvest: bool, zero_init: bool
):
    rng = np.random.default_rng(20261207 + hash((kind, reinvest, zero_init)) % 10000)
    t, n = 45, 5
    rets = rng.normal(0.001, 0.025, size=(t, n))
    close = 50.0 * np.cumprod(1.0 + rets, axis=0)
    exec_p = close * (1.0 + rng.normal(0.0, 0.005, size=(t, n)))
    exec_p[rng.random((t, n)) < 0.04] = np.nan
    can_buy = rng.random((t, n)) > 0.06
    can_sell = rng.random((t, n)) > 0.06
    split = np.ones((t, n))
    split[rng.random((t, n)) < 0.02] = 2.0
    div = np.where(rng.random((t, n)) < 0.05, rng.uniform(0.2, 1.5, size=(t, n)), 0.0)
    delist = np.zeros((t, n), bool)
    delist[35, 4] = True

    m = bt.Market(
        exec_p, close, can_buy, can_sell, split=split, cash_div=div, delist=delist
    )
    flows = np.where(rng.random(t) < 0.25, rng.uniform(500.0, 4000.0, size=t), 0.0)
    flows[0] = 3000.0 if zero_init else 0.0
    dense = np.full((t, n), np.nan)
    for d in range(t):
        if rng.random() < 0.35:
            cols = rng.choice(n, size=rng.integers(1, 3), replace=False)
            for c in cols:
                if kind == "delta_cash":
                    dense[d, c] = float(
                        rng.choice([-1.0, 1.0, 1.0]) * rng.uniform(300.0, 2500.0)
                    )
                else:
                    dense[d, c] = float(
                        rng.choice([-1.0, 1.0, 1.0]) * rng.integers(1, 35)
                    )
    targets = bt.Targets.from_dense(dense, kind=kind)
    costs = bt.Costs(
        commission_rate=5e-4,
        commission_min=1.0,
        commission_per_share=0.005,
        commission_max_rate=0.01,
        tax_sell=1e-3,
        fee_rate_buy=1e-4,
        fee_rate_sell=1e-4,
        slippage=3e-4,
    )
    init = 0.0 if zero_init else 10_000.0
    cfg = bt.Config(
        initial_cash=init,
        min_qty=1.0,
        qty_step=1.0,
        cash_flow=flows,
        dividend_tax_rate=0.10,
        reinvest_dividends=reinvest,
        carry_blocked=True,
        record_trades=True,
    )
    res = bt.run(m, targets, costs, cfg)
    ref = reference.run(m, targets, costs, cfg)
    _assert_results_close(res, ref, atol=1e-9)
    _assert_conservation(res, init)

    # Simulator parity
    sim = bt.Simulator(m, costs, cfg, kind=kind)
    for d in range(t):
        sim.step(dense[d])
    _assert_results_close(sim.result(), res, atol=1e-11)


def test_delta_target_rejections():
    px = np.array([[10.0], [11.0]])
    with pytest.raises(ValueError, match="limits"):
        bt.Targets.from_dense(
            np.array([[100.0], [np.nan]]),
            kind="delta_cash",
            limits=np.array([[9.5], [np.nan]]),
        )
    m_crypto = bt.Market(
        px, px, np.ones((2, 1), bool), np.ones((2, 1), bool), crypto_spot=True
    )
    with pytest.raises(ValueError, match="crypto_spot"):
        bt.run(
            m_crypto,
            bt.Targets.from_dense(np.array([[100.0], [np.nan]]), kind="delta_cash"),
        )


def test_xirr_cashflow_summary_and_home_currency_ledger():
    # Exact analytical XIRR: -$1000 on 2020-01-01 -> +$1210 on 2022-01-01 (2 years -> 10%/yr)
    irr = metrics.xirr([-1000.0, 1210.0], ["2020-01-01", "2022-01-01"], day_count=365.5)
    assert math.isclose(irr, 0.10, rel_tol=1e-9)
    # Same-sign or single-date returns NaN
    assert math.isnan(metrics.xirr([-100.0, -200.0], ["2020-01-01", "2021-01-01"]))
    assert math.isnan(metrics.xirr([-100.0, 100.0], ["2020-01-01", "2020-01-01"]))
    # Zero return
    assert metrics.xirr([-100.0, 100.0], ["2020-01-01", "2021-01-01"]) == 0.0
    # Extreme negative return (-90% over 1 year)
    irr_neg = metrics.xirr(
        [-1000.0, 100.0], ["2021-01-01", "2022-01-01"], day_count=365.0
    )
    assert math.isclose(irr_neg, -0.90, rel_tol=1e-9)

    # Full home-currency ledger round-trip
    dates = ["2024-01-02", "2024-07-02", "2025-01-02"]
    fx = np.array([7.0, 7.2, 7.3])
    home_flows = np.array([7000.0, 7200.0, 0.0])
    usd_flows = convert_home_flows(home_flows, fx, fx_spread=0.001)
    assert math.isclose(usd_flows[0], 7000.0 / (7.0 * 1.001), rel_tol=1e-12)

    px = np.array([[100.0], [80.0], [120.0]])
    m = bt.Market(px, px, np.ones((3, 1), bool), np.ones((3, 1), bool))
    costs = bt.Costs(
        commission_rate=0.0,
        commission_min=0.0,
        fee_rate_buy=0.0,
        fee_rate_sell=0.0,
        slippage=0.0,
    )
    cfg = bt.Config(
        initial_cash=0.0,
        min_qty=0.0,
        qty_step=0.0,
        cash_flow=usd_flows,
        record_trades=True,
    )
    targets = bt.Targets.from_dense(
        np.array([[usd_flows[0]], [usd_flows[1]], [np.nan]]), kind="delta_cash"
    )
    res = bt.run(m, targets, costs, cfg)

    cum_usd = metrics.cumulative_invested(res)
    np.testing.assert_allclose(cum_usd, np.cumsum(usd_flows))
    summ = metrics.cashflow_summary(res, dates)
    assert math.isclose(summ["total_invested"], usd_flows.sum(), rel_tol=1e-12)
    assert math.isclose(summ["final_equity"], res.equity[-1], rel_tol=1e-12)
    assert summ["equity_max_drawdown"] >= 0.0
    assert math.isfinite(summ["xirr"]) and summ["xirr"] > 0.3

    ledger = home_currency_ledger(
        res, fx, dates=dates, home_flows=home_flows, fx_spread=0.001
    )
    assert math.isclose(ledger["summary"]["total_invested"], 14200.0, rel_tol=1e-12)
    assert math.isclose(
        ledger["summary"]["final_equity"], res.equity[-1] * 7.3, rel_tol=1e-12
    )
    assert math.isfinite(ledger["summary"]["xirr"])
    assert (
        ledger["summary"]["xirr"] > summ["xirr"]
    )  # CNY weakened 7.0 -> 7.3, boosting CNY XIRR!
    assert markets.home_currency_ledger is home_currency_ledger
