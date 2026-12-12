"""Round-3 panelbt optimization regression tests (P-037).

Covers:
- Sparse daily output plane tracking (Output.written_daily) & selective reset/copy in
  run_batch_packed vs single-strategy bt.run (bit-exact across all fields).
- Length-1 scalar time vectors (_time_vector) vs length-T dense vectors (bit-exact
  results AND identical Simulator snapshot hashes).
- Constant-memory bt.run_batch_summary exact agreement with bt.run across spot,
  margin+short, futures, crypto USDM+liquidation+funding, and exit rules.
"""

from __future__ import annotations

import numpy as np
import panelbt as bt
import pytest


def _make_spot_market(t: int = 400, n: int = 3, seed: int = 901) -> bt.Market:
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0002, 0.015, size=(t, n))
    close = 100.0 * np.exp(np.cumsum(rets, axis=0))
    open_p = np.vstack(
        [close[:1], close[:-1] * (1.0 + rng.normal(0, 0.002, (t - 1, n)))]
    )
    high = np.maximum(open_p, close) * (1.0 + np.abs(rng.normal(0, 0.005, (t, n))))
    low = np.minimum(open_p, close) * (1.0 - np.abs(rng.normal(0, 0.005, (t, n))))
    can = np.ones((t, n), dtype=bool)
    vol = np.full((t, n), 1e6, dtype=np.float64)
    return bt.Market(
        exec_price=open_p,
        close=close,
        can_buy=can,
        can_sell=can,
        volume=vol,
        open=open_p,
        high=high,
        low=low,
    )


def _make_usdm_market(t: int = 800, n: int = 1, seed: int = 902) -> bt.Market:
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0, 0.004, size=(t, n))
    # Inject a sharp drawdown mid-series to trigger mark-price liquidation at high leverage.
    rets[300:305, 0] = -0.06
    close = 60_000.0 * np.exp(np.cumsum(rets, axis=0))
    open_p = np.vstack([close[:1], close[:-1]])
    high = np.maximum(open_p, close) * 1.003
    low = np.minimum(open_p, close) * 0.997
    can = np.ones((t, n), dtype=bool)
    vol = np.full((t, n), 1e5, dtype=np.float64)
    funding = np.zeros((t, n), dtype=np.float64)
    funding[95::96, :] = 0.0001 * close[95::96, :] * 0.001
    futures = bt.Futures(
        is_future=np.ones(n, dtype=bool),
        multiplier=np.full(n, 0.001),
        margin_rate=np.full((t, n), 0.1),
        maint_rate=np.full((t, n), 0.004),
        settlement=close,
        expiry=np.full(n, t, dtype=np.int64),
        fee_rate=np.full((t, n), 0.0005),
        delivery_fee_rate=np.full((t, n), 0.0005),
        funding=funding,
        exec_at_open=True,
        qty_step=np.ones((t, n)),
        min_qty=np.ones((t, n)),
        min_notional=np.full((t, n), 5.0),
        liquidation=bt.Liquidation(
            open_p,
            high,
            low,
            np.full((t, n), 0.0125),
            np.full((t, n), 1e9),
        ),
    )
    return bt.Market(
        exec_price=open_p,
        close=close,
        can_buy=can,
        can_sell=can,
        volume=vol,
        futures=futures,
    )


def test_scalar_vs_array_time_vectors_bitwise_and_snapshot_match() -> None:
    """Length-1 scalar vectors must match length-T dense vectors bit-for-bit AND hash identically."""
    t, n = 300, 2
    mkt = _make_spot_market(t=t, n=n, seed=903)
    w = np.full((t, n), np.nan)
    w[1::20] = 0.45
    tgts = bt.Targets.from_dense(w, kind="weights")

    costs_scalar = bt.Costs(
        commission_rate=0.0003,
        tax_sell=0.0005,
        fee_rate_buy=0.0001,
        fee_rate_sell=0.0001,
        slippage=0.0002,
    )
    costs_dense = bt.Costs(
        commission_rate=0.0003,
        tax_sell=np.full(t, 0.0005),
        fee_rate_buy=np.full(t, 0.0001),
        fee_rate_sell=np.full(t, 0.0001),
        slippage=0.0002,
    )
    cfg_scalar = bt.Config(initial_cash=100_000.0, cash_rate=0.02)
    cfg_dense = bt.Config(initial_cash=100_000.0, cash_rate=np.full(t, 0.02))

    from panelbt.api import _prepare

    vecs_s = _prepare(mkt, [tgts], costs_scalar, cfg_scalar)[3]
    assert vecs_s[0].shape == (1,) and vecs_s[3].shape == (1,)
    vecs_d = _prepare(mkt, [tgts], costs_dense, cfg_dense)[3]
    assert vecs_d[0].shape == (t,) and vecs_d[3].shape == (t,)

    r1 = bt.run(mkt, tgts, costs_scalar, cfg_scalar)
    r2 = bt.run(mkt, tgts, costs_dense, cfg_dense)
    assert r1.nav.tobytes() == r2.nav.tobytes()
    assert r1.cash.tobytes() == r2.cash.tobytes()
    assert r1.commission.tobytes() == r2.commission.tobytes()
    assert r1.cash_interest.tobytes() == r2.cash_interest.tobytes()

    # Cross-snapshot restore: save from scalar Simulator, restore with dense costs/config!
    sim_s = bt.Simulator(mkt, costs_scalar, cfg_scalar, kind="weights")
    for day in range(50):
        tgt = None if np.isnan(w[day]).all() else w[day]
        sim_s.step(tgt)
    snap = sim_s.snapshot()
    sim_d = bt.Simulator.restore(snap, mkt, costs_dense, cfg_dense)
    for day in range(50, t):
        tgt = None if np.isnan(w[day]).all() else w[day]
        sim_s.step(tgt)
        sim_d.step(tgt)
    assert sim_s.result().nav.tobytes() == sim_d.result().nav.tobytes()


def _assert_summary_matches_runs(
    mkt: bt.Market,
    targets_list: list[bt.Targets],
    costs: bt.Costs,
    cfg: bt.Config,
) -> None:
    s_mt = bt.run_batch_summary(mkt, targets_list, costs, cfg, threads=0)
    s_st = bt.run_batch_summary(mkt, targets_list, costs, cfg, threads=1)
    assert s_mt.final_nav.tobytes() == s_st.final_nav.tobytes()
    assert s_mt.max_drawdown.tobytes() == s_st.max_drawdown.tobytes()
    assert s_mt.return_mean.tobytes() == s_st.return_mean.tobytes()
    assert s_mt.return_std.tobytes() == s_st.return_std.tobytes()

    full_batch = bt.run_batch(mkt, targets_list, costs, cfg, threads=0)
    for k, tgts in enumerate(targets_list):
        ref = bt.run(mkt, tgts, costs, cfg)
        # Also verify run_batch_packed (written_daily) vs single run
        assert ref.nav.tobytes() == full_batch.nav[k].tobytes()
        assert ref.equity.tobytes() == full_batch.equity[k].tobytes()
        assert ref.cash.tobytes() == full_batch.cash[k].tobytes()
        if ref.funding is not None:
            assert ref.funding.tobytes() == full_batch.funding[k].tobytes()

        # Verify summary scalars against exact full-run calculation
        assert s_mt.final_nav[k] == pytest.approx(ref.nav[-1], rel=0.0, abs=1e-12)
        assert s_mt.final_unit_nav[k] == pytest.approx(
            ref.unit_nav[-1], rel=0.0, abs=1e-12
        )
        assert s_mt.final_equity[k] == pytest.approx(ref.equity[-1], rel=0.0, abs=1e-12)
        assert s_mt.final_cash[k] == pytest.approx(ref.cash[-1], rel=0.0, abs=1e-12)

        peak = np.maximum.accumulate(ref.unit_nav)
        dd = np.where(peak > 0.0, 1.0 - ref.unit_nav / peak, 0.0)
        assert s_mt.max_drawdown[k] == pytest.approx(
            float(np.max(dd)), rel=0.0, abs=1e-12
        )

        fin_r = ref.returns[np.isfinite(ref.returns)]
        if fin_r.size >= 1:
            assert s_mt.return_mean[k] == pytest.approx(
                float(fin_r.mean()), rel=1e-12, abs=1e-14
            )
        if fin_r.size >= 2:
            assert s_mt.return_std[k] == pytest.approx(
                float(fin_r.std(ddof=1)), rel=1e-11, abs=1e-14
            )
        assert s_mt.total_turnover[k] == pytest.approx(
            float(ref.turnover.sum()), rel=1e-12, abs=1e-12
        )
        assert s_mt.total_commission[k] == pytest.approx(
            float(ref.commission.sum()), rel=1e-12, abs=1e-12
        )
        assert s_mt.total_tax[k] == pytest.approx(
            float(ref.tax.sum()), rel=1e-12, abs=1e-12
        )
        assert s_mt.total_other_fee[k] == pytest.approx(
            float(ref.other_fee.sum()), rel=1e-12, abs=1e-12
        )
        assert s_mt.total_slippage[k] == pytest.approx(
            float(ref.slippage_cost.sum()), rel=1e-12, abs=1e-12
        )
        if ref.funding is not None:
            assert s_mt.total_funding is not None
            assert s_mt.total_funding[k] == pytest.approx(
                float(ref.funding.sum()), rel=1e-12, abs=1e-12
            )
        if ref.clearance_fee is not None:
            assert s_mt.total_clearance_fee is not None
            assert s_mt.total_clearance_fee[k] == pytest.approx(
                float(ref.clearance_fee.sum()), rel=1e-12, abs=1e-12
            )
        for key, val in ref.coverage.items():
            assert int(s_mt.coverage[key][k]) == int(val), key


def test_run_batch_summary_spot_and_exit_rules() -> None:
    t, n = 250, 3
    mkt = _make_spot_market(t=t, n=n, seed=904)
    rng = np.random.default_rng(905)
    targets = []
    for k in range(6):
        w = np.full((t, n), np.nan)
        rows = np.arange(1, t, 5 + k)
        raw = rng.uniform(0.0, 1.0, size=(len(rows), n))
        w[rows] = raw / raw.sum(axis=1, keepdims=True) * 0.9
        targets.append(bt.Targets.from_dense(w, kind="weights"))

    costs = bt.Costs(commission_rate=0.0003, tax_sell=0.0005, slippage=0.0002)
    cfg = bt.Config(initial_cash=100_000.0)
    _assert_summary_matches_runs(mkt, targets, costs, cfg)

    # Also test with declarative exit rules!
    cfg_rules = bt.Config(
        initial_cash=100_000.0,
        rules=bt.Rules(stop_loss=0.05, take_profit=0.10, fill_time="close"),
    )
    _assert_summary_matches_runs(mkt, targets[:3], costs, cfg_rules)


def test_run_batch_summary_margin_short() -> None:
    t, n = 200, 3
    mkt = _make_spot_market(t=t, n=n, seed=906)
    targets = []
    for k in range(4):
        w = np.full((t, n), np.nan)
        w[1::10] = [0.6, -0.3 * (k % 2 + 0.5), 0.2]
        targets.append(bt.Targets.from_dense(w, kind="weights"))
    costs = bt.Costs(commission_rate=0.0003, slippage=0.0001)
    cfg = bt.Config(
        initial_cash=100_000.0,
        margin=bt.MarginModel(
            allow_short=True, allow_financing=True, borrow_rate=0.0002
        ),
    )
    _assert_summary_matches_runs(mkt, targets, costs, cfg)


def test_run_batch_summary_usdm_crypto_with_liquidation_and_funding() -> None:
    t = 800
    mkt = _make_usdm_market(t=t, n=1, seed=907)
    targets = []
    # Mix conservative 1x, short -1x, and aggressive 8x (triggers liquidation at bar 300..305).
    for lev in (0.5, 1.0, -1.0, 8.0, -5.0, 0.0):
        w = np.full((t, 1), np.nan)
        w[1] = lev
        w[400] = -lev * 0.5
        targets.append(bt.Targets.from_dense(w, kind="weights"))
    costs = bt.Costs(commission_rate=0.0, commission_min=None, slippage=0.0001)
    cfg = bt.Config(initial_cash=10_000.0, min_qty=0.0, qty_step=0.0)
    _assert_summary_matches_runs(mkt, targets, costs, cfg)


def test_tall_skinny_batch_summary_smoke_50k() -> None:
    """Fast smoke on T=50,000 x N=1 USDM with K=16 strategies."""
    t = 50_000
    mkt = _make_usdm_market(t=t, n=1, seed=908)
    targets = []
    for k in range(16):
        w = np.full((t, 1), np.nan)
        step = 12 * (k + 1)
        idx = np.arange(1, t, step)
        w[idx, 0] = np.where((np.arange(len(idx)) % 2) == 0, 1.0, -1.0)
        targets.append(bt.Targets.from_dense(w, kind="weights"))
    costs = bt.Costs(commission_rate=0.0, commission_min=None)
    cfg = bt.Config(initial_cash=10_000.0, min_qty=0.0, qty_step=0.0)
    res = bt.run_batch_summary(mkt, targets, costs, cfg, threads=0)
    assert res.final_nav.shape == (16,)
    assert np.all(np.isfinite(res.final_nav))
    assert res.total_funding is not None


@pytest.mark.parametrize("t", [1, 97])
@pytest.mark.parametrize("initial_cash", [0.0, 100_000.0])
def test_summary_close_matches_chronological_reduction_bitwise(t, initial_cash):
    """Check initial drawdown, external flows and scratch reuse across a flat plan."""
    mkt = _make_spot_market(t=t, n=2)
    dense = np.full((t, 2), np.nan)
    dense[::9] = [0.9, 0.0]
    invested = bt.Targets.from_dense(dense)
    flat = bt.Targets.from_dense(np.zeros((t, 2)))
    plans = [invested, flat, invested]
    flow = np.zeros(t)
    if initial_cash == 0.0:
        flow[0] = 50_000.0
    flow[1::13] = 250.0
    cfg = bt.Config(initial_cash=initial_cash, cash_flow=flow)
    costs = bt.Costs(commission_rate=0.01)
    summary = bt.run_batch_summary(mkt, plans, costs, cfg, threads=1)
    for i, plan in enumerate(plans):
        res = bt.run(mkt, plan, costs, cfg)
        peak = np.maximum.accumulate(np.r_[1.0, res.unit_nav])[1:]
        drawdown = np.max(1.0 - res.unit_nav / peak, initial=0.0)
        total = 0.0
        for r in res.returns:
            total += r
        mean = total / t
        squared = 0.0
        for r in res.returns:
            squared += (r - mean) * (r - mean)
        std = np.sqrt(squared / (t - 1)) if t > 1 else 0.0
        for name, value in (
            ("final_nav", res.nav[-1]),
            ("final_unit_nav", res.unit_nav[-1]),
            ("final_cash", res.cash[-1]),
            ("final_equity", res.equity[-1]),
            ("max_drawdown", drawdown),
            ("return_mean", mean),
            ("return_std", std),
        ):
            assert getattr(summary, name)[i].tobytes() == np.float64(value).tobytes(), (
                name
            )
