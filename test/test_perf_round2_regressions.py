"""Round-2 panelbt optimization regression tests (P-026..P-032).

Each test pins an edge case or invariant discovered during the P-026..P-032
performance round so future refactors cannot silently reintroduce them.
"""

from __future__ import annotations

from dataclasses import asdict, astuple, is_dataclass, replace

import numpy as np
import panelbt as bt
import pytest
from panelbt import _core
from panelbt.api import _checks, _prepare, _rule_args
from panelbt.group_weights import run_group_weights
from panelbt.weights import GroupWeightTargets, run_weights_batch

from ashare.backtest.market import market_inputs


def _assert_result_bitwise(a: bt.Result, b: bt.Result, k: int | None = None) -> None:
    """Compare a single Result `a` against either another single Result `b` or slice `k` of a batch Result."""
    for name in (
        "nav",
        "cash",
        "turnover",
        "commission",
        "tax",
        "other_fee",
        "slippage_cost",
        "n_blocked_buy",
        "n_blocked_sell",
        "impact_cost",
        "dividend_gross",
        "dividend_tax",
        "cash_flow",
        "withdrawal_shortfall",
        "cash_interest",
        "returns",
        "unit_nav",
        "long_value",
        "short_value",
        "borrow_cost",
        "financing_interest",
        "margin_usage",
        "margin_call",
        "equity",
        "n_reduction_clipped",
        "n_invalid_quote",
        "futures_pnl",
        "futures_margin",
        "delivery_fee",
        "n_expired_target",
        "funding",
        "clearance_fee",
        "bankruptcy_deficit",
        "wallet_balance",
        "unrealized",
        "contribution",
        "positions",
    ):
        va = getattr(a, name)
        vb = getattr(b, name)
        if va is None:
            assert vb is None, name
            continue
        assert vb is not None, name
        sb = vb if k is None else vb[k]
        assert va.dtype == sb.dtype and va.shape == sb.shape, (name, va.dtype, sb.dtype)
        assert (
            np.ascontiguousarray(va).tobytes() == np.ascontiguousarray(sb).tobytes()
        ), name
    for key, val in a.diagnostics.items():
        other = b.diagnostics[key] if k is None else int(b.diagnostics[key][k])
        assert int(val) == other, key
    for key, val in a.coverage.items():
        other = b.coverage[key] if k is None else int(b.coverage[key][k])
        assert int(val) == other, key
    if a.trades is not None:
        tb = b.trades if k is None else b.trades[k]
        assert a.trades == tb
    assert a.delist_events == (b.delist_events if k is None else b.delist_events[k])
    assert a.liquidation_events == (
        b.liquidation_events if k is None else b.liquidation_events[k]
    )
    assert a.bankruptcy_events == (
        b.bankruptcy_events if k is None else b.bankruptcy_events[k]
    )
    assert a.expiry_events == (b.expiry_events if k is None else b.expiry_events[k])


def test_p026_affordable_fine_step_converges_without_ulp_stall():
    # Source: P-026 Codex review; q - step == q when q ~ 1e8 and step = 1e-8 caused
    # an infinite loop in affordable() before step_down_quantity was introduced.
    p = np.full((3, 1), 1.0)
    m = bt.Market(p, p, np.ones((3, 1), bool), np.ones((3, 1), bool))
    t = bt.Targets([0], [0, 1], [0], [1.0])
    costs = bt.Costs(
        commission_rate=0.001,
        commission_min=0.0,
        slippage=0.0,
        fee_rate_buy=0.0,
        fee_rate_sell=0.0,
    )
    cfg = bt.Config(initial_cash=1e8, min_qty=0.0, qty_step=1e-8)
    res = bt.run(m, t, costs, cfg)
    assert np.isfinite(res.nav).all()
    assert res.cash[-1] >= -1e-6


def test_p026_staggered_ipo_past_close_matches_step_simulator():
    # Source: P-026 past_close O(T*N) pre-IPO pathology & lazy cache.
    t, n = 120, 40
    rng = np.random.default_rng(26)
    close = 10.0 * np.exp(np.cumsum(rng.normal(0.0, 0.02, (t, n)), axis=0))
    ipo = np.linspace(0, t - 10, n, dtype=np.int64)
    pre = np.arange(t)[:, None] < ipo[None, :]
    close[pre] = np.nan
    # Add mid-series suspension gaps as well.
    close[50:55, :10] = np.nan
    exec_p = close.copy()
    tradable = np.isfinite(close)
    m = bt.Market(exec_p, close, tradable, tradable)
    # Target every column every 10 days (including pre-IPO columns).
    w = np.full((t, n), np.nan)
    w[::10, :] = 0.8 / n
    plan = bt.Targets.from_dense(w)
    cfg = bt.Config(initial_cash=1e6, min_qty=100, qty_step=100, record_trades=True)
    r_run = bt.run(m, plan, bt.Costs(), cfg)
    sim = bt.Simulator(m, bt.Costs(), cfg)
    for d in range(t):
        sim.step(None if d % 10 else w[d])
    _assert_result_bitwise(r_run, sim.result())


def test_p027_core_run_rejects_malformed_indptr_without_panic():
    # Source: P-027 Codex review; check_context previously ran before structural CSR check.
    p = np.full((4, 3), 10.0)
    m = bt.Market(p, p, np.ones((4, 3), bool), np.ones((4, 3), bool))
    good = bt.Targets([0, 2], [0, 1, 2], [0, 1], [0.5, 0.5])
    cfg = bt.Config()
    prepared = list(_prepare(m, [good], bt.Costs(), cfg))
    checks = _checks([good], cfg)
    rule_args = _rule_args(m, [good], cfg)
    bad_plans = [
        # indptr exceeds cols length
        (
            np.array([0], np.int64),
            np.array([0, 5], np.int64),
            np.array([0], np.int64),
            np.array([0.5], np.float64),
            False,
            np.empty(0, np.float64),
        ),
        # decreasing indptr
        (
            np.array([0, 1], np.int64),
            np.array([0, 2, 1], np.int64),
            np.array([0], np.int64),
            np.array([0.5], np.float64),
            False,
            np.empty(0, np.float64),
        ),
    ]
    for bp in bad_plans:
        prepared[2] = [bp]
        for fn in (_core.run, _core.run_batch):
            with pytest.raises(ValueError, match="invalid sparse plan"):
                fn(*prepared, *checks, 1, rule_args)


@pytest.mark.parametrize("threads", [0, 1, 4])
def test_p027_run_batch_packed_matches_single_run_bitwise(threads):
    # Source: P-027 direct packed batch tensors, per-thread RunScratch, cached pools.
    rng = np.random.default_rng(27)
    t, n = 60, 16
    close = 20.0 * np.exp(np.cumsum(rng.normal(0.0, 0.02, (t, n)), axis=0))
    open_p = close * (1.0 + rng.normal(0.0, 0.005, (t, n)))
    high = np.maximum(open_p, close) * 1.02
    low = np.minimum(open_p, close) * 0.98
    m = bt.Market(
        open_p,
        close,
        np.ones((t, n), bool),
        np.ones((t, n), bool),
        open=open_p,
        high=high,
        low=low,
    )
    plans = []
    for k in range(6):
        w = np.full((t, n), np.nan)
        for d in range(0, t, 5):
            cols = rng.choice(n, size=4, replace=False)
            w[d, :] = 0.0
            w[d, cols] = 0.2 if k % 2 == 0 else (-0.15 if k == 3 else 0.22)
        plans.append(bt.Targets.from_dense(w))
    costs = bt.Costs(tax_sell=0.0005)
    cfg = bt.Config(
        initial_cash=1e6,
        record_trades=True,
        margin=bt.MarginModel(allow_short=True, short_initial=1.0),
        rules=bt.Rules(fill_time="open", stop_loss=0.06, max_hold=15),
    )
    batch = bt.run_batch(m, plans, costs, cfg, threads=threads)
    # Written daily planes stay C-contiguous; P-049 maps globally unwritten planes
    # (here n_blocked_buy, since can_buy is all True) to read-only (0, 0) views.
    assert batch.nav.flags.c_contiguous and batch.tax.flags.c_contiguous
    assert (
        batch.n_blocked_buy.strides == (0, 0)
        and not batch.n_blocked_buy.flags.writeable
    )
    assert batch.margin_call.dtype == np.bool_ and batch.n_blocked_buy.dtype == np.int64
    for k, plan in enumerate(plans):
        single = bt.run(m, plan, costs, cfg)
        _assert_result_bitwise(single, batch, k=k)
    # Empty batch K=0
    empty = bt.run_batch(m, [], costs, cfg, threads=threads)
    assert empty.nav.shape == (0, t) and empty.trades == []


def test_p029_validation_error_precedence_and_from_dense_and_market_inputs():
    # Source: P-029 fused market scans, validate_ohlc, Rust from_dense, market_inputs inf check.
    ones = np.ones((4, 3))
    mask = np.ones((4, 3), bool)
    # split reported before cash_div, cash_div before delist
    with pytest.raises(ValueError, match="split"):
        bt.Market(
            ones,
            ones,
            mask,
            mask,
            split=np.zeros((4, 3)),
            cash_div=-ones,
            delist=np.full((4, 3), 2, dtype=np.uint8).view(bool),
        )
    # OHLC precedence: open -> high -> low -> low <= open <= high
    with pytest.raises(ValueError, match="open:"):
        bt.Market(ones, ones, mask, mask, open=np.zeros((4, 3)), high=-ones, low=-ones)
    with pytest.raises(ValueError, match="high:"):
        bt.Market(ones, ones, mask, mask, open=ones, high=-ones, low=-ones)
    with pytest.raises(ValueError, match="open/high/low"):
        bt.Market(ones, ones, mask, mask, open=ones * 2.0, high=ones, low=ones)

    # from_dense empty dimensions and read-only output flags
    t_empty_rows = bt.Targets.from_dense(np.empty((0, 4)))
    assert len(t_empty_rows.days) == 0 and t_empty_rows.indptr.tolist() == [0]
    t_empty_cols = bt.Targets.from_dense(np.empty((4, 0)))
    assert len(t_empty_cols.days) == 0 and t_empty_cols.indptr.tolist() == [0]
    t_valid = bt.Targets.from_dense([[np.nan, 0.4], [np.nan, np.nan], [0.0, 0.2]])
    for arr in (t_valid.days, t_valid.indptr, t_valid.cols, t_valid.weights):
        assert not arr.flags.writeable

    # ashare.backtest.market.market_inputs preserves inf in cash_dividend instead of clamping via nan_to_num
    panel = {
        "open": ones,
        "close": ones,
        "can_buy_open": mask,
        "can_sell_open": mask,
        "volume": ones * 1000.0,
        "split": np.full((4, 3), np.nan),
        "cash_dividend": np.array([[np.nan, np.inf, 0.1]] * 4),
        "delist": np.zeros((4, 3), bool),
    }
    inp = market_inputs(panel, exec="open")
    assert np.isinf(inp["cash_div"][0, 1]) and inp["cash_div"][0, 0] == 0.0
    with pytest.raises(ValueError, match="cash_div"):
        bt.Market(**inp, validate=True)


def test_p030_group_weights_multi_tile_matches_small_reference():
    # Source: P-030 column-tiled parallel PriceTile (COL_TILE=256) and weights parallel batch.
    rng = np.random.default_rng(30)
    t, n, s0 = 320, 300, 250  # n > 256 exercises multi-tile scatter path
    price = 10.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, (t, n)), axis=0))
    adj = np.ones((t, n))
    sig = np.ascontiguousarray(rng.standard_normal((t - s0, n)))
    logcap = np.ascontiguousarray(rng.normal(20.0, 1.0, (t - s0, n)))
    ind = np.ascontiguousarray(
        np.broadcast_to((np.arange(n) % 10).astype(np.int64), (t - s0, n))
    )
    univ = np.ones((t - s0, n), bool)
    buy = rng.random((t - s0, n)) > 0.05
    sell = rng.random((t - s0, n)) > 0.05
    out = run_group_weights(
        factor=sig,
        price=price,
        close=price,
        adjustment=adj,
        logcap=logcap,
        universes=[univ],
        signal_start=s0,
        execution_start=s0 + 1,
        industry=ind,
        can_buy=buy,
        can_sell=sell,
        n_groups=5,
        neutralize="industry",
        decay=3,
        weighted=True,
        record_holdings=True,
    )
    assert out[0]["pnl"].shape == (7, t - s0)
    assert np.isfinite(out[0]["pnl"]).all()

    # run_weights_batch multi-book matches single-book runs bit-for-bit
    ret = np.zeros_like(price)
    ret[:-1] = price[1:] / price[:-1] - 1.0
    labels = ((np.arange(n)[None, :] + np.arange(t)[:, None]) % 5).astype(np.int64)
    specs = [GroupWeightTargets(labels, g, -1, 1.0, 0.0) for g in range(5)]
    specs.append(GroupWeightTargets(labels, 0, 4, 0.5, 0.5))
    b_full = np.ones((t, n), bool)
    b_full[::7, ::5] = False
    batch = run_weights_batch(
        ret, specs, can_buy=b_full, can_sell=b_full, keep_weights=True
    )
    for spec, got in zip(specs, batch, strict=True):
        ref = run_weights_batch(
            ret, [spec], can_buy=b_full, can_sell=b_full, keep_weights=True
        )[0]
        assert got.pnl.tobytes() == ref.pnl.tobytes()
        assert got.turnover.tobytes() == ref.turnover.tobytes()
        assert got.weights.tobytes() == ref.weights.tobytes()


def test_p031_simulator_lazy_digest_state_info_and_trade_dataclass_api():
    # Source: P-031/P-032 lazy market digest, state_info spot fast path, slots TradeFactory.
    p = np.array([[10.0, 20.0], [11.0, 19.0], [12.0, 21.0]])
    m = bt.Market(p, p, np.ones((3, 2), bool), np.ones((3, 2), bool))
    cfg = bt.Config(initial_cash=1e5, record_trades=True)
    sim = bt.Simulator(m, bt.Costs(), cfg, fingerprint="full")
    assert sim._digest_cache is None  # lazy until snapshot/restore
    st0 = sim.state
    assert is_dataclass(st0) and st0.transferable == 1e5 and len(st0.pending_cols) == 0
    rec0 = sim.step(([0, 1], [0.4, 0.4]))
    assert rec0.day == 0 and np.isfinite(rec0.nav)
    blob = sim.snapshot()
    assert sim._digest_cache is not None
    sim2 = bt.Simulator.restore(blob, m, bt.Costs(), cfg, fingerprint="full")
    assert sim2.day == 1
    for _ in range(2):
        sim.step(None)
        sim2.step(None)
    res1, res2 = sim.result(), sim2.result()
    _assert_result_bitwise(res1, res2)
    assert len(res1.trades) == 2
    tr = res1.trades[0]
    assert isinstance(tr, bt.Trade) and is_dataclass(tr)
    assert len(astuple(tr)) == 10 and "reason" in asdict(tr)
    assert replace(tr, qty=50.0).qty == 50.0
    with pytest.raises(AttributeError):
        tr.qty = 0.0  # type: ignore[misc]
