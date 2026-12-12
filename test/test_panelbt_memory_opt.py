"""Storage and bitwise parity regressions for daily planes and CSR holdings."""

from dataclasses import FrozenInstanceError, replace

import numpy as np
import panelbt as bt
import pytest
from panelbt import _core
from panelbt.api import _checks, _prepare
from panelbt.models import METRICS

from .test_crypto import scenario
from .test_engine import ZERO
from .test_perf_round2_regressions import _assert_result_bitwise
from .test_perf_round3_panelbt import _make_spot_market
from .test_round4_trades_actions import _resume


def _empty():
    return bt.Targets([], [0], [], [])


@pytest.mark.parametrize("threads", [1, 3])
def test_packed_planes_omit_only_globally_unwritten_metrics(threads):
    prices = np.full((19, 1), 10.0)
    buy = np.ones_like(prices, bool)
    buy[0] = False
    market = bt.Market(prices, prices, buy, prices > 0)
    order = bt.Targets([0, 3], [0, 1, 1], [0], [0.8])
    plans = [_empty(), order, _empty()]
    costs = replace(ZERO, tax_sell=0.001)
    cfg = bt.Config(initial_cash=10000)
    raw = _core.run_batch(
        *_prepare(market, plans, costs, cfg), *_checks(plans, cfg), threads
    )
    assert sum(v is None for v in raw["daily_f64"]) >= 12
    assert 0 < sum(v is None for v in raw["daily_i64"]) < len(raw["daily_i64"])
    assert raw["margin_call"] is None

    batch = bt.run_batch(market, plans, costs, cfg, threads)
    for i, plan in enumerate(plans):
        _assert_result_bitwise(bt.run(market, plan, costs, cfg), batch[i])
    assert batch.tax[1].any() and not batch.tax[[0, 2]].any()
    assert batch.n_blocked_buy[1, 0] == 1
    for name in ("tax", "n_blocked_buy", "nav"):
        assert getattr(batch, name).flags.c_contiguous
        assert getattr(batch, name).flags.writeable
    for name, dtype in (
        ("commission", "float64"),
        ("n_blocked_sell", "int64"),
        ("margin_call", "bool"),
    ):
        plane = getattr(batch, name)
        assert plane.shape == (3, 19) and plane.dtype == dtype
        assert plane.strides == (0, 0) and plane.base.nbytes == plane.itemsize
        assert getattr(batch[-1], name).strides == (0,)
        with pytest.raises(ValueError):
            plane[1, 0] = 1
        with pytest.raises(ValueError):
            plane.setflags(write=True)
    assert np.shares_memory(batch.commission, batch.slippage_cost)


def test_margin_call_in_one_strategy_keeps_the_bool_plane():
    price = np.array([[10.0], [16.0], [16.0], [16.0]])
    market = bt.Market(price, price, price > 0, price > 0, can_short=price > 0)
    short = bt.Targets([0], [0, 1], [0], [-80], kind="shares")
    cfg = bt.Config(
        initial_cash=1000,
        min_qty=0,
        qty_step=0,
        record_positions="sparse",
        margin=bt.MarginModel(allow_short=True, short_maintenance=0.8),
    )
    plans = [_empty(), short, _empty()]
    batch = bt.run_batch(market, plans, ZERO, cfg, threads=2)
    assert batch.margin_call.flags.c_contiguous and batch.margin_call[1, 1]
    assert not batch.margin_call[[0, 2]].any()
    dense = bt.run(market, short, ZERO, replace(cfg, record_positions=True))
    _check_csr(batch[1].positions, dense.positions)
    assert (
        dense.liquidation_events
        and batch[1].liquidation_events == dense.liquidation_events
    )


def test_empty_batch_preserves_shapes_and_optional_outputs(tmp_path):
    market = _make_spot_market(1, 2)
    cfg = bt.Config(record_positions="sparse", record_trades=True)
    batch = bt.run_batch(market, [], config=cfg)
    for key in METRICS:
        assert getattr(batch, key).shape == (0, 1)
    assert batch.positions == batch.trades == []
    with pytest.raises(IndexError):
        _ = batch[0]
    path = tmp_path / "empty.npz"
    batch.to_npz(path)
    restored = bt.Result.from_npz(path)
    assert restored.positions == restored.trades == []


def _mixed_holdings():
    # Interleaved spot/futures (including a short in each book), a fractional
    # split, an expiry, a delisting, then a full exit and two empty closes.
    t, n = 7, 6
    price = np.full((t, n), 10.0)
    split = np.ones_like(price)
    split[2, 2] = 1.5
    delist = np.zeros_like(price, dtype=bool)
    delist[3, 4] = True
    futures = bt.Futures(
        is_future=[True, False, False, True, False, False],
        multiplier=np.ones(n),
        margin_rate=0.1,
        settlement=price,
        expiry=[3, t, t, t, t, t],
    )
    market = bt.Market(
        price,
        price,
        price > 0,
        price > 0,
        can_short=price > 0,
        split=split,
        delist=delist,
        futures=futures,
    )
    plan = bt.Targets([1, 5], [0, 4, 4], [0, 2, 3, 4], [-2, 3, 1, -4], kind="shares")
    cfg = bt.Config(
        initial_cash=10000,
        min_qty=0,
        qty_step=0,
        margin=bt.MarginModel(allow_short=True),
    )
    return market, plan, ZERO, cfg


def _check_csr(csr, dense):
    assert isinstance(csr, bt.SparsePositions)
    assert csr.shape == dense.shape
    assert csr.nnz == np.count_nonzero(dense)
    assert csr.indptr.shape == (len(dense) + 1,)
    assert csr.indptr[0] == 0 and csr.indptr[-1] == csr.nnz
    assert csr.indptr.dtype == csr.cols.dtype == np.dtype("int64")
    assert csr.shares.dtype == np.dtype("float64")
    assert csr.todense().tobytes() == dense.tobytes()
    np.testing.assert_array_equal(
        csr.active_columns(), np.flatnonzero(dense.any(axis=0))
    )
    np.testing.assert_array_equal(csr.row_counts(), (dense > 0).sum(axis=1))
    for day, row in enumerate(dense):
        cols, shares = csr.row(day)
        np.testing.assert_array_equal(cols, np.flatnonzero(row))
        assert shares.tobytes() == row[cols].tobytes()
        if len(cols):
            assert np.shares_memory(cols, csr.cols)
            assert np.shares_memory(shares, csr.shares)
        assert not cols.flags.writeable and not shares.flags.writeable
    for col in (csr.indptr, csr.cols, csr.shares):
        with pytest.raises(ValueError):
            col.setflags(write=True)
    with pytest.raises(FrozenInstanceError):
        csr.shape = (1, 1)
    for bad in (len(dense), -len(dense) - 1):
        with pytest.raises(IndexError):
            csr.row(bad)
    assert csr.row(-1)[1].tobytes() == csr.row(len(dense) - 1)[1].tobytes()


@pytest.mark.parametrize("trades", [False, True])
@pytest.mark.parametrize("threads", [1, 3])
def test_sparse_mixed_books_actions_batch_and_archives(trades, threads, tmp_path):
    market, plan, costs, cfg = _mixed_holdings()
    cfg = replace(cfg, record_trades=trades, record_positions="sparse")
    dense_cfg = replace(cfg, record_positions=True)
    plans = [plan, _empty(), plan]
    dense = bt.run_batch(market, plans, costs, dense_cfg, threads=threads)
    assert dense.positions[0, 2].tolist() == [-2, 0, 4.5, 1, -4, 0]
    assert dense.positions[0, 3].tolist() == [0, 0, 4.5, 1, 0, 0]
    batch = bt.run_batch(market, plans, costs, cfg, threads=threads)
    single = bt.run(market, plan, costs, cfg)
    for name, result in (("batch", batch), ("single", single)):
        path = tmp_path / f"{name}.npz"
        result.to_npz(path)
        saved = bt.Result.from_npz(path)
        pairs = (
            [(result, saved)]
            if name == "single"
            else [(result[i], saved[i]) for i in range(len(plans))]
        )
        for i, (before, after) in enumerate(pairs):
            for res in (before, after):
                _check_csr(res.positions, dense.positions[i])
                _assert_result_bitwise(
                    dense[i], replace(res, positions=res.positions.todense())
                )

    stepped = _resume(market, plan, costs, cfg)
    _check_csr(stepped.positions, dense.positions[0])


def test_sparse_wide_market_storage_scales_with_held_count():
    t, n = 101, 1000
    p = np.ones((t, n))
    market = bt.Market(p, p, p > 0, p > 0)
    plan = bt.Targets([1], [0, 2], [12, n - 1], [10.0, 20.0], kind="shares")
    sparse = bt.run(market, plan, ZERO, bt.Config(record_positions="sparse")).positions
    assert sparse.nnz == 2 * (t - 1)
    storage = sparse.indptr.nbytes + sparse.cols.nbytes + sparse.shares.nbytes
    assert storage == 8 * (t + 1) + 16 * sparse.nnz
    assert storage < p.nbytes / 100


@pytest.mark.parametrize(
    "bad", [0, 1, "Sparse", "", np.bool_(True), np.array(["sparse", "sparse"]), []]
)
def test_record_positions_rejects_invalid_values(bad):
    with pytest.raises(ValueError, match="record_positions"):
        bt.Config(record_positions=bad)


_TOTALS = {
    "turnover": "turnover",
    "commission": "commission",
    "tax": "tax",
    "other_fee": "other_fee",
    "slippage": "slippage_cost",
    "impact": "impact_cost",
    "funding": "funding",
    "clearance_fee": "clearance_fee",
    "bankruptcy_deficit": "bankruptcy_deficit",
}


def _sum_in_order(values):
    total = np.float64(0)
    for value in values:
        total += value
    return total


def _check_summary(market, plans, costs, cfg, threads):
    batch = bt.run_batch(market, plans, costs, cfg, threads)
    summary = bt.run_batch_summary(market, plans, costs, cfg, threads)
    for i in range(len(plans)):
        result = batch[i]
        returns = result.returns
        mean = _sum_in_order(returns) / len(returns)
        var = _sum_in_order((r - mean) * (r - mean) for r in returns)
        std = np.sqrt(var / (len(returns) - 1)) if len(returns) > 1 else np.float64(0)
        expected = dict(
            return_mean=mean,
            return_std=std,
            final_nav=result.nav[-1],
            final_equity=result.equity[-1],
            final_cash=result.cash[-1],
            final_unit_nav=result.unit_nav[-1],
        )
        peak = np.maximum.accumulate(np.r_[1.0, result.unit_nav])[1:]
        expected["max_drawdown"] = np.max(1.0 - result.unit_nav / peak, initial=0.0)
        for key, field in _TOTALS.items():
            values = getattr(result, field)
            if values is None:
                assert getattr(summary, "total_" + key) is None
            else:
                expected["total_" + key] = _sum_in_order(values)
        for field, value in expected.items():
            assert getattr(summary, field)[i].tobytes() == value.tobytes(), field
        for field in ("coverage", "diagnostics"):
            for k, v in getattr(result, field).items():
                assert getattr(summary, field)[k][i] == v
    return batch


@pytest.mark.parametrize("threads", [1, 3])
def test_multifill_summary_retains_chronological_rounding(threads):
    market = _make_spot_market(211, 7)
    rng = np.random.default_rng(173)
    w = rng.uniform(0, 1, market.shape)
    w /= 1.05 * w.sum(axis=1, keepdims=True)
    plans = [bt.Targets.from_dense(w), _empty(), bt.Targets.from_dense(w[::-1])]
    costs = bt.Costs(
        tax_sell=0.0013, impact_k=np.full(market.shape, 0.0002), slippage=0.0009
    )
    cfg = bt.Config(
        min_qty=0, qty_step=0, record_trades=True, record_positions="sparse"
    )
    batch = _check_summary(market, plans, costs, cfg, threads)
    for key in (
        "turnover",
        "commission",
        "tax",
        "other_fee",
        "slippage_cost",
        "impact_cost",
    ):
        assert getattr(batch, key)[0].any()


@pytest.mark.parametrize("case", ["funding", "liquidation", "deficit"])
def test_crypto_summary_and_csr_at_liquidation(case):
    if case == "funding":
        args = scenario(
            [[100], [100], [100]], [[1], [-1], [0]], funding=[[2], [3], [7]]
        )
        metric = "funding"
    elif case == "liquidation":
        args = scenario([[100]], [[1]], cash=10, low=[[80]], clearance=0.1)
        metric = "clearance_fee"
    else:
        args = scenario(
            [[100], [80]], [[1], [np.nan]], cash=10, fee_rate=0.001, initial=0.09
        )
        metric = "bankruptcy_deficit"
    market, plan, costs, cfg = args
    dense = bt.run(market, plan, costs, replace(cfg, record_positions=True))
    cfg = replace(cfg, record_positions="sparse")
    batch = _check_summary(market, [plan, _empty(), plan], costs, cfg, 1)
    assert getattr(batch, metric)[0].any()
    _check_csr(batch[0].positions, dense.positions)
    _check_csr(_resume(market, plan, costs, cfg).positions, dense.positions)


@pytest.mark.parametrize(
    "options", [dict(record_positions=True), dict(record_trades=True)]
)
def test_dense_positions_checked_before_batch_allocation(monkeypatch, options):
    market, plan, costs, cfg = _mixed_holdings()
    cfg = replace(cfg, **options)
    size = 2 * market.shape[0] * market.shape[1] * 8
    actual = bt.run_batch(market, [plan, plan], costs, cfg, max_position_bytes=size)
    assert actual.positions.nbytes == size
    for i in range(2):
        _assert_result_bitwise(bt.run(market, plan, costs, cfg), actual[i])
    sparse = bt.run_batch(
        market,
        [plan],
        costs,
        replace(cfg, record_positions="sparse"),
        max_position_bytes=0,
    )
    _check_csr(sparse.positions[0], actual.positions[0])
    monkeypatch.setattr(_core, "run_batch", lambda *a: pytest.fail("entered kernel"))
    with pytest.raises(MemoryError, match=str(size)):
        bt.run_batch(market, [plan, plan], costs, cfg, max_position_bytes=size - 1)
    for bad in (-1, True, 1.1):
        with pytest.raises(ValueError, match="max_position_bytes"):
            bt.run_batch(market, [plan], costs, cfg, max_position_bytes=bad)


def test_isolated_snapshot_freezes_all_plan_inputs():
    days, ptr, cols = np.array([0]), np.array([0, 1]), np.array([0])
    w = np.array([0.25])
    limits = np.array([12.0])
    borrowed = bt.Targets(days, ptr, cols, w, limits=limits)
    plan = borrowed.snapshot()
    for key, a in zip(
        ("days", "indptr", "cols", "weights", "limits"),
        (days, ptr, cols, w, limits),
        strict=True,
    ):
        saved = getattr(plan, key)
        assert saved.tobytes() == a.tobytes() and not np.shares_memory(saved, a)
        with pytest.raises(ValueError):
            saved.setflags(write=True)
    w[0] = 0.75
    limits[0] = 13
    assert plan.weights[0] == plan.max_row_sum == 0.25
    assert plan.limits[0] == 12
    assert borrowed.snapshot().max_row_sum == 0.75
