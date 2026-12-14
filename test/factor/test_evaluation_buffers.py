"""因子评估的基准、标签驻留和价格一致性回归。"""

import tracemalloc
import weakref
from types import SimpleNamespace

import numpy as np
import panelops
import pytest

from ashare import labels
from ashare.backtest import execution_targets
from ashare.factor.evaluate import FactorEvaluator, equal_weight_benchmark
from ashare.factor.mining.synthetic import market


def test_previous_label_owner_is_released_before_next_horizon(monkeypatch):
    # 上一轮完整标签原先一直被局部变量持有，峰值包括两套中间面板。
    source = market(t=96, n=27, seed=32, blocked=0.15)
    original = labels.compute
    refs = []
    expected = {}

    def monitor(panel, spec, universe):
        assert not refs or refs[-1]() is None
        result = original(panel, spec, universe)
        expected[spec.horizon] = np.where(result.buyable, result.raw, np.nan).tobytes()
        refs.append(weakref.ref(result.end))
        return result

    monkeypatch.setattr(labels, "compute", monitor)
    evaluator = FactorEvaluator(source, horizons=(3, 7, 13), rebalance=7)
    assert len(refs) == 3 and all(r() is None for r in refs)
    assert {h: x.tobytes() for h, x in evaluator.returns.items()} == expected


@pytest.mark.parametrize("rebalance", [1, 2, 5, 13, 160])
@pytest.mark.parametrize("lag", [1, 3])
def test_equal_weight_signals_match_original_csr(rebalance, lag):
    p = market(t=123, n=33, seed=7)
    mask = np.random.default_rng(77).random(p.shape) > 0.31
    mask[::6] = False
    mask[1::11] = True
    eval_ = FactorEvaluator(
        p, universe=mask, horizons=(5,), rebalance=rebalance, lag=lag, size_buckets=1
    )
    old = panelops.targets(np.where(mask, 1.0, np.nan), days=eval_.grid(), fraction=1.0)
    expected = execution_targets(old, t=p.shape[0], lag=lag)
    seen = []

    def check(batch):
        seen.extend(batch)
        return [{"returns": np.arange(p.shape[0], dtype=float)}]

    eval_.run_long = check
    result = eval_.benchmark
    assert eval_.benchmark is result
    assert np.isnan(result[:lag]).all() and result[lag] == lag
    assert len(seen) == 1
    for name in ("days", "indptr", "cols", "weights"):
        a, b = getattr(seen[0], name), getattr(expected, name)
        assert (a.dtype, a.shape, a.tobytes()) == (b.dtype, b.shape, b.tobytes())


def test_benchmark_does_not_expand_every_signal_day_to_double():
    # 每 21 日调仓，只有约 1/21 的股票池参与权重构造。
    evaluator = object.__new__(FactorEvaluator)
    evaluator._benchmark = None
    evaluator.shape = 1024, 2048
    evaluator.lag = 1
    evaluator.rebalance = 21
    evaluator.universe = np.ones(evaluator.shape, dtype=bool)
    evaluator.run_long = lambda _: [{"returns": np.zeros(evaluator.shape[0])}]
    tracemalloc.start()
    try:
        result = evaluator.benchmark
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert np.isnan(result[0]) and not result[1:].any()
    assert peak < 4 * 1024**2


def test_equivalent_prices_and_late_mismatch_use_bounded_memory():
    evaluator = object.__new__(FactorEvaluator)
    prices = np.ones((1024, 2048))
    prices[::4, 2] = np.nan
    prices[1, 3] = -0.0
    evaluator.shape = prices.shape
    evaluator.panel = {"open": prices}
    evaluator.exec = "open"
    market = SimpleNamespace(shape=prices.shape, exec_price=prices.copy())
    market.exec_price[1, 3] = 0.0
    market.exec_price[::4, 2] = -np.nan
    tracemalloc.start()
    try:
        actual, _, _ = evaluator._backtest_inputs(market, object(), object())
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert actual is market
    assert peak < 2 * 1024**2
    for wrong in (np.nan, np.nextafter(1.0, 2.0)):
        market.exec_price[-1, -1] = wrong
        with pytest.raises(ValueError, match="成交价"):
            evaluator._backtest_inputs(market, object(), object())
    market.exec_price = prices[:, ::-1]
    with pytest.raises(ValueError, match="成交价"):
        evaluator._backtest_inputs(market, object(), object())


def test_size_buckets_exact_nonfinite_endpoints_and_ties():
    p = market(t=71, n=41, seed=2)
    rng = np.random.default_rng(523)
    cap = rng.integers(-2, 7, p.shape).astype(float)
    cap[::5] = np.nan
    cap[1::7, ::4] = np.inf
    cap[2::7, ::5] = -np.inf
    cap.setflags(write=False)
    mask = rng.random(p.shape) > 0.2
    rank = panelops.cs_rank(
        np.where(mask & np.isfinite(cap) & (cap > 0), cap, np.nan), normalize=True
    )
    for k in (2, 3, 7):
        evaluator = FactorEvaluator(
            p.replace(total_market_cap=cap), universe=mask, size_buckets=k
        )
        for i, actual in enumerate(evaluator._size_masks.values()):
            expected = (
                np.isfinite(rank)
                & (rank > i / k if i else rank >= 0)
                & (rank <= (i + 1) / k)
            )
            assert actual.tobytes() == expected.tobytes()


@pytest.mark.parametrize("order", ["C", "F"])
def test_close_benchmark_every_bit_and_no_input_writes(order):
    rng = np.random.default_rng(35)
    shape = (521, 719)
    x = np.array(rng.uniform(0.1, 200, size=shape), order=order)
    x[3::17, ::4] = np.nan
    x[1::31, ::7] = -0.0
    x[4::23, ::9] = np.inf
    x.setflags(write=False)
    adj = np.array(rng.uniform(0.5, 2.0, size=shape), order=order)
    mask = np.array(rng.random(shape) > 0.17, order=order)
    mask[128:130] = False
    price = x * adj
    price = np.where(np.isfinite(price) & (price > 0), price, np.nan)
    ret = price[1:] / price[:-1] - 1
    ok = mask[:-1] & np.isfinite(ret)
    count = ok.sum(axis=1)
    total = np.where(ok, ret, 0.0).sum(axis=1)
    expected = np.r_[np.nan, np.where(count > 0, total / np.maximum(count, 1), np.nan)]
    actual = equal_weight_benchmark(dict(close=x, adj_factor=adj), mask)
    assert actual.tobytes() == expected.tobytes()


@pytest.mark.parametrize("trade_at", ["open", "close", "vwap"])
def test_reused_eligibility_equals_original_universe_at_every_horizon(trade_at):
    p = market(t=75, n=19, seed=9, blocked=0.3)
    mask = np.random.default_rng(15).random(p.shape) > 0.21
    before = mask.tobytes()
    fe = FactorEvaluator(
        p, horizons=(71, 4, 11, 7, 90), rebalance=2, universe=mask, lag=3, exec=trade_at
    )
    for h, actual in fe.returns.items():
        values = labels.compute(p, labels.Label(horizon=h, lag=3, exec=trade_at), mask)
        assert (
            actual.tobytes() == np.where(values.buyable, values.raw, np.nan).tobytes()
        )
    assert mask.tobytes() == before


def test_evaluator_releases_previous_streamed_input():
    p = market(t=75, n=19, seed=5)
    fe = FactorEvaluator(p, horizons=(1,), size_buckets=1)

    def factors():
        for i in range(3):
            x = np.array(p["close"], copy=True)
            ref = weakref.ref(x)
            yield str(i), x
            del x
            assert ref() is None

    assert len(fe.evaluate_many(factors(), long=False)) == 3


@pytest.mark.parametrize("start", [None, 0, 1, 63, 64, 255, 256, 992, 1023])
def test_first_signal_search_bounded_and_aligned(start):
    evaluator = object.__new__(FactorEvaluator)
    evaluator.shape = 1024, 2048
    evaluator.rebalance = 7
    x = np.full(evaluator.shape, np.nan)
    if start is not None:
        x[start, -1] = -0.0
    tracemalloc.start()
    try:
        days = evaluator.rebalance_days(x)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    grid = evaluator.grid()
    np.testing.assert_array_equal(
        days, grid[:0] if start is None else grid[grid >= start]
    )
    assert peak < x.size // 2


def test_unaligned_capitalization_can_be_ranked():
    evaluator = object.__new__(FactorEvaluator)
    evaluator.shape = shape = 3, 5
    evaluator.universe = np.ones(shape, dtype=bool)
    evaluator.size_buckets = 3
    x = np.arange(15, dtype=np.float64).reshape(shape)
    view = np.frombuffer(b" " + x.tobytes(), dtype=np.float64, offset=1).reshape(shape)
    a = evaluator._size(dict(total_market_cap=x))
    b = evaluator._size(dict(total_market_cap=view))
    for name in a:
        assert a[name].tobytes() == b[name].tobytes()


@pytest.mark.parametrize("shape", [(0, 35), (2, 0), (10000, 16), (128, 5929)])
def test_rebalance_empty_and_strided_panels_use_row_order(shape):
    evaluator = object.__new__(FactorEvaluator)
    evaluator.shape = shape
    evaluator.rebalance = 5
    x = np.full(shape, np.nan, order="F")
    grid = evaluator.grid()
    for values in (x.copy(), x, x[:, ::-1]):
        assert evaluator.rebalance_days(values).size == 0
        if x.size:
            values[47, -1] = 0.0
            values[57, 0] = 1.0
            assert (
                evaluator.rebalance_days(values).tobytes() == grid[grid >= 47].tobytes()
            )
            values[:] = np.nan
