"""P-050：稀疏选股必须保留旧版选股与求和顺序，包括没有成交日的末行。"""

import numpy as np
import panelops
import pytest

from ashare.backtest import execution_targets
from ashare.platform.backtest.engine import build_targets
from ashare.portfolio import to_targets, top_equal


def historical(alpha, pool, days, count):
    weights = np.array([top_equal(alpha[d], count, pool[d]) for d in days])
    cols = np.flatnonzero(weights.any(axis=0))
    return execution_targets(
        to_targets(days, np.ascontiguousarray(weights[:, cols]), cols), t=len(alpha)
    )


def assert_plan(actual, expected):
    for name in ("days", "indptr", "cols", "weights"):
        a, b = getattr(actual, name), getattr(expected, name)
        assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


@pytest.mark.parametrize("count", [1, 7, 30, 100, 500])
@pytest.mark.parametrize("step", [1, 3])
def test_bitwise_sparse_top_n(count, step):
    rng = np.random.default_rng(212)
    alpha = rng.integers(-3, 4, (133, 561)).astype(float)
    alpha[3::7, ::4] = -0.0
    alpha[:, ::13] = np.inf
    alpha[4::11] = np.nan
    pool = rng.random(alpha.shape) < 0.55
    pool[::19] = False
    days = np.arange(len(alpha))[::step]
    if step > 1:
        alpha, pool = alpha[:, ::-1], pool[:, ::-1]
    expected = historical(alpha, pool, days, count)
    actual = build_targets(alpha, pool, days, count, len(alpha))
    assert_plan(actual, expected)


def test_sparse_selection_uses_mask_and_corrects_roundoff(monkeypatch):
    # 稀疏等权中可能有超出 1 的尾数。直接把 panelops 输出交给引擎会丢失修正。
    rng = np.random.default_rng(106)
    alpha = rng.normal(size=(100, 20))
    pool = np.ones_like(alpha, dtype=bool)
    days = np.arange(len(alpha))
    expected = historical(alpha, pool, days, 100)
    raw = panelops.targets(alpha, mask=pool, days=days, k=100)
    assert np.any(raw.weights[: len(expected.weights)] != expected.weights)
    original = panelops.targets
    calls = []

    def capture(values, **kw):
        calls.append(values.shape)
        assert np.shares_memory(values, alpha)
        assert np.shares_memory(kw["mask"], pool)
        return original(values, **kw)

    monkeypatch.setattr(panelops, "targets", capture)
    assert_plan(build_targets(alpha, pool, days, 100, len(alpha)), expected)
    assert calls == [alpha.shape]


def test_all_empty_rows_and_no_days():
    alpha = np.ones((4, 3))
    pool = np.zeros_like(alpha, dtype=bool)
    for days in (np.arange(4), np.array([], dtype=np.int64)):
        plan = build_targets(alpha, pool, days, 1, 4)
        assert plan.days.tolist() == (days[days < 3] + 1).tolist()
        assert not plan.cols.size and not plan.indptr.any()


@pytest.mark.parametrize("step", [1, 7])
def test_float32_conversion_bounded_by_signal_days(step, monkeypatch):
    # P-050：实盘缓存中的 float32 面板不能整张升为 float64。
    alpha = np.random.default_rng(7).normal(size=(333, 91)).astype(np.float32)
    mask = alpha > -1
    days = np.arange(0, len(alpha), step)
    expected = historical(alpha, mask, days, 30)
    original = panelops.targets
    sizes = []

    def track(block, **kwargs):
        sizes.append(len(block))
        return original(block, **kwargs)

    monkeypatch.setattr(panelops, "targets", track)
    assert_plan(build_targets(alpha, mask, days, 30, len(alpha)), expected)
    assert max(sizes) <= 128 and sum(sizes) == len(days)
