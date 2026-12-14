"""分组 Rank IC 的前十分之一必须按信号日选出，同分取原列顺序。"""

import numpy as np
import panelops
import pytest

from ashare.factor.groupbt import rank_ic


def reference(x, pool, returns, offset, min_pool, min_top):
    x = np.ascontiguousarray(x[:-1], dtype=np.float64)
    ret = np.ascontiguousarray(returns[offset + 1 :], dtype=np.float64)
    valid = np.isfinite(x) & pool[:-1]
    top = np.zeros_like(x, dtype=bool)
    for i, values in enumerate(x):
        indices = np.flatnonzero(valid[i])
        order = np.argsort(-values[indices], kind="stable")
        top[i, indices[order[: (len(indices) + 9) // 10]]] = True
    out = []
    for mask, threshold in ((valid, min_pool), (top, min_top)):
        pair = mask & np.isfinite(ret)
        r = panelops.rank_ic(x, ret, mask=np.ascontiguousarray(pair))
        result = np.full(len(returns), np.nan)
        result[offset + 1 :] = np.where(pair.sum(axis=1) >= threshold, r, np.nan)
        out.append(result)
    return out


@pytest.mark.parametrize("width", [0, 1, 9, 10, 11, 90, 91, 100, 1001, 5929])
@pytest.mark.parametrize("limits", [(20, 10), (2, 2), (0, 0)])
def test_bitwise_equivalence_to_stable_sort(width, limits):
    rng = np.random.default_rng(width + 12)
    x = np.round(rng.normal(size=(15, width)), 1)
    x[0, :] = np.arange(width) // 3
    x[1, :] = -0.0
    x[1, ::3] = 0.0
    x[2, ::2] = np.inf
    x[3, ::2] = -np.inf
    x[4, ::5] = np.nan
    pool = rng.random(x.shape) > 0.2
    pool[0:3] = True
    pool[5] = False
    ret = rng.normal(size=(18, width))
    ret[::2, ::7] = np.nan
    ret[1::3, ::4] = np.inf
    x, pool, ret = x[:, ::-1], pool[:, ::-1], np.asfortranarray(ret[:, ::-1])
    for value in (x, pool, ret):
        value.flags.writeable = False
    expected = reference(x, pool, ret, 3, *limits)
    actual = rank_ic.series(x, pool, ret, 3, min_pool=limits[0], min_top=limits[1])
    for a, b in zip(actual, expected, strict=True):
        assert a.dtype == b.dtype and a.shape == b.shape
        assert a.tobytes() == b.tobytes()


def test_missing_return_does_not_promote_next_tied_stock():
    x = np.zeros((3, 21))
    x[0, :5] = [4, 3, 2, 2, 2]
    pool = np.ones(x.shape, bool)
    ret = np.zeros_like(x)
    ret[1, :5] = [1, 2, np.nan, 3, 4]
    _, top = rank_ic.series(x, pool, ret, 0, min_top=3)
    assert np.isnan(top[1])


def test_full_sort_is_not_needed_to_pick_the_top(monkeypatch):
    x = np.tile(np.arange(2200, dtype=float), (4, 1))
    pool = np.ones(x.shape, bool)

    def unexpected(*args, **kwargs):
        pytest.fail("选股只需要阈值和分界上的列序")

    monkeypatch.setattr(rank_ic.np, "argsort", unexpected)
    a, b = rank_ic.series(x, pool, x, 0)
    assert np.isfinite(a[1:]).all() and np.isfinite(b[1:]).all()


def test_narrow_pool_skips_only_a_group_that_cannot_meet_its_threshold(monkeypatch):
    calls = []
    original = panelops.rank_ic

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(panelops, "rank_ic", counted)
    x = np.tile(np.arange(90, dtype=float), (4, 1))
    mask = np.ones_like(x, bool)
    full, top = rank_ic.series(x, mask, x, 0, min_top=10)
    assert len(calls) == 1
    assert np.isfinite(full[1:]).all() and np.isnan(top).all()
    calls.clear()
    _, top = rank_ic.series(x, mask, x, 0, min_top=9)
    assert len(calls) == 2 and np.isfinite(top[1:]).all()
