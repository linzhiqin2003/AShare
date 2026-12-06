"""Round-3 panelops optimization regression tests (P-033 & P-034).

Covers:
- P-033: LSD radix sort edge cases (sub-threshold < 128, 8-bit 128..1024, 11-bit >= 1024,
  ties, -0.0/+0.0, subnormals, extreme finite values, NaN separation) in cs_rank,
  group_returns, factor_autocorr, group_turnover, rank_ic.
- P-034: Tall-skinny time-axis parallelism (N < threads, T >= 4096) bit-exactness vs
  threads=1, contiguous RowSlice fast path, sorted_mad binary search, and OrderTree
  Treap paths at W > 1024 (median/quantile/mad) and W > 4096 (rank).
"""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import panelops as po
import pytest


@contextmanager
def _with_threads(n: int):
    prev = po.get_num_threads()
    po.set_num_threads(n)
    try:
        yield
    finally:
        po.set_num_threads(prev)


def _assert_bitwise(a: np.ndarray, b: np.ndarray, label: str = "") -> None:
    assert a.shape == b.shape and a.dtype == b.dtype, label
    assert np.isnan(a).tolist() == np.isnan(b).tolist(), f"{label}: NaN mismatch"
    mask = ~np.isnan(a)
    assert (
        np.ascontiguousarray(a[mask]).tobytes()
        == np.ascontiguousarray(b[mask]).tobytes()
    ), f"{label}: value bytes differ"


@pytest.mark.parametrize("n_cols", [32, 200, 1500])
def test_radix_sort_cs_rank_matches_exact_tie_and_signed_zero(n_cols: int) -> None:
    rng = np.random.default_rng(100 + n_cols)
    t = 12
    x = rng.standard_normal((t, n_cols))
    # Inject heavy ties, -0.0, +0.0, subnormals, extreme values, and NaNs.
    x[:, ::7] = 0.0
    x[:, ::11] = -0.0
    x[:, ::13] = np.nan
    x[0, :5] = [np.finfo(float).tiny, -np.finfo(float).tiny, 1e300, -1e300, 0.0]
    x[1, : min(40, n_cols)] = 3.141592653589793

    with _with_threads(0):
        got_mt = po.cs_rank(x)
    with _with_threads(1):
        got_st = po.cs_rank(x)
    _assert_bitwise(got_mt, got_st, f"cs_rank n={n_cols}")

    for row in range(t):
        valid = np.isfinite(x[row])
        v = x[row, valid]
        order = np.argsort(v, kind="mergesort")
        sv = v[order]
        g = got_st[row, valid]
        assert np.all(np.isfinite(g))
        sg = g[order]
        same = sv[1:] == sv[:-1]
        strict = sv[1:] > sv[:-1]
        assert np.all(sg[1:][same] == sg[:-1][same])
        assert np.all(sg[1:][strict] > sg[:-1][strict])


@pytest.mark.parametrize("n_cols", [64, 512, 2048])
def test_radix_evaluation_ops_thread_exactness(n_cols: int) -> None:
    rng = np.random.default_rng(200 + n_cols)
    t = 24
    factor = rng.standard_normal((t, n_cols))
    ret = rng.standard_normal((t, n_cols)) * 0.02
    factor[:, ::17] = np.nan
    factor[:, ::19] = 0.0

    for fn_name, call in [
        ("group_returns", lambda: po.group_returns(factor, ret, 5)[0]),
        ("group_turnover", lambda: po.group_turnover(factor, 5)),
        ("factor_autocorr", lambda: po.factor_autocorr(factor, 1)),
        ("rank_ic", lambda: po.rank_ic(factor, ret)),
    ]:
        with _with_threads(0):
            mt = call()
        with _with_threads(1):
            st = call()
        _assert_bitwise(mt, st, f"{fn_name} n={n_cols}")


@pytest.mark.parametrize(
    "op_name,fn",
    [
        ("ts_min", lambda a, b: po.ts_min(a, 288)),
        ("ts_max", lambda a, b: po.ts_max(a, 288)),
        ("ts_argmax", lambda a, b: po.ts_argmax(a, 288)),
        ("ts_argmin", lambda a, b: po.ts_argmin(a, 288)),
        ("ts_sum", lambda a, b: po.ts_sum(a, 288)),
        ("ts_mean", lambda a, b: po.ts_mean(a, 288)),
        ("ts_mean_exact", lambda a, b: po.ts_mean(a, 288, exact=True)),
        ("ts_std", lambda a, b: po.ts_std(a, 288)),
        ("ts_rank", lambda a, b: po.ts_rank(a, 288)),
        ("ts_median", lambda a, b: po.ts_median(a, 288)),
        ("ts_quantile", lambda a, b: po.ts_quantile(a, 288, q=0.25)),
        ("ts_mad", lambda a, b: po.ts_mad(a, 288)),
        ("ts_product", lambda a, b: po.ts_product(a, 60)),
        ("ts_decay_linear", lambda a, b: po.ts_decay_linear(a, 120)),
        ("ts_corr", lambda a, b: po.ts_corr(a, b, 288)),
        ("ts_cov", lambda a, b: po.ts_cov(a, b, 288)),
        ("ts_skew", lambda a, b: po.ts_skew(a, 288)),
        ("ts_kurt", lambda a, b: po.ts_kurt(a, 288)),
        ("ts_slope", lambda a, b: po.ts_slope(a, 288)),
    ],
)
def test_tall_skinny_time_parallel_is_bitwise_exact(op_name: str, fn) -> None:
    """T=12000, N=2 triggers time-axis splitting across threads; must match threads=1 bit-for-bit."""
    rng = np.random.default_rng(303)
    t, n = 12_000, 2
    a = rng.standard_normal((t, n))
    b = rng.standard_normal((t, n)) * 0.5 + a * 0.3
    # Inject constant segments, NaN gaps, and signed zeros crossing 128/512 chunk boundaries.
    a[2000:2600, 0] = 1.25
    b[2000:2600, 0] = -0.75
    a[4090:4120, 1] = np.nan
    b[6100:6150, 0] = np.nan
    a[8190:8200, :] = -0.0
    if op_name == "ts_product":
        a = 1.0 + a * 0.001
        a[4090:4120, 1] = np.nan

    with _with_threads(0):
        mt = fn(a, b)
    with _with_threads(1):
        st = fn(a, b)
    _assert_bitwise(mt, st, f"tall_skinny {op_name}")


def test_order_tree_large_window_mad_median_quantile_and_rank() -> None:
    """Verify OrderTree Treap paths (W > 1024 for mad/median/quantile, W > 4096 for rank)."""
    rng = np.random.default_rng(404)
    # 1) W=1200 exercises OrderTree::mad / OrderTree::quantile (> 1024 threshold).
    t1, w1 = 2200, 1200
    x1 = rng.standard_normal((t1, 1))
    x1[300:340, 0] = 0.0
    x1[340:360, 0] = -0.0
    x1[900:930, 0] = np.nan
    x1[1500:1515, 0] = 2.5

    with _with_threads(1):
        med = po.ts_median(x1, w1, min_periods=1)
        q25 = po.ts_quantile(x1, w1, q=0.25, min_periods=1)
        mad = po.ts_mad(x1, w1, min_periods=1)

    for idx in (w1 - 1, w1 + 50, 1510, 1800, t1 - 1):
        win = x1[idx - w1 + 1 : idx + 1, 0]
        win = win[np.isfinite(win)]
        ref_med = float(np.median(win))
        ref_q25 = float(np.quantile(win, 0.25))
        ref_mad = float(np.median(np.abs(win - ref_med)))
        assert med[idx, 0] == pytest.approx(ref_med, rel=0.0, abs=1e-14)
        assert q25[idx, 0] == pytest.approx(ref_q25, rel=0.0, abs=1e-14)
        assert mad[idx, 0] == pytest.approx(ref_mad, rel=0.0, abs=1e-14)

    # 2) W=4200 exercises OrderTree::rank (> 4096 threshold) and time-parallelism (T >= 4096).
    t2, w2 = 5200, 4200
    x2 = rng.standard_normal((t2, 1))
    x2[1000:1050, 0] = 0.0
    x2[2500:2520, 0] = np.nan
    x2[4800, 0] = 0.0

    with _with_threads(0):
        r_mt = po.ts_rank(x2, w2, min_periods=1)
    with _with_threads(1):
        r_st = po.ts_rank(x2, w2, min_periods=1)
    _assert_bitwise(r_mt, r_st, "ts_rank treap W=4200")

    for idx in (w2 - 1, 4500, 4800, t2 - 1):
        win = x2[idx - w2 + 1 : idx + 1, 0]
        fin = win[np.isfinite(win)]
        with _with_threads(1):
            ref = po.ts_rank(fin[:, None], fin.size)[-1, 0]
        assert r_st[idx, 0] == pytest.approx(ref, rel=0.0, abs=1e-14)


def test_sorted_mad_binary_search_edge_cases() -> None:
    """Exercise sorted_mad binary search across odd/even sizes, all-equal, and heavy ties."""
    with _with_threads(1):
        for w in (5, 6, 20, 21, 64, 128, 252):
            rng = np.random.default_rng(500 + w)
            t = w + 40
            x = rng.standard_normal((t, 3))
            x[:, 1] = 7.0  # all constant -> MAD == 0
            x[::4, 2] = 0.0  # heavy ties
            x[w // 2, 2] = np.nan
            got = po.ts_mad(x, w, min_periods=1)
            for col in range(3):
                for idx in (w - 1, w + 10, t - 1):
                    win = x[idx - w + 1 : idx + 1, col]
                    win = win[np.isfinite(win)]
                    ref = float(np.median(np.abs(win - np.median(win))))
                    assert got[idx, col] == pytest.approx(ref, rel=0.0, abs=1e-14)
