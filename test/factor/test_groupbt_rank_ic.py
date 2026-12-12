"""groupbt.rank_ic 的测试：手算样例、并列平均秩、常数因子、停牌前填与独立参考对拍。"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.stats import spearmanr

from ashare.factor.groupbt import rank_ic
from ashare.factor.groupbt.api import _adjusted, _forward_return


def _forward(price, adjustment):
    return _forward_return(
        _adjusted({"price": price, "adj_factor": adjustment}, "price")
    )


def _forward_filled_ref(price, adjustment):
    """独立参考：逐列前填复权价。"""
    out = np.full(price.shape, np.nan)
    last = np.full(price.shape[1], np.nan)
    for row in range(price.shape[0]):
        value = price[row] * adjustment[row]
        ok = np.isfinite(value) & (value > 0.0)
        last[ok] = value[ok]
        out[row] = last
    return out


def _avg_rank_spearman(a, b):
    if a.size < 2 or np.ptp(a) == 0.0 or np.ptp(b) == 0.0:
        return math.nan
    return float(spearmanr(a, b).statistic)


def reference(factor, pool, price, adjustment, first, min_pool=20, min_top=10):
    """逐日逐股独立参考：前填价格、scipy 平均秩 Spearman、手写 top 1/10 组。"""
    px = _forward_filled_ref(price, adjustment)
    rows = px.shape[0]
    out_pool = np.full(rows, np.nan)
    out_top = np.full(rows, np.nan)
    for t in range(first, rows - 1):
        signal = t - 1 - first
        if signal < 0:
            continue
        with np.errstate(invalid="ignore", divide="ignore"):
            forward = px[t + 1] / px[t] - 1.0
        x = factor[signal]
        valid = pool[signal] & np.isfinite(x) & np.isfinite(forward)
        if valid.sum() >= min_pool:
            out_pool[t] = _avg_rank_spearman(x[valid], forward[valid])
        columns = np.flatnonzero(pool[signal] & np.isfinite(x))
        if columns.size:
            order = np.argsort(-x[columns], kind="stable")
            size = max(1, math.ceil(columns.size / 10))
            top = columns[order[:size]]
            keep = np.isfinite(forward[top])
            if keep.sum() >= min_top:
                out_top[t] = _avg_rank_spearman(x[top][keep], forward[top][keep])
    return out_pool, out_top


def test_hand_example_and_padding():
    price = np.array([[10.0, 10.0], [np.nan, 11.0], [12.0, 12.0]])
    adjustment = np.ones_like(price)
    factor = np.array([[1.0, 2.0], [0.5, 1.5], [0.0, 0.0]])
    pool = np.ones((3, 2), dtype=bool)
    out_pool, out_top = rank_ic.series(
        factor, pool, _forward(price, adjustment), 0, min_pool=2, min_top=1
    )
    assert out_pool.shape == (3,) and out_top.shape == (3,)
    assert np.isnan(out_pool[0]) and np.isnan(out_pool[2])
    # t=1：因子 [1, 2] 与收益 [0.2, 12/11-1] 的秩相反，相关 -1。
    assert out_pool[1] == pytest.approx(-1.0, abs=1e-12)
    assert np.isnan(out_top[1])  # top 组只有 1 只，min_top=1 时秩相关无定义


def test_constant_factor_and_tied_average_ranks():
    """回归（PR #3 审查项 2）：常数因子必须返回 NaN，并列值按平均秩计算，
    同时 top 1/10 边界并列仍按面板列顺序截断。"""
    adjustment = np.ones((3, 20))
    pool = np.ones((3, 20), dtype=bool)

    # 1. 严格单调因子：全池与 top 1/10 组内均为 +1.0
    price = np.full((3, 20), 100.0)
    factor = np.zeros((3, 20))
    factor[0] = np.arange(20, dtype=float)
    price[2] = 100.0 * (1.0 + 0.001 * factor[0])
    out_pool, out_top = rank_ic.series(
        factor, pool, _forward(price, adjustment), 0, min_pool=2, min_top=2
    )
    assert out_pool[1] == pytest.approx(1.0, abs=1e-12)
    assert out_top[1] == pytest.approx(1.0, abs=1e-12)

    # 2. 常数因子（全部并列）：无信息，全池和 top 组都必须是 NaN（不能是 1.0）
    constant = np.zeros((3, 20))
    px = np.full((3, 20), 100.0)
    px[2, :] = 100.0 * (1.0 + 0.001 * np.arange(20))
    out_pool, out_top = rank_ic.series(
        constant, pool, _forward(px, adjustment), 0, min_pool=2, min_top=2
    )
    assert np.isnan(out_pool[1])
    assert np.isnan(out_top[1])

    # 3. 组内与边界部分并列（含收益为 0 的并列）：结果必须与平均秩 Spearman 一致
    partial = np.zeros((3, 30))
    # 30 只股票里前 3 只进 top 组：列 0(值 5.0)、列 1(值 4.0)、列 2(值 4.0)，列 3(值 4.0) 在边界外
    partial[0] = [5.0, 4.0, 4.0, 4.0] + [-float(i // 3) for i in range(26)]
    ret_px = np.full((3, 30), 100.0)
    ret_px[2] = 100.0 * (
        1.0
        + np.array(
            [0.05, 0.02, 0.0, -0.09]
            + [0.0 if i % 4 == 0 else 0.001 * i for i in range(26)]
        )
    )
    adj30 = np.ones((3, 30))
    pool30 = np.ones((3, 30), dtype=bool)
    out_pool, out_top = rank_ic.series(
        partial, pool30, _forward(ret_px, adj30), 0, min_pool=2, min_top=2
    )
    expected_pool = float(spearmanr(partial[0], ret_px[2] / 100.0 - 1.0).statistic)
    # top 组按列序取前 3 列 [0, 1, 2]，因子 [5, 4, 4]、收益 [0.05, 0.02, 0.0]
    expected_top = float(spearmanr([5.0, 4.0, 4.0], [0.05, 0.02, 0.0]).statistic)
    assert out_pool[1] == pytest.approx(expected_pool, abs=1e-12)
    assert out_top[1] == pytest.approx(expected_top, abs=1e-12)


def test_suspension_uses_previous_price():
    price = np.array(
        [[10.0, 10.0], [np.nan, 10.0], [10.5, 10.2], [11.0, 10.4], [11.0, 10.6]]
    )
    adjustment = np.ones_like(price)
    factor = np.array([[1.0, 2.0], [1.0, 2.0], [2.0, 1.0], [1.0, 2.0], [0.0, 0.0]])
    pool = np.ones((5, 2), dtype=bool)
    out_pool, _ = rank_ic.series(
        factor, pool, _forward(price, adjustment), 0, min_pool=2, min_top=2
    )
    assert np.isfinite(out_pool[1:4]).all()
    # t=1 停牌列 0 用前价 10.0→10.5（+5%），列 1 10.0→10.2（+2%）；因子 [1, 2] 反向 → -1
    assert out_pool[1] == pytest.approx(-1.0, abs=1e-12)


def test_random_with_ties_matches_reference_and_inputs_unchanged():
    rng = np.random.default_rng(7)
    rows, columns, first = 40, 80, 6
    price = 10.0 * np.exp(np.cumsum(rng.normal(0, 0.02, (rows, columns)), axis=0))
    price[rng.random(price.shape) < 0.06] = np.nan  # 制造停牌零收益并列
    adjustment = np.ones((rows, columns))
    adjustment[:, : columns // 4] = 1.3
    # 故意粗量化以产生大量因子并列，同时掺入 NaN 和 inf
    factor = np.round(rng.normal(size=(rows - first, columns)), 1)
    factor[rng.random(factor.shape) < 0.05] = np.nan
    factor[0, 0] = np.inf
    pool = rng.random((rows - first, columns)) > 0.1
    forward = _forward(price, adjustment)
    copies = [array.copy() for array in (factor, pool, forward)]

    got = rank_ic.series(factor, pool, forward, first)
    want = reference(factor, pool, price, adjustment, first)
    for actual, expected in zip(got, want, strict=True):
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12, equal_nan=True)

    for array, copy in zip((factor, pool, forward), copies, strict=True):
        np.testing.assert_allclose(array, copy, rtol=0, atol=0, equal_nan=True)


def test_window_offsets_and_shape_errors():
    rows, columns = 12, 40
    price = np.full((rows, columns), 100.0)
    adjustment = np.ones_like(price)
    forward = _forward(price, adjustment)
    pool = np.ones((rows - 4, columns), dtype=bool)
    factor = np.random.default_rng(0).normal(size=(rows - 4, columns))
    out_pool, out_top = rank_ic.series(factor, pool, forward, 4)
    assert np.isnan(out_pool[:5]).all() and np.isnan(out_pool[-1])
    assert np.isnan(out_top[:5]).all() and np.isnan(out_top[-1])

    with pytest.raises(ValueError):
        rank_ic.series(factor, pool, forward[:-1], 4)
    with pytest.raises(ValueError):
        rank_ic.series(factor[:-1], pool[:-1], forward, 4)
    with pytest.raises(ValueError):
        rank_ic.series(factor, pool, forward, -1)


def test_cumulative():
    values = np.array([0.1, np.nan, -0.05, 0.02])
    copy = values.copy()
    np.testing.assert_allclose(
        rank_ic.cumulative(values), [0.1, 0.1, 0.05, 0.07], rtol=0, atol=1e-15
    )
    np.testing.assert_allclose(values, copy, rtol=0, atol=0, equal_nan=True)
