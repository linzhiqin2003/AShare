"""建模与核验只需边界数值。返回给用户的放宽明细仍须完整且有序。"""

import tracemalloc

import numpy as np
import pytest

from ashare.portfolio import Constraints, optimize
from ashare.portfolio.problem import box_limits, violations, weight_bounds
from test.portfolio.test_portfolio_review import problem


def _frozen(n):
    p = problem(n)
    p.current = np.tile([1.75 / n, 0.25 / n], n // 2)
    p.can_buy[:] = False
    p.can_sell[:] = False
    p.constraints = Constraints(max_weight=1.2 / n, active_bound=0.2 / n)
    return p


@pytest.mark.parametrize("query", ["bounds", "violations"])
def test_intermediate_bounds_do_not_keep_discarded_records(query):
    n = 4096
    p = _frozen(n)
    tracemalloc.start()
    try:
        if query == "bounds":
            low, high = weight_bounds(p)
        else:
            result = violations(p, p.current)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

    if query == "bounds":
        assert low.tobytes() == high.tobytes() == p.current.tobytes()
        assert not np.shares_memory(low, p.current)
        assert not np.shares_memory(high, p.current)
    else:
        assert all(value == 0.0 for value in result.values())
    # 允许同时保存 32 个完整的浮点向量，不能为每次冲突额外保留字典。
    assert peak < n * 256


def test_frozen_positions_report_all_conflicts_in_column_order():
    n = 16
    p = _frozen(n)
    upper, low, high, records = box_limits(p)
    expected = []
    for name, side, start, before in (
        ("max_weight", "upper", 0, 1.2 / n),
        ("active_bound", "upper", 0, 1.0 / n + 0.2 / n),
        ("active_bound", "lower", 1, 1.0 / n - 0.2 / n),
    ):
        for i in range(start, n, 2):
            expected.append(
                {
                    "index": i,
                    "symbol": str(i),
                    "constraint": name,
                    "side": side,
                    "before": before,
                    "after": float(p.current[i]),
                    "reason": "cannot_buy" if start else "cannot_sell",
                }
            )
    assert records == expected
    assert upper[::2].tobytes() == high[::2].tobytes() == p.current[::2].tobytes()
    assert low[1::2].tobytes() == p.current[1::2].tobytes()
    assert np.all(upper[1::2] == 1.2 / n)
    assert np.all(high[1::2] == 1.0 / n + 0.2 / n)
    assert np.all(low[::2] == 1.0 / n - 0.2 / n)
    result = optimize(p)
    assert result.success
    assert result.weights.tobytes() == p.current.tobytes()
    assert result.bound_relaxations == expected


@pytest.mark.parametrize("field", ["current", "benchmark"])
def test_invalid_shape_after_construction_keeps_original_error(field):
    p = problem(2)
    p.can_sell[1] = False
    if field == "current":
        p.current = p.current[:1]
        p.constraints = Constraints(max_weight=0.25)
    else:
        p.benchmark = p.benchmark[:1]
        p.current[1] = 1.0
        p.constraints = Constraints(max_weight=None, active_bound=0.1)
    with pytest.raises(IndexError) as original:
        box_limits(p)
    # 待核验的权重仍须有两列，才能抵达个股边界的检查。
    for query, args in ((weight_bounds, (p,)), (violations, (p, p.alpha))):
        with pytest.raises(IndexError) as error:
            query(*args)
        assert error.value.args == original.value.args


def test_invalid_trade_shape_fails_before_box_relaxation():
    p = problem(2)
    p.current = p.current[:1]
    p.can_sell[1] = False
    p.constraints = Constraints(max_weight=0.25)
    trade = p.current - p.current
    with pytest.raises(IndexError) as original:
        trade[~p.can_buy]
    with pytest.raises(IndexError) as error:
        violations(p, p.current)
    assert error.value.args == original.value.args
