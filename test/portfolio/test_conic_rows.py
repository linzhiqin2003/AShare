"""组合建模只组装一次完整约束矩阵，行序与右端更新保持对应。"""

from dataclasses import replace

import numpy as np
import pytest

from ashare.portfolio import Constraints, PortfolioProblem, canonical
from ashare.risk import RiskModel


def problem(frozen, tracking_error):
    n = 13
    b = np.arange(n * 3, dtype=float).reshape(n, 3) / 64
    b[::3, 0] = -0.0
    risk = RiskModel(
        tuple(map(str, range(n))),
        b,
        ("f0", "f1", "f2"),
        np.diag([0.0001, 0.0002, 0.0003]),
        np.linspace(0.0001, 0.0007, n),
    )
    free = np.arange(n) >= frozen
    return PortfolioProblem(
        np.linspace(-0.001, 0.001, n),
        risk,
        np.full(n, 1 / n),
        np.arange(n, dtype=float) / 128,
        constraints=Constraints(
            max_weight=0.5,
            industry_bound=0.07,
            style_bound=0.01,
            turnover=0.25,
            tracking_error=tracking_error,
        ),
        industry_factors=[2, 0],
        styles=np.eye(n, 2),
        can_buy=free,
        can_sell=free,
    )


@pytest.mark.parametrize("tracking_error", [None, 0.2])
@pytest.mark.parametrize("frozen", [0, 3, 13])
def test_stacks_constraints_once(monkeypatch, frozen, tracking_error):
    p = problem(frozen, tracking_error)
    stack = canonical.sparse.vstack
    calls = []

    def count(*args, **kwargs):
        result = stack(*args, **kwargs)
        calls.append(result.shape)
        return result

    with monkeypatch.context() as patch:
        patch.setattr(canonical.sparse, "vstack", count)
        model = canonical.canonicalize(p)

    assert calls == [model.A.shape]
    nf = 13 - frozen
    cones = [(0, 3 + nf + 1), (1, 4 * nf + 8 + 2)]
    if tracking_error is not None:
        cones.append((2, 3 + nf + 1 + int(frozen > 0)))
    assert model.cones == cones
    assert model.A.shape == (sum(rows for _, rows in cones), 3 * nf + 3)
    assert model.A.has_canonical_format
    assert len(model.b) == model.A.shape[0]


@pytest.mark.parametrize("frozen", [0, 3, 13])
@pytest.mark.parametrize("tracking_error", [None, 0.2])
def test_row_order_keeps_vector_updates_in_sync(frozen, tracking_error):
    p = problem(frozen, tracking_error)
    model = canonical.canonicalize(p)
    other = replace(
        p,
        alpha=-p.alpha,
        current=p.current[::-1],
        constraints=replace(p.constraints, turnover=0.75, style_bound=0.05),
    )
    rebuilt = canonical.canonicalize(other)
    model.update_vectors(other)
    assert rebuilt.cones == model.cones
    for left, right in ((model.A, rebuilt.A), (model.P, rebuilt.P)):
        for key in ("indptr", "indices", "data"):
            a, b = getattr(left, key), getattr(right, key)
            assert a.dtype == b.dtype and a.tobytes() == b.tobytes()
    assert model.b.tobytes() == rebuilt.b.tobytes()
    assert model.q.tobytes() == rebuilt.q.tobytes()
