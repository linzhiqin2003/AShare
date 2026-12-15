"""约束列匹配必须核对完整位模式，校验值冲突不能改变求解器输入。"""

from types import SimpleNamespace

import numpy as np
import pytest

from ashare.portfolio import Constraints, PortfolioProblem, canonical
from ashare.portfolio import problem as problem_module
from ashare.portfolio.problem import factor_indices
from ashare.risk import RiskModel


def make_problem(n=1061, k=12):
    rng = np.random.default_rng(127)
    b = rng.normal(size=(n, k))
    b[:, 0] = 0.0
    b[:, 1] = 0.0
    b[35, 1] = -0.0
    b[:, -1] = b[:, 2]
    risk = RiskModel(
        tuple(map(str, range(n))),
        b,
        tuple(map(str, range(k))),
        np.eye(k) * 0.0001,
        np.full(n, 0.001),
    )
    return PortfolioProblem(
        rng.normal(0, 0.001, n),
        risk,
        np.full(n, 1 / n),
        np.full(n, 1 / n),
        constraints=Constraints(industry_bound=0.1, style_bound=0.1),
        industry_factors=[2, 3, 1],
        style_factors=[4, 5],
    )


def original(p, matrix):
    b = p.risk.B
    columns = {b[:, j].tobytes(): j for j in range(b.shape[1])}
    indices = [columns.get(matrix[:, j].tobytes()) for j in range(matrix.shape[1])]
    return None if None in indices else np.asarray(indices, dtype=int)


@pytest.mark.parametrize("n,k", [(1023, 8), (1024, 7), (1024, 8), (1617, 16)])
def test_exact_lookup_reordered_empty_and_external(n, k):
    p = make_problem(n, k)
    b = p.risk.B
    original_bits = b.tobytes()
    for matrix in (
        b[:, [2, 1, 0, 2]],
        b[:, ::2],
        b[:, ::-1],
        b[:, :0],
        b.copy(),
        b[:, 1:4].astype("f4"),
    ):
        result = factor_indices(p, matrix)
        expected = original(p, matrix)
        if expected is None:
            assert result is None
        else:
            assert result.dtype == expected.dtype
            assert result.shape == expected.shape
            assert result.tobytes() == expected.tobytes()
    np.testing.assert_array_equal(
        factor_indices(p, b[:, [2, 1, 0, 2]]), [k - 1, 1, 0, k - 1]
    )
    external = b[:, [3, 4]].copy()
    external.view("u8")[-1, 1] ^= np.uint64(1)
    assert factor_indices(p, external) is None
    assert b.tobytes() == original_bits


def test_forced_collision_preserves_last_match_and_external_fallback(monkeypatch):
    p = make_problem()
    b = p.risk.B
    calls = []

    def collide(array):
        calls.append(array.shape)
        return 0

    monkeypatch.setattr(problem_module, "zlib", SimpleNamespace(crc32=collide))
    np.testing.assert_array_equal(factor_indices(p, b[:, [2, 1, 0, 2]]), [11, 1, 0, 11])
    assert len(calls) >= b.shape[1] + 2
    external = b[:, [3]].copy()
    external[-1, 0] = np.nextafter(external[-1, 0], np.inf)
    assert factor_indices(p, external) is None


@pytest.mark.parametrize("external", [False, True])
def test_canonical_data_matches_full_byte_index(monkeypatch, external):
    p = make_problem()
    p.can_buy[::13] = False
    p.can_sell[::13] = False
    if external:
        p.styles[-1, -1] += 1.0
    with monkeypatch.context() as context:
        context.setattr(canonical, "factor_indices", original)
        expected = canonical.canonicalize(p)
    actual = canonical.canonicalize(p)
    assert actual.cones == expected.cones
    for a, b in ((actual.P, expected.P), (actual.A, expected.A)):
        assert a.shape == b.shape
        for field in ("indptr", "indices", "data"):
            assert getattr(a, field).tobytes() == getattr(b, field).tobytes()
    assert actual.q.tobytes() == expected.q.tobytes()
    assert actual.b.tobytes() == expected.b.tobytes()
    p.alpha += 1.0e-7
    expected.update_vectors(p)
    actual.update_vectors(p)
    assert actual.q.tobytes() == expected.q.tobytes()
    assert actual.b.tobytes() == expected.b.tobytes()
