"""容差扫描期间，初始求解与更新求解必须分别和独立会话一致。"""

import pickle
from dataclasses import replace

import clarabel
import numpy as np
import pytest

from ashare.portfolio import SolverSession, optimize
from test.portfolio.test_optimizer import fixture


def _same(actual, expected):
    # 同结构优化的第二次调用可能在单容差对照中仍是首次调用。
    assert actual.diagnostics.pop("vectors_only") in (True, False)
    assert expected.diagnostics.pop("vectors_only") in (True, False)
    assert actual.success and expected.success
    assert pickle.dumps(actual) == pickle.dumps(expected)


def _instances(session):
    return len({id(solver) for solver in session.clarabel_solvers.values()})


@pytest.mark.parametrize("backend", ["auto", "clarabel"])
def test_distinct_tolerances_keep_one_native_solver_for_the_same_start(backend):
    session = SolverSession(backend)
    problem = fixture(179, n=32)
    tolerances = [i * 1e-8 for i in range(3, 10)]
    controls = {tol: SolverSession(backend) for tol in tolerances}
    for step in range(4):
        for offset, tol in enumerate(tolerances):
            scale = 1.0 if not step else (step + offset + 1) / 5
            p = replace(problem, alpha=problem.alpha * scale)
            result = optimize(p, session=session, tolerance=tol)
            assert result.diagnostics["vectors_only"] == bool(step or offset)
            _same(result, optimize(p, session=controls[tol], tolerance=tol))
        tolerances.reverse()
    primary = session.primary if backend == "auto" else session
    assert _instances(primary) == 1


@pytest.mark.parametrize("field", ["alpha", "current"])
def test_distinct_initial_vectors_are_kept_separate(field):
    session = SolverSession("clarabel")
    a = fixture(181)
    b = replace(a, **{field: getattr(a, field) * 0.625})
    for tol, p in [(3e-8, a), (5e-8, b), (7e-8, b)]:
        result = optimize(p, session=session, tolerance=tol)
        _same(result, optimize(p, session=SolverSession("clarabel"), tolerance=tol))
    assert _instances(session) == 2
    c = fixture(182, n=24)
    for tol in (5e-8, 3e-8):
        _same(
            optimize(c, session=session, tolerance=tol),
            optimize(c, session=SolverSession("clarabel"), tolerance=tol),
        )
    assert _instances(session) == 1


def test_signed_zeros_do_not_share_initialization():
    session = SolverSession("clarabel")
    p = fixture(183)
    for amount, tol in zip([0.0, -0.0], [4e-8, 6e-8], strict=True):
        problem = replace(p, buy_cost=np.full(len(p.alpha), amount))
        assert optimize(problem, session=session, tolerance=tol).success
    assert _instances(session) == 2


def test_tolerance_is_restored_after_an_interrupted_update(monkeypatch):
    p = fixture(184, n=40)
    q = replace(p, alpha=p.alpha * -2)
    reference = SolverSession("clarabel")
    optimize(p, session=reference, tolerance=8e-8)
    expected = optimize(q, session=reference, tolerance=8e-8)
    interrupted = False
    real = clarabel.DefaultSolver

    class Wrapper:
        def __init__(self, *args):
            self.solver = real(*args)

        def update(self, **kwargs):
            nonlocal interrupted
            self.solver.update(**kwargs)
            if not interrupted:
                interrupted = True
                raise InterruptedError("after update")

        def solve(self):
            return self.solver.solve()

    monkeypatch.setattr(clarabel, "DefaultSolver", Wrapper)
    session = SolverSession("clarabel")
    for tolerance in [8e-8, 3e-8]:
        assert optimize(p, session=session, tolerance=tolerance).success
    assert _instances(session) == 1
    with pytest.raises(InterruptedError, match="after update"):
        optimize(q, session=session, tolerance=3e-8)
    actual = optimize(q, session=session, tolerance=8e-8)
    assert pickle.dumps(actual) == pickle.dumps(expected)


@pytest.mark.parametrize("value", [[], {}, np.array([1e-9]), np.array([1e-8, 1e-9])])
def test_bad_tolerance_after_solve_keeps_original_error(value):
    # 查找相邻配置时若提前散列非法容差，会掩盖求解器原有的参数错误。
    problem = fixture(185)
    session = SolverSession("clarabel")
    assert optimize(problem, session=session).success
    with pytest.raises(TypeError) as original:
        SolverSession("clarabel").solve(problem, value)
    with pytest.raises(TypeError) as repeated:
        session.solve(problem, value)
    assert repeated.value.args == original.value.args
