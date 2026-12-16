"""求解器中途失败后不能复用不完整的建模或矩阵状态。"""

from dataclasses import replace

import cvxpy as cp
import numpy as np
import osqp
import pytest

from ashare.portfolio import SolverSession, optimize
from test.portfolio.test_optimizer import fixture


def assert_recovered(session, problem):
    expected = optimize(problem, session=SolverSession(session.backend))
    actual = optimize(problem, session=session)
    assert expected.success and actual.success
    assert actual.status == expected.status
    assert actual.weights.tobytes() == expected.weights.tobytes()
    assert (
        np.float64(actual.objective).tobytes()
        == np.float64(expected.objective).tobytes()
    )


def fail(*args, **kwargs):
    raise MemoryError("model allocation")


@pytest.mark.parametrize("first", [True, False])
@pytest.mark.parametrize("stage", ["Parameter", "Problem", "is_dpp"])
def test_reference_retries_after_interrupted_build(first, stage, monkeypatch):
    session = SolverSession("cvxpy_clarabel")
    problem = fixture(163, n=18)
    if not first:
        assert optimize(fixture(164, n=20), session=session).success
    with monkeypatch.context() as fault:
        if stage == "is_dpp":
            fault.setattr(cp.Problem, stage, fail)
        else:
            fault.setattr(cp, stage, fail)
        with pytest.raises(MemoryError, match="model allocation"):
            optimize(problem, session=session)
    assert session.reference.key is None
    assert_recovered(session, problem)
    assert session.reference.key is not None


def test_reference_does_not_cache_non_dpp_problem(monkeypatch):
    session = SolverSession("cvxpy_clarabel")
    problem = fixture(164)
    monkeypatch.setattr(cp.Problem, "is_dpp", lambda *args, **kwargs: False)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="DPP"):
            optimize(problem, session=session)


def test_osqp_setup_failure_after_shape_change(monkeypatch):
    session = SolverSession("osqp")
    problem = fixture(165)
    assert optimize(problem, session=session).success
    with monkeypatch.context() as fault:
        fault.setattr(osqp.OSQP, "setup", fail)
        with pytest.raises(MemoryError, match="model allocation"):
            optimize(fixture(166, n=21), session=session)
    assert_recovered(session, problem)


def test_osqp_interrupted_matrix_update_cannot_reuse_old_values(monkeypatch):
    session = SolverSession("osqp")
    problem = fixture(167)
    # 先完成一次矩阵更新，让最近一次求解与初次配置使用不同的矩阵对象。
    assert optimize(replace(problem, risk_aversion=15.0), session=session).success
    assert optimize(problem, session=session).diagnostics["reused"]
    update = session.solver.update

    def interrupt(**changes):
        assert "Px" in changes
        update(**changes)
        raise InterruptedError("after update")

    with monkeypatch.context() as fault:
        fault.setattr(session.solver, "update", interrupt)
        with pytest.raises(InterruptedError, match="after update"):
            optimize(replace(problem, risk_aversion=30.0), session=session)
    assert_recovered(session, problem)
    assert optimize(problem, session=session).diagnostics["reused"]


@pytest.mark.parametrize("stage", ["update_settings", "solve"])
def test_osqp_discards_interrupted_instance(monkeypatch, stage):
    session = SolverSession("osqp")
    problem = fixture(168)
    assert optimize(problem, session=session).success
    original = getattr(session.solver, stage)

    def interrupt(*args, **kwargs):
        original(*args, **kwargs)
        raise KeyboardInterrupt

    with monkeypatch.context() as fault:
        fault.setattr(session.solver, stage, interrupt)
        with pytest.raises(KeyboardInterrupt):
            optimize(replace(problem, risk_aversion=31.0), session=session)
    assert session.solver is None and session.previous is None
    assert_recovered(session, problem)
