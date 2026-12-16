"""直接调用求解器；OSQP 会复用同结构问题的分解和热启动。"""

import clarabel
import numpy as np
import osqp

from .canonical import canonicalize, structure_key
from .problem import violations, weight_bounds
from .reference import CvxpySession


def csc_tuple(matrix):
    return (
        matrix.shape[0],
        matrix.shape[1],
        matrix.indptr.astype(np.uint64),
        matrix.indices.astype(np.uint64),
        matrix.data,
    )


class SolverSession:
    def __init__(self, backend="auto"):
        self.backend = backend
        self.solver = None
        self.previous = None
        self.primary = None
        self.canonical = None
        self.canonical_key = None
        self.clarabel_solvers = {}
        self._initial_config = None
        self._shared_configs = None
        self.fallback = None
        self.reference = (
            CvxpySession(backend.removeprefix("cvxpy_").upper())
            if backend.startswith("cvxpy_")
            else None
        )

    def _update_and_compare(self, p):
        # 只对紧邻的两次新容差求解比较初始化向量，不在会话中另存数组。
        data = self.canonical
        q, b = data.q, data.b
        data.update_vectors(p)
        if not (q.dtype == b.dtype == data.q.dtype == data.b.dtype == np.float64):
            return False
        return np.array_equal(
            q.view(np.uint64), data.q.view(np.uint64)
        ) and np.array_equal(b.view(np.uint64), data.b.view(np.uint64))

    def solve(self, p, tolerance=1e-9):
        if self.backend == "auto":
            primary_backend = "clarabel"
            if self.primary is None or self.primary.backend != primary_backend:
                self.primary = SolverSession(primary_backend)
            weights, status, info = self.primary.solve(p, tolerance)
            info["primary_backend"] = primary_backend
            if status != "optimal" and status not in (
                "PrimalInfeasible",
                "DualInfeasible",
                "infeasible",
                "unbounded",
            ):
                if self.fallback is None:
                    self.fallback = CvxpySession("CLARABEL", expanded_quadratic=True)
                primary_status = status
                primary_statuses = info.get("numerical_statuses", [status])
                weights, status, fallback_info = self.fallback.solve(p, tolerance)
                info = {
                    **fallback_info,
                    "primary_backend": primary_backend,
                    "primary_status": primary_status,
                    "primary_numerical_statuses": primary_statuses,
                    "fallback_backend": "cvxpy_clarabel",
                }
            return weights, status, info
        if self.reference:
            return self.reference.solve(p, tolerance)
        key = structure_key(p)
        vectors_only = self.canonical is not None and key == self.canonical_key
        previous = self._initial_config
        self._initial_config = None
        same_start = False
        if vectors_only:
            if (
                previous is not None
                # 非浮点输入仍先由求解器验证，提前散列会改变报错。
                and isinstance(tolerance, (float, np.floating))
                and (*previous[:2], tolerance) not in self.clarabel_solvers
            ):
                same_start = self._update_and_compare(p)
            else:
                self.canonical.update_vectors(p)
        else:
            self.canonical = canonicalize(p)
            self.canonical_risk = p.risk
            self.canonical_key = key
            self.clarabel_solvers.clear()
            self._shared_configs = None
        data = self.canonical
        if data.nf == 0:
            lower_abs, _ = weight_bounds(p)
            w = lower_abs.copy()
            max_v = max(violations(p, w).values(), default=0.0)
            if max_v <= max(tolerance * 100.0, 1e-9):
                return (
                    w,
                    "optimal",
                    {
                        "primal_residual": float(max_v),
                        "dual_residual": 0.0,
                        "gap": 0.0,
                        "iterations": 0,
                        "vectors_only": vectors_only,
                        "reused": False,
                        "numerical_statuses": ["Solved"],
                    },
                )
            infeas = "infeasible" if self.backend == "osqp" else "PrimalInfeasible"
            return (
                None,
                infeas,
                {
                    "primal_residual": float(max_v),
                    "dual_residual": 0.0,
                    "gap": 0.0,
                    "iterations": 0,
                    "vectors_only": vectors_only,
                    "reused": False,
                    "numerical_statuses": [infeas],
                },
            )
        if self.backend == "rust":
            import portopt

            x, status, obj, dual, rp, rd, iterations, statuses = portopt.solve(
                csc_tuple(data.P),
                data.q,
                csc_tuple(data.A),
                data.b,
                data.cones,
                tolerance,
            )
            return (
                data.reconstruct(x, p) if status == "Solved" else None,
                "optimal" if status == "Solved" else status,
                {
                    "primal_residual": rp,
                    "dual_residual": rd,
                    "gap": abs(obj - dual) / data.scale,
                    "iterations": iterations,
                    "numerical_statuses": statuses,
                },
            )
        if self.backend == "clarabel":
            cones = None
            statuses = []
            for equilibrate, regularization in (
                (True, 1e-10),
                (False, 1e-10),
                (True, 1e-12),
                (False, 1e-12),
            ):
                settings = clarabel.DefaultSettings()
                settings.verbose = False
                settings.max_iter = 200
                settings.tol_gap_abs = settings.tol_gap_rel = settings.tol_feas = (
                    tolerance
                )
                settings.max_threads = 1
                settings.static_regularization_constant = regularization
                settings.equilibrate_enable = equilibrate
                config = (equilibrate, regularization, tolerance)
                solver = self.clarabel_solvers.get(config)
                fresh = solver is None
                if fresh:
                    if cones is None:
                        kinds = (
                            clarabel.ZeroConeT,
                            clarabel.NonnegativeConeT,
                            clarabel.SecondOrderConeT,
                        )
                        cones = [kinds[kind](size) for kind, size in data.cones]
                    solver = clarabel.DefaultSolver(
                        data.P, data.q, data.A, data.b, cones, settings
                    )
                    self.clarabel_solvers[config] = solver
                elif (
                    self._shared_configs is not None and config in self._shared_configs
                ):
                    solver.update(q=data.q, b=data.b, settings=settings)
                else:
                    solver.update(q=data.q, b=data.b)
                sol = solver.solve()
                status = str(sol.status)
                if fresh and not statuses and status == "Solved":
                    # 首次求解与更新时的缩放顺序不同，必须先独立求解再共享。
                    if same_start:
                        if self._shared_configs is None:
                            self._shared_configs = set()
                        self._shared_configs.update((previous, config))
                        self.clarabel_solvers[config] = self.clarabel_solvers[previous]
                    self._initial_config = config
                statuses.append(status)
                if status in ("Solved", "PrimalInfeasible", "DualInfeasible"):
                    break
            return (
                data.reconstruct(sol.x, p) if status == "Solved" else None,
                "optimal" if status == "Solved" else status,
                {
                    "primal_residual": sol.r_prim,
                    "dual_residual": sol.r_dual,
                    "gap": abs(sol.obj_val - sol.obj_val_dual) / data.scale,
                    "iterations": sol.iterations,
                    "vectors_only": vectors_only,
                    "numerical_statuses": statuses,
                },
            )
        if self.backend != "osqp":
            raise ValueError(f"未知求解器 {self.backend}")
        if p.constraints.tracking_error is not None:
            raise ValueError("OSQP 不支持跟踪误差二阶锥约束")
        eq = data.cones[0][1]
        lower = np.full(len(data.b), -np.inf)
        lower[:eq] = data.b[:eq]
        reusable = self.previous is not None
        if reusable:
            for new, old in ((data.P, self.previous.P), (data.A, self.previous.A)):
                reusable &= (
                    new.shape == old.shape
                    and np.array_equal(new.indptr, old.indptr)
                    and np.array_equal(new.indices, old.indices)
                )
        try:
            if reusable:
                self.solver.update_settings(eps_abs=tolerance, eps_rel=tolerance)
                changes = {"q": data.q, "l": lower, "u": data.b}
                if not np.array_equal(data.P.data, self.previous.P.data):
                    changes["Px"] = data.P.data
                if not np.array_equal(data.A.data, self.previous.A.data):
                    changes["Ax"] = data.A.data
                self.solver.update(**changes)
            else:
                self.solver = osqp.OSQP()
                self.solver.setup(
                    P=data.P,
                    q=data.q,
                    A=data.A,
                    l=lower,
                    u=data.b,
                    verbose=False,
                    eps_abs=tolerance,
                    eps_rel=tolerance,
                    max_iter=100000,
                    polishing=True,
                )
            self.previous = data
            sol = self.solver.solve(raise_error=False)
        except BaseException:
            # 配置和矩阵更新会就地修改原生状态。中断后不能再拿旧系数判断可复用。
            self.previous = self.solver = None
            raise
        status = sol.info.status
        return (
            data.reconstruct(sol.x, p) if status == "solved" else None,
            "optimal"
            if status == "solved"
            else ("infeasible" if status == "primal infeasible" else status),
            {
                "primal_residual": sol.info.prim_res,
                "dual_residual": sol.info.dual_res,
                "iterations": sol.info.iter,
                "reused": bool(reusable),
            },
        )
