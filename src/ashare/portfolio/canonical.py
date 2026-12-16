"""因子结构的稀疏锥表示，变量顺序为主动权重、因子权重、买入、卖出。"""

from dataclasses import dataclass, field

import numpy as np
from scipy import sparse

from .problem import factor_indices, vector, weight_bounds


@dataclass
class ConicData:
    P: sparse.csc_matrix
    q: np.ndarray
    A: sparse.csc_matrix
    b: np.ndarray
    cones: list[tuple[int, int]]
    n: int
    scale: float = 1000.0
    vector_blocks: list = field(default_factory=list, repr=False)
    free_idx: np.ndarray | None = field(default=None, repr=False)
    fixed_idx: np.ndarray | None = field(default=None, repr=False)

    @property
    def nf(self):
        return self.n if self.free_idx is None else len(self.free_idx)

    def update_vectors(self, p):
        lower_abs, upper_abs = weight_bounds(p)
        lower, upper = lower_abs - p.benchmark, upper_abs - p.benchmark
        self.q = linear_objective(p, self.free_idx)
        a_fix = lower[self.fixed_idx] if self.fixed_idx is not None else np.empty(0)
        delta_fix = (
            lower_abs[self.fixed_idx] - p.current[self.fixed_idx]
            if self.fixed_idx is not None
            else np.empty(0)
        )
        self.b = (
            np.concatenate(
                [fn(p, lower, upper, a_fix, delta_fix) for fn in self.vector_blocks]
            )
            * self.n
        )

    def reconstruct(self, x, p):
        a_free = np.asarray(x[: self.nf], dtype=float) / self.n
        if self.free_idx is None:
            return a_free + p.benchmark
        lower_abs, _ = weight_bounds(p)
        w = p.benchmark.copy()
        w[self.free_idx] += a_free
        w[self.fixed_idx] = lower_abs[self.fixed_idx]
        return w


def linear_objective(p, free_idx=None):
    if free_idx is None:
        return (
            np.concatenate(
                (
                    -p.alpha + 2 * p.impact * (p.benchmark - p.current),
                    np.zeros(p.risk.B.shape[1]),
                    p.buy_cost,
                    p.sell_cost,
                )
            )
            * 1000
        )
    return (
        np.concatenate(
            (
                -p.alpha[free_idx]
                + 2
                * p.impact[free_idx]
                * (p.benchmark[free_idx] - p.current[free_idx]),
                np.zeros(p.risk.B.shape[1]),
                p.buy_cost[free_idx],
                p.sell_cost[free_idx],
            )
        )
        * 1000
    )


def structure_key(p):
    # P/A 不变时只更新 q/b；任何会改变行布局或系数的输入均进入键。
    low, high = weight_bounds(p)
    fixed = np.isfinite(low) & np.isfinite(high) & (low == high)
    c = p.constraints
    return (
        id(p.risk),
        p.risk_aversion,
        p.impact.tobytes(),
        c.long_only,
        tuple(
            getattr(c, name) is not None
            for name in (
                "invested",
                "max_weight",
                "active_bound",
                "industry_bound",
                "style_bound",
                "turnover",
                "tracking_error",
            )
        ),
        np.isfinite(low).tobytes(),
        np.isfinite(high).tobytes(),
        fixed.tobytes(),
        None if p.industries is None else (p.industries.shape, p.industries.tobytes()),
        None if p.styles is None else (p.styles.shape, p.styles.tobytes()),
    )


def canonicalize(problem, *, factor_constraints=True):
    p, c = problem, problem.constraints
    n, k = p.risk.B.shape
    lower_abs, upper_abs = weight_bounds(p)
    lower, upper = lower_abs - p.benchmark, upper_abs - p.benchmark
    # 预解消除：上下界相切的冻结/禁买股票不进入变量与约束，将其精确贡献折入右端。
    fixed = np.isfinite(lower) & np.isfinite(upper) & (lower == upper)
    has_fixed = bool(fixed.any())
    free_idx = np.flatnonzero(~fixed) if has_fixed else None
    fixed_idx = np.flatnonzero(fixed) if has_fixed else None
    nf = n if free_idx is None else len(free_idx)
    m = 3 * nf + k
    identity = sparse.eye(nf, format="csc")

    def Z(rows, cols):
        return sparse.csc_matrix((rows, cols))

    b_free = p.risk.B if free_idx is None else p.risk.B[free_idx]
    b_fix_t = p.risk.B[fixed_idx].T if has_fixed else None
    d_free = p.risk.D if free_idx is None else p.risk.D[free_idx]
    d_fix = p.risk.D[fixed_idx] if has_fixed else np.empty(0)
    imp_free = p.impact if free_idx is None else p.impact[free_idx]
    a_fix = lower[fixed_idx] if has_fixed else np.empty(0)
    delta_fix = (
        lower_abs[fixed_idx] - p.current[fixed_idx] if has_fixed else np.empty(0)
    )

    # q 的常数项无关解，报告目标值始终用原始定义独立重算。
    P = sparse.block_diag(
        (
            sparse.diags(2 * p.risk_aversion * d_free + 2 * imp_free),
            2 * p.risk_aversion * sparse.csc_matrix(p.risk.F),
            Z(2 * nf, 2 * nf),
        ),
        format="csc",
    )
    q = linear_objective(p, free_idx)
    eq = [
        sparse.hstack(
            (-sparse.csc_matrix(b_free.T), sparse.eye(k, format="csc"), Z(k, 2 * nf)),
            format="csc",
        ),
        sparse.hstack((identity, Z(nf, k), -identity, identity), format="csc"),
    ]
    if has_fixed:
        rhs = [b_fix_t @ a_fix, p.current[free_idx] - p.benchmark[free_idx]]
        eq_updates = [
            lambda p, lo, hi, af, df, bt=b_fix_t: bt @ af,
            lambda p, lo, hi, af, df, fi=free_idx: p.current[fi] - p.benchmark[fi],
        ]
    else:
        rhs = [np.zeros(k), p.current - p.benchmark]
        eq_updates = [
            lambda p, lo, hi, af, df: np.zeros(k),
            lambda p, lo, hi, af, df: p.current - p.benchmark,
        ]
    ineq_updates = []
    if c.invested is not None:
        eq.append(
            sparse.csc_matrix(
                np.concatenate((np.ones(nf), np.zeros(k + 2 * nf)))[None, :]
            )
        )
        rhs.append(np.array([c.invested - p.benchmark.sum() - a_fix.sum()]))
        eq_updates.append(
            lambda p, lo, hi, af, df: np.array(
                [p.constraints.invested - p.benchmark.sum() - af.sum()]
            )
        )
    inequalities, limits = [], []

    def add_weights(matrix, bound):
        matrix = sparse.csc_matrix(matrix)
        inequalities.append(
            sparse.hstack((matrix, Z(matrix.shape[0], k + 2 * nf)), format="csc")
        )
        limits.append(np.atleast_1d(bound))

    lo_free = lower if free_idx is None else lower[free_idx]
    hi_free = upper if free_idx is None else upper[free_idx]
    valid_hi = np.isfinite(hi_free)
    add_weights(identity[valid_hi], hi_free[valid_hi])
    if free_idx is None:
        ineq_updates.append(lambda p, lo, hi, af, df, ix=valid_hi: hi[ix])
    else:
        hi_orig = free_idx[valid_hi]
        ineq_updates.append(lambda p, lo, hi, af, df, ix=hi_orig: hi[ix])
    valid_lo = np.isfinite(lo_free)
    add_weights(-identity[valid_lo], -lo_free[valid_lo])
    if free_idx is None:
        ineq_updates.append(lambda p, lo, hi, af, df, ix=valid_lo: -lo[ix])
    else:
        lo_orig = free_idx[valid_lo]
        ineq_updates.append(lambda p, lo, hi, af, df, ix=lo_orig: -lo[ix])
    inequalities.append(
        sparse.hstack(
            (Z(2 * nf, nf + k), -sparse.eye(2 * nf, format="csc")), format="csc"
        )
    )
    limits.append(np.zeros(2 * nf))
    ineq_updates.append(lambda p, lo, hi, af, df: np.zeros(2 * nf))
    for name, matrix, bound in (
        ("industry_bound", p.industries, c.industry_bound),
        ("style_bound", p.styles, c.style_bound),
    ):
        if bound is not None:
            limit = vector(bound, matrix.shape[1], "exposure_bound")
            ix = factor_indices(p, matrix) if factor_constraints else None
            if ix is None:
                m_free = matrix if free_idx is None else matrix[free_idx]
                shift = matrix[fixed_idx].T @ a_fix if has_fixed else 0.0
                add_weights(m_free.T, limit - shift)
                add_weights(-m_free.T, limit + shift)
                if has_fixed:
                    m_fix_t = matrix[fixed_idx].T
                    ineq_updates.append(
                        lambda p, lo, hi, af, df, name=name, size=matrix.shape[1], mt=m_fix_t: (
                            vector(getattr(p.constraints, name), size, name) - mt @ af
                        )
                    )
                    ineq_updates.append(
                        lambda p, lo, hi, af, df, name=name, size=matrix.shape[1], mt=m_fix_t: (
                            vector(getattr(p.constraints, name), size, name) + mt @ af
                        )
                    )
                else:
                    for _ in range(2):
                        ineq_updates.append(
                            lambda p, lo, hi, af, df, name=name, size=matrix.shape[1]: (
                                vector(getattr(p.constraints, name), size, name)
                            )
                        )
            else:
                # 因子暴露 z 已通过等式包含冻结股贡献，无需额外平移右端。
                rows = np.arange(len(ix))
                selection = sparse.csc_matrix(
                    (np.ones(len(ix)), (rows, nf + ix)), shape=(len(ix), m)
                )
                inequalities.extend((selection, -selection))
                limits.extend((limit, limit))
                for _ in range(2):
                    ineq_updates.append(
                        lambda p, lo, hi, af, df, name=name, size=matrix.shape[1]: (
                            vector(getattr(p.constraints, name), size, name)
                        )
                    )
    if c.turnover is not None:
        row = np.zeros((2, m))
        row[0, nf + k : nf + k + nf] = 1
        row[1, nf + k + nf :] = 1
        inequalities.append(sparse.csc_matrix(row))
        buy_fix = float(np.maximum(delta_fix, 0.0).sum()) if has_fixed else 0.0
        sell_fix = float(np.maximum(-delta_fix, 0.0).sum()) if has_fixed else 0.0
        limits.append(np.array([c.turnover - buy_fix, c.turnover - sell_fix]))
        if has_fixed:
            ineq_updates.append(
                lambda p, lo, hi, af, df: np.array(
                    [
                        p.constraints.turnover - float(np.maximum(df, 0.0).sum()),
                        p.constraints.turnover - float(np.maximum(-df, 0.0).sum()),
                    ]
                )
            )
        else:
            ineq_updates.append(
                lambda p, lo, hi, af, df: np.full(2, p.constraints.turnover)
            )
    # 各锥按原行序登记。只在所有块就绪后构造一次完整的 CSC 矩阵。
    cones = [
        (0, sum(block.shape[0] for block in eq)),
        (1, sum(block.shape[0] for block in inequalities)),
    ]
    blocks = [*eq, *inequalities]
    b = np.concatenate((*rhs, *limits))
    soc_updates = []
    if c.tracking_error is not None:
        vals, vec = np.linalg.eigh(p.risk.F)
        root = np.sqrt(np.maximum(vals, 0))[:, None] * vec.T
        blocks.extend(
            (
                Z(1, m),
                sparse.hstack(
                    (Z(k, nf), -sparse.csc_matrix(root), Z(k, 2 * nf)), format="csc"
                ),
                sparse.hstack(
                    (-sparse.diags(np.sqrt(d_free), format="csc"), Z(nf, k + 2 * nf)),
                    format="csc",
                ),
            )
        )
        if has_fixed:
            s_fix = float(np.sqrt(np.sum(d_fix * (a_fix**2))))
            blocks.append(Z(1, m))
            b = np.concatenate((b, [c.tracking_error], np.zeros(k + nf), [s_fix]))
            cones.append((2, k + nf + 2))
            soc_updates.append(
                lambda p, lo, hi, af, df, dfix=d_fix: np.r_[
                    p.constraints.tracking_error,
                    np.zeros(k + nf),
                    float(np.sqrt(np.sum(dfix * (af**2)))),
                ]
            )
        else:
            b = np.concatenate((b, [c.tracking_error], np.zeros(k + nf)))
            cones.append((2, k + nf + 1))
            soc_updates.append(
                lambda p, lo, hi, af, df: np.r_[
                    p.constraints.tracking_error, np.zeros(k + nf)
                ]
            )
    A = sparse.vstack(blocks, format="csc")
    A.sort_indices()
    P = sparse.triu(P, format="csc")
    return ConicData(
        P * (1000 / n),
        q,
        A,
        b * n,
        cones,
        n,
        1000.0 * n,
        eq_updates + ineq_updates + soc_updates,
        free_idx,
        fixed_idx,
    )
