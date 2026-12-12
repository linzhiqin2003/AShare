"""Round-3 risk model & portfolio optimization regression tests (P-035 & P-036).

Covers:
- P-035: FWL O(N) closed-form industry-neutral standardize (singleton industries,
  unobserved industries, non-one-hot fallback, NaNs), orthogonalize normal-eq fast
  path + ill-conditioned fallback, portopt.regress sparse Gram vs dense lstsq and
  rank-deficient fallback + multi-thread determinism.
- P-036: canonicalize fixed-stock presolve (can_buy=False & can_sell=False) with
  factor exposure bounds, custom non-factor exposure bounds, turnover L1,
  tracking-error SOC, all-frozen feasible & infeasible, dynamic update_vectors,
  and zero-clone portopt.solve_many.
"""

from __future__ import annotations

import numpy as np
import portopt as po
import pytest

from ashare.portfolio import Constraints, PortfolioProblem, optimize
from ashare.portfolio.canonical import canonicalize
from ashare.risk import RiskModel
from ashare.risk.fundamental import orthogonalize, standardize


def _lstsq_standardize_reference(
    values: np.ndarray,
    cap: np.ndarray,
    estimation: np.ndarray,
    industries: np.ndarray,
    size: np.ndarray | None = None,
    limit: float = 5.0,
) -> np.ndarray:
    """Reference lstsq imputation matching pre-P-035 standardize."""
    x = np.asarray(values, dtype=float).copy()
    est = estimation & np.isfinite(cap) & (cap > 0)
    observed = est & np.isfinite(x)
    if not observed.any():
        return np.zeros(len(x))
    med = np.median(x[observed])
    mad = 1.4826 * np.median(np.abs(x[observed] - med))
    if mad > 0:
        x = np.clip(x, med - limit * mad, med + limit * mad)
    missing = ~np.isfinite(x)
    if missing.any():
        if int(observed.sum()) >= 2:
            design = industries if size is None else np.column_stack((industries, size))
            beta = np.linalg.lstsq(design[observed], x[observed], rcond=1e-12)[0]
            x[missing] = design[missing] @ beta
            known_groups = industries[observed].any(axis=0)
            unsupported = missing & ~industries[:, known_groups].any(axis=1)
            if unsupported.any():
                fallback = (
                    np.ones((len(x), 1))
                    if size is None
                    else np.column_stack((np.ones(len(x)), size))
                )
                beta_fb = np.linalg.lstsq(fallback[observed], x[observed], rcond=1e-12)[
                    0
                ]
                x[unsupported] = fallback[unsupported] @ beta_fb
        else:
            x[missing] = med
    mean = np.average(x[est], weights=cap[est])
    sd = np.std(x[est])
    return (x - mean) / sd if sd > 1e-12 else np.zeros_like(x)


def test_fwl_standardize_matches_lstsq_across_edge_cases() -> None:
    rng = np.random.default_rng(601)
    n, k = 300, 12
    raw = rng.standard_normal(n) * 3.0 + 1.5
    cap = np.exp(rng.standard_normal(n) + 8.0)
    size = np.log(cap)
    ind_id = rng.integers(0, k - 2, size=n)
    # Industry k-2 has a single observed stock; industry k-1 has only missing stocks (unobserved).
    ind_id[0] = k - 2
    ind_id[1] = k - 1
    ind = np.zeros((n, k), dtype=np.float64)
    ind[np.arange(n), ind_id] = 1.0
    est = np.ones(n, dtype=bool)
    est[[5, 17, 99]] = False
    raw[[1, 12, 23, 88]] = np.nan
    cap[41] = 0.0

    for sz in (None, size):
        got_auto = standardize(raw, cap, est, ind, size=sz)
        got_gid = standardize(raw, cap, est, ind, size=sz, group_ids=ind_id)
        ref = _lstsq_standardize_reference(raw, cap, est, ind, size=sz)
        np.testing.assert_allclose(got_auto, ref, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(got_gid, ref, rtol=1e-12, atol=1e-12)

    # Non-one-hot soft industry weights must cleanly fall back to lstsq.
    soft_ind = ind.copy()
    soft_ind[10, 0] = 0.4
    soft_ind[10, 1] = 0.6
    got_soft = standardize(raw, cap, est, soft_ind, size=size)
    ref_soft = _lstsq_standardize_reference(raw, cap, est, soft_ind, size=size)
    np.testing.assert_allclose(got_soft, ref_soft, rtol=1e-12, atol=1e-12)


def test_orthogonalize_normal_eq_and_ill_conditioned_fallback() -> None:
    rng = np.random.default_rng(602)
    n = 250
    y = rng.standard_normal(n)
    cap = np.exp(rng.standard_normal(n) + 8.0)
    est = np.ones(n, dtype=bool)
    est[:10] = False

    X = rng.standard_normal((n, 2))
    got = orthogonalize(y, X, cap, est)
    w = np.sqrt(cap[est])
    w /= w.mean()
    assert abs(float(np.sum(w * got[est]))) < 1e-12
    for j in range(X.shape[1]):
        assert abs(float(np.sum(w * got[est] * X[est, j]))) < 1e-12

    # Nearly collinear columns trigger condition-number SVD fallback cleanly.
    X_bad = np.column_stack([X[:, 0], X[:, 0] + 1e-12 * rng.standard_normal(n)])
    got_bad = orthogonalize(y, X_bad, cap, est)
    assert np.all(np.isfinite(got_bad[est]))
    assert abs(float(np.sum(w * got_bad[est]))) < 1e-10


def test_portopt_regress_sparse_gram_and_rank_deficient_fallback() -> None:
    rng = np.random.default_rng(603)
    t, n, k = 16, 200, 15
    returns = rng.standard_normal((t, n)) * 0.02
    cap = np.exp(rng.standard_normal((t, n)) + 8.0)
    est = np.ones((t, n), dtype=bool)
    est[:, ::19] = False
    exposures = np.zeros((t, n, k), dtype=np.float64)
    for d in range(t):
        # 10 sparse one-hot industries + 5 dense styles
        g = rng.integers(0, 10, size=n)
        exposures[d, np.arange(n), g] = 1.0
        exposures[d, :, 10:] = rng.standard_normal((n, 5))
    # Day 3: make industry 9 completely empty (rank deficient -> SVD fallback).
    exposures[3, :, 9] = 0.0
    # Day 7: make column 14 duplicate column 13 (rank deficient -> SVD fallback).
    exposures[7, :, 14] = exposures[7, :, 13]

    f_mt, u_mt = po.regress(returns, exposures, cap, est, threads=0)
    f_st, u_st = po.regress(returns, exposures, cap, est, threads=1)
    np.testing.assert_array_equal(f_mt, f_st)
    np.testing.assert_array_equal(u_mt, u_st)

    # Compare every day against numpy weighted lstsq (w = sqrt(cap), normalized).
    for d in range(t):
        ok = est[d]
        w = np.sqrt(cap[d, ok])
        w = w / w.sum()
        sw = np.sqrt(w)
        beta, *_ = np.linalg.lstsq(
            exposures[d, ok] * sw[:, None], returns[d, ok] * sw, rcond=None
        )
        resid = returns[d] - exposures[d] @ beta
        np.testing.assert_allclose(f_st[d], beta, rtol=1e-10, atol=1e-11)
        np.testing.assert_allclose(u_st[d], resid, rtol=1e-10, atol=1e-11)


def _make_portfolio_problem(
    seed: int = 701,
    n: int = 120,
    k_ind: int = 5,
    k_sty: int = 3,
    fixed_frac: float = 0.4,
    *,
    with_te: bool = True,
    with_turnover: bool = True,
    with_nonfactor_styles: bool = True,
) -> PortfolioProblem:
    rng = np.random.default_rng(seed)
    k = k_ind + k_sty
    alpha = rng.standard_normal(n) * 0.002
    B = np.zeros((n, k), dtype=np.float64)
    ind_ids = rng.integers(0, k_ind, size=n)
    B[np.arange(n), ind_ids] = 1.0
    B[:, k_ind:] = rng.standard_normal((n, k_sty)) * 0.5
    A_cov = rng.standard_normal((k, k)) * 0.004
    F = A_cov @ A_cov.T + np.eye(k) * 1e-4
    D = rng.uniform(1e-4, 6e-4, size=n)
    symbols = tuple(f"S{i:04d}" for i in range(n))
    factors = tuple(f"ind_{j}" for j in range(k_ind)) + tuple(
        f"sty_{j}" for j in range(k_sty)
    )
    risk = RiskModel(symbols=symbols, B=B, factors=factors, F=F, D=D, date="2025-03-01")

    bench = np.full(n, 1.0 / n)
    current = bench.copy()
    can_buy = np.ones(n, dtype=bool)
    can_sell = np.ones(n, dtype=bool)
    n_fix = int(round(n * fixed_frac))
    if n_fix > 0:
        fixed_idx = rng.choice(n, size=n_fix, replace=False)
        can_buy[fixed_idx] = False
        can_sell[fixed_idx] = False

    extra_styles = rng.standard_normal((n, 2)) * 0.4 if with_nonfactor_styles else None
    constraints = Constraints(
        invested=1.0,
        long_only=True,
        max_weight=0.05,
        active_bound=0.03,
        industry_bound=0.08,
        style_bound=0.25 if with_nonfactor_styles else None,
        turnover=0.5 if with_turnover else None,
        tracking_error=0.015 if with_te else None,
    )
    return PortfolioProblem(
        alpha=alpha,
        risk=risk,
        benchmark=bench,
        current=current,
        risk_aversion=8.0,
        constraints=constraints,
        buy_cost=0.0005,
        sell_cost=0.0015,
        impact=0.01,
        can_buy=can_buy,
        can_sell=can_sell,
        industry_factors=tuple(range(k_ind)),
        styles=extra_styles,
    )


@pytest.mark.parametrize("backend", ["clarabel", "rust"])
def test_portfolio_presolve_matches_unreduced_problem(backend: str) -> None:
    prob = _make_portfolio_problem(fixed_frac=0.45)
    cd = canonicalize(prob)
    assert cd.free_idx is not None and len(cd.free_idx) == 120 - int(round(120 * 0.45))

    sol = optimize(prob, backend=backend)
    assert sol.status in ("optimal", "almost_optimal")

    fixed = (~prob.can_buy) & (~prob.can_sell)
    np.testing.assert_allclose(sol.weights[fixed], prob.current[fixed], atol=1e-12)

    # Compare against unreduced canonicalization by forcing factor_constraints=False on
    # a tiny active_bound jitter for fixed stocks (so presolve keeps all N variables).
    # Even cleaner: perturb current on fixed stocks with active_bound=1e-11 while allowing buy/sell.
    eps = 1e-11
    ab = np.full(120, 0.03)
    ab[fixed] = eps
    prob_no_presolve = PortfolioProblem(
        alpha=prob.alpha,
        risk=prob.risk,
        benchmark=prob.benchmark,
        current=prob.current,
        risk_aversion=prob.risk_aversion,
        constraints=Constraints(
            invested=prob.constraints.invested,
            long_only=prob.constraints.long_only,
            max_weight=prob.constraints.max_weight,
            active_bound=ab,
            industry_bound=prob.constraints.industry_bound,
            style_bound=prob.constraints.style_bound,
            turnover=prob.constraints.turnover,
            tracking_error=prob.constraints.tracking_error,
        ),
        buy_cost=prob.buy_cost,
        sell_cost=prob.sell_cost,
        impact=prob.impact,
        can_buy=np.ones(120, dtype=bool),
        can_sell=np.ones(120, dtype=bool),
        industry_factors=prob.industry_factors,
        styles=prob.styles,
    )
    assert canonicalize(prob_no_presolve).free_idx is None
    sol_ref = optimize(prob_no_presolve, backend=backend)
    assert sol_ref.status in ("optimal", "almost_optimal")
    np.testing.assert_allclose(sol.weights, sol_ref.weights, atol=2e-6)
    assert abs(sol.objective - sol_ref.objective) < 1e-9


def test_portfolio_presolve_all_frozen_and_vectors_only_update() -> None:
    # 1) All stocks frozen at benchmark (feasible)
    prob_all = _make_portfolio_problem(seed=702, n=30, k_ind=3, k_sty=2, fixed_frac=1.0)
    sol_ok = optimize(prob_all, backend="rust")
    assert sol_ok.status == "optimal"
    np.testing.assert_allclose(sol_ok.weights, prob_all.current, atol=1e-12)

    # 2) All stocks frozen at infeasible invested budget
    bad = PortfolioProblem(
        alpha=prob_all.alpha,
        risk=prob_all.risk,
        benchmark=prob_all.benchmark,
        current=prob_all.current,
        risk_aversion=prob_all.risk_aversion,
        constraints=Constraints(invested=0.8, long_only=True, max_weight=0.1),
        can_buy=prob_all.can_buy,
        can_sell=prob_all.can_sell,
    )
    sol_bad = optimize(bad, backend="rust")
    assert sol_bad.status == "fallback_previous"
    assert sol_bad.violations["invested"] == pytest.approx(0.2, abs=1e-9)

    # 3) update_vectors on presolved ConicData must match fresh canonicalize bit-for-bit!
    p1 = _make_portfolio_problem(seed=703, n=60, k_ind=4, k_sty=2, fixed_frac=0.5)
    cd = canonicalize(p1)
    assert cd.nf == 30
    rng = np.random.default_rng(704)
    p2 = PortfolioProblem(
        alpha=rng.standard_normal(60) * 0.003,
        risk=p1.risk,
        benchmark=p1.benchmark,
        current=p1.current,
        risk_aversion=p1.risk_aversion,
        constraints=Constraints(
            invested=p1.constraints.invested,
            long_only=p1.constraints.long_only,
            max_weight=p1.constraints.max_weight,
            active_bound=p1.constraints.active_bound,
            industry_bound=p1.constraints.industry_bound,
            style_bound=p1.constraints.style_bound,
            turnover=0.35,
            tracking_error=0.012,
        ),
        buy_cost=p1.buy_cost,
        sell_cost=p1.sell_cost,
        impact=p1.impact,
        can_buy=p1.can_buy,
        can_sell=p1.can_sell,
        industry_factors=p1.industry_factors,
        styles=p1.styles,
    )
    cd_fresh = canonicalize(p2)
    cd.update_vectors(p2)
    np.testing.assert_allclose(cd.q, cd_fresh.q, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(cd.b, cd_fresh.b, rtol=1e-14, atol=1e-14)


def test_portopt_solve_many_zero_clone_matches_single_solve() -> None:
    p0 = _make_portfolio_problem(seed=800, n=50, k_ind=3, k_sty=2, fixed_frac=0.35)
    cd = canonicalize(p0)
    p_csc = (cd.P.shape[0], cd.P.shape[1], cd.P.indptr, cd.P.indices, cd.P.data)
    a_csc = (cd.A.shape[0], cd.A.shape[1], cd.A.indptr, cd.A.indices, cd.A.data)

    rng = np.random.default_rng(801)
    qs = []
    bs = []
    for _ in range(4):
        pk = PortfolioProblem(
            alpha=rng.standard_normal(50) * 0.002,
            risk=p0.risk,
            benchmark=p0.benchmark,
            current=p0.current,
            risk_aversion=p0.risk_aversion,
            constraints=p0.constraints,
            buy_cost=p0.buy_cost,
            sell_cost=p0.sell_cost,
            impact=p0.impact,
            can_buy=p0.can_buy,
            can_sell=p0.can_sell,
            industry_factors=p0.industry_factors,
            styles=p0.styles,
        )
        cd.update_vectors(pk)
        qs.append(cd.q.copy())
        bs.append(cd.b.copy())

    batch_out = po.solve_many(p_csc, qs, a_csc, bs, cd.cones, threads=0)
    for q, b, res_b in zip(qs, bs, batch_out, strict=True):
        res_s = po.solve(p_csc, q, a_csc, b, cd.cones)
        assert res_b[1] == res_s[1]
        np.testing.assert_allclose(res_b[0], res_s[0], atol=1e-12)
