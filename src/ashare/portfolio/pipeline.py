"""多因子合成、风险约束组合优化与真实成本回测管线。

全部信号合成权重严格在样本内（IS）估计，组合调仓在信号日收盘后生成并滞后 1 个交易日
（T+1）交由 ``panelbt`` 按 A 股真实规则成交，严禁触碰 TEST 留出段。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import panelops

from ashare.backtest import execution_targets
from ashare.factor import groupbt
from ashare.factor.groupbt.metrics import performance
from ashare.platform.analysis import CutPanel, finite
from ashare.platform.backtest import engine as bt_engine
from ashare.platform.storage import _correlation
from ashare.portfolio.construction import (
    to_targets,
    top_equal_targets,
)
from ashare.portfolio.optimize import optimize as solve_portfolio
from ashare.portfolio.problem import Constraints, PortfolioProblem, Relaxation
from ashare.portfolio.solvers import SolverSession
from ashare.risk import STYLE_NAMES, ModelCache, from_panel, model_series

WEIGHT_METHODS = ("equal", "icir", "sharpe", "min_corr")
STANDARDIZE_METHODS = ("rank_z", "zscore")


def _clean_float(value: Any, digits: int = 5) -> float | None:
    v = finite(value)
    return None if v is None else round(v, digits)


def standardize_factor(
    alpha: np.ndarray,
    pool: np.ndarray,
    *,
    method: str = "rank_z",
) -> np.ndarray:
    """逐日截面标准化，仅使用当日池内有限值（严格因果，无前视）。"""
    if method not in STANDARDIZE_METHODS:
        raise ValueError(f"不支持的标准化方式：{method}")
    raw = np.asarray(alpha, dtype=np.float64)
    mask = np.asarray(pool, dtype=bool)
    masked = np.where(mask & np.isfinite(raw), raw, np.nan)
    if method == "rank_z":
        # cs_rank 输出 [0, 1] 均匀秩，映射到近似标准正态尺度（均值 0，std ≈ 1）
        ranked = panelops.cs_rank(np.ascontiguousarray(masked))
        centered = (ranked - 0.5) * math.sqrt(12.0)
        return np.where(np.isfinite(masked), centered, np.nan)

    # zscore：按日截面 MAD 去极值后标准化，截断在 [-3, 3]
    out = np.full_like(masked, np.nan)
    for t in range(masked.shape[0]):
        row = masked[t]
        valid = np.isfinite(row)
        if valid.sum() < 3:
            continue
        vals = row[valid]
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med)))
        if mad > 1e-12:
            scale = 1.4826 * mad
            clipped = np.clip(vals, med - 3.0 * scale, med + 3.0 * scale)
        else:
            clipped = vals
        std = float(np.std(clipped))
        if std > 1e-12:
            out[t, valid] = np.clip(
                (clipped - float(np.mean(clipped))) / std, -3.0, 3.0
            )
    return out


def _compute_weights(
    method: str,
    stats_rows: list[dict[str, Any]],
    pnl_rows: list[np.ndarray],
) -> np.ndarray:
    k = len(stats_rows)
    if k == 0:
        raise ValueError("去重后没有剩余有效因子")
    if k == 1 or method == "equal":
        return np.full(k, 1.0 / k, dtype=np.float64)
    if method == "icir":
        raw = np.array([max(0.0, float(r.get("icir") or 0.0)) for r in stats_rows])
        return raw / raw.sum() if raw.sum() > 0 else np.full(k, 1.0 / k)
    if method == "sharpe":
        raw = np.array([max(0.0, float(r.get("sharpe") or 0.0)) for r in stats_rows])
        return raw / raw.sum() if raw.sum() > 0 else np.full(k, 1.0 / k)
    if method == "min_corr":
        # 样本内日盈亏协方差收缩求最小方差权重，自动压低高相关因子簇权重
        mat = np.vstack([np.nan_to_num(p, nan=0.0) for p in pnl_rows])
        cov = np.cov(mat)
        if cov.ndim == 0:
            return np.full(k, 1.0 / k)
        diag = np.diag(np.maximum(np.diag(cov), 1e-10))
        reg = 0.8 * cov + 0.2 * diag + np.eye(k) * 1e-8
        try:
            inv = np.linalg.solve(reg, np.ones(k, dtype=np.float64))
        except np.linalg.LinAlgError:
            inv = np.ones(k, dtype=np.float64)
        clipped = np.maximum(inv, 0.0)
        return clipped / clipped.sum() if clipped.sum() > 0 else np.full(k, 1.0 / k)
    raise ValueError(f"不支持的合成加权方式：{method}")


@dataclass
class CombinedResult:
    alpha: np.ndarray
    dates: np.ndarray
    symbols: tuple[str, ...]
    factors: list[dict[str, Any]]
    dropped: list[dict[str, Any]]
    method: str
    standardize: str
    is_metrics: dict[str, Any]
    validation_metrics: dict[str, Any] | None
    is_arrays: dict[str, Any]
    validation_arrays: dict[str, Any] | None


def _groupbt_window_metrics(
    alpha: np.ndarray,
    panel: Any,
    *,
    window: tuple[str, str],
    universe: str,
    neutralize: str | None,
    rebalance: int,
    trade_at: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    from ashare.platform.analysis import _ic_inputs, _lagged_ic, stats

    cut = CutPanel(panel, window[1])
    sig = alpha[: cut.stop]
    result = groupbt.run(
        sig,
        cut,
        universe=universe,
        group_neutralize=neutralize,
        rebalance=rebalance,
        trade_at=trade_at,
        weights_portfolio=True,
        sub_universes=False,
        window=window,
    )
    keep = np.asarray(result.dates) >= window[0]
    dates = np.asarray(result.dates)[keep]
    summary = stats(result)
    pool, forward = _ic_inputs(panel, cut, universe, window[0], trade_at)
    ic = _lagged_ic(sig, forward, pool)[keep]
    valid_ic = ic[np.isfinite(ic)]
    ic_mean = float(np.mean(valid_ic)) if len(valid_ic) else None
    ic_std = float(np.std(valid_ic, ddof=1)) if len(valid_ic) > 1 else 0.0
    icir = (
        (ic_mean / ic_std * math.sqrt(240.0))
        if (ic_mean is not None and ic_std > 1e-12)
        else None
    )
    summary["ic"] = finite(ic_mean)
    summary["icir"] = finite(icir)
    summary["coverage"] = finite(
        float(np.isfinite(sig[-1, pool[-1]]).mean()) if pool[-1].any() else None
    )
    summary["years"] = result.table(by="year").to_dicts()[:-1]
    summary["subs"] = {}
    summary["exposure"] = {k: finite(v) for k, v in result.exposure_mean().items()}
    arrays = {
        "dates": dates,
        "pnl.long_short": result.pnl["long_short"][keep],
        "pnl.weights": result.pnl["weights"][keep],
        "groups": result.group_pnl[:, keep],
        "ic": ic,
    }
    return summary, arrays


def combine_factors(
    signals: list[np.ndarray],
    meta_rows: list[dict[str, Any]],
    panel: Any,
    *,
    universe: str = "TOP1800",
    neutralize: str | None = "industry",
    rebalance: int = 1,
    trade_at: str = "open",
    method: str = "equal",
    standardize: str = "rank_z",
    max_corr: float | None = None,
    include_validation: bool = False,
) -> CombinedResult:
    """在 IS 窗口严格因果地评估、去重、加权并合成多因子信号。"""
    if not signals or len(signals) != len(meta_rows):
        raise ValueError("至少需要提供 1 个有效因子信号")
    if method not in WEIGHT_METHODS:
        raise ValueError(f"加权方式仅支持 {', '.join(WEIGHT_METHODS)}")
    if max_corr is not None and not 0.0 <= max_corr <= 1.0:
        raise ValueError("--max-corr 必须在 0 到 1 之间")

    cut_val = CutPanel(panel, groupbt.VALIDATION[1])
    cut_is = CutPanel(panel, groupbt.IS[1])
    is_start = int(np.searchsorted(cut_is.dates, groupbt.IS[0]))
    if cut_is.stop - is_start < 3:
        raise ValueError("样本内窗口交易日不足")

    full_pool = groupbt.universe_mask(cut_val, universe)
    std_signals = [
        standardize_factor(sig[: cut_val.stop], full_pool, method=standardize)
        for sig in signals
    ]

    # 在样本内评估各因子（连续权重快速口径 + 滞后 Rank IC）
    from ashare.platform.analysis import _ic_inputs, _lagged_ic

    is_pool, is_forward = _ic_inputs(panel, cut_is, universe, groupbt.IS[0], trade_at)
    options = [
        dict(
            universe=universe,
            group_neutralize=neutralize,
            rebalance=rebalance,
            decay=0,
            trade_at=trade_at,
            weights_portfolio=True,
            sub_universes=False,
            window=groupbt.IS,
        )
        for _ in std_signals
    ]
    results = groupbt.run_many(
        [s[: cut_is.stop] for s in std_signals],
        cut_is,
        options,
        weights_only=True,
    )

    is_dates = np.asarray(cut_is.dates)[is_start:]
    evaluated: list[dict[str, Any]] = []
    for idx, (meta, res, sig) in enumerate(
        zip(meta_rows, results, std_signals, strict=True)
    ):
        pnl = res.pnl["weights"][is_start:].copy()
        perf = performance(pnl, res.turnover["weights"][is_start:])
        ic = _lagged_ic(sig[: cut_is.stop], is_forward, is_pool)[is_start:]
        valid_ic = ic[np.isfinite(ic)]
        ic_mean = float(np.mean(valid_ic)) if len(valid_ic) else None
        ic_std = float(np.std(valid_ic, ddof=1)) if len(valid_ic) > 1 else 0.0
        icir = (
            (ic_mean / ic_std * math.sqrt(240.0))
            if (ic_mean is not None and ic_std > 1e-12)
            else None
        )
        evaluated.append(
            {
                "index": idx,
                "id": meta.get("id"),
                "name": meta.get("name") or f"factor_{idx + 1}",
                "source": meta.get("source") or "",
                "sharpe": finite(perf["sharpe"]),
                "return": finite(perf["return"]),
                "turnover": finite(perf["turnover"]),
                "ic": finite(ic_mean),
                "icir": finite(icir),
                "pnl": pnl,
            }
        )

    # 可选按样本内日盈亏相关度贪心去重（按 IS 夏普降序）
    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    order = sorted(
        evaluated,
        key=lambda r: -(r["sharpe"] if r["sharpe"] is not None else -1e9),
    )
    for item in order:
        worst_corr = None
        worst_peer = None
        for other in kept:
            c = _correlation(is_dates, item["pnl"], is_dates, other["pnl"])
            if c is not None and (worst_corr is None or abs(c) > abs(worst_corr)):
                worst_corr = c
                worst_peer = other["name"]
        if (
            max_corr is not None
            and worst_corr is not None
            and abs(worst_corr) > max_corr
        ):
            dropped.append(
                {
                    "id": item["id"],
                    "name": item["name"],
                    "source": item["source"],
                    "is_sharpe": _clean_float(item["sharpe"], 3),
                    "correlated_with": worst_peer,
                    "corr": _clean_float(worst_corr, 4),
                    "reason": f"与「{worst_peer}」样本内相关 {worst_corr:+.2f} 超出上限 {max_corr:.2f}",
                }
            )
            continue
        item["max_peer_corr"] = _clean_float(worst_corr, 4)
        kept.append(item)

    weights = _compute_weights(method, kept, [item["pnl"] for item in kept])

    # 按当日有效因子重归一化加权合成，避免单因子缺失拖垮全截面
    shape = cut_val.shape
    num = np.zeros(shape, dtype=np.float64)
    den = np.zeros(shape, dtype=np.float64)
    for w, item in zip(weights, kept, strict=True):
        if w <= 0.0:
            continue
        sig = std_signals[item["index"]]
        ok = np.isfinite(sig)
        num += np.where(ok, w * sig, 0.0)
        den += np.where(ok, w, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        combined = np.where(den > 0.0, num / den, np.nan)
    combined.flags.writeable = False

    is_summary, is_arrays = _groupbt_window_metrics(
        combined,
        panel,
        window=groupbt.IS,
        universe=universe,
        neutralize=neutralize,
        rebalance=rebalance,
        trade_at=trade_at,
    )
    val_summary, val_arrays = None, None
    if (
        include_validation
        and (np.asarray(cut_val.dates) >= groupbt.VALIDATION[0]).sum() >= 3
    ):
        val_summary, val_arrays = _groupbt_window_metrics(
            combined,
            panel,
            window=groupbt.VALIDATION,
            universe=universe,
            neutralize=neutralize,
            rebalance=rebalance,
            trade_at=trade_at,
        )

    factor_table = [
        {
            "id": item["id"],
            "name": item["name"],
            "source": item["source"],
            "weight": round(float(w), 5),
            "is_sharpe": _clean_float(item["sharpe"], 3),
            "is_return": _clean_float(item["return"], 4),
            "is_ic": _clean_float(item["ic"], 4),
            "is_icir": _clean_float(item["icir"], 3),
            "max_peer_corr": item["max_peer_corr"],
        }
        for w, item in zip(weights, kept, strict=True)
    ]

    return CombinedResult(
        alpha=combined,
        dates=np.asarray(cut_val.dates),
        symbols=tuple(cut_val.symbols),
        factors=factor_table,
        dropped=dropped,
        method=method,
        standardize=standardize,
        is_metrics=is_summary,
        validation_metrics=val_summary,
        is_arrays=is_arrays,
        validation_arrays=val_arrays,
    )


def _industry_onehot(codes_row: np.ndarray) -> np.ndarray | None:
    arr = np.asarray(codes_row)
    valid = np.isfinite(arr) & (arr > 0) if arr.dtype.kind == "f" else arr > 0
    if not valid.any():
        return None
    uniq = np.unique(arr[valid].astype(np.int64))
    if len(uniq) < 2:
        return None
    mat = np.zeros((len(arr), len(uniq)), dtype=np.float64)
    idx = np.searchsorted(uniq, arr[valid].astype(np.int64))
    mat[valid, idx] = 1.0
    return mat


def _build_benchmark_vector(
    pool_row: np.ndarray,
    cap_row: np.ndarray | None,
    mode: str,
) -> np.ndarray:
    n = len(pool_row)
    w = np.zeros(n, dtype=np.float64)
    if not pool_row.any():
        return w
    if mode == "cap" and cap_row is not None:
        caps = np.where(pool_row & np.isfinite(cap_row) & (cap_row > 0), cap_row, 0.0)
        total = float(caps.sum())
        if total > 0:
            return caps / total
    w[pool_row] = 1.0 / float(pool_row.sum())
    return w


def optimize_window_targets(
    alpha: np.ndarray,
    panel: Any,
    window: tuple[str, str],
    *,
    universe: str = "TOP1800",
    rebalance: str = "month",
    mode: str = "optimize",
    top_n: int = 30,
    benchmark_weights: str = "cap",
    risk_aversion: float = 10.0,
    max_weight: float = 0.03,
    industry_bound: float | None = 0.03,
    style_bound: float | None = 0.5,
    max_turnover: float | None = None,
    tracking_error: float | None = None,
    cost_bps: float = 15.0,
    risk_model: str = "fundamental",
    trade_at: str = "open",
    risk_cache_dir: str | Path | None = None,
) -> tuple[Any, np.ndarray, np.ndarray, dict[str, Any]]:
    """在单个研究窗口内构建风险约束优化目标权重（严格因果，T+1 成交）。"""
    dates = np.asarray(panel.dates)
    start = int(np.searchsorted(dates, window[0]))
    stop = int(np.searchsorted(dates, window[1]))
    if stop - start < 2:
        raise ValueError("窗口内交易日不足")
    view = bt_engine.WindowPanel(panel, start, stop)
    pool = bt_engine.universe_mask(view, universe)
    days = bt_engine.signal_days(panel, start, stop, rebalance)
    rebalance_dates = np.asarray(view.dates)[days]
    n_symbols = len(panel.symbols)

    if mode == "top_n":
        sparse = top_equal_targets(
            np.asarray(alpha)[start:stop], pool, days, int(top_n)
        )
        targets = execution_targets(sparse, t=stop - start, lag=1)
        dense = np.zeros((len(days), n_symbols), dtype=np.float64)
        for i in range(len(days)):
            lo, hi = sparse.indptr[i], sparse.indptr[i + 1]
            dense[i, sparse.cols[lo:hi]] = sparse.weights[lo:hi]
        stats = {
            "mode": "top_n",
            "top_n": int(top_n),
            "rebalances": len(days),
            "solved": len(days),
            "relaxed": 0,
            "failed": 0,
            "risk_model": None,
            "mean_holdings": _clean_float(float((dense > 1e-6).sum(axis=1).mean()), 1)
            if len(days)
            else 0.0,
            "mean_max_weight": _clean_float(float(dense.max(axis=1).mean()), 4)
            if len(days)
            else 0.0,
            "mean_turnover": _clean_float(
                float(np.abs(np.diff(dense, axis=0)).sum(axis=1).mean() / 2.0), 4
            )
            if len(days) > 1
            else 0.0,
        }
        return targets, dense, rebalance_dates, stats

    # 风险约束优化模式：读取风险模型面板（截断到窗口末，防前视）
    effective_kind = risk_model
    if effective_kind == "fundamental" and n_symbols < 60:
        effective_kind = "statistical"

    risk_panel = CutPanel(panel, window[1])
    source, cfg = from_panel(panel.data, panel=risk_panel)
    cache = ModelCache(risk_cache_dir) if risk_cache_dir else None
    wanted_abs = set(int(start + d) for d in days)
    models: dict[int, Any] = {}
    for offset, model in enumerate(
        model_series(
            source,
            config=cfg,
            cache=cache,
            start=start,
            end=stop,
            kind=effective_kind,
            threads=1,
        )
    ):
        abs_day = start + offset
        if abs_day in wanted_abs:
            models[abs_day] = model

    has_cap = "float_market_cap" in panel.arrays
    cap_mat = panel["float_market_cap"][start:stop] if has_cap else None
    ind_mat = panel["industry"][start:stop] if "industry" in panel.arrays else None
    has_open_masks = (
        trade_at == "open"
        and "can_buy_open" in panel.arrays
        and "can_sell_open" in panel.arrays
    )
    can_buy_mat = (
        np.asarray(panel["can_buy_open"][start:stop], dtype=bool)
        if has_open_masks
        else (
            np.asarray(panel["is_listed"][start:stop], dtype=bool)
            & ~np.asarray(panel["is_suspended"][start:stop], dtype=bool)
        )
    )
    can_sell_mat = (
        np.asarray(panel["can_sell_open"][start:stop], dtype=bool)
        if has_open_masks
        else can_buy_mat
    )

    cost_rate = max(0.0, float(cost_bps)) / 1e4
    daily_te = (
        float(tracking_error) / math.sqrt(240.0)
        if tracking_error is not None and tracking_error > 0
        else None
    )

    problems = []
    valid_days = []
    alpha_win = np.asarray(alpha, dtype=np.float64)[start:stop]

    for d in days:
        abs_day = int(start + d)
        model = models.get(abs_day)
        if model is None:
            continue
        p_row = np.asarray(pool[d], dtype=bool)
        a_row = alpha_win[d]
        eligible = p_row & np.isfinite(a_row) & can_buy_mat[d]
        if eligible.sum() < 2:
            eligible = p_row & np.isfinite(a_row)
        if eligible.sum() < 1:
            continue

        # 标准化日度预期超额收益尺度（1 std ≈ 10 bp/日），与风险厌恶和成本单位匹配
        scaled_alpha = np.zeros(n_symbols, dtype=np.float64)
        vals = a_row[eligible]
        std = float(np.std(vals))
        z = (vals - float(np.mean(vals))) / std if std > 1e-12 else np.zeros_like(vals)
        scaled_alpha[eligible] = np.clip(z, -3.0, 3.0) * 1e-3

        bench = _build_benchmark_vector(
            p_row, cap_mat[d] if cap_mat is not None else None, benchmark_weights
        )
        eff_max_w = max(float(max_weight), min(1.0, 1.5 / float(eligible.sum())))

        # 行业与风格约束因子对齐
        ind_names = tuple(f for f in model.factors if f.startswith("industry_"))
        sty_names = tuple(f for f in model.factors if f in STYLE_NAMES)
        industries_mat = None
        ind_factors = None
        use_ind_bound = industry_bound
        if use_ind_bound is not None:
            if ind_names:
                ind_factors = ind_names
            elif ind_mat is not None:
                industries_mat = _industry_onehot(ind_mat[d])
                if industries_mat is None:
                    use_ind_bound = None
            else:
                use_ind_bound = None

        use_sty_bound = style_bound if (style_bound is not None and sty_names) else None

        constraints = Constraints(
            invested=1.0,
            long_only=True,
            max_weight=eff_max_w,
            industry_bound=use_ind_bound,
            style_bound=use_sty_bound,
            turnover=max_turnover,
            tracking_error=daily_te,
        )
        problems.append(
            PortfolioProblem(
                alpha=scaled_alpha,
                risk=model,
                benchmark=bench,
                current=np.zeros(n_symbols, dtype=np.float64),
                risk_aversion=float(risk_aversion),
                constraints=constraints,
                buy_cost=cost_rate,
                sell_cost=cost_rate,
                can_buy=eligible,
                can_sell=can_sell_mat[d],
                industries=industries_mat,
                industry_factors=ind_factors,
                style_factors=sty_names if use_sty_bound is not None else None,
            )
        )
        valid_days.append(int(d))

    if not problems:
        raise ValueError("选定窗口与股票池内没有可优化的调仓日")

    # 按当期实际启用的软约束构造放松梯队（避免冷启动期与统计期因子名不同导致冲突）
    session = SolverSession("auto")
    current = np.zeros(n_symbols, dtype=np.float64)
    results = []
    for p in problems:
        c = p.constraints
        relax_steps: list[Relaxation] = []
        if c.turnover is not None:
            relax_steps.append(Relaxation("turnover", None))
        if c.tracking_error is not None:
            relax_steps.append(Relaxation("tracking_error", None))
        if c.style_bound is not None:
            relax_steps.append(Relaxation("style_bound", None))
        if c.industry_bound is not None:
            relax_steps.append(Relaxation("industry_bound", None))
        if c.max_weight is not None:
            relax_steps.append(Relaxation("max_weight", None))
        res = solve_portfolio(
            replace(p, current=current),
            session=session,
            relaxations=tuple(relax_steps),
        )
        results.append(res)
        current = res.weights
    sparse = to_targets(
        np.asarray(valid_days, dtype=np.int64),
        np.array([r.weights for r in results], dtype=np.float64),
    )
    targets = execution_targets(sparse, t=stop - start, lag=1)
    dense = np.array([r.weights for r in results], dtype=np.float64)
    solved_dates = np.asarray(view.dates)[valid_days]

    solved_n = sum(1 for r in results if r.success)
    relaxed_n = sum(1 for r in results if r.relaxations)
    failed_n = len(results) - solved_n
    mean_turn = (
        float(np.abs(np.diff(dense, axis=0)).sum(axis=1).mean() / 2.0)
        if len(dense) > 1
        else 0.0
    )
    stats = {
        "mode": "optimize",
        "rebalances": len(results),
        "solved": solved_n,
        "relaxed": relaxed_n,
        "failed": failed_n,
        "risk_model": effective_kind,
        "mean_holdings": _clean_float(float((dense > 1e-4).sum(axis=1).mean()), 1),
        "mean_max_weight": _clean_float(float(dense.max(axis=1).mean()), 4),
        "mean_turnover": _clean_float(mean_turn, 4),
    }
    return targets, dense, solved_dates, stats


def backtest_portfolio_window(
    panel: Any,
    targets: Any,
    window: tuple[str, str],
    *,
    universe: str = "TOP1800",
    trade_at: str = "open",
    capital: float = 1000.0,
    lots: str = "board",
    benchmark: str | None = "000300.SH",
    commission: float = 0.00025,
    commission_min: float = 5.0,
    slippage_bps: float = 5.0,
    dividend_tax: float = 0.2,
    carry_blocked: bool = True,
) -> tuple[Any, dict[str, Any]]:
    """用 panelbt 按真实 A 股交易规则与费用执行目标权重回测并构建 Tearsheet。"""
    settings = {
        "universe": universe,
        "rebalance": "month",
        "top_n": 30,
        "trade_at": trade_at,
        "capital": float(capital),
        "commission": float(commission),
        "commission_min": float(commission_min),
        "slippage_bps": float(slippage_bps),
        "dividend_tax": float(dividend_tax),
        "carry_blocked": bool(carry_blocked),
        "lots": lots,
        "benchmark": benchmark,
    }
    bt_engine.ensure_fields(panel, settings)
    names, ind_names = bt_engine.securities_context(panel.data)
    from ashare.backtest import boards
    from ashare.data import index_names

    bench_names = index_names()
    context = {
        "data": panel.data,
        "names": names,
        "industry_names": ind_names,
        "boards": boards(panel.data.securities(), panel.symbols),
        "benchmark": benchmark,
        "benchmark_name": bench_names.get(benchmark, benchmark) if benchmark else None,
        "markets": {},
    }
    result, _market, _targets, report = bt_engine.run_window(
        panel, None, settings, window, context, targets=targets
    )
    return result, report
