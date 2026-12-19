"""多因子合成与风险约束组合优化的 CLI 入口。"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from .core import CLIError, calculate, result_root, store


def _resolve_factor_inputs(entries: list[str], exprs: list[str]):
    from ashare.platform.language import suggested_name

    from .expressions import prepare
    from .library import find_entry

    resolved: list[dict[str, Any]] = []
    if entries:
        with store() as database:
            for token in entries:
                row = find_entry(database, token)
                variants, _ = prepare(row["source"])
                if len(variants) != 1:
                    raise CLIError(f"条目 {token} 包含多个表达式，无法直接合成")
                resolved.append(
                    {
                        "id": row["id"],
                        "name": row["name"],
                        "source": variants[0].source,
                        "variant": variants[0],
                    }
                )
    for raw in exprs:
        variants, _ = prepare(raw)
        for v in variants:
            resolved.append(
                {
                    "id": None,
                    "name": suggested_name(v.source),
                    "source": v.source,
                    "variant": v,
                }
            )
    if not resolved:
        raise CLIError("请至少提供一个因子条目或 --expr 表达式")
    return resolved


def _compact_groupbt(summary: dict[str, Any] | None) -> dict[str, Any] | None:
    if not summary:
        return None
    keys = (
        "return",
        "sharpe",
        "maxdrawdown",
        "turnover",
        "margin",
        "fitness",
        "t",
        "ic",
        "icir",
        "coverage",
    )
    return {k: summary.get(k) for k in keys if k in summary}


def _compact_tearsheet(report: dict[str, Any]) -> dict[str, Any]:
    s = report["summary"]
    keys = (
        "start",
        "end",
        "annual_return",
        "total_return",
        "annual_volatility",
        "sharpe",
        "max_drawdown",
        "calmar",
        "excess_annual_return",
        "tracking_error",
        "information_ratio",
        "annual_turnover_one_sided",
        "total_fees_to_initial",
        "total_slippage_to_initial",
        "rebalances",
    )
    return {k: s.get(k) for k in keys if k in s}


def combine(args):
    from ashare.factor import groupbt
    from ashare.paths import data_root
    from ashare.platform.analysis import evaluate_signal
    from ashare.platform.runner import PanelCache
    from ashare.portfolio.pipeline import combine_factors
    from ashare.report.factor import (
        build_factor_payload,
        render_factor_html,
        render_factor_png,
    )
    from ashare.report.hub import save_report

    items = _resolve_factor_inputs(list(args.entries or []), list(args.expr or []))
    panel = PanelCache(str(data_root()))
    needed = set(groupbt.FIELDS).union(
        *(it["variant"].expression.fields for it in items)
    )
    panel.ensure(needed)

    signals = [
        calculate(evaluate_signal, it["variant"].expression, panel) for it in items
    ]
    neutral = None if args.neutralize == "none" else args.neutralize
    combined = calculate(
        combine_factors,
        signals,
        items,
        panel,
        universe=args.universe,
        neutralize=neutral,
        rebalance=args.rebalance,
        trade_at=args.trade_at,
        method=args.method,
        standardize=args.standardize,
        max_corr=args.max_corr,
        include_validation=bool(args.validation),
    )

    signal_path = None
    if args.save_signal:
        from ashare.ml.blend import save_alpha_panel

        dest = save_alpha_panel(
            args.save_signal,
            combined.dates,
            combined.symbols,
            combined.alpha,
        )
        signal_path = str(dest)

    report_id = None
    viewer_url = None
    if args.report:
        title = (
            args.title.strip()
            if args.title
            else f"多因子合成（{len(combined.factors)} 因子 · {args.method}）"
        )
        expr_desc = " + ".join(
            f"{f['weight']:.2f}*{f['name']}" for f in combined.factors[:6]
        )
        if len(combined.factors) > 6:
            expr_desc += f" + …({len(combined.factors)}因子)"
        arrays = {f"is.{k}": v for k, v in combined.is_arrays.items()}
        summary = {
            "is": combined.is_metrics,
            "validation": combined.validation_metrics or {},
        }
        if combined.validation_arrays:
            arrays.update(
                {f"validation.{k}": v for k, v in combined.validation_arrays.items()}
            )
        payload = build_factor_payload(
            title=title,
            expression=expr_desc,
            summary=summary,
            arrays=arrays,
            settings={
                "universe": args.universe,
                "group_neutralize": neutral,
                "rebalance": args.rebalance,
                "decay": 0,
                "weights_portfolio": True,
                "trade_at": args.trade_at,
            },
            data=panel.data,
        )
        html_text = render_factor_html(payload)
        png_bytes = None if args.no_png else render_factor_png(payload)
        saved = save_report(
            kind="factor",
            title=title,
            subtitle=f"{args.universe} · {len(combined.factors)} 因子 {args.method} 合成",
            html=html_text,
            png_bytes=png_bytes,
            metrics={
                "sharpe": payload["metrics"]["is"].get("sharpe"),
                "validation_sharpe": payload["metrics"]["validation"].get("sharpe"),
                "return": payload["metrics"]["is"].get("return"),
                "ic": payload["metrics"]["is"].get("ic"),
            },
            alerts=payload["alerts"],
            expression=expr_desc,
            entries=[f["id"] for f in combined.factors if f.get("id")],
        )
        report_id = saved["id"]
        viewer_url = saved["viewer_url"]

    out: dict[str, Any] = {
        "method": combined.method,
        "standardize": combined.standardize,
        "universe": args.universe,
        "neutralize": args.neutralize,
        "factors": combined.factors,
        "dropped": combined.dropped,
        "is": _compact_groupbt(combined.is_metrics),
        "signal_path": signal_path,
        "report_id": report_id,
        "viewer_url": viewer_url,
    }
    if args.validation:
        out["validation"] = _compact_groupbt(combined.validation_metrics)
    return out


def optimize(args):
    from ashare.factor import groupbt
    from ashare.paths import data_root
    from ashare.platform.analysis import evaluate_signal
    from ashare.platform.backtest import engine as bt_engine
    from ashare.platform.runner import PanelCache
    from ashare.portfolio.pipeline import (
        backtest_portfolio_window,
        combine_factors,
        optimize_window_targets,
    )
    from ashare.report import Tearsheet, save_report
    from ashare.risk.panel import PANEL_FIELDS

    if args.max_weight <= 0 or args.max_weight > 1:
        raise CLIError("--max-weight 必须在 (0, 1] 之间")
    if args.risk_aversion <= 0:
        raise CLIError("--risk-aversion 必须大于 0")
    if args.cost_bps < 0:
        raise CLIError("--cost-bps 不能为负")
    if args.capital <= 0:
        raise CLIError("--capital 必须大于 0")

    industry_bound = (
        None
        if args.industry_bound is None or args.industry_bound < 0
        else args.industry_bound
    )
    style_bound = (
        None if args.style_bound is None or args.style_bound < 0 else args.style_bound
    )

    signal_file = getattr(args, "signal", None)
    if signal_file and (args.entries or args.expr):
        raise CLIError("使用 --signal 外部 Alpha 面板时，请勿同时传因子条目或 --expr")

    panel = PanelCache(str(data_root()))
    bt_settings = {
        "universe": args.universe,
        "trade_at": args.trade_at,
    }
    base_needed = (
        set(groupbt.FIELDS)
        | set(PANEL_FIELDS.values())
        | {"industry"}
        | bt_engine.fields(bt_settings, panel)
    )

    if signal_file:
        from ashare.ml.blend import load_alpha_panel

        try:
            panel.ensure(base_needed)
        except FileNotFoundError:
            bt_engine.ensure_fields(panel, bt_settings)
            panel.ensure(
                set(groupbt.FIELDS) | set(PANEL_FIELDS.values()) | {"industry"}
            )
        _, _, alpha_panel, sig_meta = calculate(
            load_alpha_panel,
            signal_file,
            target_dates=panel.dates,
            target_symbols=panel.symbols,
        )
        factors_info = [
            {
                "id": None,
                "name": str(sig_meta.get("title") or Path(signal_file).stem),
                "source": str(sig_meta.get("source") or "alpha_panel"),
                "weight": 1.0,
                "is_sharpe": None,
                "is_ic": None,
            }
        ]
        dropped_info: list[dict[str, Any]] = []
        used_method = str(sig_meta.get("blend") or sig_meta.get("method") or "signal")
        default_title = (
            str(sig_meta.get("title"))
            if sig_meta.get("title")
            else f"Alpha 组合（{Path(signal_file).stem} · {'风险优化' if args.mode == 'optimize' else f'Top{args.top_n}'}）"
        )
    else:
        items = _resolve_factor_inputs(list(args.entries or []), list(args.expr or []))
        expr_fields = set().union(*(it["variant"].expression.fields for it in items))
        try:
            panel.ensure(base_needed | expr_fields)
        except FileNotFoundError:
            bt_engine.ensure_fields(panel, bt_settings)
            panel.ensure(
                set(groupbt.FIELDS)
                | set(PANEL_FIELDS.values())
                | {"industry"}
                | expr_fields
            )
        signals = [
            calculate(evaluate_signal, it["variant"].expression, panel) for it in items
        ]
        neutral = None if args.neutralize == "none" else args.neutralize
        combined = calculate(
            combine_factors,
            signals,
            items,
            panel,
            universe=args.universe
            if args.universe in ("TOP800", "TOP1800", "ALL")
            else "ALL",
            neutralize=neutral,
            rebalance=1,
            trade_at=args.trade_at,
            method=args.method,
            standardize=args.standardize,
            max_corr=args.max_corr,
            include_validation=False,
        )
        alpha_panel = combined.alpha
        factors_info = combined.factors
        dropped_info = combined.dropped
        used_method = combined.method
        default_title = f"多因子组合（{len(factors_info)} 因子 · {'风险优化' if args.mode == 'optimize' else f'Top{args.top_n}'}）"

    risk_cache = result_root() / "risk_cache"
    bench_code = None if args.benchmark in ("", "none", None) else args.benchmark
    opt_kwargs = dict(
        universe=args.universe,
        rebalance=args.rebalance,
        mode=args.mode,
        top_n=args.top_n,
        benchmark_weights=args.benchmark_weights,
        risk_aversion=args.risk_aversion,
        max_weight=args.max_weight,
        industry_bound=industry_bound,
        style_bound=style_bound,
        max_turnover=args.max_turnover,
        tracking_error=args.tracking_error,
        cost_bps=args.cost_bps,
        risk_model=args.risk_model,
        trade_at=args.trade_at,
        risk_cache_dir=risk_cache,
    )

    is_targets, is_weights, is_dates, is_opt_stats = calculate(
        optimize_window_targets, alpha_panel, panel, groupbt.IS, **opt_kwargs
    )
    _, is_report = calculate(
        backtest_portfolio_window,
        panel,
        is_targets,
        groupbt.IS,
        universe=args.universe,
        trade_at=args.trade_at,
        capital=args.capital,
        lots=args.lots,
        benchmark=bench_code,
    )

    val_summary = None
    val_opt_stats = None
    all_dates = [is_dates]
    all_weights = [is_weights]
    if (
        args.validation
        and (np.asarray(panel.dates) >= groupbt.VALIDATION[0]).sum() >= 3
    ):
        val_targets, val_weights, val_dates, val_opt_stats = calculate(
            optimize_window_targets,
            alpha_panel,
            panel,
            groupbt.VALIDATION,
            **opt_kwargs,
        )
        _, val_report = calculate(
            backtest_portfolio_window,
            panel,
            val_targets,
            groupbt.VALIDATION,
            universe=args.universe,
            trade_at=args.trade_at,
            capital=args.capital,
            lots=args.lots,
            benchmark=bench_code,
        )
        val_summary = _compact_tearsheet(val_report)
        all_dates.append(val_dates)
        all_weights.append(val_weights)

    weights_out = None
    if args.weights_out:
        dest = Path(args.weights_out)
        dest.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            dest,
            dates=np.concatenate(all_dates),
            symbols=np.asarray(panel.symbols),
            weights=np.vstack(all_weights),
        )
        weights_out = str(dest)

    title = args.title.strip() if args.title else default_title
    is_report["meta"]["title"] = title
    ts = Tearsheet(is_report)
    html_text = ts.html()

    html_out = None
    report_id = None
    viewer_url = None
    if not args.no_register:
        png_bytes = None
        if not args.no_png:
            try:
                with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                    tmp_path = Path(tmp.name)
                try:
                    ts.save_png(tmp_path)
                    png_bytes = tmp_path.read_bytes()
                finally:
                    tmp_path.unlink(missing_ok=True)
            except Exception:
                png_bytes = None
        s = is_report["summary"]
        saved = save_report(
            kind="backtest",
            title=title,
            subtitle=f"{args.universe} · {len(factors_info)} 因子 · {args.rebalance} 调仓",
            html=html_text,
            png_bytes=png_bytes,
            metrics={
                "annual_return": s.get("annual_return"),
                "total_return": s.get("total_return"),
                "sharpe": s.get("sharpe"),
                "max_drawdown": s.get("max_drawdown"),
                "calmar": s.get("calmar"),
                "rebalances": is_opt_stats.get("rebalances"),
            },
            entries=[f["id"] for f in factors_info if f.get("id")],
        )
        report_id = saved["id"]
        html_out = saved["html_path"]
        viewer_url = saved["viewer_url"]

    if args.html:
        dest = Path(args.html)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(html_text, encoding="utf-8")
        html_out = str(dest)

    result: dict[str, Any] = {
        "title": title,
        "mode": args.mode,
        "method": used_method,
        "universe": args.universe,
        "rebalance": args.rebalance,
        "factors": factors_info,
        "dropped": dropped_info,
        "optimization": is_opt_stats,
        "is": _compact_tearsheet(is_report),
        "report_id": report_id,
        "html": html_out,
        "weights_out": weights_out,
        "viewer_url": viewer_url,
    }
    if args.validation:
        result["validation"] = val_summary
        result["validation_optimization"] = val_opt_stats
    return result
