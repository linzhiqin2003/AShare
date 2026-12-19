"""机器学习与深度学习多模型滚动融合 CLI 入口（统一产出 Alpha 面板 NPZ）。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .core import CLIError, calculate, result_root
from .portfolio import _compact_groupbt, _resolve_factor_inputs

NEURAL_MODELS = {"mlp", "cs_attn", "gru"}


def _resolve_features(args) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    import ashare.ml as ml

    features: dict[str, Any] = {}
    meta_rows: list[dict[str, Any]] = []

    if getattr(args, "feature_set", None) == "basic":
        for name, expr in ml.basic_features().items():
            features[name] = expr
            meta_rows.append({"id": None, "name": name, "source": str(expr)})

    if args.entries or args.expr:
        resolved = _resolve_factor_inputs(
            list(args.entries or []), list(args.expr or [])
        )
        for idx, item in enumerate(resolved):
            base_name = item["name"] or f"f{idx}"
            name = base_name
            suffix = 2
            while name in features:
                name = f"{base_name}_{suffix}"
                suffix += 1
            features[name] = item["variant"].expression
            meta_rows.append(
                {
                    "id": item["id"],
                    "name": name,
                    "source": item["source"],
                }
            )

    if not features:
        raise CLIError("请提供因子条目、--expr 或 --feature-set basic")
    return features, meta_rows


def _model_params(name: str, args) -> dict[str, Any]:
    params: dict[str, Any] = {}
    if name in NEURAL_MODELS:
        params.update(
            loss=args.loss,
            epochs=args.epochs,
            backend=args.backend,
            seed=args.seed,
        )
        if name == "gru":
            params["lookback"] = args.lookback
    return params


def fuse(args):
    import ashare.ml as ml
    from ashare.factor import groupbt
    from ashare.ml.blend import blend_predictions, save_alpha_panel
    from ashare.paths import data_root
    from ashare.platform.analysis import CutPanel, finite
    from ashare.platform.runner import PanelCache
    from ashare.portfolio.pipeline import _groupbt_window_metrics
    from ashare.report.factor import (
        build_factor_payload,
        render_factor_html,
        render_factor_png,
    )
    from ashare.report.hub import save_report

    model_names = [m.strip() for m in str(args.models).split(",") if m.strip()]
    if not model_names:
        raise CLIError("--models 不能为空")
    if len(set(model_names)) != len(model_names):
        raise CLIError("--models 中存在重复模型名")
    if args.epochs < 1 or args.lookback < 2:
        raise CLIError("--epochs 必须 >= 1，--lookback 必须 >= 2")

    features, feature_meta = _resolve_features(args)
    label_obj = ml.label(args.label)

    panel = PanelCache(str(data_root()))
    needed = set(groupbt.FIELDS) | set(
        ml.required_fields(features, label_obj, universe=True)
    )
    try:
        panel.ensure(needed)
    except FileNotFoundError:
        from ashare.ml.labels import MASKS, RULES

        panel.ensure((needed - set(MASKS)) | set(RULES))

    # 严格截断至验证期末（未开 --validation 时止于样本内末），TEST 永不进入特征库或训练。
    stop_date = groupbt.VALIDATION[1] if args.validation else groupbt.IS[1]
    cut = CutPanel(panel, stop_date)
    dates = np.asarray(cut.dates)
    is_start_idx = int(np.searchsorted(dates, groupbt.IS[0]))
    is_stop_idx = int(np.searchsorted(dates, groupbt.IS[1]))
    avail_is = is_stop_idx - is_start_idx
    if avail_is < 40:
        raise CLIError("样本内可用交易日不足，无法执行滚动训练", 2, "data_unavailable")

    gap = label_obj.span
    if args.train_days is not None:
        train_days = int(args.train_days)
    else:
        train_days = min(720, max(40, int(avail_is * 0.45)))
    valid_days = min(
        int(args.valid_days), max(0, (avail_is - train_days - 2 * gap) // 3)
    )
    extra_valid = (valid_days + gap) if valid_days > 0 else 0
    needed_before = train_days + extra_valid + gap
    first_pred_idx = is_start_idx + needed_before
    if first_pred_idx >= is_stop_idx - 10:
        train_days = max(25, (avail_is - 2 * gap - 15) // 2)
        valid_days = max(
            0, min(valid_days, (avail_is - train_days - 2 * gap - 12) // 2)
        )
        extra_valid = (valid_days + gap) if valid_days > 0 else 0
        first_pred_idx = min(
            is_stop_idx - 10, is_start_idx + train_days + extra_valid + gap
        )
    min_train = min(60, max(20, train_days - 5))
    start_pred = str(dates[first_pred_idx])
    end_pred = str(dates[-1])

    pool_mask = groupbt.universe_mask(cut, args.universe)
    ml_root = result_root() / "ml"
    feature_store = calculate(
        ml.build_store,
        features,
        cut,
        pool_mask,
        root=ml_root,
        memory=True,
    )

    results: dict[str, Any] = {}
    per_model: list[dict[str, Any]] = []
    for name in model_names:
        params = _model_params(name, args)
        res = calculate(
            ml.walk_forward,
            features,
            label_obj,
            data=cut,
            universe=pool_mask,
            model=name,
            params=params,
            retrain=args.retrain,
            train_days=train_days,
            valid_days=valid_days,
            min_train_days=min_train,
            start=start_pred,
            end=end_pred,
            seed=args.seed,
            store=feature_store,
            root=ml_root,
            ledger=False,
            cache=False,
            keep_models=False,
        )
        res.check()
        results[name] = res
        per_model.append(
            {
                "model": name,
                "ic_mean": finite(res.metrics.get("ic_mean")),
                "icir": finite(res.metrics.get("icir")),
                "long_short": finite(res.metrics.get("long_short")),
                "folds": len(res.folds),
                "seconds": round(float(res.seconds), 2),
            }
        )

    raw_fwd = next(iter(results.values())).raw
    blended = calculate(
        blend_predictions,
        results,
        method=args.blend,
        forward_returns=raw_fwd,
        lookback=args.blend_lookback,
        min_periods=min(20, max(5, args.blend_lookback // 3)),
        purge_lag=label_obj.span + 1,
    )

    # 将切分后的预测矩阵放回完整验证前时间轴（未预测前期为 NaN）
    full_alpha = np.full(
        (len(panel.dates), len(panel.symbols)), np.nan, dtype=np.float64
    )
    full_alpha[: cut.stop] = blended.alpha

    neutral = None if args.neutralize == "none" else args.neutralize
    is_metrics, is_arrays = calculate(
        _groupbt_window_metrics,
        full_alpha,
        panel,
        window=groupbt.IS,
        universe=args.universe,
        neutralize=neutral,
        rebalance=args.rebalance,
        trade_at=args.trade_at,
    )
    val_metrics = None
    val_arrays = None
    if (
        args.validation
        and (np.asarray(panel.dates) >= groupbt.VALIDATION[0]).sum() >= 3
    ):
        val_metrics, val_arrays = calculate(
            _groupbt_window_metrics,
            full_alpha,
            panel,
            window=groupbt.VALIDATION,
            universe=args.universe,
            neutralize=neutral,
            rebalance=args.rebalance,
            trade_at=args.trade_at,
        )

    title = (
        args.title.strip()
        if args.title
        else f"ML/DL 融合（{'+'.join(model_names)} · {args.blend}）"
    )
    if args.save_signal:
        sig_dest = Path(args.save_signal)
    else:
        tag = (getattr(args, "job_id", None) or "adhoc")[:8]
        sig_dest = result_root() / "signals" / f"ml-fuse-{tag}.npz"
    saved_sig = save_alpha_panel(
        sig_dest,
        cut.dates,
        cut.symbols,
        blended.alpha,
        meta={
            "source": "ashare.cli.ml.fuse",
            "title": title,
            "models": model_names,
            "blend": args.blend,
            "weights": blended.mean_weights,
            "label": str(args.label),
            "universe": args.universe,
            "features": list(features.keys()),
        },
    )

    report_id = None
    viewer_url = None
    if args.report:
        expr_desc = f"models=[{','.join(model_names)}] blend={args.blend} label={args.label} ({len(features)} features)"
        arrays = {f"is.{k}": v for k, v in is_arrays.items()}
        if val_arrays:
            arrays.update({f"validation.{k}": v for k, v in val_arrays.items()})
        payload = build_factor_payload(
            title=title,
            expression=expr_desc,
            summary={"is": is_metrics, "validation": val_metrics or {}},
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
        saved_rep = save_report(
            kind="factor",
            title=title,
            subtitle=f"{args.universe} · {'+'.join(model_names)} · {args.blend}",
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
            entries=[f["id"] for f in feature_meta if f.get("id")],
        )
        report_id = saved_rep["id"]
        viewer_url = saved_rep["viewer_url"]

    out: dict[str, Any] = {
        "title": title,
        "models": per_model,
        "blend": args.blend,
        "weights": blended.mean_weights,
        "label": str(args.label),
        "features": len(features),
        "universe": args.universe,
        "is": _compact_groupbt(is_metrics),
        "signal_path": str(saved_sig),
        "report_id": report_id,
        "viewer_url": viewer_url,
    }
    if args.validation:
        out["validation"] = _compact_groupbt(val_metrics)
    return out
