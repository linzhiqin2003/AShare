"""报告和模拟盘的轻量适配，以及面向 Agent 的因子/对比报告生成与索引。"""

from __future__ import annotations

import base64
import json
import tempfile
from pathlib import Path

import numpy as np

from .core import CLIError, calculate, store


def show(args):
    from ashare.report import Tearsheet

    report = Tearsheet.load(args.path)
    sections = [v for group in (args.section or []) for v in group.split(",")]
    return json.loads(
        report.text(
            sections or None, "json", lang=args.lang, start=args.start, end=args.end
        )
    )


def html(args):
    from ashare.report import Tearsheet, save_report

    ts = Tearsheet.load(args.path)
    output = ts.save(args.output)
    result = {"output": str(output)}
    if getattr(args, "register", False):
        summary = ts.summary
        meta_title = (
            getattr(args, "title", None)
            or ts.data.get("meta", {}).get("title")
            or Path(args.path).stem
        )
        png_bytes = None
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
        saved = save_report(
            kind="backtest",
            title=str(meta_title),
            subtitle=f"{summary.get('first_trade_day', '')} ~ {summary.get('end', '')}".strip(
                " ~"
            ),
            html=Path(output).read_text(encoding="utf-8"),
            png_bytes=png_bytes,
            metrics={
                "annual_return": summary.get("annual_return"),
                "total_return": summary.get("total_return"),
                "sharpe": summary.get("sharpe"),
                "max_drawdown": summary.get("max_drawdown"),
                "calmar": summary.get("calmar"),
                "first_trade_day": summary.get("first_trade_day"),
                "end": summary.get("end"),
            },
            source_path=args.path,
        )
        result["report_id"] = saved["id"]
        result["viewer_url"] = saved["viewer_url"]
    return result


def factor(args):
    from ashare.platform.analysis import evaluate_signal, run_variant
    from ashare.platform.config import DEFAULTS, expand_settings
    from ashare.platform.language import suggested_name
    from ashare.report.factor import (
        build_factor_payload,
        render_factor_html,
        render_factor_png,
    )
    from ashare.report.hub import save_report

    from .alpha import panel_for
    from .expressions import prepare
    from .library import find_entry

    override_fields = (
        args.universe is not None
        or args.neutralize is not None
        or args.rebalance is not None
        or args.decay is not None
        or bool(args.weights_portfolio)
        or args.trade_at is not None
    )

    row = None
    entry_id = None
    summary = None
    arrays = None
    config = None
    rewrites = []
    expression = args.target
    data_handle = None
    compare_summary = None
    compare_arrays = None
    compare_label = None

    with store() as database:
        row = find_entry(database, args.target, optional=True)
        if (
            row is not None
            and not override_fields
            and not args.compare_neutral
            and row.get("latest")
            and row.get("summary")
        ):
            with database.open_series(row["latest"]) as saved_arrays:
                if saved_arrays is not None:
                    arrays = {
                        k: np.asarray(saved_arrays[k]) for k in saved_arrays.files
                    }
                    summary = row["summary"]
                    config = row["settings"]
                    entry_id = row["id"]
                    expression = row["source"]

    if summary is None or arrays is None:
        source_expr = row["source"] if row is not None else args.target
        variants, info = prepare(source_expr)
        if len(variants) != 1:
            raise CLIError("因子报告一次只支持单个表达式，不能包含参数扫描")
        variant = variants[0]
        expression = variant.source
        rewrites = info.get("rewrites", [])
        base_cfg = dict(row["settings"]) if row is not None else dict(DEFAULTS)
        if args.universe is not None:
            base_cfg["universe"] = args.universe
        if args.neutralize is not None:
            base_cfg["group_neutralize"] = (
                None if args.neutralize == "none" else args.neutralize
            )
        if args.rebalance is not None:
            base_cfg["rebalance"] = int(args.rebalance)
        if args.decay is not None:
            base_cfg["decay"] = int(args.decay)
        if args.weights_portfolio:
            base_cfg["weights_portfolio"] = True
        if args.trade_at is not None:
            base_cfg["trade_at"] = args.trade_at
        config = expand_settings(base_cfg, 1)[0]
        panel = panel_for([variant])
        signal = evaluate_signal(variant.expression, panel)
        summary, arrays = calculate(
            run_variant, variant.expression, panel, config, signal=signal
        )
        if args.compare_neutral:
            alt_neutral = None if config.get("group_neutralize") else "industry"
            alt_cfg = config | {"group_neutralize": alt_neutral}
            compare_summary, compare_arrays = calculate(
                run_variant, variant.expression, panel, alt_cfg, signal=signal
            )
            compare_label = "行业中性" if alt_neutral == "industry" else "不中性化"
        data_handle = panel.data
        entry_id = row["id"] if (row is not None and not override_fields) else None
    else:
        try:
            import ashare.data as ashare_data
            from ashare.paths import data_root

            data_handle = ashare_data.open(data_root())
        except Exception:
            data_handle = None

    title = (
        args.title.strip()
        if args.title
        else (
            row["name"]
            if row is not None and row.get("name")
            else suggested_name(expression)
        )
    )
    payload = build_factor_payload(
        title=title,
        expression=expression,
        summary=summary,
        arrays=arrays,
        settings=config,
        data=data_handle,
        entry_id=entry_id,
        rewrites=rewrites,
        compare_summary=compare_summary,
        compare_arrays=compare_arrays,
        compare_label=compare_label,
    )
    html_text = render_factor_html(payload)
    png_bytes = None if args.no_png else render_factor_png(payload)

    html_out: str | None = None
    png_out: str | None = None
    report_id: str | None = None
    viewer_url: str | None = None

    if not args.no_register:
        saved = save_report(
            kind="factor",
            title=title,
            subtitle=f"{payload['meta']['settings']['universe']} · {payload['meta']['settings']['neutralize_label']}",
            html=html_text,
            png_bytes=png_bytes,
            data={
                "meta": payload["meta"],
                "metrics": payload["metrics"],
                "alerts": payload["alerts"],
                "yearly": payload["yearly"],
                "deciles": payload["deciles"],
            },
            metrics={
                "sharpe": payload["metrics"]["is"].get("sharpe"),
                "validation_sharpe": payload["metrics"]["validation"].get("sharpe"),
                "return": payload["metrics"]["is"].get("return"),
                "maxdrawdown": payload["metrics"]["is"].get("maxdrawdown"),
                "turnover": payload["metrics"]["is"].get("turnover"),
                "margin": payload["metrics"]["is"].get("margin"),
                "ic": payload["metrics"]["is"].get("ic"),
            },
            alerts=payload["alerts"],
            expression=expression,
            entries=[entry_id] if entry_id else [],
        )
        report_id = saved["id"]
        html_out = saved["html_path"]
        png_out = saved["png_path"]
        viewer_url = saved["viewer_url"]

    if args.html:
        target = Path(args.html)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(html_text, encoding="utf-8")
        html_out = str(target)
    if args.png and png_bytes is not None:
        target = Path(args.png)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(png_bytes)
        png_out = str(target)

    return {
        "id": report_id,
        "kind": "factor",
        "title": title,
        "expression": expression,
        "entry": entry_id,
        "settings": payload["meta"]["settings"],
        "metrics": payload["metrics"],
        "alerts": payload["alerts"],
        "html": html_out,
        "png": png_out,
        "viewer_url": viewer_url,
    }


def compare(args):
    from ashare.platform.compare import MAX_ITEMS, _parse_ids
    from ashare.platform.compare import compare as platform_compare
    from ashare.report.factor import (
        build_compare_payload,
        render_compare_html,
        render_compare_png,
    )
    from ashare.report.hub import save_report

    from .library import find_entry

    if len(args.entries) < 2:
        raise CLIError("对比报告至少需要 2 个因子条目")
    if len(args.entries) > MAX_ITEMS:
        raise CLIError(f"对比报告最多支持 {MAX_ITEMS} 个因子条目")

    with store() as database:
        resolved = [find_entry(database, value) for value in args.entries]
        ids = _parse_ids(",".join(row["id"] for row in resolved))
        raw = platform_compare(database, ids, validation=bool(args.validation))

    daily_series = {
        key: np.frombuffer(base64.b64decode(v["data"]), dtype="<f4")
        .reshape(v["shape"])
        .tolist()
        for key, v in raw["series"].items()
    }
    payload = build_compare_payload(
        items=raw["items"],
        dates=raw["dates"],
        daily_series=daily_series,
        correlation=raw["correlation"],
        include_validation=bool(args.validation),
        title=args.title.strip() if args.title else None,
    )
    html_text = render_compare_html(payload)
    png_bytes = None if args.no_png else render_compare_png(payload)

    html_out: str | None = None
    png_out: str | None = None
    report_id: str | None = None
    viewer_url: str | None = None

    if not args.no_register:
        saved = save_report(
            kind="compare",
            title=payload["meta"]["title"],
            subtitle=f"{payload['meta']['count']} 个因子 · {'含验证期' if args.validation else '样本内对比'}",
            html=html_text,
            png_bytes=png_bytes,
            data={
                "meta": payload["meta"],
                "items": payload["items"],
                "blend": payload["blend"],
                "correlation": payload["correlation"],
                "high_corr_pairs": payload["high_corr_pairs"],
                "alerts": payload["alerts"],
            },
            metrics={
                "sharpe": payload["blend"].get("sharpe"),
                "return": payload["blend"].get("return"),
                "maxdrawdown": payload["blend"].get("maxdrawdown"),
                "avg_corr": payload["blend"].get("avg_pairwise_corr"),
                "count": payload["meta"]["count"],
            },
            alerts=payload["alerts"],
            entries=ids,
        )
        report_id = saved["id"]
        html_out = saved["html_path"]
        png_out = saved["png_path"]
        viewer_url = saved["viewer_url"]

    if args.html:
        target = Path(args.html)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(html_text, encoding="utf-8")
        html_out = str(target)
    if args.png and png_bytes is not None:
        target = Path(args.png)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(png_bytes)
        png_out = str(target)

    compact_items = [
        {
            "id": it["id"],
            "name": it["name"],
            "is_sharpe": (it.get("is") or {}).get("sharpe"),
            "is_return": (it.get("is") or {}).get("return"),
            "is_turnover": (it.get("is") or {}).get("turnover"),
            "is_margin": (it.get("is") or {}).get("margin"),
            **(
                {"validation_sharpe": (it.get("validation") or {}).get("sharpe")}
                if args.validation
                else {}
            ),
        }
        for it in payload["items"]
    ]
    return {
        "id": report_id,
        "kind": "compare",
        "title": payload["meta"]["title"],
        "count": len(compact_items),
        "validation": bool(args.validation),
        "items": compact_items,
        "blend": payload["blend"],
        "high_corr_pairs": payload["high_corr_pairs"],
        "alerts": payload["alerts"],
        "html": html_out,
        "png": png_out,
        "viewer_url": viewer_url,
    }


def list_reports(args):
    from ashare.report.hub import list_reports as hub_list

    return hub_list(
        kind=args.kind,
        query=args.query or "",
        limit=args.limit,
    )


def paper_report(args):
    from ashare.paths import dataset_dir

    root = Path(args.directory) if args.directory else dataset_dir("paper")
    return json.loads((root / "latest.json").read_text(encoding="utf-8"))
