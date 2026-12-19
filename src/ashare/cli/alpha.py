"""平台计算的 CLI 适配；不启动 Manager，不复刻平台计算逻辑。"""

import json
import sqlite3
import time
from pathlib import Path

from .core import CLIError, calculate, dumps, store
from .expressions import prepare


def check(args):
    variants, info = prepare(args.expression)
    return info | {
        "variants": [
            {
                "source": v.source,
                "digest": v.expression.digest,
                "fields": sorted(v.expression.fields),
                "lookback": v.expression.lookback,
            }
            for v in variants
        ]
    }


def settings(args, count=1):
    from ashare.platform.config import expand_settings

    selected = {
        "universe": args.universe.split(","),
        "group_neutralize": [
            None if n == "none" else n for n in args.neutralize.split(",")
        ],
        "rebalance": [int(v) for v in args.rebalance.split(",")],
        "decay": [int(v) for v in args.decay.split(",")],
        "weights_portfolio": args.weights_portfolio,
        "trade_at": args.trade_at,
    }
    return expand_settings(selected, count)


def panel_for(variants, full=False):
    from ashare.factor import groupbt
    from ashare.paths import data_root
    from ashare.platform.runner import PanelCache

    panel = PanelCache(str(data_root()))
    if full:
        # 保持 PanelCache 的别名、只读字段和诊断缓存；只放开其数据边界。
        meta = panel.data.panel([])
        panel.dates, panel.symbols = meta.dates, meta.symbols
        panel.end = str(meta.dates[-1])
    panel.ensure(set(groupbt.FIELDS).union(*(v.expression.fields for v in variants)))
    return panel


def run(args):
    from ashare.platform.analysis import evaluate_signal, run_variant
    from ashare.platform.language import suggested_name

    variants, info = prepare(args.expression)
    configs = settings(args, len(variants))
    if not args.weights_portfolio and any(int(d) > 1 for d in args.decay.split(",")):
        info["warnings"].append(
            "decay 仅作用于连续权重，需加 --weights-portfolio；当前分组回测忽略衰减。"
        )
    panel = panel_for(variants)
    name = args.name or suggested_name(variants[0].source)
    name = name.strip()
    if not name or len(name) > 120:
        raise CLIError("名称需要 1–120 个字符")
    chart_rows, items = [], []
    with store() as database:
        job, runs = (
            (None, [])
            if args.no_save
            else database.begin(
                "cli-" + args.job_id,
                name,
                [(v, c) for v in variants for c in configs],
                {"cli": 1},
            )
        )
        try:
            index = 0
            for variant in variants:
                signal = evaluate_signal(variant.expression, panel)
                for config in configs:
                    started = time.perf_counter()
                    summary, arrays = calculate(
                        run_variant, variant.expression, panel, config, signal=signal
                    )
                    elapsed = time.perf_counter() - started
                    row = runs[index] if runs else {"entry": None, "id": None}
                    index += 1
                    if runs:
                        database.save(
                            row["id"],
                            summary,
                            arrays,
                            elapsed,
                            panel.version_for(variant.expression),
                        )
                    items.append(
                        {
                            "entry": row["entry"],
                            "run": row["id"],
                            "settings": config,
                            "summary": summary,
                        }
                    )
                    if args.chart:
                        chart_rows.append((variant, config, summary, arrays))
                del signal
            if job:
                database.finish(job, "complete")
                for item in items:
                    item["summary"] = database.entry(item["entry"])["summary"]
        except BaseException:
            if job:
                database.finish(job, "failed")
            raise
    charts = []
    if args.chart:
        from .charts import alpha_chart

        for index, variant in enumerate(variants):
            rows = [r for r in chart_rows if r[0] == variant]
            base = configs[0]
            comparison = []
            for neutral in (None, "industry"):
                config = base | {"group_neutralize": neutral}
                match = next((r for r in rows if r[1] == config), None)
                if match:
                    comparison.append((config, match[2], match[3]))
                else:
                    summary, arrays = calculate(
                        run_variant, variant.expression, panel, config
                    )
                    comparison.append((config, summary, arrays))
            path = Path(args.chart)
            if len(variants) > 1:
                path = path.with_name(f"{path.stem}-{index + 1}{path.suffix}")
            alpha_chart(comparison, panel.data, path, name)
            charts.append(str(path))
    return info | {
        "job": args.job_id,
        "platform_job": job,
        "saved": not args.no_save,
        "items": items,
        "charts": charts,
        "priority": args.priority,
    }


def _test_schema(database):
    with database.connect() as db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS cli_test_views (expression_id TEXT PRIMARY KEY, source TEXT NOT NULL, entry TEXT, viewed REAL NOT NULL, origin TEXT NOT NULL, status TEXT NOT NULL, summary TEXT)"
        )


def import_views(database, path):
    _test_schema(database)
    records = [
        json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()
    ]
    prepared = []
    for row in records:
        source = row.get("expression") or row.get("source") or row.get("expr")
        if not isinstance(source, str):
            raise CLIError("查看记录缺少 expression/source/expr；未导入任何行")
        variants, _ = prepare(source)
        prepared.extend(variants)
    inserted = 0
    with database.connect() as db:
        for variant in prepared:
            inserted += db.execute(
                "INSERT OR IGNORE INTO cli_test_views VALUES (?,?,?,?,?,?,NULL)",
                (
                    variant.expression.digest,
                    variant.source,
                    None,
                    time.time(),
                    "import",
                    "viewed",
                ),
            ).rowcount
    return {
        "records": len(records),
        "imported": inserted,
        "duplicates": len(prepared) - inserted,
    }


def import_views_command(args):
    with store() as database:
        return import_views(database, args.path)


def reserve_test(database, variant, entry=None):
    _test_schema(database)
    try:
        with database.connect() as db:
            db.execute(
                "INSERT INTO cli_test_views VALUES (?,?,?,?,?,?,NULL)",
                (
                    variant.expression.digest,
                    variant.source,
                    entry,
                    time.time(),
                    "cli",
                    "reserved",
                ),
            )
    except sqlite3.IntegrityError:
        raise CLIError(
            "这个表达式的测试期已经查看或预约过，不能再次执行",
            3,
            "refused",
            "查看已有测试记录；不要通过更换别名、配置或数据版本重试",
        ) from None


def resolve(database, value):
    from .library import find_entry

    row = find_entry(database, value, optional=True)
    variants, info = prepare(row["source"] if row else value)
    if len(variants) != 1:
        raise CLIError("这里只接受一个表达式，不能扫描")
    return row, variants[0], info


def test(args):
    from ashare.factor import Evaluator, groupbt
    from ashare.factor.windows import TEST
    from ashare.paths import dataset_dir
    from ashare.platform.analysis import stats

    if not args.once:
        raise CLIError(
            "测试期只许一次，执行须显式加 --once",
            3,
            "refused",
            "最终选定后再运行 ashare alpha test ENTRY --once",
        )
    with store() as database:
        legacy = (
            Path(args.import_views)
            if args.import_views
            else dataset_dir("research") / "alpha_try/test_views.jsonl"
        )
        if args.import_views or legacy.exists():
            import_views(database, legacy)
        row, variant, info = resolve(database, args.entry)
        config = row["settings"] if row else settings(args)[0]
        _test_schema(database)
        with database.connect() as db:
            if db.execute(
                "SELECT 1 FROM cli_test_views WHERE expression_id=?",
                (variant.expression.digest,),
            ).fetchone():
                raise CLIError(
                    "这个表达式的测试期已经查看或预约过，不能再次执行",
                    3,
                    "refused",
                    "查看已有记录",
                )
        panel = panel_for([variant], full=True)
        if sum(panel.dates >= TEST[0]) < 2:
            raise CLIError("面板没有足够的测试期数据", 2, "data_unavailable")
        reserve_test(database, variant, row["id"] if row else None)
        try:
            alpha = Evaluator().evaluate(variant.expression, panel)
            options = {k: v for k, v in config.items() if k != "benchmark"} | {
                "sub_universes": False
            }
            result = calculate(groupbt.run, alpha, panel, **options, window=TEST)
            summary = stats(result)
            import numpy as np

            keep = np.asarray(result.dates) >= TEST[0]
            arrays = {
                "test.dates": np.asarray(result.dates)[keep],
                "test.groups": result.group_pnl[:, keep],
                **{f"test.pnl.{k}": v[keep] for k, v in result.pnl.items()},
            }
            destination = database.root / "test-series"
            destination.mkdir(exist_ok=True)
            with (destination / f"{variant.expression.digest}.npz").open(
                "wb"
            ) as stream:
                np.savez_compressed(stream, **arrays)
            with database.connect() as db:
                db.execute(
                    "UPDATE cli_test_views SET status='complete',summary=? WHERE expression_id=?",
                    (dumps(summary), variant.expression.digest),
                )
            return info | {
                "expression_id": variant.expression.digest,
                "entry": row["id"] if row else None,
                "window": TEST,
                "summary": summary,
            }
        except BaseException:
            with database.connect() as db:
                db.execute(
                    "UPDATE cli_test_views SET status='failed' WHERE expression_id=?",
                    (variant.expression.digest,),
                )
            raise


def corr(args):
    from ashare.platform.analysis import run_variant
    from ashare.platform.language import family_id

    with store() as database:
        row, variant, info = resolve(database, args.entry)
        if row:
            with database.open_series(row["latest"]) as arrays:
                if arrays is None:
                    raise CLIError("条目尚无已完成结果", 2, "data_unavailable")
                correlations = database.correlations(
                    row["id"], arrays["is.dates"], arrays["is.pnl.long_short"]
                )
        else:
            _, arrays = calculate(
                run_variant, variant.expression, panel_for([variant]), settings(args)[0]
            )
            correlations = database.correlations(
                "",
                arrays["is.dates"],
                arrays["is.pnl.long_short"],
                family=family_id(variant.expression),
            )
        return info | {"items": correlations}
