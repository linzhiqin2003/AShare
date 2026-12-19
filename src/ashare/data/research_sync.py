"""可选研究源采集。行情日历只读，写入独立的研究库。"""

import asyncio
from datetime import date, timedelta

import polars as pl

from ashare.paths import dataset_dir

from .catalog import FINANCIAL, FLOW_COLUMNS, REPORT_SOURCES, REPORT_TYPES, STATEMENTS
from .sources import Tushare
from .store import Store
from .sync import compact, sync

SOURCES = ("moneyflow", *FINANCIAL)
QUARTERS = ("0331", "0630", "0930", "1231")


def research_root(root):
    return dataset_dir("research", root=root) / "stock_fields"


def check_partition(name, partition, table):
    """入库前检查请求范围与关键约束，异常响应不能替换上一版。"""
    if not len(table):
        if name == "moneyflow":
            raise ValueError(f"{name}/{partition} 资金流返回空表")
        return  # 未来预告或无更正的季度允许首个版本为空。
    day = "trade_date" if name == "moneyflow" else "end_date"
    required = {"ts_code", day}
    if name == "moneyflow":
        required.update(FLOW_COLUMNS)
    else:
        required.add("ann_date")
    if name in REPORT_SOURCES:
        required.update(("report_type", "comp_type"))
    missing = required.difference(table.columns)
    if missing:
        raise ValueError(f"{name}/{partition} 缺少必需列 {sorted(missing)}")
    if (
        table["ts_code"].null_count()
        or not table["ts_code"].cast(pl.String).str.strip_chars().ne("").all()
    ):
        raise ValueError(f"{name}/{partition} 证券代码为空")
    if table[day].null_count() or not table[day].cast(pl.String).eq(partition).all():
        raise ValueError(f"{name}/{partition} 分区日期错位")
    if name in REPORT_SOURCES:
        kind = REPORT_SOURCES[name][1]
        if (
            table["report_type"].null_count()
            or not table["report_type"].cast(pl.String).eq(kind).all()
        ):
            raise ValueError(f"{name}/{partition} 报表类型与请求不符")
    if name == "moneyflow":
        if table["ts_code"].n_unique() != len(table):
            raise ValueError(f"moneyflow/{partition} 出现重复证券")
        for col in FLOW_COLUMNS:
            data = table[col].cast(pl.Float64)
            if not data.is_finite().fill_null(True).all() or (
                not col.startswith("net_") and (data < 0).any()
            ):
                raise ValueError(f"moneyflow/{partition} {col} 非法金额或成交量")
        if not any(
            table[c].count()
            for c in FLOW_COLUMNS
            if c.endswith("_amount") and not c.startswith("net_")
        ):
            raise ValueError(f"moneyflow/{partition} 买卖金额全部缺失")


def quarter_end(day, offset=0):
    """不晚于给定日期的最近季末，按季度偏移。"""
    year, suffix = int(day[:4]), day[4:]
    number = 4 * year + sum(x <= suffix for x in QUARTERS) - 1 + offset
    return f"{number // 4:04d}{QUARTERS[number % 4]}"


def day_string(value):
    return date.fromisoformat(compact(value)).strftime("%Y%m%d")


async def sync_research(
    source,
    store,
    *,
    dates,
    end,
    start=None,
    names=SOURCES,
    report_types=("1", "4", "5"),
    quarters=8,
    workers=6,
    force=False,
    refresh=True,
):
    """报告起点取报告期末。未给起点时，资金流回看 61 日、财报覆盖最近若干季。"""
    end = day_string(end)
    start = day_string(start) if start is not None else None
    if start is not None and start > end:
        raise ValueError("start 必须不晚于 end")
    if quarters < 1 or workers < 1:
        raise ValueError("quarters 和 workers 必须为正")
    if not names or set(names) - set(SOURCES):
        raise ValueError("研究源名称无效")
    if not report_types or set(report_types) - REPORT_TYPES.keys():
        raise ValueError("财报类型只允许 1、4、5")
    refresh_from = quarter_end(end, 1 - quarters)
    first = start or refresh_from
    selected = list(dict.fromkeys(names))
    result = []
    options = dict(
        force=force,
        refresh=refresh,
        workers=workers,
        calendar=dates,
        refresh_reports_from=refresh_from,
    )
    if "moneyflow" in selected:
        begin = start or (date.fromisoformat(end) - timedelta(days=61)).strftime(
            "%Y%m%d"
        )
        if not len(dates) or end > dates[-1] or end < dates[0]:
            raise ValueError("资金流区间超出已发布行情日历，请先同步行情并构建面板")
        if start is not None and max(begin, "20100101") < dates[0]:
            raise ValueError("资金流起点早于已发布行情日历，请先同步行情并构建面板")
        begin = max(begin, str(dates[0]))
        result.extend(await sync(source, store, begin, end, ["moneyflow"], **options))
    closed = []
    for name in selected:
        if name in STATEMENTS:
            closed.extend(name + REPORT_TYPES[k] for k in report_types)
        elif name in ("fina_indicator", "express"):
            closed.append(name)
    if closed:
        result.extend(await sync(source, store, first, end, closed, **options))
    if "forecast" in selected:
        # 预告可以在所属报告期结束以前披露；前瞻四季，后续使用时仍以披露日为准。
        result.extend(
            await sync(
                source, store, first, quarter_end(end, 4), ["forecast"], **options
            )
        )
    return result


def add_parser(commands):
    p = commands.add_parser(
        "sync-research", help="独立同步 A 股资金流及有版本的财报，不写行情库"
    )
    p.add_argument(
        "--start", help="资金流起始交易区间或财报起始报告期（历史计算另留预热期）"
    )
    p.add_argument("--end", help="默认最近一个已发布行情交易日")
    p.add_argument("--datasets", nargs="+", choices=SOURCES, default=SOURCES)
    p.add_argument(
        "--quarters", type=int, default=8, help="最近需要刷新及默认枚举的报告期数"
    )
    p.add_argument(
        "--report-types", nargs="+", choices=REPORT_TYPES, default=tuple(REPORT_TYPES)
    )
    p.add_argument("--rate", type=float, default=120)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--budget", type=int, default=3000)
    p.add_argument("--force", action="store_true")
    p.add_argument("--no-refresh", action="store_true")


def run(args):
    from .reader import Data

    primary = Data(args.root)
    dates = primary.panel([]).dates.tolist()
    dest = Store(research_root(args.root))
    if args.workers < 1 or args.rate <= 0 or args.budget < 1:
        raise ValueError("workers、rate、budget 必须为正数")

    async def collect():
        async with Tushare(
            rate=args.rate,
            concurrency=args.workers,
            budget=args.budget,
            state_path=dest.root / "account.json",
        ) as source:
            rows = await sync_research(
                source,
                dest,
                dates=dates,
                end=args.end or dates[-1],
                start=args.start,
                names=args.datasets,
                report_types=args.report_types,
                quarters=args.quarters,
                workers=args.workers,
                force=args.force,
                refresh=not args.no_refresh,
            )
            return dict(
                partitions=len(rows),
                rows=sum(row["rows"] for row in rows),
                calls=source.calls,
                datasets={
                    name: sum(
                        1
                        for e in dest.entries(name).values()
                        if e["status"] == "complete"
                    )
                    for name in sorted({r["dataset"] for r in rows})
                },
            )

    return asyncio.run(collect())
