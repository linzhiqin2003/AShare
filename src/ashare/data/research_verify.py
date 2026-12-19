"""研究字段独立验收。按年读资金流，报告只写汇总，错误不会进入行情日更基线。"""

import hashlib
from collections import Counter, defaultdict

import numpy as np
import polars as pl

from .catalog import REPORT_TYPES, STATEMENTS
from .moneyflow import FLOW_DIFF, FLOW_HELP, FLOW_RAW, MAIN, TOTALS
from .pit_fields import PIT_FIELDS, RATIOS
from .reader import Data
from .research_archive import check_policy
from .research_sync import QUARTERS, SOURCES, day_string, research_root
from .store import atomic_json, atomic_text

MEMBERS = ("member_csi300", "member_csi500", "member_csi1000")
ANCHORS = {
    "income": "fin_revenue_ttm",
    "cashflow": "fin_operating_cf_ttm",
    "balancesheet": "fin_assets",
    "fina_indicator": "fi_roe",
    "forecast": "forecast_profit_low",
    "express": "express_revenue",
}


def _fraction(n, d):
    return round(n / d, 8) if d else None


def _inventory(archive, name, days):
    groups = {
        k: v for k, v in archive.versions(name).items() if days is None or k in days
    }
    corrupt = []
    revisions = 0
    for part, versions in groups.items():
        revisions += len(versions)
        for rev in versions:
            if (
                not rev.path.is_file()
                or hashlib.sha256(rev.path.read_bytes()).hexdigest() != rev.file_hash
            ):
                corrupt.append(part)
    latest = [
        e
        for e in archive.extra.entries(name).values()
        if days is None or e["partition"] in days
    ]
    return dict(
        partitions=len(groups),
        revisions=revisions,
        first=min(groups, default=None),
        last=max(groups, default=None),
        nonempty=sum(x[-1].rows > 0 for x in groups.values()),
        corrupt=sorted(set(corrupt)),
        confirmed={
            e["partition"]: e.get("confirmation_reason")
            for e in latest
            if e.get("quality_state") == "confirmed"
        },
        incomplete=sorted(r["partition"] for r in latest if r["status"] != "complete"),
        refresh_errors=sorted(r["partition"] for r in latest if r.get("refresh_error")),
    )


def _members(p):
    return np.logical_or.reduce([p[k] for k in MEMBERS]) & p["is_listed"]


def _count_flow_fields(data, counts, top, comparable, passed):
    """只统计沪深口径，分别查每列有值率和加对账条件后的有效样本。"""
    available = {k: np.isfinite(data[k].to_numpy()) for k in FLOW_RAW}
    for key, (buy, sell) in FLOW_DIFF.items():
        available[key] = available[buy] & available[sell]
    available["mf_net_main_amount"] = available[MAIN[0]] & available[MAIN[1]]
    available["mf_reconciled"] = comparable
    supported = (data["exchange"] != "BJ").to_numpy()
    domain = top & supported
    for key, valid in available.items():
        counts[key, "all"] += int((valid & supported).sum())
        counts[key, "top"] += int((valid & domain).sum())
        counts[key, "checked"] += int((valid & domain & passed).sum())


def _flow_statistics(yearly):
    counts = Counter()
    for year in yearly.values():
        counts.update(year)
    return {
        key: dict(
            top_valid=counts[key, "top"],
            top_total=counts["top_quoted"],
            top_coverage=_fraction(counts[key, "top"], counts["top_quoted"]),
            top_checked=_fraction(counts[key, "checked"], counts["top_quoted"]),
            yearly_top_coverage={
                y: _fraction(c[key, "top"], c["top_quoted"]) for y, c in yearly.items()
            },
            yearly_top_checked={
                y: _fraction(c[key, "checked"], c["top_quoted"])
                for y, c in yearly.items()
            },
            all_valid=counts[key, "all"],
            all_quoted=counts["quoted"],
            all_coverage=_fraction(counts[key, "all"], counts["quoted"]),
        )
        for key in FLOW_HELP
    }


def _flow_year(ds, first, last, policy, all_fields):
    p = ds.panel(
        ["amount", "volume", "is_listed", "has_quote", *MEMBERS], start=first, end=last
    )
    traded = p["is_listed"] & p["has_quote"] & (p["amount"] > 0)
    pool = _members(p)
    stats = Counter()
    markets = defaultdict(Counter)
    ratios = defaultdict(list)
    gaps = defaultdict(dict)
    counts = Counter()
    exchanges = np.array([s.rsplit(".", 1)[-1] for s in p.symbols])
    # 分块控制长表、坐标连接和金额四档加总的临时内存。
    for i in range(0, len(p.dates), 64):
        sl = slice(i, i + 64)
        rows, cols = np.nonzero(traded[sl])
        stats["quoted"] += len(rows)
        stats["top_quoted"] += int(pool[sl][rows, cols].sum())
        exchanges_block = exchanges[cols]
        for exchange in np.unique(exchanges_block):
            chosen = exchanges_block == exchange
            markets[str(exchange)]["quoted"] += int(chosen.sum())
            markets[str(exchange)]["top_quoted"] += int(
                pool[sl][rows, cols][chosen].sum()
            )
        quotes = pl.DataFrame(
            {
                "symbol": p.symbols[cols],
                "date": p.dates[sl][rows],
                "top": pool[sl][rows, cols],
                "amount": p["amount"][sl][rows, cols].astype(float),
                "volume": p["volume"][sl][rows, cols].astype(float),
                "exchange": exchanges_block,
            }
        )
        f = ds.table(
            "moneyflow",
            start=str(p.dates[sl][0]),
            end=str(p.dates[sl][-1]),
            policy=policy,
        ).collect()
        stats["source_rows"] += f.height
        valid = quotes.join(f, on=["date", "symbol"], validate="1:1")
        membership = valid["top"].to_numpy()
        exchange_masks = {
            code: (valid["exchange"] == code).to_numpy() for code in markets
        }
        for code, chosen in exchange_masks.items():
            markets[code]["matched"] += int(chosen.sum())
            markets[code]["top_matched"] += int((chosen & membership).sum())
            if code in ("SH", "SZ") and policy == "disclosed":
                # 有分区但某一市场全部缺失时，普通的缺交易日检查发现不了。
                days, sizes = np.unique(
                    p.dates[sl][rows][exchanges_block == code], return_counts=True
                )
                seen = set(valid["date"].filter(pl.Series(chosen)).to_list())
                for day, size in zip(days, sizes, strict=True):
                    if day not in seen:
                        gaps[code][str(day)] = int(size)
        stats["matched"] += len(valid)
        stats["top_matched"] += int(valid["top"].sum())
        stats["net_present"] += int(valid["mf_net_amount"].count())
        stats["top_net_present"] += int(
            (valid["top"] & valid["mf_net_amount"].is_not_null()).sum()
        )
        for metric in ("amount", "volume"):
            expected = valid[metric].to_numpy()
            ok = np.isfinite(expected) & (expected > 0)
            bad = np.zeros(len(expected), bool)
            for side, fields in TOTALS.items():
                cols = [k.replace("_amount", "_" + metric) for k in fields]
                actual = (
                    valid.select(pl.sum_horizontal(cols, ignore_nulls=False))
                    .to_series()
                    .to_numpy()
                )
                finite = np.isfinite(actual)
                if metric == "amount":
                    ratios[side].append(actual[finite] / expected[finite])
                ok &= finite
                off = finite & (abs(actual - expected) > 0.01 * expected)
                bad |= off
                stats[f"{metric}_{side}_off"] += int(off.sum())
            stats[metric + "_comparable"] += int(ok.sum())
            if all_fields and metric == "amount":
                _count_flow_fields(valid, counts, membership, ok, ok & ~bad)
            stats[metric + "_off"] += int((bad & ok).sum())
            stats["top_" + metric + "_comparable"] += int(
                (ok & valid["top"].to_numpy()).sum()
            )
            stats["top_" + metric + "_off"] += int(
                (bad & ok & valid["top"].to_numpy()).sum()
            )
            for code, chosen in exchange_masks.items():
                for key, mask in (
                    ("", chosen & ok),
                    ("top_", chosen & ok & membership),
                ):
                    markets[code][key + metric + "_comparable"] += int(mask.sum())
                    markets[code][key + metric + "_off"] += int((mask & bad).sum())
    quantiles = {}
    for side, pieces in ratios.items():
        values = np.concatenate(pieces)
        if values.size:
            levels = [1, 5, 50, 95, 99]
            quantiles[side] = {
                f"p{p}": round(float(x), 8)
                for p, x in zip(levels, np.percentile(values, levels), strict=True)
            }
    for code, market in markets.items():
        if code != "BJ":
            counts["quoted"] += market["quoted"]
            counts["top_quoted"] += market["top_quoted"]
    return stats, markets, quantiles, gaps, counts


def _metrics(s):
    return dict(
        **s,
        coverage=_fraction(s["matched"], s["quoted"]),
        top_coverage=_fraction(s["top_matched"], s["top_quoted"]),
        top_reconciled_coverage=_fraction(
            s["top_amount_comparable"] - s["top_amount_off"], s["top_quoted"]
        ),
        top_amount_within_1pct=_fraction(
            s["top_amount_comparable"] - s["top_amount_off"], s["top_amount_comparable"]
        ),
        amount_within_1pct=_fraction(
            s["amount_comparable"] - s["amount_off"], s["amount_comparable"]
        ),
        volume_within_1pct=_fraction(
            s["volume_comparable"] - s["volume_off"], s["volume_comparable"]
        ),
    )


def _financial_fields(sources, all_fields):
    if not all_fields:
        return [ANCHORS[s] for s in sources]
    keys = [k for k, spec in PIT_FIELDS.items() if spec.source in sources]
    return keys + [
        k for k, deps in RATIOS.items() if all(col in keys for col in deps[:3] if col)
    ]


def _financial_statistics(p, keys, warnings):
    pool = _members(p)
    listed = int(p["is_listed"].sum())
    count = int(pool.sum())
    years, starts = np.unique(p.dates.astype("U4"), return_index=True)
    totals = np.add.reduceat(pool.sum(axis=1), starts)
    stats = {}
    for k in keys:
        finite = np.isfinite(p[k])
        by_day = np.count_nonzero(finite & pool, axis=1)
        n = int(by_day.sum())
        yearly = np.add.reduceat(by_day, starts)
        valid = int(finite.sum())
        stats[k] = dict(
            top_valid=n,
            top_total=count,
            top_coverage=_fraction(n, count),
            yearly_top_coverage={
                str(y): _fraction(int(num), int(den))
                for y, num, den in zip(years, yearly, totals, strict=True)
            },
            all_valid=valid,
            all_listed=listed,
            all_coverage=_fraction(valid, listed),
        )
        if not valid:
            warnings.append(k + "_empty")
    return stats


def verify_research(
    ds, *, start=None, end=None, names=SOURCES, policy="disclosed", all_fields=False
):
    """校验物理修订、请求区间内交易日覆盖、单位和已登记财务字段。"""
    check_policy(policy)
    if not names or set(names) - set(SOURCES):
        raise ValueError("研究源名称无效")
    names = list(dict.fromkeys(names))
    d = ds.panel([]).dates
    first = day_string(start) if start else max("20160101", str(d[0]))
    last = day_string(end) if end else str(d[-1])
    days = ds.panel([], start=first, end=last).dates.tolist()
    if not days:
        raise ValueError("区间内没有交易日")
    quarters = {
        f"{year}{q}"
        for year in range(int(first[:4]), int(last[:4]) + 1)
        for q in QUARTERS
        if first <= f"{year}{q}" <= last
    }
    inventory = {}
    failed = []
    warnings = []
    for name in names:
        for suffix in REPORT_TYPES.values() if name in STATEMENTS else [""]:
            key = name + suffix
            record = inventory[key] = _inventory(
                ds._research, key, set(days) if name == "moneyflow" else None
            )
            if name != "moneyflow":
                missing = sorted(quarters - ds._research.versions(key).keys())
                record["missing_quarters"] = missing
                if missing:
                    warnings.append(key + "_missing_quarters")
            if (
                record["corrupt"]
                or record["incomplete"]
                or (not suffix and not record["partitions"])
            ):
                failed.append(key)
            if record["refresh_errors"] or suffix and not record["partitions"]:
                warnings.append(key)
    summary = dict(
        start=days[0],
        end=days[-1],
        trading_days=len(days),
        policy=policy,
        all_fields=all_fields,
        version=ds._research.version(ds.version, policy, 270, {}),
        files=inventory,
        errors=failed,
        warnings=warnings,
    )
    if "moneyflow" in names:
        dates = [x for x in days if x >= "20100101"]
        missing = sorted(set(dates) - ds._research.versions("moneyflow").keys())
        summary["missing_days"] = missing
        if missing:
            failed.append("moneyflow_calendar")
        if "moneyflow" not in failed:
            total = Counter()
            by_year = {}
            markets = defaultdict(Counter)
            market_gaps = defaultdict(dict)
            yearly_counts = {}
            for year in sorted({day[:4] for day in dates}):
                block = [day for day in dates if day.startswith(year)]
                stats, by_market, ratios, gaps, counts = _flow_year(
                    ds, block[0], block[-1], policy, all_fields
                )
                yearly_counts[year] = counts
                for code, dates_missing in gaps.items():
                    market_gaps[code].update(dates_missing)
                by_year[year] = _metrics(stats) | {
                    "by_exchange": {k: _metrics(v) for k, v in by_market.items()},
                    "amount_ratio": ratios,
                }
                for code, values in by_market.items():
                    markets[code].update(values)
                total.update(stats)
            supported = Counter()
            for code, counters in markets.items():
                if code != "BJ":
                    supported.update(counters)
            summary["moneyflow"] = dict(
                yearly=by_year,
                by_exchange={k: _metrics(v) for k, v in markets.items()},
                panel_markets=_metrics(supported),
                market_day_gaps=dict(market_gaps),
                total=_metrics(total),
            )
            if market_gaps:
                warnings.append("moneyflow_exchange_gaps")
            if all_fields:
                summary["flow_fields"] = _flow_statistics(yearly_counts)
            if not total["matched"] or not total["amount_comparable"]:
                if policy == "observed" and not total["source_rows"]:
                    warnings.append("moneyflow_not_observed")
                else:
                    failed.append("moneyflow_matched")
            if (
                total["amount_off"]
                or total["volume_off"]
                or total["matched"] < total["quoted"]
                or total["amount_comparable"] < total["matched"]
                or total["net_present"] < total["matched"]
            ):
                warnings.append("moneyflow_reconciliation")
    sources = [
        s
        for s in names
        if s in ANCHORS
        and s not in failed
        and not any(k.startswith(s + "_") for k in failed)
    ]
    fields = _financial_fields(sources, all_fields)
    if fields:
        p = ds.panel(
            [*fields, *MEMBERS, "is_listed"],
            start=first,
            end=last,
            policy=policy,
        )
        summary["financial"] = _financial_statistics(p, fields, warnings)
    summary["status"] = "fail" if failed else "review" if warnings else "pass"
    return summary


def add_parser(commands):
    p = commands.add_parser(
        "verify-research", help="单独核对财报修订、资金流覆盖和成交对账"
    )
    p.add_argument("--start")
    p.add_argument("--end")
    p.add_argument("--datasets", nargs="+", choices=SOURCES, default=SOURCES)
    p.add_argument("--policy", choices=("observed", "disclosed"), default="disclosed")
    p.add_argument(
        "--all-fields",
        action="store_true",
        help="输出逐年字段覆盖 CSV，检查所选来源全部预置字段",
    )


def _catalog_csv(ds, result):
    """供研究者直接筛选，库中只写汇总，日期列用小数比例。"""
    rows = []
    for key, s in (result.get("financial", {}) | result.get("flow_fields", {})).items():
        meta = ds.field(key)
        flow = key in FLOW_HELP
        rows.append(
            {
                "字段": key,
                "说明": meta["description"],
                "单位": meta["unit"],
                "源表": meta.get("table", "派生"),
                "源列或依赖": meta.get("column") or " / ".join(meta["dependencies"]),
                "最早可用": meta["known_at"],
                "TOP1800分母": "沪深有成交" if flow else "在市",
                "有值股票日": s["top_valid"],
                "样本股票日": s["top_total"],
                "覆盖率": s["top_coverage"],
                "通过对账且有值的比例": s.get("top_checked"),
                **s["yearly_top_coverage"],
                **{f"{y}对账后": x for y, x in s.get("yearly_top_checked", {}).items()},
                "起始交易日": result["start"],
                "结束交易日": result["end"],
                "时点策略": result["policy"],
                "版本": result["version"],
            }
        )
    if rows:
        return pl.DataFrame(rows, infer_schema_length=None).write_csv(include_bom=True)


def run(args):
    ds = Data(args.root, stock_fields="raw")
    result = verify_research(
        ds,
        start=args.start,
        end=args.end,
        names=args.datasets,
        policy=args.policy,
        all_fields=args.all_fields,
    )
    folder = research_root(args.root) / "reports"
    tag = "_".join(sorted(set(args.datasets)))
    if args.all_fields:
        tag += "_all"
    path = folder / f"{tag}_{result['start']}_{result['end']}_{args.policy}.json"
    csv = _catalog_csv(ds, result) if args.all_fields else None
    catalog = path.with_suffix(".csv") if csv else None
    if catalog:
        atomic_text(catalog, csv)
    atomic_json(path, result)
    return {
        k: v
        for k, v in result.items()
        if k not in ("files", "moneyflow", "missing_days", "financial", "flow_fields")
    } | {
        "report": str(path),
        "catalog": str(catalog) if catalog else None,
        "financial_coverage": {
            k: v["top_coverage"] for k, v in result.get("financial", {}).items()
        },
        "missing_days": len(result.get("missing_days", [])),
        "moneyflow": result.get("moneyflow", {}).get("total"),
    }
