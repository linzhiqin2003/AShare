"""独立从公告、分部档案逐条重建营业收入，核对在市事件日、分级、集中度和对账标记。"""

import argparse
import json
import math
import re
from bisect import bisect_right
from collections import Counter, defaultdict
from datetime import date
from functools import lru_cache
from pathlib import Path

import polars as pl

import ashare.data as ad
from ashare.data.catalog import SYMBOL_ALIASES
from ashare.data.stock_fields import Published
from ashare.paths import dataset_dir


@lru_cache(maxsize=20000)
def _date(text):
    try:
        d = date.fromisoformat(text)
        return text if len(text) == 8 and d.strftime("%Y%m%d") == text else None
    except (TypeError, ValueError):
        return None


def _versions(revs):
    for i, v in enumerate(revs):
        if v.rows:
            yield (
                v.path,
                v.day if i else None,
                revs[i + 1].day if i + 1 < len(revs) else None,
            )


def _filings(codes, period, revs):
    first = {}
    for path, lower, upper in _versions(revs):
        for s, form, p, ann, actual, sales in pl.read_parquet(
            path,
            columns=[
                "ts_code",
                "report_type",
                "end_date",
                "ann_date",
                "f_ann_date",
                "revenue",
            ],
        ).iter_rows():
            if (
                p != period
                or str(form) != "1"
                or not _date(ann)
                or (actual and not _date(actual))
            ):
                continue
            filing = max(ann, actual or ann)
            if (
                filing < period
                or (lower and filing < lower)
                or (upper and filing >= upper)
            ):
                continue
            key = codes.get(s, s)
            if key not in first or first[key][0] > filing:
                first[key] = filing, set()
            if first[key][0] == filing and sales is not None and math.isfinite(sales):
                first[key][1].add(sales)
    return first


def _events(data, group, axes):
    arch = data._research
    codes = {a["old"]: a["new"] for a in SYMBOL_ALIASES} | arch.bse_aliases
    dates = list(axes.dates)
    col = {s: i for i, s in enumerate(axes.symbols)}
    income = arch.versions("income_wide")
    result = {}
    for p, revs in arch.versions(group).items():
        if p not in income or not any(v.rows for v in revs):
            continue
        filings = _filings(codes, p, income[p])
        batches = defaultdict(set)
        for path, lower, upper in _versions(revs):
            for symbol, currency, name, sales, profit, cost in pl.read_parquet(
                path,
                columns=[
                    "ts_code",
                    "curr_type",
                    "bz_item",
                    "bz_sales",
                    "bz_profit",
                    "bz_cost",
                ],
            ).iter_rows():
                symbol = codes.get(symbol, symbol)
                if (
                    symbol not in col
                    or symbol not in filings
                    or currency not in ("CNY", "RMB", "人民币")
                ):
                    continue
                ann, _ = filings[symbol]
                i = bisect_right(dates, ann)
                if not 0 < i < len(dates) or not axes["is_listed"][i, col[symbol]]:
                    continue
                day = dates[i]
                if (lower and lower >= day) or (upper and upper < day):
                    continue
                batches[day, symbol].add((name, sales, profit, cost))
        for key, rows in batches.items():
            if key in result and result[key][0] > p:
                continue
            _, sales = filings[key[1]]
            result[key] = (
                p,
                next(iter(sales)) if len(sales) == 1 else None,
                _aggregate(group, rows),
            )
    return result


def _aggregate(group, rows):
    header = {
        "business_p": "产品",
        "business_i": "行业",
        "business_d": "地区",
        "business_s": "销售渠道",
    }[group]
    raw, net, pos = [], [], []
    children = adjustments = 0

    def norm(n):
        return re.sub(r"\s*[:：]\s*", ":", (n or "").strip())

    names = {norm(r[0]) for r in rows} - {header, ""}
    for item, sales, _, _ in rows:
        name = norm(item)
        known = sales is not None and math.isfinite(sales)
        if known:
            raw.append(sales)
        if name == header:
            continue
        parts = name.split(":")
        if any(":".join(parts[:i]) in names for i in range(1, len(parts))):
            children += 1
            continue
        if known:
            net.append(sales)
        if (
            name == "合计特别调整"
            or name.startswith("减:")
            or any(k in name for k in ["抵销", "抵消", "抵减"])
        ):
            adjustments += 1
        elif known and sales > 0:
            pos.append(sales)
    positive = math.fsum(pos)
    return (
        math.fsum(raw) if raw else None,
        math.fsum(net) if net else None,
        math.fsum((x / positive) ** 2 for x in pos) if pos else None,
        children,
        adjustments,
    )


def _compare(group, frame, expected):
    prefix = "segment_" + group[-1] + "_"
    total = Counter()
    rows = frame.select(
        "trade_date",
        "ts_code",
        *[prefix + k for k in ("sales", "hhi", "reconciled", "sales_gap")],
    )
    for d, s, sales, hhi, ok, gap in rows.iter_rows():
        if (d, s) not in expected:
            raise ValueError(f"{group} {d} 出现重复或不应披露的事件")
        _, revenue, (raw, net, concentration, nested, adjustments) = expected.pop(
            (d, s)
        )
        total.update(events=1, nested=nested, adjustments=adjustments)
        target = delta = None
        if net is not None and revenue:
            total["comparable"] += 1
            target = abs(net - revenue) <= abs(revenue) * 0.05
            delta = net / revenue - 1
            total["pass"] += int(target)
            total["naive_pass"] += int(abs(raw - revenue) <= abs(revenue) * 0.05)
        for field, actual, ref in [
            ("sales", sales, net),
            ("hhi", hhi, concentration),
            ("reconciled", ok, target),
            ("sales_gap", gap, delta),
        ]:
            if actual is None and ref is None:
                continue
            if (
                actual is None
                or ref is None
                or not math.isclose(
                    actual,
                    ref,
                    rel_tol=1e-12,
                    abs_tol=1e-4 if field == "sales" else 1e-12,
                )
            ):
                raise ValueError(f"{group} {d} {field} 独立复算不一致")
    return total


def verify(data, release):
    axes = data.panel(["is_listed"], include_actions=False)
    result = {}
    for code in "pids":
        group = "business_" + code
        expected = _events(data, group, axes)
        years = {}
        total = Counter()
        for year in sorted({d[:4] for d in axes.dates}):
            frame = pl.read_parquet(release.file(f"equity/{group}/{year}.parquet"))
            years[year] = _compare(group, frame, expected)
            total.update(years[year])
        if expected:
            raise ValueError(f"{group} 遗漏 {len(expected)} 个在市事件")
        result[group] = dict(years=years, total=total)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--fields-root", type=Path)
    args = parser.parse_args()
    data = ad.open(args.root, stock_fields="raw")
    release = Published(
        dataset_dir("cn", root=args.fields_root or args.root) / "stock_fields",
        data._meta,
    )
    release.require()
    print(
        json.dumps(
            dict(version=release.version, checks=verify(data, release)), allow_nan=False
        )
    )


if __name__ == "__main__":
    main()
