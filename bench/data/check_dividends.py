"""逐行重建分红各阶段的在市股票日，独立核对方案、实施公告与基准股本。"""

import argparse
import json
import math
from bisect import bisect_right
from collections import Counter, defaultdict
from datetime import date
from functools import lru_cache
from pathlib import Path

import polars as pl

import ashare.data as ad
from ashare.data.catalog import SYMBOL_ALIASES
from ashare.data.equity_read import BSE_PILOT
from ashare.data.stock_fields import Published
from ashare.paths import dataset_dir

GROUPS = {
    "dividend_plan": "div_plan_",
    "dividend_draft": "div_draft_",
    "dividend_preview": "div_preview_",
    "dividend_full": "div_notice_",
    "dividend_basis": "div_basis_",
}
PAYMENTS = {
    "shares": "stk_div",
    "stock": "stk_bo_rate",
    "capitalization": "stk_co_rate",
    "cash_before": "cash_div_tax",
    "cash_after": "cash_div",
}
DATES = {
    "record": "record_date",
    "pay": "pay_date",
    "ex": "ex_date",
    "stock": "div_listdate",
}


@lru_cache(maxsize=50000)
def _date(raw):
    try:
        s = raw.strip()
        d = date.fromisoformat(s)
        return s if len(s) == 8 and d.strftime("%Y%m%d") == s else None
    except (TypeError, AttributeError, ValueError):
        return None


def _signal_days(row):
    ann = _date(row["ann_date"])
    stage = row["div_proc"]
    if ann:
        yield "dividend_plan", ann
    if not _date(row["end_date"]):
        return
    if stage in ("预披露", "预案") and ann:
        yield ("dividend_draft" if stage == "预案" else "dividend_preview"), ann
    if stage not in ("实施", "特别分红实施"):
        return
    if not ann and (row["ann_date"] or "").strip():
        return
    implementation = _date(row["imp_ann_date"])
    if not implementation:
        return
    visible = max(implementation, ann or implementation)
    yield "dividend_full", visible
    basis = _date(row["base_date"])
    if basis:
        yield "dividend_basis", max(visible, basis)


def _history(arch, panel):
    # 同日两套证券代码并存时优先采用换码规则指定的一套，另一套仅作补缺。
    switches = {r["old"]: (r["new"], r["switch"]) for r in SYMBOL_ALIASES}
    switches.update(
        {
            k: (v, "20250506" if k in BSE_PILOT else "20251009")
            for k, v in arch.bse_aliases.items()
        }
    )
    reverse = {new: day for new, day in switches.values()}
    dates = list(panel.dates)
    columns = dict(zip(panel.symbols, range(len(panel.symbols)), strict=True))
    accepted = {}
    stats = Counter()
    labels = Counter()
    comparison = defaultdict(dict)
    for revs in arch.versions("dividend_full").values():
        for i, rev in enumerate(revs):
            if not rev.rows:
                continue
            start = rev.day if i else None
            stop = revs[i + 1].day if i + 1 < len(revs) else None
            for row in pl.read_parquet(rev.path).iter_rows(named=True):
                symbol = row["ts_code"]
                code, switch = switches.get(symbol, (symbol, None))
                j = columns.get(code)
                stage = row["div_proc"] = (row["div_proc"] or "").strip()
                if i == len(revs) - 1:
                    labels[stage] += 1
                    if stage in ("预案", "股东大会通过") and (
                        ann := _date(row["ann_date"])
                    ):
                        first = comparison[symbol, row["end_date"]]
                        first[stage] = min(ann, first.get(stage, ann))
                    if stage in ("实施", "特别分红实施"):
                        a, b = _date(row["imp_ann_date"]), _date(row["base_date"])
                        stats["implementation_rows"] += 1
                        if a and b:
                            stats["comparable_basis"] += 1
                            stats["later_basis"] += int(b > a)
                if j is None:
                    continue
                for group, origin in _signal_days(row):
                    t = bisect_right(dates, origin)
                    if not 0 < t < len(dates) or not panel["is_listed"][t, j]:
                        continue
                    trade = dates[t]
                    if (start and start >= trade) or (stop and stop < trade):
                        continue
                    preferred = (switch and origin < switch) or (
                        symbol in reverse and origin >= reverse[symbol]
                    )
                    identity = group, trade, code, origin
                    if (
                        identity not in accepted
                        or preferred
                        and not accepted[identity][0]
                    ):
                        accepted[identity] = preferred, []
                    if preferred == accepted[identity][0]:
                        accepted[identity][1].append(row)
    for first in comparison.values():
        if len(first) == 2:
            stats["both_draft_and_decision"] += 1
            stats["same_first_date"] += int(first["预案"] == first["股东大会通过"])
    events = {group: defaultdict(list) for group in GROUPS}
    for (group, trade, code, origin), (_, rows) in accepted.items():
        events[group][trade, code].extend((origin, r) for r in rows)
    return events, dict(stages=labels, checks=stats)


def _days(a, b):
    if a and b:
        return (date.fromisoformat(a) - date.fromisoformat(b)).days
    return None


def _aggregate(seq, fn=max):
    values = [x for x in seq if x is not None]
    return fn(values) if values else None


def _mean(seq):
    return _aggregate(seq, lambda xs: math.fsum(xs) / len(xs))


def _project(group, rows):
    if group == "dividend_plan":
        return {
            "div_plan_count": len(
                {
                    r["end_date"].strip()
                    for _, r in rows
                    if (r["end_date"] or "").strip()
                }
            )
        }
    basis = group == "dividend_basis"
    full = group == "dividend_full"
    fields = (
        ["base_share", "base_date", "imp_ann_date"]
        if basis
        else list(PAYMENTS.values())
    )
    if full:
        fields.extend([*DATES.values(), "imp_ann_date"])
    by_period = defaultdict(list)
    for origin, row in rows:
        by_period[_date(row["end_date"])].append((origin, row))
    n = conflicts = 0
    events = []
    for period, records in by_period.items():
        last = max(origin for origin, _ in records)
        block = [row for origin, row in records if origin == last]
        n += len(block)
        item = dict(
            end_date=period,
            ann_date=_aggregate(_date(r["ann_date"]) for r in block),
            special=any(r["div_proc"] == "特别分红实施" for r in block),
        )
        conflict = False
        for field in fields:
            values = {r[field] for r in block if r[field] is not None}
            if field.endswith("date"):
                values = {_date(v) for v in values} - {None}
            else:
                values = {v for v in values if math.isfinite(v)}
            conflict |= len(values) > 1
            item[field] = next(iter(values)) if len(values) == 1 else None
        conflicts += int(conflict)
        events.append(item)
    out = dict(rows=n, periods=len(events), conflicts=conflicts)
    prefix = GROUPS[group]
    if basis:
        days = [_days(e["base_date"], e["imp_ann_date"]) for e in events]
        out.update(
            days=_mean(days), deferred=_aggregate(d > 0 for d in days if d is not None)
        )
        amount = _aggregate(e["base_share"] for e in events)
        return {
            **{prefix + k: v for k, v in out.items()},
            "div_notice_base": None if amount is None else amount * 10000,
        }
    for key, field in PAYMENTS.items():
        amounts = [e[field] for e in events]
        out[key] = None if None in amounts else math.fsum(amounts)
    checks, flags = [], []
    for e in events:
        stock, converted, shares, before, after = (
            e[c]
            for c in [
                "stk_bo_rate",
                "stk_co_rate",
                "stk_div",
                "cash_div_tax",
                "cash_div",
            ]
        )
        if shares is not None and (stock is not None or converted is not None):
            checks.append(abs(shares - (stock or 0) - (converted or 0)) <= 1e-4)
        flags.extend(
            v < 0 or v > 3 for v in [stock, converted, shares] if v is not None
        )
        flags.extend(v < 0 or v > 30 for v in [before, after] if v is not None)
        if before is not None and after is not None:
            flags.append(after > before + 1e-7)
    out.update(split_ok=_aggregate(checks, min), unusual=_aggregate(flags))
    if full:
        out.update(
            special=any(e["special"] for e in events),
            approval_days=_mean(
                _days(e["imp_ann_date"], e["ann_date"]) for e in events
            ),
        )
        for key, col in DATES.items():
            out[key + "_days"] = _mean(_days(e[col], e["imp_ann_date"]) for e in events)
    else:
        out["age"] = _mean(_days(e["ann_date"], e["end_date"]) for e in events)
    return {prefix + k: v for k, v in out.items()}


def verify(data, release):
    panel = data.panel(["is_listed"], include_actions=False)
    events, report = _history(data._research, panel)
    counts = {}
    for group, expected in events.items():
        years = {}
        total = Counter()
        for year in sorted({s[:4] for s in panel.dates}):
            f = pl.read_parquet(release.file(f"equity/{group}/{year}.parquet"))
            stats = Counter()
            for row in f.iter_rows(named=True):
                key = row.pop("trade_date"), row.pop("ts_code")
                if key not in expected:
                    raise ValueError(f"{group} {year} 事件重复或可见日错误")
                ref = _project(group, expected.pop(key))
                if row.keys() != ref.keys():
                    raise ValueError(f"{group} 字段数或名称不符")
                for name, value in ref.items():
                    actual = row[name]
                    stats["cells"] += 1
                    if actual is None and value is None:
                        continue
                    if (
                        actual is None
                        or value is None
                        or not math.isclose(actual, value, abs_tol=1e-12, rel_tol=1e-12)
                    ):
                        raise ValueError(
                            f"{name} {key[0]} 金额、比例、日期或缺失状态不一致"
                        )
                    stats["nonempty"] += 1
                stats["events"] += 1
                if group != "dividend_plan":
                    prefix = GROUPS[group]
                    stats["combined_rows"] += (
                        ref[prefix + "rows"] - ref[prefix + "periods"]
                    )
                    stats["conflict_periods"] += ref[prefix + "conflicts"]
                    stats["unusual"] += int(ref.get(prefix + "unusual") or 0)
                    stats["deferred"] += int(ref.get(prefix + "deferred") or 0)
            total.update(stats)
            years[year] = stats
        if expected:
            raise ValueError(f"{group} 还缺 {len(expected)} 个股票日")
        counts[group] = dict(years=years, total=total)
    return dict(raw=report, groups=counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--fields-root", type=Path, required=True)
    args = parser.parse_args()
    data = ad.open(args.root, stock_fields="raw")
    release = Published(
        dataset_dir("cn", root=args.fields_root) / "stock_fields", data._meta
    )
    release.require()
    print(
        json.dumps(
            dict(version=release.version, **verify(data, release)),
            allow_nan=False,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
