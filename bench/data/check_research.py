"""只读复核研究数据。独立重选历史披露和复算资金流，只打印汇总，不计算任何收益。"""

import argparse
import json
import math
from datetime import date

import numpy as np
import polars as pl

import ashare.data as ad
from ashare.data.catalog import SYMBOL_ALIASES

DATES = ("20160429", "20181031", "20200430", "20221031", "20241031")
FLOW_DAYS = tuple(
    sorted(
        (
            "20100104",
            "20100330",
            "20111028",
            "20160902",
            "20181031",
            "20200630",
            "20221118",
            "20241031",
            "20261211",
            *(s[k] for s in SYMBOL_ALIASES for k in ("old_last", "switch")),
        )
    )
)
NAMES = {a["old"]: a["new"] for a in SYMBOL_ALIASES}
ACCOUNTS = [
    ("balancesheet", "total_assets", ["fin_assets"]),
    ("cashflow", "n_cashflow_act", ["fin_operating_cf_ttm", "fin_operating_cf_q"]),
    ("income", "n_income_attr_p", ["fin_parent_profit_ttm", "fin_parent_profit_q"]),
]


def compare(expected, actual, tolerance):
    valid = np.isfinite(expected)
    overlap = valid & np.isfinite(actual)
    error = np.abs(expected[overlap] - actual[overlap])
    return dict(
        cells=int(expected.size),
        valid=int(valid.sum()),
        missing_diff=int((valid != np.isfinite(actual)).sum()),
        amount_diff=int((error > tolerance).sum()),
        max_error=float(error.max(initial=0)),
    )


def filings(data, source, column):
    # 不用 PIT 的事件整理、日期解析、状态机或转换函数。只从固定的清单取得原件。
    scans = []
    for suffix in ("", "_original", "_restated"):
        for period, versions in data._research.versions(source + suffix).items():
            if not "20130101" <= period <= DATES[-1]:
                continue
            for i, v in enumerate(versions):
                if not v.rows or (i and (not v.day or v.day >= DATES[-1])):
                    continue
                scans.append(
                    pl.scan_parquet(v.path).select(
                        "ts_code",
                        "end_date",
                        "ann_date",
                        "f_ann_date",
                        "comp_type",
                        "report_type",
                        pl.col(column).cast(pl.Float64),
                        pl.lit(i).alias("rev"),
                        pl.lit(v.day if i else "").alias("barrier"),
                    )
                )
    if not scans:
        raise ValueError(f"无可复核的 {source} 原件")
    return (
        pl.concat(scans, how="vertical_relaxed")
        .with_columns(
            pl.max_horizontal("ann_date", "f_ann_date").alias("published"),
            pl.col("ts_code").replace(NAMES),
        )
        .filter(pl.col("published") >= pl.col("end_date"))
        .collect()
    )


def reconstruct(table, column, cutoff, members, balance):
    # 直接对单个历史截面求当时各期的最后一次公告，再在各类报表内取最后可见批次。
    keys = ["ts_code", "end_date"]
    eligible = table.filter(
        (pl.col("published") < cutoff)
        & (pl.col("barrier") < cutoff)
        & (pl.col("end_date") >= str(int(cutoff[:4]) - 3) + "0101")
        & pl.col("ts_code").is_in(members)
    )
    latest = eligible.group_by(*keys).agg(pl.col("published").max())
    known = eligible.join(latest, on=[*keys, "published"])
    known = known.filter(
        pl.col("rev") == pl.col("rev").max().over(*keys, "report_type")
    )
    by_symbol = {}
    for sym, period, kind, company, amount in known.select(
        *keys, "report_type", "comp_type", column
    ).iter_rows():
        items = (
            by_symbol.setdefault(sym, {}).setdefault(period, {}).setdefault(kind, set())
        )
        if company != "1":
            items.add(None)
        elif amount is not None and math.isfinite(amount):
            items.add(amount)

    def value(periods, year, suffix):
        groups = list(periods.get(str(year) + suffix, {}).values())
        if not groups or any(len(s) != 1 or None in s for s in groups):
            return math.nan
        unique = set.union(*groups)
        return next(iter(unique)) if len(unique) == 1 else math.nan

    result = np.full((len(members), 1 if balance else 2), np.nan)
    for j, code in enumerate(members):
        periods = by_symbol.get(code)
        if not periods:
            continue
        last = max(periods)
        if (date.fromisoformat(cutoff) - date.fromisoformat(last)).days > 270:
            continue
        y, q = int(last[:4]), last[4:]
        current = value(periods, y, q)
        if balance:
            result[j, 0] = current
            continue
        # 自然季末作为键，不能把上一个披露行当作上一个自然季。
        previous = {"0630": "0331", "0930": "0630", "1231": "0930"}
        result[j, 0] = (
            current
            if q == "1231"
            else current + value(periods, y - 1, "1231") - value(periods, y - 1, q)
        )
        result[j, 1] = (
            current if q == "0331" else current - value(periods, y, previous[q])
        )
    return result


def check_financial(data):
    members = ["member_csi300", "member_csi500", "member_csi1000"]
    p = data.panel(
        ["is_listed", *members, *[k for _, _, names in ACCOUNTS for k in names]],
        start=DATES[0],
        end=DATES[-1],
    )
    rows = np.searchsorted(p.dates, DATES)
    np.testing.assert_array_equal(p.dates[rows], DATES)
    pool = np.logical_or.reduce([p[k][rows] for k in members]) & p["is_listed"][rows]
    for src, col, names in ACCOUNTS:
        table = filings(data, src, col)
        actual = {name: p[name][rows] for name in names}
        for i, dt in enumerate(DATES):
            codes = p.symbols[pool[i]].tolist()
            refs = reconstruct(table, col, dt, codes, src == "balancesheet")
            values = np.column_stack([actual[name][i, pool[i]] for name in names])
            yield f"{src}/{dt}", compare(refs, values, 0.01)


def reference_flow(row, amount):
    def read(key):
        return math.nan if row[key] is None else row[key]

    ref = {}
    for source, size in zip(
        ("sm", "md", "lg", "elg"), ("small", "medium", "large", "xlarge"), strict=True
    ):
        for side in ("buy", "sell"):
            ref[f"mf_{side}_{size}_amount"] = read(f"{side}_{source}_amount") * 10000
            ref[f"mf_{side}_{size}_volume"] = read(f"{side}_{source}_vol") * 100
        ref[f"mf_net_{size}_amount"] = (
            read(f"buy_{source}_amount") - read(f"sell_{source}_amount")
        ) * 10000
    ref["mf_net_main_amount"] = ref["mf_net_large_amount"] + ref["mf_net_xlarge_amount"]
    ref["mf_net_amount"] = read("net_mf_amount") * 10000
    ref["mf_net_volume"] = read("net_mf_vol") * 100
    buy, sell = (
        sum(read(side + "_" + size + "_amount") for size in ("sm", "md", "lg", "elg"))
        * 10000
        for side in ("buy", "sell")
    )
    ref["mf_reconciled"] = math.nan
    if math.isfinite(buy) and math.isfinite(sell) and amount > 0:
        ref["mf_reconciled"] = float(
            0.99 * amount <= buy <= 1.01 * amount
            and 0.99 * amount <= sell <= 1.01 * amount
        )
    return ref


def check_moneyflow(data):
    names = sorted(k for k in ad.research_fields() if k.startswith("mf_"))
    for day in FLOW_DAYS:
        p = data.panel(["amount", "has_quote", "is_listed", *names], start=day, end=day)
        raw = data._research.versions("moneyflow")[day]
        observed = [r for r in raw if r.day == day]
        f = pl.read_parquet((observed[-1] if observed else raw[0]).path)
        present = set(f["ts_code"])
        # 新旧码同时出现时只有交易日有效的一条记录有资格参与，不按文件顺序覆盖。
        superseded = {
            s["new"] if day <= s["old_last"] else s["old"]
            for s in SYMBOL_ALIASES
            if {s["new"], s["old"]} <= present
        }
        ids = {code: i for i, code in enumerate(p.symbols)}
        expected = np.full((len(names), len(ids)), np.nan)
        for row in f.iter_rows(named=True):
            source = row["ts_code"]
            if source in superseded or source.endswith(".BJ"):
                continue
            j = ids.get(NAMES.get(source, source))
            if j is None or not (p["is_listed"][0, j] and p["has_quote"][0, j]):
                continue
            ref = reference_flow(row, float(p["amount"][0, j]))
            expected[:, j] = [ref[k] for k in names]
        yield day, compare(expected, np.stack([p[k][0] for k in names]), 0.0001)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    args = parser.parse_args()
    data = ad.open(args.root)
    failed = False
    for kind, checks in (
        ("financial", check_financial),
        ("moneyflow", check_moneyflow),
    ):
        rows = dict(checks(data))
        totals = {
            k: sum(r[k] for r in rows.values())
            for k in ("cells", "valid", "missing_diff", "amount_diff")
        }
        errors = {
            k: r
            for k, r in rows.items()
            if r["missing_diff"] or r["amount_diff"] or not r["valid"]
        }
        print(
            json.dumps(
                dict(
                    source=kind,
                    version=data.research_version,
                    checks=len(rows),
                    totals=totals,
                    errors=errors,
                )
            )
        )
        failed |= bool(errors)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
