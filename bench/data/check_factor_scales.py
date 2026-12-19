"""用逐股平均排名独立复核成品因子刻度。按可用日计算，不读取导出端的秩实现。"""

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import polars as pl

import ashare.data as ad
from ashare.data.stock_fields import Published
from ashare.paths import dataset_dir

COLUMNS = ("至少100只日数", "百分秩吻合日数", "二至十档日数", "零一两档日数")
LABELS = ("呈百分秩特征", "截面档位少", "截面仅零一两档")


def check(path, names):
    d = {}
    for i in range(0, len(names), 6):
        chosen = names[i : i + 6]
        frame = pl.read_parquet(path, columns=["trade_date", *chosen])
        if frame.is_empty():
            return dict.fromkeys(names, (0, 0, 0, 0))
        stats = []
        for key in chosen:
            x = pl.col(key).filter(pl.col(key).is_finite())
            n = x.len()
            stats.extend(
                [
                    n.alias(key + "#n"),
                    x.n_unique().alias(key + "#k"),
                    x.min().alias(key + "#a"),
                    x.max().alias(key + "#b"),
                    (x - x.rank(method="average") / n).abs().max().alias(key + "#e"),
                ]
            )
        per = frame.group_by("trade_date").agg(stats)
        for key in chosen:
            n, k, a, b, e = [per[key + "#" + s].to_numpy() for s in "nkabe"]
            ok = n >= 100
            d[key] = tuple(
                int(np.count_nonzero(v))
                for v in (
                    ok,
                    ok & (k >= 20) & (e <= 1e-8),
                    ok & (k >= 2) & (k <= 10),
                    ok & (k == 2) & (a == 0) & (b == 1),
                )
            )
    return d


def _rows(release, table):
    with release.file(table + ".csv").open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def verify(release, *, verbose=False):
    release.require()
    quality = {
        r["字段"]: r for r in _rows(release, "quality") if r["分组"] == "factor_value"
    }
    expected = {
        r["字段"]: r for r in _rows(release, "fields") if r["分组"] == "factor_value"
    }
    if not quality or quality.keys() != expected.keys():
        raise ValueError("缺少成品因子或字段表与质量表不一致")
    years = release.meta["years"]
    annual = {}
    for r in _rows(release, "annual"):
        if r["字段"] not in quality:
            if any(r[k] for k in COLUMNS[1:]):
                raise ValueError("其他来源混入成品因子统计")
            continue
        key = (r["年份"], r["字段"])
        if key in annual:
            raise ValueError("成品因子年度重复")
        annual[key] = tuple(int(r[k]) for k in COLUMNS)
    totals = defaultdict(Counter)
    flags = defaultdict(list)
    report = {}
    for y in years:
        path = release.file(f"equity/factor_value/{y}.parquet")
        result = check(path, list(quality))
        counted = Counter()
        for name, values in result.items():
            if values != annual.pop((y, name), None):
                raise ValueError(f"{name} {y} 逐日排名统计不符")
            totals[name].update(dict(zip(COLUMNS, values, strict=True)))
            for label, days in zip(LABELS, values[1:], strict=True):
                if values[0] >= 60 and days / values[0] >= 0.8:
                    flags[name, label].append(y)
                    counted[label] += 1
        report[y] = {k: counted[k] for k in LABELS}
        if verbose:
            print(y, len(result), dict(counted), file=sys.stderr, flush=True)
    if annual:
        raise ValueError("成品因子有未核对的年度")
    counts = Counter()
    for name, row in quality.items():
        if any(int(row[k]) != totals[name][k] for k in COLUMNS):
            raise ValueError(f"{name} 全期统计不符")
        for label, column in zip(
            LABELS, ("百分秩吻合年份", "二至十档年份", "零一两档年份"), strict=True
        ):
            hit = flags[name, label]
            if row[column] != "、".join(hit) or any(
                (label in r["质量标记"].split("、")) != bool(hit)
                for r in (row, expected[name])
            ):
                raise ValueError(f"{name} {label} 年份或标记不符")
            counts[label] += bool(hit)
    return dict(
        version=release.version, fields=len(quality), years=report, any_year=counts
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--fields-root", type=Path)
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()
    data = ad.open(args.root, stock_fields="raw")
    folder = dataset_dir("cn", root=args.fields_root or args.root) / "stock_fields"
    print(
        json.dumps(
            verify(Published(folder, data._meta), verbose=args.verbose),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
