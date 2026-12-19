"""从落盘数据直接计数，独立核对发布版的原列物理缺失。需要对应版本的原始归档。"""

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import polars as pl

import ashare.data as ad
from ashare.data.stock_fields import Published
from ashare.paths import dataset_dir


def _paths(data, name, panel):
    if not panel:
        for chain in data._research.versions(name).values():
            yield chain[-1].path, chain[-1].rows
        return
    store = data._research.primary
    pending = {
        k: v for k, v in data._meta["inputs"].items() if k.startswith(name + "/")
    }
    for key, entry in store.entries(name).items():
        if key not in pending:
            continue
        for raw in (entry, *entry.get("revisions", ())):
            if raw["content_hash"] == pending[key]:
                yield store.root / raw["file"], raw["rows"]
                pending.pop(key)
                break
    if pending:
        raise ValueError(f"{name} 找不到对应面板快照")


def scan(data, name, requested, *, panel):
    """直接解码源文件。检验落地空值，避免直接复用行组或发布汇总。"""
    counts = {k: Counter() for k in requested}
    totals = Counter()
    for path, rows in _paths(data, name, panel):
        totals["核对分区"] += 1
        frame = pl.read_parquet(path, parallel="none", use_statistics=False)
        if len(frame) != rows:
            raise ValueError(f"{name} 分区实际行数不符")
        if not rows:
            continue
        totals["有行分区"] += 1
        totals["最近快照行数"] += rows
        for col in requested.intersection(frame.columns):
            n = rows - frame[col].null_count()
            counts[col].update(
                {"含列分区": 1, "含列行数": rows, "非空分区": int(n > 0), "非空行数": n}
            )
        del frame
    if not totals["核对分区"]:
        raise ValueError(f"{name} 归档无已核分区")
    for r in counts.values():
        r.update(totals)
    return counts


def verify(data, published, *, verbose=False):
    published.require()
    if data.research_version != published.meta["research_version"]:
        raise ValueError("研究源版本与待核验版本不同")
    with published.file("source_columns.csv").open(
        encoding="utf-8-sig", newline=""
    ) as f:
        groups = defaultdict(dict)
        for r in csv.DictReader(f):
            name, col = r["分区源"], r["原列"]
            if col in groups[name] or not r["非空行数"]:
                raise ValueError(f"{name}.{col} 未匹配版本或重复")
            groups[name][col] = r
    pairs, nonempty = set(), set()
    measured = Counter()
    dimensions = (
        "核对分区",
        "有行分区",
        "最近快照行数",
        "含列分区",
        "含列行数",
        "非空分区",
        "非空行数",
    )
    for name, rows in sorted(groups.items()):
        panel = next(iter(rows.values()))["核对版本"] == "面板输入"
        checks = scan(data, name, set(rows), panel=panel)
        data._research._sources.pop(name, None)
        for col, row in rows.items():
            c = checks[col]
            if any(int(row[k]) != c[k] for k in dimensions):
                raise ValueError(f"{name}.{col} 非空列实测与已发布目录不符")
            key = (row["接口"], col)
            pairs.add(key)
            if c["非空行数"]:
                nonempty.add(key)
            measured[row["原列标记"] or "未标记"] += 1
        if verbose:
            print(name, len(rows), file=sys.stderr, flush=True)
    with published.file("columns.csv").open(encoding="utf-8-sig", newline="") as f:
        inputs = {(r["接口"], r["原列"]) for r in csv.DictReader(f) if r["关联字段"]}
    if (
        len(pairs) != published.meta["lineage"]["columns"]
        or not inputs <= pairs
        or measured.total() != published.meta["source_columns"]
    ):
        raise ValueError("原列或输入统计总量不符")
    return dict(
        version=published.version,
        sources=len(groups),
        source_columns=measured.total(),
        columns=len(pairs),
        nonempty=len(nonempty),
        empty=sorted(pairs - nonempty),
        inputs=len(inputs),
        nonempty_inputs=len(inputs & nonempty),
        flags=measured,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--fields-root", type=Path)
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()
    data = ad.open(args.root, stock_fields="raw")
    folder = dataset_dir("cn", root=args.fields_root or args.root) / "stock_fields"
    pbl = Published(folder, data._meta)
    print(json.dumps(verify(data, pbl, verbose=args.verbose), ensure_ascii=False))


if __name__ == "__main__":
    main()
