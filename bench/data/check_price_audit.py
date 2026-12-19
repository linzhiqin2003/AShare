"""独立核对行情附表的数据边界和逐列统计。一次只解压一个批次。"""

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

import polars as pl
import pyarrow.compute as pc
import pyarrow.parquet as pq

import ashare.data as ad
from ashare.data.field_price_audit import TERMS
from ashare.data.stock_fields import read_pointer
from ashare.paths import dataset_dir


def _audit_file(path, year, terms, dates, codes):
    """独立读回每个有序键、浮点列，不采用 Parquet 页头中的汇总。"""
    later = missing = size = 0
    counts, lows, highs = Counter(), {}, {}
    keys = ["trade_date", "snapshot", "ts_code"]
    extra = ["calculation_end", "first_seen"]
    last = None
    source = pq.ParquetFile(path)
    if sorted(source.schema_arrow.names) != sorted([*keys, *extra, *terms]):
        raise ValueError(f"行情核查列集合不同 {path.name}")
    for block in source.iter_batches(batch_size=65536, use_threads=False):
        k = pl.from_arrow(block.select(keys + extra))
        if not k.select(
            pl.col("trade_date").is_in(dates).fill_null(False).all()
            & pl.col("ts_code").is_in(codes).fill_null(False).all()
            & (pl.col("snapshot") >= 0).fill_null(False).all()
            & pl.col("first_seen")
            .str.strptime(pl.Date, "%Y%m%d", strict=False)
            .is_not_null()
            .all()
            & (
                pl.col("calculation_end").is_null()
                | pl.col("calculation_end")
                .str.strptime(pl.Date, "%Y%m%d", strict=False)
                .is_not_null()
            ).all()
        ).item():
            raise ValueError(f"行情核查键或观测日期非法 {path.name}")
        ordered = k.select(keys)
        if (
            (last is not None and last >= ordered.row(0))
            or not ordered.equals(ordered.sort(keys))
            or ordered.is_duplicated().any()
        ):
            raise ValueError(f"行情核查键重复或跨批次乱序 {path.name}")
        last = ordered.row(-1)
        size += len(k)
        later += int((k["calculation_end"] > k["trade_date"]).sum())
        missing += k["calculation_end"].null_count()
        for c in terms:
            a = block.column(c)
            present = len(a) - a.null_count
            if not present:
                continue
            if not pc.all(pc.is_finite(a)).as_py():
                raise ValueError(f"行情核查值非有限 {year}/{c}")
            counts[c] += present
            limits = pc.min_max(a).as_py()
            lows[c] = min(lows.get(c, math.inf), limits["min"])
            highs[c] = max(highs.get(c, -math.inf), limits["max"])
    return size, later, missing, counts, lows, highs


def verify(data, folder):
    """核查表支持准备目录或正式发布目录，生成各接口行数和时间错位统计。"""
    dates = data._meta["dates"]
    codes = list(data._meta["symbols"])
    years = sorted({d[:4] for d in dates})
    values = {}
    with (folder / "price_audit.csv").open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            key = (row["核查表"], row["年份"], row["原列"])
            if key in values:
                raise ValueError(f"行情核查表行重复 {key}")
            values[key] = row
    result = {}
    for name, terms in TERMS.items():
        info = Counter()
        for year in years:
            key = f"audit/prices/{name}/{year}.parquet"
            size, later, missing, counts, lows, highs = _audit_file(
                folder / key, year, terms, [d for d in dates if d[:4] == year], codes
            )
            info.update(
                rows=size,
                after=later,
                without_end=missing,
                files=1,
                nonempty=sum(counts.values()),
            )
            for c, (title, source_unit, unit, scale) in terms.items():
                row = values.pop((name, year, c), {})
                flags = set(row.get("质量标记", "").split("、"))
                expected = {
                    "前复权基准会变化": "qfq" in c,
                    "计算截至日晚于标签日": name.startswith("check_") and later > 0,
                    "计算截至日缺失": name.startswith("check_") and missing > 0,
                    "全空": not counts[c],
                    "常数": counts[c] > 0 and lows[c] == highs[c],
                    "低覆盖": 0 < counts[c] < 0.5 * size,
                }

                def number(k, row=row):
                    return float(row[k]) if row[k] else None

                if (
                    not row
                    or row["文件"] != key
                    or row["单位"] != unit
                    or row["源单位"] != source_unit
                    or row["含义"] != title
                    or number("乘数") != scale
                    or int(row["记录数"]) != size
                    or int(row["非空"]) != counts[c]
                    or number("最小值") != lows.get(c)
                    or number("最大值") != highs.get(c)
                    or number("行覆盖率") != (counts[c] / size if size else None)
                    or number("截止日晚于标签行数")
                    != (later if name.startswith("check_") else None)
                    or any((f in flags) != wanted for f, wanted in expected.items())
                ):
                    raise ValueError(f"行情核查表统计或标记不符 {name}/{year}/{c}")
        result[name] = dict(info, fields=len(terms))
    if values:
        raise ValueError("行情核查表存在多余行")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", help="面板数据根目录")
    arguments = parser.add_mutually_exclusive_group()
    arguments.add_argument(
        "--stage", type=Path, help="行情核查准备目录，含 price_audit.csv"
    )
    arguments.add_argument("--fields-root", type=Path, help="已发布字段根目录")
    args = parser.parse_args()
    data = ad.open(args.root, stock_fields="raw")
    folder = args.stage
    if folder is None:
        parent = dataset_dir("cn", root=args.fields_root or args.root) / "stock_fields"
        folder = parent / read_pointer(parent)
    result = verify(data, folder)
    print(
        json.dumps(
            dict(version=folder.name, tables=result),
            ensure_ascii=False,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
