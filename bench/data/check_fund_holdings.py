"""只读核对逐基金归档和旧版按季度取数的差异，独立检查持仓估值与股本口径。"""

import argparse
import json
from collections import defaultdict

import numpy as np
import polars as pl

import ashare.data as ad
from ashare.data.equity_read import chunks
from ashare.data.equity_sources import FEEDS
from bench.data.check_equity_units import Ratios, _files

COLS = FEEDS["fund_holdings"].columns.split(",")
NUMBERS = COLS[-4:]


def _normalize(path):
    f = pl.read_parquet(path, columns=COLS)
    return f.select(
        *(pl.col(c).cast(pl.String) for c in COLS[:-4]),
        *(pl.col(c).cast(pl.Float64, strict=False) for c in NUMBERS),
    )


def _profile(f):
    return (
        f.with_columns(f.hash_rows(seed=1781).alias("_hash"))
        .group_by("ts_code", "end_date", "ann_date")
        .agg(
            pl.len().alias("n"),
            pl.col("_hash").sum(),
            pl.col("stk_mkv_ratio").sum().alias("weight"),
        )
        .group_by("ts_code", "end_date")
        .agg(
            pl.col("n").sum(),
            pl.col("_hash").sum(),
            pl.len().alias("filings"),
            pl.col("weight").sum().alias("uncorrected"),
            pl.col("weight").sort_by("ann_date").last(),
        )
    )


def _units(f, price, q):
    f = f.filter(pl.col("symbol").is_not_null()).join(price, on=["symbol", "end_date"])
    q.add("value", f["mkv"], f["amount"] * f["close"])
    q.add("float", f["stk_float_ratio"] * 0.01 * f["float_share"] * 1e4, f["amount"])
    q.add("total", f["stk_float_ratio"] * 0.01 * f["total_share"] * 1e4, f["amount"])
    q.add("market", f["stk_mkv_ratio"] * 0.01 * f["total_mv"] * 1e4, f["mkv"])
    large = f.filter(pl.col("stk_float_ratio") >= 0.25)
    q.add(
        "float_large",
        large["stk_float_ratio"] * 0.01 * large["float_share"] * 1e4,
        large["amount"],
    )


def _prices(daily, basic, periods):
    items = []
    for p in sorted(periods):
        d = max((k for k in daily if k <= p and k in basic), default=None)
        if d is None or d[:6] != p[:6]:
            continue
        a = pl.read_parquet(daily[d], columns=["ts_code", "close"])
        b = pl.read_parquet(
            basic[d], columns=["ts_code", "float_share", "total_share", "total_mv"]
        )
        items.append(
            a.join(b, on="ts_code")
            .rename({"ts_code": "symbol"})
            .with_columns(pl.lit(p).alias("end_date"))
        )
    return pl.concat(items, how="vertical_relaxed")


def compare(data):
    portfolio = _files(data, "fund_portfolio")
    by_fund = _files(data, "fund_holdings")
    if not portfolio or not by_fund:
        raise ValueError("需要逐基金归档和按报告期获取的两套数据")
    counts, stats = defaultdict(int), Ratios()
    prices = _prices(_files(data, "daily"), _files(data, "daily_basic"), portfolio)
    quarters = []
    for d, path in sorted(portfolio.items()):
        frame = _normalize(path)
        if frame["end_date"].unique().to_list() != [d]:
            raise ValueError(f"{d} 返回报告期不一致")
        counts["period_rows"] += len(frame)
        quarters.append(_profile(frame))
    old = pl.concat(quarters)
    records = []
    for paths in chunks(by_fund.values(), 100):
        f = pl.concat([_normalize(p) for p in paths], how="vertical_relaxed")
        counts["by_fund_rows"] += len(f)
        f = f.filter(pl.col("end_date").is_in(list(portfolio)))
        counts["same_period_rows"] += len(f)
        if not len(f):
            continue
        _units(f, prices, stats)
        records.append(_profile(f))
    by_code = pl.concat(records)
    keys = ["ts_code", "end_date"]
    if len(by_code) != by_code.unique(keys).height:
        raise ValueError("不同归档文件出现同一基金代码")
    join = old.join(by_code, on=keys)
    mismatch = join.filter(
        (pl.col("n") != pl.col("n_right")) | (pl.col("_hash") != pl.col("_hash_right"))
    )
    left = old.join(by_code, on=keys, how="anti")
    right = by_code.join(old, on=keys, how="anti")
    metrics = {}
    for ending in ["0331", "0630", "0930", "1231"]:
        f = by_code.filter(
            pl.col("end_date").str.ends_with(ending) & (pl.col("weight") > 0)
        )
        vals = np.asarray(f["weight"])
        if len(vals):
            metrics[ending] = dict(
                funds=len(vals),
                multiple_filings=len(f.filter(pl.col("filings") > 1)),
                uncorrected_median=float(f["uncorrected"].median()),
                sum_pct_median=float(np.median(vals)),
                within_2pct_of_100=float(np.mean(np.abs(vals - 100) < 2)),
            )
    counts.update(
        periods=len(portfolio),
        fund_periods=len(by_code),
        both=join.height,
        unequal=mismatch.height,
        only_period=left.height,
        only_fund=right.height,
        rows_only_period=left["n"].sum(),
        rows_only_fund=right["n"].sum(),
        unlisted_symbols=left["ts_code"].n_unique(),
    )
    return dict(counts=counts, ratios=stats.summary(), weights=metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root")
    args = parser.parse_args()
    print(
        json.dumps(
            compare(ad.open(args.root, stock_fields="raw")),
            ensure_ascii=False,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
