"""只读复核同日成分与板块行情的量纲、分类、覆盖和同名列偏差。"""

import argparse
import json
from collections import Counter

import numpy as np
import polars as pl

import ashare.data as ad
from ashare.data.equity_fields import GROUPS
from ashare.data.equity_read import KEYS, Window, aliases, data_block
from bench.data.check_equity_units import Ratios, _files

CAPITAL = ["float_mv", "total_share", "float_share"]
FIRM = ["total_mv", "circ_mv", "total_share", "float_share"]


def prices(daily, basic, old):
    market = aliases(
        pl.read_parquet(daily, columns=["ts_code", "trade_date", "amount", "vol"]),
        bse=old,
    ).select(
        pl.col("ts_code").alias("con_code"),
        (pl.col("vol") * 100).alias("_shares"),
        (pl.col("amount") * 1000).alias("_cash"),
    )
    caps = aliases(
        pl.read_parquet(basic, columns=["ts_code", "trade_date", *FIRM]), bse=old
    ).select(
        pl.col("ts_code").alias("con_code"),
        *((pl.col(c) * 10_000).alias("_" + c) for c in FIRM),
    )
    return market.join(caps, on="con_code", how="left", validate="1:1")


def compare_day(key, data, paths, dt, ratios, counts):
    def load(name):
        frame = pl.read_parquet(paths[name][dt])
        return frame.cast(
            {
                k: pl.Float64
                for k, dtype in frame.schema.items()
                if dtype == pl.Null and k not in ("idx_type", "category")
            }
        )

    member = load(key + "_member").select("ts_code", "con_code")
    counts["rows"] += member.height
    f = member.unique()
    counts["duplicates"] += member.height - f.height
    old = data._research.bse_aliases
    market = prices(paths["daily"][dt], paths["daily_basic"][dt], old)
    f = f.with_columns(pl.col("con_code").replace(old))
    sector = (
        f.join(market, on="con_code", how="left")
        .group_by("ts_code")
        .agg(
            pl.len().alias("_size"),
            pl.col("_cash").count().alias("_covered"),
            *[pl.col(c).sum().alias(c) for c in market.columns[1:]],
        )
    )

    def distinct(name, frame):
        excess = frame.height - frame["ts_code"].n_unique()
        counts[name + "_duplicate_rows"] += excess
        if not excess:
            return frame
        rows = frame.filter(pl.col("ts_code").is_duplicated())
        columns = [c for c in frame.columns if c != "ts_code"]
        conflicts = rows.group_by("ts_code").agg(
            (pl.col(c).drop_nulls().n_unique() > 1).alias(c) for c in columns
        )
        counts[name + "_conflicting_keys"] += conflicts.filter(
            pl.any_horizontal(columns)
        ).height
        return frame.group_by("ts_code").agg(
            pl.when(pl.col(c).drop_nulls().n_unique() == 1)
            .then(pl.col(c).drop_nulls().first())
            .alias(c)
            for c in columns
        )

    index = distinct("overview", load(key + "_index").drop("_fetched_at", "trade_date"))
    index = index.rename({c: "ref_" + c for c in index.columns if c != "ts_code"})
    daily = load(key + "_daily")
    n = sector.join(index, on="ts_code", how="left", validate="1:1").join(
        daily, on="ts_code", how="left", validate="1:1"
    )
    counts["board_days"] += n.height
    counts["unclassified"] += n["ref_idx_type"].null_count()
    counts["unpriced"] += n["close"].null_count()
    counts["unclassified_member_rows"] += n.filter(pl.col("ref_idx_type").is_null())[
        "_size"
    ].sum()
    counts["member_rows"] += n["_size"].sum()
    if key == "dc":
        valid = n.filter(
            pl.col("category").is_not_null() & pl.col("ref_idx_type").is_not_null()
        )
        counts["comparable_class"] += len(valid)
        counts["conflicting_class"] += int(
            (valid["ref_idx_type"] != valid["category"]).sum()
        )
        counts["daily_class_only"] += n.filter(
            pl.col("category").is_not_null() & pl.col("ref_idx_type").is_null()
        ).height
        flow = "moneyflow_ind_dc"
        if dt in paths[flow]:
            cash = distinct(
                "flow", load(flow).select("ts_code", "net_amount", "net_amount_rate")
            )
            tied = n.join(cash, on="ts_code", how="inner", validate="1:1")
            ratios.add(
                "flow",
                tied["net_amount"],
                tied["amount"] * tied["net_amount_rate"] * 0.01,
            )
    else:
        ratios.add("size", n["ref_idx_count"], n["_size"])
        for c in CAPITAL:
            common = n.drop_nulls([c, "ref_" + c])
            counts[c + "_both"] += len(common)
            counts[c + "_diff"] += int((common[c] != common["ref_" + c]).sum())
            ratios.add(c + "_ref_to_quote", common["ref_" + c], common[c])
        for k in ("bm", "bm_buy"):
            # 用成交额与占比反推，较小的占比对显示精度敏感。
            significant = n.filter(pl.col(k + "_ratio").abs() >= 0.5)
            ratios.add(
                k + "_cash",
                significant[k + "_net"] * 1e4,
                significant[k + "_ratio"] * significant["amount"] * 100,
            )
    # 仅用能在日线中对上九成以上成分的板块检查数量级。
    valid = n.filter(pl.col("_covered") >= pl.col("_size") * 0.9)
    counts["covered"] += valid.height
    ratios.add("volume", valid["vol"] * 100, valid["_shares"])
    ratios.add(
        "amount", valid["amount"] * (10000 if key == "tdx" else 1), valid["_cash"]
    )
    ratios.add(
        "total_mv",
        valid["ref_total_mv"] * (1e8 if key == "tdx" else 1e4),
        valid["_total_mv"],
    )
    if key == "tdx":
        for c in CAPITAL:
            match = "_circ_mv" if c == "float_mv" else "_" + c
            ratios.add(c, valid[c] * 1e8, valid[match])
            ratios.add("ref_" + c, valid["ref_" + c] * 1e8, valid[match])


def flow_units(paths):
    """单独覆盖所有通达信行情日期，含没有成分档案的板块。"""
    result = {}
    for dt, path in sorted(paths.items()):
        table = pl.read_parquet(path)
        stats = result.setdefault(dt[:4], Ratios())
        for k in ("bm", "bm_buy"):
            significant = table.filter(
                pl.col(k + "_ratio").cast(pl.Float64).abs() >= 0.5
            )
            stats.add(
                k + "_cash",
                significant[k + "_net"].cast(pl.Float64) * 1e4,
                significant[k + "_ratio"].cast(pl.Float64)
                * significant["amount"]
                * 100,
            )
    return {y: obj.summary() for y, obj in result.items()}


def check_columns(data, days):
    """按不同组合查单列，避免同名指标被源表连接顺序改变。"""
    results = {}
    for dt in days:
        sample = data.panel(
            ["is_listed"], dt, dt, data._meta["symbols"][::-43], include_actions=False
        )
        w = Window(
            np.asarray(data._meta["dates"]),
            sample.dates,
            sample.symbols,
            sample["is_listed"],
        )
        if w.dates.tolist() != [dt]:
            raise ValueError("板块复查日期必须是已归档的单个交易日")
        runs = {}
        for group_name in ("tdx_themes", "dc_themes"):
            g = GROUPS[group_name]
            combined = data_block(data._research, w, g, list(g.items))
            if not len(combined):
                raise ValueError(f"{group_name}/{dt} 无成分投影，不能检查单列")
            checks = 0
            for name in g.items:
                single = data_block(data._research, w, g, [name])
                ref = combined.select(*KEYS, name).drop_nulls(name).sort(KEYS)
                single = single.sort(KEYS)
                if not single.select(KEYS).equals(ref.select(KEYS)):
                    raise ValueError(f"{name}/{dt} 单列与整组非空位置不一致")
                np.testing.assert_allclose(
                    single[name].to_numpy(),
                    ref[name].to_numpy(),
                    rtol=1e-12,
                    atol=1e-12,
                    err_msg=f"{name}/{dt}",
                )
                checks += len(single)
            runs[group_name] = dict(
                fields=len(g.items), stocks=len(combined), values=checks
            )
        results[dt] = runs
    return results


def check(data, samples=None):
    if samples is not None and samples < 1:
        raise ValueError("抽样天数需为正")
    paths = {
        name: _files(data, name)
        for name in ["daily", "daily_basic", "moneyflow_ind_dc"]
    }
    out = {}
    for key in ("tdx", "dc"):
        sources = [key + s for s in ("_member", "_index", "_daily")]
        paths.update({name: _files(data, name) for name in sources})
        days = sorted(
            set.intersection(
                *(set(paths[k]) for k in [*sources, "daily", "daily_basic"])
            )
        )
        if samples and samples < len(days):
            days = [days[i] for i in np.linspace(0, len(days) - 1, samples, dtype=int)]
        counts = Counter()
        ratios = Ratios()
        for dt in days:
            compare_day(key, data, paths, dt, ratios, counts)
        out[key] = dict(days=len(days), counts=dict(counts), ratios=ratios.summary())
    out["tdx_flow_units"] = flow_units(paths["tdx_daily"])
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True)
    p.add_argument("--samples", type=int)
    p.add_argument(
        "--columns",
        nargs="+",
        metavar="YYYYMMDD",
        help="仅核对这些交易日的逐列和整组读取",
    )
    args = p.parse_args()
    source = ad.open(args.root, stock_fields="raw")
    output = (
        check_columns(source, args.columns)
        if args.columns
        else check(source, args.samples)
    )
    print(json.dumps(output, ensure_ascii=False, allow_nan=False, sort_keys=True))
