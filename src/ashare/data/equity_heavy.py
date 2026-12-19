"""证券年长表按证券小批处理。成品因子先转宽再对齐，不生成跨期稠密副本。"""

from collections import defaultdict

import numpy as np
import polars as pl

from .equity_ops import value
from .equity_read import ALIASES, KEYS, day, effective, normalized, read_many, revisions


def chips(f, specs):
    """价位绝对水平可能随复权回写。只计算同日不依赖统一乘数的统计量。"""
    if not f.height:
        return None
    x, v = pl.col("price"), pl.col("percent")
    group_keys = [*KEYS, "_origin"]
    f = f.with_columns(value("price").alias("price"), value("percent").alias("percent"))
    f = f.with_columns((v / v.sum().over(group_keys)).alias("_p"))
    p = pl.col("_p")
    f = f.with_columns(((p * x).sum().over(group_keys)).alias("_mu"))
    mu = pl.col("_mu")
    diff = x / mu - 1
    var = (diff.pow(2) * p).sum()
    good = (
        (x.count() == pl.len())
        & (v.count() == pl.len())
        & (v.min() >= 0)
        & (x.min() > 0)
        & (x.n_unique() == pl.len())
        & v.sum().is_between(98.0, 102.0)
    )
    rules = {
        "levels": x.n_unique(),
        "mass": v.sum() * 0.01,
        "valid": good.cast(pl.Float64),
        "max_weight": p.max(),
        "top5_weight": p.top_k(5).sum(),
        "hhi": p.pow(2).sum(),
        "effective_levels": 1 / p.pow(2).sum(),
        "entropy": -(p * p.log()).filter(p > 0).sum(),
        "relative_std": var.sqrt(),
        "skew": pl.when(var > 1e-20).then((diff.pow(3) * p).sum() / var.pow(1.5)),
        "upper_weight": p.filter(diff > 0).sum(),
        "lower_weight": p.filter(diff < 0).sum(),
        "within_5pct": p.filter(diff.abs() <= 0.05).sum(),
        "within_10pct": p.filter(diff.abs() <= 0.10).sum(),
        "peak_rel": x.filter(v == v.max()).min() / mu.first(),
    }
    expressions = []
    for spec in specs:
        k = spec.op.removeprefix("chip_")
        expr = rules[k]
        if k not in ("levels", "mass", "valid"):
            expr = pl.when(good).then(expr)
        expressions.append(expr.alias(spec.name))
    return f.group_by(group_keys).agg(expressions)


def _factor_columns(f, names):
    """按证券日及可见版本一次散布到矩阵，保留缺列并拒绝重复坐标。"""
    labels = [*KEYS, "_from", "_until"]
    group = f.select(pl.struct(labels).rle_id()).to_series().to_numpy()
    first = np.flatnonzero(np.r_[True, group[1:] != group[:-1]])
    keys = f.select(labels)[first]
    # 同一版本若在输入中分散到多段，必须重新建立完整键，不能拆成多行。
    if keys.is_duplicated().any():
        keys = f.select(labels).unique(maintain_order=True)
        group = (
            f.select(labels)
            .join(
                keys.with_row_index("_i"),
                on=labels,
                how="left",
                nulls_equal=True,
                maintain_order="left",
                validate="m:1",
            )["_i"]
            .to_numpy()
        )
    column = f["factor_name"].cast(pl.Enum(list(names))).to_physical().to_numpy()
    coords = group.astype(np.int64) * len(names) + column
    if np.bincount(coords).max() > 1:
        raise ValueError("同一证券日及版本有重复的因子名")
    matrix = np.full((len(keys), len(names)), np.nan)
    matrix[group, column] = f["factor_value"].cast(pl.Float64).to_numpy()
    return keys.hstack(
        pl.from_numpy(matrix, schema=list(names.values()), orient="row").fill_nan(None)
    )


def _provider(f, w, specs):
    names = {s.vendor: s.name for s in specs}
    f = f.filter(
        pl.col("factor_name").is_in(list(names))
        & pl.col("trade_date").is_between(pl.lit(w.before), pl.lit(w.end))
    )
    if not f.height:
        return None
    wide = _factor_columns(f, names)
    return effective(wide, w, day("trade_date"), 1)


def wide_batches(archive, w, group, specs, rows=1_200_000):
    """返回互不重叠的一组证券日。跨年度的上一交易日和换码前后文件置于同一批。"""
    name = group.sources[0]
    w = w.with_codes(archive)
    records = revisions(archive, name, w, lo=w.source_start(group.lag))
    by_code = defaultdict(list)
    for record in records:
        code = record[0].partition.split("_", 1)[1]
        by_code[w.bse.get(code, ALIASES.get(code, code))].append(record)
    if not by_code:
        return
    if group.process == "intraday":
        from .equity_minutes import intraday, reference

        rows = min(rows, 540_000)
        base = reference(archive, w, specs)

    def produce(records):
        if group.process == "intraday":
            out = intraday(records, w, specs, base)
        elif group.process == "provider":
            f = read_many(records, [*KEYS, "factor_name", "factor_value"])
            out = _provider(f, w, specs)
        else:
            f = read_many(records, [*KEYS, "price", "percent"])
            f = f.filter(
                pl.col("trade_date").is_between(pl.lit(w.start), pl.lit(w.end))
            )
            out = chips(effective(f, w, day("trade_date"), 0), specs)
        return normalized(out, [s.name for s in specs], w)

    pending = []
    count = 0
    for code in sorted(by_code):
        pending.extend(by_code[code])
        count += sum(item[0].rows for item in by_code[code])
        if count >= rows:
            yield produce(pending)
            count = 0
            pending = []
    if pending:
        yield produce(pending)


def large(archive, w, group, specs):
    if group.process == "basket":
        from .equity_groups import basket

        return basket(archive, w, group, specs)
    parts = [a for a in wide_batches(archive, w, group, specs) if len(a)]
    return pl.concat(parts, how="vertical") if parts else None
