"""按财报输入批次清点同批多值。统计与交易日展开、衍生公式及收益完全独立。"""

from collections import defaultdict

import polars as pl

from .pit import OBSERVATION_KEYS, _applicable, _observation_rows
from .pit_fields import ALL_SPECS

LABELS = (
    "原科目有值组",
    "原科目同批冲突组",
    "其中北交所双码冲突组",
    "原科目同批冲突率",
)


def _counts(raw, stream, columns):
    """同一组内仅比较适用的有限值。双码子集要求新旧代码在本列各自都有值。"""
    if raw is None:
        return dict.fromkeys(columns, (0, 0, 0))
    raw = raw.with_columns(
        pl.when(pl.col("symbol").str.ends_with(".BJ"))
        .then((pl.col("symbol") == pl.col("_source_symbol")).cast(pl.UInt8))
        .alias("_bse")
    )
    applicable = _applicable(stream)

    def state(name):
        finite = pl.col(name).is_finite()
        x = pl.when(finite).then(pl.col(name))
        b = pl.when(finite).then(pl.col("_bse"))
        return (
            pl.when(~applicable | x.min().is_null())
            .then(0)
            .when(x.min() == x.max())
            .then(1)
            .when(b.min() != b.max())
            .then(3)
            .otherwise(2)
            .cast(pl.UInt8)
            .alias(name)
        )

    # 不保留逐科目、逐批次的矩阵，宽表按列分块限制同时参与聚合的列数。
    out = {}
    for i in range(0, len(columns), 32):
        block = columns[i : i + 32]
        summary = (
            raw.group_by(OBSERVATION_KEYS)
            .agg(state(k) for k in block)
            .select(
                (pl.col(k) >= n).sum().alias(f"{k}_{n}")
                for k in block
                for n in (1, 2, 3)
            )
            .collect()
            .row(0)
        )
        for j, name in enumerate(block):
            out[name] = summary[j * 3 : j * 3 + 3]
    return out


def disclosures(archive, symbols, end):
    """只对单科目给出统计。同比、累计等口径复用源科目组数，不作加总。"""
    sources = defaultdict(lambda: defaultdict(list))
    for name, spec in ALL_SPECS.items():
        sources[spec.stream][spec.column].append(name)
    result = {}
    for stream, columns in sources.items():
        cols = list(columns)
        raw = _observation_rows(archive, stream, cols, "disclosed", end, symbols)
        for col, (total, conflicts, both) in _counts(raw, stream, cols).items():
            if not 0 <= both <= conflicts <= total:
                raise ValueError(f"{stream[0]}.{col} 同批冲突计数异常")
            ratio = round(conflicts / total, 10) if total else None
            stats = dict(zip(LABELS, (total, conflicts, both, ratio), strict=True))
            for key in columns[col]:
                result[key] = stats
    return result
