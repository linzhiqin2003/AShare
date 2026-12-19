"""逐财报字段核算尾部分布。权重为有效交易日数，避免把一年一报和短时更正等权。"""

import csv
import io

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .field_disclosures import LABELS as DISCLOSURE_COLUMNS
from .field_quality import MAGNITUDES, NEGATIVE_ALERT
from .pit_fields import ALL_PIT


def _quantiles(values, weights):
    """按累计股票日数的逆经验分布取分位，不按公告次数计。"""
    if not len(values):
        return [None] * 3
    order = np.argsort(values)
    mass = np.cumsum(weights[order], dtype=np.int64)
    ranks = (mass[-1] * np.array([1, 50, 99]) + 99) // 100
    return values[order[np.searchsorted(mass, ranks)]].tolist()


def _one(path, field, days, cache):
    name = field["字段"]
    frame = pq.read_table(
        path, columns=["ts_code", "first_date", "last_date", "value"], use_threads=False
    )

    def index(key):
        col = frame[key]
        if col.type not in cache:
            cache[col.type] = pa.array(days, type=col.type)
        where = pc.index_in(col, value_set=cache[col.type])
        if where.null_count:
            raise ValueError(f"{name} 区间端点未落在交易日")
        return where.to_numpy()

    length = index("last_date") - index("first_date") + 1
    values = frame["value"].to_numpy()
    count = int(length.sum())
    if (
        count != int(field["非空格数"])
        or np.any(length <= 0)
        or not np.isfinite(values).all()
        or frame["ts_code"].null_count
    ):
        raise ValueError(f"{name} 财报区间与有值股票日不一致")
    cap = MAGNITUDES.get(field["单位"])
    negative = (values < 0) & (name in NEGATIVE_ALERT)
    large = np.abs(values) > (cap if cap is not None else np.inf)
    affected = negative | large
    flagged = int(length[affected].sum())
    p01, p50, p99 = _quantiles(values, length)
    return {
        **{
            key: field[key]
            for key in ("字段", "原115项", "含义", "单位", "筛选层", "质量标记")
        },
        "非空股票日": count,
        "P01": p01,
        "P50": p50,
        "P99": p99,
        "最小值": float(values.min()) if count else None,
        "最大值": float(values.max()) if count else None,
        "数量级复核线": cap,
        "量级偏大股票日": int(length[large].sum()),
        "检查负数": int(name in NEGATIVE_ALERT),
        "非预期负值股票日": int(length[negative].sum()),
        "触发任一复核线股票日": flagged,
        "触发占非空比": flagged / count if count else None,
        "触发证券数": pc.count_distinct(
            frame["ts_code"].filter(pa.array(affected))
        ).as_py(),
    }


def financial_checks(folder, dates, fields_csv):
    """只读本次待发区间，股票日数须与独立累计的发布计数完全一致。"""
    fields = {
        row["字段"]: row
        for row in csv.DictReader(io.StringIO(fields_csv.lstrip("\ufeff")))
    }
    days = list(dates)
    cache = {}
    checks = []
    for key in ALL_PIT:
        field = fields[key]
        row = _one(folder / "financial" / (key + ".parquet"), field, days, cache)
        for label in DISCLOSURE_COLUMNS:
            convert = float if label.endswith("率") else int
            row[label] = convert(field[label]) if field[label] else None
        checks.append(row)
    return pl.DataFrame(checks, infer_schema_length=None).write_csv(include_bom=True)
