"""类型 11、12 的核对附表。保留科目和披露证据，不将日后才有的旧版本标签当成当时的信号。"""

import numpy as np
import polars as pl

from .catalog import STATEMENTS
from .pit import _observations
from .wide_terms import KEYS

TABLES = {
    (source, kind): f"audit/{source}_{kind}.parquet"
    for source in sorted(STATEMENTS)
    for kind in ("11", "12")
}
EVIDENCE = [
    "ts_code",
    "period_end",
    "disclosed_on",
    "first_seen",
    "company_type",
    "snapshot",
]
CAUTION = (
    "类型 11、12 归属有歧义，历史标签可能事后生成。仅供数据核查，禁止按原披露日交易"
)


def _terms(source):
    for basis, unit, pairs in KEYS[source][1]:
        for k, label in pairs:
            yield k, label, unit, basis


def audit_reports(data, source, kind, columns=None):
    key = (source, str(kind))
    if key not in TABLES:
        raise ValueError("核对附表仅用于三张主表的 11、12 类")
    terms = dict((k, unit) for k, _, unit, _ in _terms(source))
    requested = list(terms) if columns is None else list(columns)
    if (
        not requested
        or len(set(requested)) != len(requested)
        or set(requested) - terms.keys()
    ):
        raise ValueError("请指定不重复的有效核对列")
    cols = [*EVIDENCE, *requested]
    if data._published is not None:
        data._published.require()
        if TABLES[key] not in data._published.meta["files"]:
            raise ValueError("此版无核对附表")
        return pl.read_parquet(data._published.file(TABLES[key]), columns=cols)
    stream = source + "_wide_type" + str(kind)
    symbols = data._meta["symbols"]
    # 这里的披露日只是一条核对记录的属性，不隐含可得性。首次入库日和修订序号同时给出。
    f = _observations(
        data._research,
        (stream, "all"),
        requested,
        "disclosed",
        data._meta["dates"][-1],
        symbols,
    )
    schema = {
        **dict.fromkeys(EVIDENCE[:-1], pl.String),
        "snapshot": pl.Int32,
        **dict.fromkeys(requested, pl.Float64),
    }
    if f is None or not f.height:
        return pl.DataFrame(schema=schema)
    f = f.filter(pl.col("applicable"))
    values = f["values"].list.to_array(len(requested)).to_numpy()
    first = {
        (part, ix): v.day
        for part, versions in data._research.versions(stream).items()
        for ix, v in enumerate(versions)
    }
    seen = [first[(p, i)] for p, i in f.select("period_end", "revision").iter_rows()]
    result = pl.DataFrame(
        {
            "ts_code": f["symbol"],
            "period_end": f["period_end"],
            "disclosed_on": f["disclosed_on"],
            "first_seen": seen,
            "company_type": f["entity"],
            "snapshot": f["revision"],
            **{
                k: np.where(np.isfinite(values[:, i]), values[:, i], np.nan)
                for i, k in enumerate(requested)
            },
        },
        schema=schema,
    ).with_columns(pl.col(pl.Float64).fill_nan(None))
    return result.select(cols).sort("ts_code", "period_end", "disclosed_on", "snapshot")


def export_audit(data, folder):
    (folder / "audit").mkdir()
    rows = []
    for (src, kind), path in TABLES.items():
        arr = audit_reports(data, src, kind)
        arr.write_parquet(folder / path, compression="zstd")
        for k, label, unit, basis in _terms(src):
            v = arr[k]
            n = v.count()
            notes = ["仅核查"]
            if not len(v):
                notes.append("整表无记录")
            elif not n:
                notes.append("全空")
            else:
                if v.min() == v.max():
                    notes.append("常数")
                if n * 2 < len(v):
                    notes.append("低覆盖")
            rows.append(
                {
                    "来源": src,
                    "报告类型": kind,
                    "科目": k,
                    "含义": label,
                    "源单位": unit,
                    "科目性质": basis,
                    "归档记录": len(v),
                    "非空记录": n,
                    "行覆盖率": round(n / len(v), 10) if len(v) else None,
                    "最小值": v.min(),
                    "最大值": v.max(),
                    "质量标记": "、".join(notes),
                    "使用限制": CAUTION,
                    "文件": path,
                }
            )
    return pl.DataFrame(rows, infer_schema_length=None).write_csv(include_bom=True)
