"""逐归档、逐原列统计物理缺失。研究源取最新分区，基础面板输入按构建摘要匹配。"""

from collections import Counter, defaultdict

import pyarrow.parquet as pq

from .field_lineage import declared_columns
from .field_sources import BASE_DOCS, USABLE, source_name
from .research_archive import Revision
from .stock_fields import _digest, _regular


def _counts(path, rows, requested):
    """普通平面表优先读行组统计。缺少空值统计时只扫描相关列。"""
    with pq.ParquetFile(path) as file:
        meta = file.metadata
        names = file.schema.names
        if (
            rows != meta.num_rows
            or len(names) != len(set(names))
            or names != file.schema_arrow.names
        ):
            raise ValueError("归档行数或列结构与平面表不符")
        positions = {i: name for i, name in enumerate(names) if name in requested}
        result = dict.fromkeys(positions.values(), 0)
        scan = set()
        for i in range(meta.num_row_groups):
            group = meta.row_group(i)
            for j, name in positions.items():
                col = group.column(j)
                stats = col.statistics
                if stats is None or not stats.has_null_count:
                    scan.add(name)
                else:
                    if not 0 <= stats.null_count <= group.num_rows:
                        raise ValueError(f"归档原列空值数越界 {name}")
                    result[name] += group.num_rows - stats.null_count
        if scan:
            # 任一行组无统计时，整列统一从内容重算，不能重复计入其他行组。
            result.update(dict.fromkeys(scan, 0))
            for batch in file.iter_batches(columns=sorted(scan), use_threads=False):
                for name, col in zip(batch.schema.names, batch.columns, strict=True):
                    result[name] += len(col) - col.null_count
    return result


def coverage(source, api, requested, versions, *, panel=False):
    """无行归档的列存在性不作推定，保留单独的整源无行标记。"""
    parts = rows = 0
    present, volume, filled, values = (Counter() for _ in range(4))
    for revisions in versions.values():
        latest = revisions[-1]
        if not latest.rows:
            continue
        parts += 1
        rows += latest.rows
        for name, n in _counts(latest.path, latest.rows, requested).items():
            present[name] += 1
            volume[name] += latest.rows
            filled[name] += int(n > 0)
            values[name] += n
    for name in sorted(requested):
        notes = []
        if not parts:
            notes.append("整源无行")
        elif not present[name]:
            notes.append("有行分区均缺列")
        else:
            if present[name] < parts:
                notes.append("部分分区缺列")
            if not values[name]:
                notes.append("已存列全空")
            elif values[name] * 10 < rows:
                notes.append("非空不足一成")
        yield {
            "分区源": source,
            "接口": api,
            "原列": name,
            "核对版本": "面板输入" if panel else "分区最新",
            "核对分区": len(versions),
            "有行分区": parts,
            "含列分区": present[name],
            "非空分区": filled[name],
            "最近快照行数": rows,
            "含列行数": volume[name],
            "非空行数": values[name],
            "非空率": round(values[name] / rows, 10) if rows else None,
            "原列标记": "、".join(notes),
        }


def _panel_files(store, inputs, source):
    """按面板记录的内容摘要选择对应版本。若源文件未保留则不做局部推断。"""
    entries = store.entries(source)
    result = {}
    for key, digest in inputs.items():
        if not key.startswith(source + "/"):
            continue
        entry = entries.get(key, {})
        choices = (entry, *reversed(entry.get("revisions", ())))
        raw = next((v for v in choices if v.get("content_hash") == digest), None)
        if raw is None or not raw.get("file_hash"):
            return {}
        path = store.root / raw["file"]
        if not path.exists():
            return {}
        _regular(path)
        if _digest(path) != raw["file_hash"]:
            raise ValueError(f"面板输入文件摘要错误 {key}")
        part = key.split("/", 1)[1]
        result[part] = (
            Revision(part, path, digest, None, raw["rows"], raw["file_hash"]),
        )
    return result


class Presence:
    """在封版核对来源时逐源处理，避免再装载全部分区索引。"""

    def __init__(self):
        self.names = defaultdict(set)
        self.rows = []
        for (api, col), sources in declared_columns().items():
            for source in sources:
                if api != source_name(source):
                    raise ValueError(f"归档接口不一致 {source}")
                self.names[source].add(col)

    def collect(self, source, versions):
        if not self.names.get(source):
            raise ValueError(f"归档未登记任何原列 {source}")
        self.rows.extend(
            coverage(source, source_name(source), self.names[source], versions)
        )

    def collect_panel(self, data):
        for source in sorted(BASE_DOCS.keys() - USABLE):
            files = _panel_files(
                data._research.primary, data._meta.get("inputs", {}), source
            )
            for row in coverage(
                source, source_name(source), self.names[source], files, panel=True
            ):
                if not files:
                    for k in (
                        "有行分区",
                        "含列分区",
                        "非空分区",
                        "最近快照行数",
                        "含列行数",
                        "非空行数",
                    ):
                        row[k] = None
                    row["原列标记"] = "底板输入未匹配"
                self.rows.append(row)
