"""只读归档的分组导出。准备目录以输入内容为键，任何未完成分组都不会出现在下载指针。"""

import gc
import hashlib
import json
import logging
import os
import tempfile
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq

from ashare.paths import dataset_dir

from .catalog import FIELDS
from .equity_fields import GROUPS
from .equity_heavy import wide_batches
from .equity_read import data_block, empty, partition_kind
from .equity_sources import FEEDS
from .field_stats import Intervals, Sample, Summary
from .moneyflow import FLOW_HELP, flow_arrays
from .pit import PITMatrix, _report_kinds
from .pit_fields import ALL_SPECS, RATIOS
from .stock_fields import _check_folder, _digest, _encoded, _file_info, _regular
from .store import atomic_json

LOG = logging.getLogger(__name__)


def _module_path(name):
    direct = Path(__file__).with_name(name + ".py")
    if direct.is_file():
        return direct
    nested = Path(__file__).parent / name / "matrix.py"
    if nested.is_file():
        return nested
    return direct


# 对长时间运行的处理进程，不能把已加载的旧代码误记成磁盘上刚更新的版本。
MODULE_HASHES = {p.stem: _digest(p) for p in Path(__file__).parent.glob("*.py")}
if (Path(__file__).parent / "pit" / "matrix.py").is_file():
    MODULE_HASHES["pit"] = _digest(Path(__file__).parent / "pit" / "matrix.py")
STAT_KEYS = frozenset(f.name for f in fields(Summary))


@dataclass(frozen=True)
class Batch:
    key: str
    fields: tuple[str, ...]
    sources: tuple[str, ...]
    years: tuple[str, ...]
    group: str = ""
    lower: str | None = None

    @property
    def files(self):
        if self.key == "base":
            return set()
        if self.key == "moneyflow":
            return {f"moneyflow/{y}.parquet" for y in self.years}
        if self.group:
            return {f"equity/{self.group}/{y}.parquet" for y in self.years}
        return {f"financial/{name}.parquet" for name in self.fields}

    def relevant(self, name, part):
        if self.lower is None or partition_kind(name) not in (
            "basket_year",
            "symbol_year",
            "day",
        ):
            return True
        # 按披露日匹配的最小申赎单位信息、开关和前日份额可能在上年分区。
        lower = self.lower
        if name.startswith(("etf_bs_", "pcf_flags_")) or name in (
            "pcf_size",
            "pcf_adjust",
        ):
            lower = str(int(self.years[-1]) - 1)
        return lower <= part[:4] <= self.years[-1]


def batches(sample):
    years = tuple(sample.windows)
    yield Batch("base", tuple(FIELDS), (), years)
    yield Batch("moneyflow", tuple(FLOW_HELP), ("moneyflow",), years)
    work = {}
    for name, spec in ALL_SPECS.items():
        work.setdefault(spec.stream[0], []).append(name)
    for stream, names in work.items():
        src = tuple(stream + suffix for suffix in _report_kinds(stream)[1].values())
        yield Batch("pit_" + stream, tuple(names), src, years)
    ratio_streams = {
        ALL_SPECS[n].stream[0] for deps in RATIOS.values() for n in deps[:3] if n
    }
    src = tuple(
        k + suffix
        for k in sorted(ratio_streams)
        for suffix in _report_kinds(k)[1].values()
    )
    yield Batch("pit_ratios", tuple(RATIOS), src, years)
    for key, g in GROUPS.items():
        if g.process in ("chips", "provider", "basket", "intraday"):
            for year, w in sample.windows.items():
                yield Batch(
                    key + "_" + year,
                    tuple(g.items),
                    g.sources,
                    (year,),
                    key,
                    w.source_start(g.lag)[:4],
                )
        else:
            yield Batch(key, tuple(g.items), g.sources, years, key)


def select(sample, keys, years):
    wanted = set(keys)
    groups = list(batches(sample))
    unknown = (
        wanted
        - {b.group or b.key for b in groups}
        - {b.key for b in groups}
        - {"financial", "equity", "all"}
    )
    if unknown:
        raise ValueError(f"未登记的发布组 {sorted(unknown)}")
    selected = [
        b
        for b in groups
        if "all" in wanted
        or b.key in wanted
        or b.group in wanted
        or "financial" in wanted
        and b.key.startswith("pit_")
        or "equity" in wanted
        and b.group
    ]
    if years:
        if set(years) - sample.windows.keys() or any(b.lower is None for b in selected):
            raise ValueError(
                "--years 只能与按年处理的筹码、供应商因子、ETF 篮子、分时配合使用，且交易年须存在"
            )
        selected = [b for b in selected if b.years[0] in years]
    if not selected:
        raise ValueError("未选中任何发布组")
    return selected


def _definition(batch):
    modules = [
        "field_stage",
        "field_stats",
        "catalog",
        "aliases",
        "research_archive",
        "research_verify",
        "reader",
        "equity_read",
    ]
    definition = {}
    if batch.group:
        g = GROUPS[batch.group]
        definition["group"] = asdict(g)
        definition["feeds"] = {k: asdict(FEEDS[k]) for k in batch.sources if k in FEEDS}
        modules.append("equity_ops")
        if g.process == "basket":
            modules.append("equity_heavy")
        if g.process in ("provider", "chips", "intraday"):
            modules.append("equity_heavy")
            if g.process == "intraday":
                modules.extend(("equity_minutes", "equity_minute_terms"))
        elif g.process == "restatement":
            modules.extend(("equity_restatements", "pit", "wide_terms"))
        elif g.process not in ("direct", "seats", "roster"):
            modules.extend(("equity_events", "equity_event_terms"))
            if g.process in (
                "issuer",
                "member",
                "industry",
                "sector",
                "basket",
                "profile",
                "leader",
            ):
                modules.append("equity_groups")
    elif batch.key.startswith("pit_"):
        definition["feeds"] = {k: asdict(FEEDS[k]) for k in batch.sources if k in FEEDS}
        modules.extend(("pit", "pit_fields", "wide_terms", "financial_terms"))
    elif batch.key == "moneyflow":
        modules.extend(("moneyflow", "sync"))
    for k in modules:
        if MODULE_HASHES[k] != _digest(_module_path(k)):
            raise RuntimeError(f"运行中检测到实现变化 {k}，请在新进程续跑")
    return {
        "modules": {k: MODULE_HASHES[k] for k in modules},
        "definition": definition,
    }


def signature(data, batch):
    archive = data._research
    h = hashlib.sha256(_encoded([asdict(batch), data.version, _definition(batch)]))
    if batch.group or batch.key.startswith("pit_"):
        h.update(_encoded(archive.bse_aliases))
    for key in batch.sources:
        versions = archive.versions(key)
        if not versions:
            raise FileNotFoundError(f"缺少归档 {key}")
        for part, revisions in versions.items():
            if not batch.relevant(key, part):
                continue
            for v in revisions:
                h.update(
                    json.dumps(
                        [key, part, v.digest, v.file_hash, v.rows, str(v.seen)]
                    ).encode()
                )
    return h.hexdigest()


def _fiscal(data, sample, dest, batch, stats):
    matrix = PITMatrix(
        data._research, sample.base, batch.fields, "disclosed", 270, {}, full_width=True
    )
    for age in sorted(set(matrix.ages.values())):
        spans = Intervals(matrix, sample, age)
        for name in batch.fields:
            if matrix.ages[name] != age:
                continue
            block = spans.materialize(name, matrix.values[:, matrix.keys[name]], stats)
            block.write_parquet(
                dest / f"financial/{name}.parquet",
                compression="zstd",
                compression_level=5,
            )
        del spans


def _flow(data, sample, dest, year, stats):
    w = sample.windows[year]
    panel = data.panel(
        ["is_listed", "has_quote", "amount"], w.start, w.end, include_actions=False
    )
    arrays = flow_arrays(data._research, panel, list(stats), "disclosed")
    sample.dense(year, stats, arrays)
    active = np.zeros(panel.shape, bool)
    for v in arrays.values():
        active |= np.isfinite(v)
    r, c = np.nonzero(active)
    f = pl.DataFrame(
        {
            "trade_date": w.dates[r],
            "ts_code": w.symbols[c],
            **{k: a[r, c] for k, a in arrays.items()},
        }
    ).with_columns(pl.col(pl.Float64).fill_nan(None))
    f.write_parquet(dest / f"moneyflow/{year}.parquet", compression="zstd")


def _write_blocks(path, sample, year, stats, frames):
    # 年内分小块，成品因子不拼出全市场三百列浮点矩阵。
    seen = np.zeros(sample.windows[year].listed.shape, dtype=bool)
    schema = empty(stats).to_arrow().schema
    with pq.ParquetWriter(
        path,
        schema,
        compression="zstd",
        compression_level=4,
        use_dictionary=["ts_code", "trade_date"],
        write_statistics=True,
    ) as writer:
        pending = []
        size = 0
        for frame in frames:
            if not len(frame):
                continue
            sample.frame(year, stats, frame, seen)
            pending.append(frame.sort(["ts_code", "trade_date"]))
            size += frame.estimated_size()
            if size >= 48 * 1024 * 1024:
                writer.write_table(pl.concat(pending).to_arrow(), row_group_size=65536)
                size = 0
                pending.clear()
        if pending:
            writer.write_table(pl.concat(pending).to_arrow(), row_group_size=65536)


def _equity(data, sample, dest, batch, stats):
    group = GROUPS[batch.group]
    names = list(batch.fields)
    archive = data._research
    once = group.process == "fund" or partition_kind(group.sources[0]) in (
        "symbol",
        "bond",
    )
    all_rows = data_block(archive, sample.w, group, names) if once else None
    for year in batch.years:
        w = sample.windows[year]
        if all_rows is not None:
            parts = [
                all_rows.filter(
                    pl.col("trade_date").is_between(pl.lit(w.start), pl.lit(w.end))
                )
            ]
        elif group.process in ("chips", "provider", "intraday"):
            parts = wide_batches(archive, w, group, list(group.items.values()))
        elif group.process in ("industry", "sector", "profile", "leader") or (
            group.process in ("direct", "seats", "roster") and len(names) > 26
        ):
            parts = (data_block(archive, sub, group, names) for sub in w.split(32))
        else:
            parts = [data_block(archive, w, group, names)]
        _write_blocks(
            dest / f"equity/{group.key}/{year}.parquet",
            sample,
            year,
            stats[year],
            parts,
        )
        del parts


def _build(data, sample, dest, batch):
    stats = {year: sample.table(year, batch.fields) for year in batch.years}
    for file in sorted(batch.files):
        (dest / file).parent.mkdir(parents=True, exist_ok=True)
    if batch.key == "base":
        arrays = data.panel(list(batch.fields), include_actions=False)
        for year in batch.years:
            sample.dense(year, stats[year], arrays)
    elif batch.key == "moneyflow":
        for year in batch.years:
            _flow(data, sample, dest, year, stats[year])
    elif batch.key.startswith("pit_"):
        _fiscal(data, sample, dest, batch, stats)
    else:
        _equity(data, sample, dest, batch, stats)
    return sample.records(stats)


def verify_stage(path, batch, token):
    _check_folder(path)
    _regular(path / "stage.json")
    _regular(path / "stage.sha256")
    meta = json.loads((path / "stage.json").read_bytes())
    if meta["signature"] != token or set(meta["files"]) != batch.files:
        raise ValueError(f"{batch.key} 缓存版本或文件不符")
    if set(meta["stats"]) != set(batch.years) or any(
        set(row) != set(batch.fields) or any(set(r) != STAT_KEYS for r in row.values())
        for row in meta["stats"].values()
    ):
        raise ValueError(f"{batch.key} 缓存统计字段不符")
    for key, info in meta["files"].items():
        for ancestor in (path / key).parents:
            _check_folder(ancestor)
            if ancestor == path:
                break
        if _file_info(path / key) != info:
            raise ValueError(f"{batch.key} 缓存摘要不符 {key}")
        schema = (
            {
                "ts_code": pl.String,
                "first_date": pl.String,
                "last_date": pl.String,
                "value": pl.Float64,
            }
            if key.startswith("financial/")
            else empty(batch.fields).schema
        )
        if dict(pl.read_parquet_schema(path / key)) != dict(schema):
            raise ValueError(f"{batch.key} 缓存数据列不符 {key}")
    if _digest(path / "stage.json") != (path / "stage.sha256").read_text().strip():
        raise ValueError(f"{batch.key} 缓存统计摘要不符")
    return meta


def stage(data, sample, root, batch):
    parent = (
        dataset_dir("research", root=root, create=True)
        / "stock_fields_stage"
        / batch.key
    )
    parent.mkdir(parents=True, exist_ok=True)
    _check_folder(parent.parent)
    _check_folder(parent)
    token = signature(data, batch)
    folder = parent / token
    cached = folder.exists()
    LOG.info("%s %s", batch.key, "复核" if cached else "计算")
    if not cached:
        with tempfile.TemporaryDirectory(dir=parent, prefix=".building-") as tmp:
            dest = Path(tmp) / "payload"
            dest.mkdir()
            stats = _build(data, sample, dest, batch)
            _definition(batch)
            files = {k: _file_info(dest / k) for k in sorted(batch.files)}
            meta = dict(signature=token, files=files, stats=stats)
            atomic_json(dest / "stage.json", meta)
            (dest / "stage.sha256").write_text(_digest(dest / "stage.json"))
            if not folder.exists():
                os.rename(dest, folder)
    meta = verify_stage(folder, batch, token)
    return folder, meta, cached


def stages(data, sample, root, selected):
    """同一快照内按批处理，仅保留下一批继续使用的来源索引。"""
    selected = list(selected)
    for i, batch in enumerate(selected):
        following = selected[i + 1].sources if i + 1 < len(selected) else ()
        try:
            yield batch, *stage(data, sample, root, batch)
        finally:
            for name in batch.sources:
                if name not in following:
                    data._research._sources.pop(name, None)
            if not batch.lower or batch.sources != following:
                gc.collect()


def prepare(data, root, keys, years=None):
    """预处理阶段可以在采集中重复运行，签名改变的组会在整包发布时重算。"""
    if data._published is not None:
        raise ValueError("需要本地档案")
    sample = Sample(data)
    results = {}
    selected = select(sample, keys, years)
    for batch, folder, meta, cached in stages(data, sample, root, selected):
        results[batch.key] = dict(
            signature=folder.name,
            cached=cached,
            fields=len(batch.fields),
            objects=len(batch.files),
            bytes=sum(e["size"] for e in meta["files"].values()),
            nonempty=sum(
                any(r[n]["count"] for r in meta["stats"].values()) for n in batch.fields
            ),
        )
    return dict(panel_version=data.version, prepared=results)
