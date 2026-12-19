"""不可变三表档案与两种可见时钟。磁盘上的日期为 YYYYMMDD，金额为人民币元。"""

import hashlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path

import polars as pl

from ashare.locks import lock

from ..catalog import SYMBOL_ALIASES
from .sources import ITEMS, KEYS, atomic_text, digest

FORMAT = 1
CLOCKS = ("observed", "disclosed")
COL = pl.col
GROUP = ["symbol", "period"]
IDENTITY = ["record_hash", "observed_at", "batch"]


def _date(name):
    return (
        COL(name)
        .cast(pl.String)
        .str.strptime(pl.Date, "%Y%m%d", strict=False)
        .dt.strftime("%Y%m%d")
    )


def _sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def normalize(raw, name, batch):
    """不合日期规则的原始记录仍留档，无可见日，不参与计算。"""
    raw = raw.lazy() if isinstance(raw, pl.DataFrame) else raw
    keys = KEYS + ITEMS[name]
    cols = raw.collect_schema().names()
    if missing := set((*keys, "_fetched_at")) - set(cols):
        raise ValueError(f"{name} 缺少字段 {sorted(missing)}")
    mapping = {a["old"]: a["new"] for a in SYMBOL_ALIASES}
    frame = (
        raw.select(
            *(COL(k).cast(pl.String) for k in KEYS),
            *(COL(k).cast(pl.Float64).fill_nan(None) for k in ITEMS[name]),
            COL("_fetched_at")
            .cast(pl.String)
            .str.to_datetime(time_zone="UTC")
            .alias("observed_at"),
        )
        .with_columns(
            COL("ts_code").replace(mapping).alias("symbol"),
            _date("end_date").alias("period"),
            pl.max_horizontal(_date("ann_date"), _date("f_ann_date")).alias(
                "disclosed"
            ),
            pl.lit(batch).alias("batch"),
            pl.concat_str(pl.lit(name), pl.struct(keys).struct.json_encode())
            .map_elements(_sha, return_dtype=pl.String)
            .alias("record_hash"),
        )
        .collect()
    )
    if frame.filter(
        COL("symbol").is_null()
        | COL("observed_at").is_null()
        | COL("report_type").is_null()
        | ~COL("report_type").is_in(["1", "5"])
        | pl.any_horizontal([COL(k).is_infinite() for k in ITEMS[name]])
    ).height:
        raise ValueError(f"无效合并报表记录 {name}")
    valid = (
        COL("period").str.slice(4).is_in(["0331", "0630", "0930", "1231"])
        & (COL("disclosed") >= COL("period"))
        & (COL("ann_date").is_null() | _date("ann_date").is_not_null())
        & (COL("f_ann_date").is_null() | _date("f_ann_date").is_not_null())
    )
    return frame.with_columns(pl.when(valid).then(COL("disclosed")).alias("disclosed"))


def consolidate(frames):
    """同内容每次抓取均留凭证，重复导入同一批无影响。"""
    return (
        pl.concat(
            [
                f.select(
                    [
                        *IDENTITY,
                        *sorted(set(f.columns) - set(IDENTITY) - {"first_seen_at"}),
                    ]
                )
                for f in frames
            ],
            how="vertical_relaxed",
        )
        .unique(subset=IDENTITY)
        .with_columns(
            COL("observed_at").min().over("record_hash").alias("first_seen_at")
        )
        .sort([*GROUP, "disclosed", *IDENTITY])
    )


def resolve(records, name, clock):
    """按首次可见日形成每份表的稀疏变化。后补旧公告不能覆盖较新的公告。"""
    if clock not in CLOCKS:
        raise ValueError("clock 只能为 observed 或 disclosed")
    known = COL("disclosed")
    if clock == "observed":
        observed = (
            COL("first_seen_at")
            .dt.convert_time_zone("Asia/Shanghai")
            .dt.strftime("%Y%m%d")
        )
        known = pl.max_horizontal(known, observed)
    events = (
        records.lazy()
        .filter(COL("disclosed").is_not_null())
        .unique("record_hash")
        .with_columns(known.alias("available"))
        .sort([*GROUP, "available", "disclosed", "record_hash"])
        .filter(COL("disclosed") == COL("disclosed").cum_max().over(GROUP))
        .filter(COL("disclosed") == COL("disclosed").max().over([*GROUP, "available"]))
    )
    # 同一披露日被分批看见时，必须保留此前已观察到的冲突，不能反写旧样本。
    group = [*GROUP, "disclosed"]
    fields = (*ITEMS[name], "comp_type")
    step = (
        events.group_by([*group, "available"])
        .agg(
            *[
                e
                for k in fields
                for e in (COL(k).min().alias(k), COL(k).max().alias(k + "_hi"))
            ],
            COL("record_hash").sort().alias("new_ids"),
        )
        .sort([*group, "available"])
    )
    if clock == "observed":
        step = step.with_columns(
            *[
                e
                for k in fields
                for e in (
                    COL(k).cum_min().forward_fill().over(group).alias(k),
                    COL(k + "_hi")
                    .cum_max()
                    .forward_fill()
                    .over(group)
                    .alias(k + "_hi"),
                )
            ]
        )
    return (
        step.select(
            *GROUP,
            "available",
            "disclosed",
            "new_ids",
            pl.any_horizontal([COL(k) != COL(k + "_hi") for k in fields])
            .fill_null(False)
            .alias("conflict"),
            ((COL("comp_type") == "1") & (COL("comp_type_hi") == "1"))
            .fill_null(False)
            .alias("industrial"),
            *[
                pl.when(COL(k) == COL(k + "_hi")).then(COL(k)).alias(k)
                for k in ITEMS[name]
            ],
        )
        .sort([*GROUP, "available"])
        .collect()
    )


def _read_batch(folder, name, manifest):
    files = [folder / file for file in manifest if file.startswith(name + "-")]
    if not files:
        raise ValueError("批次缺少 " + name)
    for file in files:
        if digest(file) != manifest[file.name]["sha256"]:
            raise ValueError(f"文件校验失败 {file.name}")
    frames = [
        pl.scan_parquet(file).select(
            *[COL(c).cast(pl.String) for c in KEYS],
            *[COL(c).cast(pl.Float64) for c in ITEMS[name]],
            "_fetched_at",
        )
        for file in files
    ]
    return pl.concat(frames)


def batch_files(folder):
    folder = Path(folder)
    contract = json.loads((folder / "request.json").read_text())
    manifest = json.loads((folder / "batch.json").read_text())
    expected = {
        f"{name}-{kind}-{period}.parquet"
        for name in ITEMS
        for kind in contract["kinds"]
        for period in contract["periods"]
    }
    if (
        set(manifest) != expected
        or not expected
        or any(not re.fullmatch(r"[a-z]+-[15]-\d{8}\.parquet", x) for x in expected)
    ):
        raise ValueError("补抓批次不完整")
    return manifest


def release(root, version=None, *, verify=False):
    """读取固定版清单。摘要覆盖源版本、加工规则及所有已发布文件。"""
    root = Path(root)
    if version is None:
        version = (root / "CURRENT").read_text().strip()
    if not re.fullmatch(r"[a-f0-9]{64}", version):
        raise ValueError("版本号无效")
    path = root / "releases" / version
    text = (path / "manifest.json").read_text()
    if _sha(text) != version:
        raise ValueError("清单校验失败")
    info = json.loads(text)
    if info["format"] != FORMAT:
        raise ValueError("档案格式不支持")
    if verify:
        for file, rec in info["files"].items():
            f = path / file
            if (
                digest(f) != rec["sha256"]
                or pl.scan_parquet(f).select(pl.len()).collect().item() != rec["rows"]
            ):
                raise ValueError(f"档案校验失败 {file}")
    return path, info


def build(root, *, data=None, batches=(), frames=None):
    """导入本地行情库或显式表快照，合并往期观测后原子发布。"""
    if (data is None) == (frames is None):
        raise ValueError("提供 data 或 frames 二者之一")
    root = Path(root)
    if data is not None and root.resolve().is_relative_to(
        Path(data._store.root).resolve()
    ):
        raise ValueError("时点库须独立于行情原始库")
    extras = [(Path(p), batch_files(p)) for p in batches]
    with lock(root / ".publish.lock"):
        prior = None
        sources = {}
        if (root / "CURRENT").exists():
            prior, info = release(root, verify=True)
            sources = info["sources"].copy()
        store = data._store.raw.snapshot() if data is not None else None
        revisions = {}
        if store is not None:
            for name in ITEMS:
                entries = store.entries(name)
                if not entries or any(not store.complete(k) for k in entries):
                    raise ValueError(f"原始库分区未完成 {name}")
                revisions[name] = {
                    k: {x: v[x] for x in ("file_hash", "fetched_at", "rows")}
                    for k, v in entries.items()
                }
        batch_id = (
            _sha(json.dumps(revisions, sort_keys=True))
            if store is not None
            else "input"
        )
        sources[batch_id] = revisions
        extra_sources = []
        for folder, batch in extras:
            b = _sha(json.dumps(batch, sort_keys=True))
            sources[b] = batch
            extra_sources.append((folder, b, batch))
        base = root / "releases"
        base.mkdir(exist_ok=True)
        temp = Path(tempfile.mkdtemp(dir=base, prefix=".building-"))
        try:
            files = {}
            stats = {}

            def save(f, fn):
                f.write_parquet(temp / fn, compression="zstd")
                files[fn] = {"rows": len(f), "sha256": digest(temp / fn)}

            for name in ITEMS:
                new = store.scan(name) if store is not None else frames[name]
                parts = [normalize(new, name, batch_id)]
                for folder, b, manifest in extra_sources:
                    parts.append(
                        normalize(_read_batch(folder, name, manifest), name, b)
                    )
                filename = f"{name}.parquet"
                if prior:
                    parts.append(pl.read_parquet(prior / filename))
                records = consolidate(parts)
                del parts
                if records.is_empty() or not records["disclosed"].is_not_null().any():
                    raise ValueError("无可用财报 " + name)
                save(records, filename)
                stats[name] = dict(
                    observations=len(records),
                    unique=records["record_hash"].n_unique(),
                    invalid=records["disclosed"].null_count(),
                    periods=records["period"].n_unique(),
                    original=records.filter(COL("report_type") == "5")[
                        "record_hash"
                    ].n_unique(),
                    through=records["disclosed"].max(),
                )
                for clock in CLOCKS:
                    timeline = resolve(records, name, clock)
                    stats[name][clock + "_conflicts"] = timeline["conflict"].sum()
                    save(timeline, f"{name}-{clock}.parquet")
                del records, timeline
            text = json.dumps(
                dict(format=FORMAT, sources=sources, files=files, statistics=stats),
                ensure_ascii=False,
                sort_keys=True,
                indent=2,
            )
            (temp / "manifest.json").write_text(text)
            version = _sha(text)
            if not (base / version).exists():
                os.rename(temp, base / version)
            release(root, version, verify=True)
            atomic_text(root / "CURRENT", version + "\n")
            return version
        finally:
            if temp.exists():
                shutil.rmtree(temp)
