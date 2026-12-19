"""行情核查表按独立签名预处理，发布时按精确文件集复核。"""

import hashlib
import json
import os
import tempfile
from dataclasses import asdict
from pathlib import Path

import polars as pl

from ashare.paths import dataset_dir

from .equity_sources import FEEDS
from .export_fields import _as_text
from .field_price_audit import TERMS, _blank, export_prices, paths
from .field_stage import MODULE_HASHES, Batch, signature
from .field_stats import Sample
from .stock_fields import _check_folder, _digest, _encoded, _file_info, _regular
from .store import atomic_json

KEY = "audit_prices"
MODULES = ("field_price_stage", "field_price_audit", "equity_read", "equity_ops")


def _token(data, years):
    batch = Batch(KEY, (), tuple(TERMS), tuple(years))
    for k in MODULES:
        if MODULE_HASHES[k] != _digest(Path(__file__).with_name(k + ".py")):
            raise RuntimeError(f"运行中检测到实现变化 {k}，请在新进程续跑")
    settings = [
        signature(data, batch),
        data._research.bse_aliases,
        {k: MODULE_HASHES[k] for k in MODULES},
        [asdict(FEEDS[k]) for k in TERMS],
        list((k, list(t.items())) for k, t in TERMS.items()),
    ]
    return hashlib.sha256(_encoded(settings)).hexdigest()


def verify_prices(path, years, token):
    _check_folder(path)
    for name in ("stage.json", "stage.sha256"):
        _regular(path / name)
    if _digest(path / "stage.json") != (path / "stage.sha256").read_text().strip():
        raise ValueError("行情核查缓存清单摘要不符")
    meta = json.loads((path / "stage.json").read_bytes())
    if meta["signature"] != token or set(meta["files"]) != paths(years) | {
        "price_audit.csv"
    }:
        raise ValueError("行情核查缓存签名或文件集不符")
    for key, expected in meta["files"].items():
        f = path / key
        for parent in f.parents:
            _check_folder(parent)
            if parent == path:
                break
        if _file_info(f) != expected:
            raise ValueError(f"行情核查缓存摘要不符 {key}")
        if key.endswith(".parquet"):
            schema = _blank(TERMS[f.parent.name]).schema
            if list(pl.read_parquet_schema(f).items()) != list(schema.items()):
                raise ValueError(f"行情核查缓存列不符 {key}")
    rows = pl.read_csv(path / "price_audit.csv", infer_schema=False)
    expected = {
        (name, year, col, f"audit/prices/{name}/{year}.parquet")
        for name, terms in TERMS.items()
        for col in terms
        for year in years
    }
    if (
        len(rows) != len(expected)
        or set(rows.select("核查表", "年份", "原列", "文件").iter_rows()) != expected
    ):
        raise ValueError("行情核查目录与数据文件不匹配")
    return meta


def price_stage(data, sample, root):
    if data._published is not None:
        raise ValueError("需要本地档案")
    years = tuple(sample.windows)
    token = _token(data, years)
    parent = (
        dataset_dir("research", root=root, create=True) / "stock_fields_stage" / KEY
    )
    parent.mkdir(parents=True, exist_ok=True)
    _check_folder(parent.parent)
    _check_folder(parent)
    folder = parent / token
    cached = folder.exists()
    if not cached:
        with tempfile.TemporaryDirectory(dir=parent, prefix=".building-") as tmp:
            dest = Path(tmp) / "payload"
            dest.mkdir()
            _as_text(dest / "price_audit.csv", export_prices(data, sample, dest))
            if _token(data, years) != token:
                raise RuntimeError("核查表来源已改变，请重新运行")
            files = {
                k: _file_info(dest / k)
                for k in sorted(paths(years) | {"price_audit.csv"})
            }
            atomic_json(dest / "stage.json", dict(signature=token, files=files))
            (dest / "stage.sha256").write_text(_digest(dest / "stage.json"))
            if not folder.exists():
                os.rename(dest, folder)
    return folder, verify_prices(folder, years, token), cached


def prepare_prices(data, root):
    folder, meta, cached = price_stage(data, Sample(data), root)
    result = dict(
        signature=folder.name,
        cached=cached,
        fields=sum(map(len, TERMS.values())),
        objects=len(meta["files"]),
        bytes=sum(v["size"] for v in meta["files"].values()),
    )
    return dict(panel_version=data.version, prepared={KEY: result})
