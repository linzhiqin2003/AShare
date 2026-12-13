"""轻量只读查询：元数据、目录和 mmap 单列；不构建面板或全库清单。"""

import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path

from .core import CLIError, readonly_uri, result_root

ADJUSTED_FIELDS = ("open", "high", "low", "close", "vwap", "volume")


def metadata(required=True):
    from ashare.paths import dataset_dir

    folder = dataset_dir("cn") / "panel"
    current = folder / "current.json"
    if not current.exists() and not required:
        return None, None
    version = json.loads(current.read_text())["version"]
    # 元数据中的路径只允许直接子目录。
    if Path(version).name != version or version in (".", ".."):
        raise CLIError("面板版本标记无效", 2, "data_unavailable")
    path = folder / version
    return path, json.loads((path / "metadata.json").read_text())


def data_status(args=None):
    _, meta = metadata(False)
    return {
        "available": bool(meta),
        "version": meta["version"] if meta else None,
        "first": meta["dates"][0] if meta else None,
        "latest": meta["dates"][-1] if meta else None,
        "shape": meta.get("shape") if meta else None,
        "fields": sorted(meta["fields"]) if meta else [],
    }


def locations(args=None):
    from ashare.paths import (
        DATASETS,
        POINTER,
        DataLocationError,
        data_root,
        dataset_dir,
    )

    rows = []
    for name, spec in DATASETS.items():
        redirected = (data_root() / name / POINTER).exists()
        try:
            path = dataset_dir(name)
            readable = path.is_dir() and os.access(path, os.R_OK)
            error = None if readable else "目录尚未创建或不可读"
        except DataLocationError:
            path, readable, error = (
                None,
                False,
                "数据位置不可用；请检查外置盘或 LOCATION.json",
            )
        rows.append(
            {
                "name": name,
                "hot": spec.hot,
                "path": str(path) if path else None,
                "redirected": redirected,
                "readable": readable,
                "error": error,
            }
        )
    return {"items": rows}


def status(args=None):
    from .jobs import read_jobs

    count, running = 0, []
    database = result_root() / "platform.sqlite3"
    if database.exists():
        with closing(sqlite3.connect(readonly_uri(database), uri=True)) as db:
            tables = {
                r[0]
                for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
            }
            if "entries" in tables:
                count = db.execute("SELECT count(*) FROM entries").fetchone()[0]
            if "jobs" in tables:
                running = [
                    dict(id=r[0], status=r[1])
                    for r in db.execute(
                        "SELECT id,status FROM jobs WHERE status IN ('queued','running')"
                    )
                ]
    return {
        "data": data_status(),
        "locations": locations()["items"],
        "library_count": count,
        "jobs": [r for r in read_jobs() if r["status"] in ("queued", "running")],
        "platform_jobs": running,
    }


def fields(args=None):
    from ashare.data import field_specs

    _, meta = metadata(False)
    return {
        "items": [
            {
                "name": name,
                "unit": spec.unit,
                "dtype": spec.dtype,
                "known_at": (meta or {})
                .get("fields", {})
                .get(name, {})
                .get("known_at", spec.known_at),
                "dataset": spec.dataset,
                "available": bool(meta and name in meta["fields"]),
            }
            for name, spec in field_specs().items()
        ]
    }


def field(args):
    for item in fields()["items"]:
        if item["name"] == args.name:
            return item
    raise CLIError("没有这个字段", hint="运行 ashare data fields --json")


def search(args):
    from ashare.platform.language import FIELD_LABELS

    query = args.query.casefold()
    items = [
        r | {"label": FIELD_LABELS.get(r["name"], r["name"])} for r in fields()["items"]
    ]
    _, meta = metadata(False)
    return {
        "fields": [
            r for r in items if query in json.dumps(r, ensure_ascii=False).casefold()
        ],
        "symbols": [
            s for s in (meta or {}).get("symbols", []) if query in s.casefold()
        ],
    }


def day(value):
    from datetime import datetime

    return (
        datetime.strptime(value.replace("-", ""), "%Y%m%d").strftime("%Y%m%d")
        if value
        else None
    )


def quote(args):
    import numpy as np

    if not 1 <= args.days <= 10000:
        raise CLIError("--days 须在 1–10000 之间")
    path, meta = metadata()
    if args.symbol not in meta["symbols"]:
        raise CLIError(
            "面板里没有这个证券",
            2,
            "data_unavailable",
            "运行 ashare data search 代码 --json",
        )
    start, end = day(args.start), day(args.end)
    if start and end and start > end:
        raise CLIError("--start 不能晚于 --end")
    dates = np.asarray(meta["dates"])
    indices = np.flatnonzero(
        (dates >= (start or dates[0])) & (dates <= (end or dates[-1]))
    )[-args.days :]
    column = meta["symbols"].index(args.symbol)
    names = [
        f
        for f in (
            *ADJUSTED_FIELDS,
            "amount",
            "turnover",
            "adj_factor",
        )
        if f in meta["fields"]
    ]
    columns = {
        name: np.load(path / f"{name}.npy", mmap_mode="r", allow_pickle=False)[
            indices, column
        ]
        for name in names
    }
    if args.adjusted:
        if "adj_factor" not in columns:
            raise CLIError("面板缺少复权因子", 2, "data_unavailable")
        factor = columns["adj_factor"].astype(np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            for name in ADJUSTED_FIELDS:
                if name in columns:
                    raw = columns[name]
                    columns[name] = raw / factor if name == "volume" else raw * factor
    return {
        "symbol": args.symbol,
        "version": meta["version"],
        "adjusted": args.adjusted,
        "items": [
            {
                "date": str(dates[index]),
                **{name: values[i].item() for name, values in columns.items()},
            }
            for i, index in enumerate(indices)
        ],
    }
