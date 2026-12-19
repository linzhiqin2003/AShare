"""轻量只读查询：元数据、目录和 mmap 单列；不构建面板或全库清单。"""

import csv
import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path

from .core import CLIError, dumps, readonly_uri, result_root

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


def fields(args=None, *, include_research=False):
    from ashare.data import (
        field_specs,
        published_fields,
        research_field,
        research_fields,
    )

    recent = getattr(args, "min_recent", None)
    train = getattr(args, "min_train", None)
    groups = set(getattr(args, "group", None) or ())
    required = set(getattr(args, "require_flag", None) or ())
    excluded = set(getattr(args, "exclude_flag", None) or ())
    days = getattr(args, "min_recent_cs_days", None)
    tier = getattr(args, "tier", None)
    unique = getattr(args, "unique_values", False)
    varying = getattr(args, "varying_only", False) or unique
    summary = getattr(args, "summary", False)
    names_only = getattr(args, "names_only", False)
    limit = getattr(args, "limit", None)
    offset = getattr(args, "offset", 0) or 0
    output = getattr(args, "output", None)
    if recent is not None and not 0 <= recent <= 1:
        raise CLIError("--min-recent 必须在 0 到 1 之间")
    if train is not None and not 0 <= train <= 1:
        raise CLIError("--min-train 必须在 0 到 1 之间")
    if required & excluded:
        raise CLIError("同一个质量标记不能同时要求和排除")
    if days is not None and not 0 <= days <= 252:
        raise CLIError("--min-recent-cs-days 必须在 0 到 252 之间")
    if summary and names_only:
        raise CLIError("--summary 和 --names-only 不能同时使用")
    if offset < 0:
        raise CLIError("--offset 不能为负")
    if limit is not None and limit < 1:
        raise CLIError("--limit 必须大于 0")
    if summary and (limit is not None or offset > 0):
        raise CLIError("--summary 不能与 --limit 或 --offset 同时使用")
    filter_release = bool(
        tier
        or summary
        or varying
        or groups
        or required
        or excluded
        or train is not None
        or days is not None
        or recent is not None
    )
    _, meta = metadata(False)
    result = {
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
    if filter_release or include_research or getattr(args, "include_research", False):
        try:
            package = published_fields(meta, explicit=filter_release)
        except ValueError as exc:
            raise CLIError(str(exc), 2, "data_unavailable") from exc
        if filter_release and (not package or package["edition"] != 2):
            raise CLIError(
                "筛选需要与行情匹配的第二版下载目录",
                2,
                "data_unavailable",
                hint="运行 ashare data oss pull --scope cn-panel,cn-fields",
            )
        included = None
        if package:
            included = research_fields(edition=package["edition"])
        for name in research_fields():
            item = research_field(name)
            result["items"].append(
                item
                | {
                    "dataset": item.get("table", "derived"),
                    "available": name in included if included is not None else None,
                }
            )
        if package and package["edition"] == 2:
            result["version"] = package["version"]
            for item in result["items"]:
                score = package["quality"][item["name"]]
                item.update(
                    coverage=score["全期覆盖率"],
                    quality=score,
                    nonempty=bool(score["有值"]),
                )
    if filter_release:
        scores = [item["quality"] for item in result["items"]]
        unknown = groups - {s["分组"] for s in scores}
        if unknown:
            raise CLIError(
                f"下载版不存在字段组 {sorted(unknown)}",
                hint="运行 ashare data fields --summary --json",
            )
        unknown = (required | excluded) - {
            k for s in scores for k in s["质量标记"].split("、")
        }
        if unknown:
            raise CLIError(
                f"下载版未出现质量标记 {sorted(unknown)}",
                hint="运行 ashare data fields --summary --json",
            )

        def selected(score):
            flags = set(score["质量标记"].split("、"))
            return (
                (not tier or score["筛选层"] == tier)
                and (not groups or score["分组"] in groups)
                and required <= flags
                and not excluded & flags
                and (
                    train is None
                    or (
                        score["训练期TOP1800覆盖率"] is not None
                        and score["训练期TOP1800覆盖率"] >= train
                    )
                )
                and (not varying or (score["非恒定"] and score["表达式可用"]))
                and (
                    recent is None
                    or (
                        score["近252日覆盖率"] is not None
                        and score["近252日覆盖率"] >= recent
                    )
                )
                and (days is None or score["近252日足20只有差异日数"] >= days)
            )

        result["items"] = [
            item for item in result["items"] if selected(item["quality"])
        ]
        if unique:
            representatives = {}
            for item in sorted(result["items"], key=lambda entry: entry["name"]):
                if "同值参照" not in item["quality"]:
                    raise CLIError("此版未提供全期同值核查")
                key = item["quality"]["同值参照"] or item["name"]
                representatives.setdefault(key, item)
            result["items"] = list(representatives.values())
        if summary:
            from collections import Counter

            rows = [item["quality"] for item in result.pop("items")]
            result.update(
                count=len(rows),
                nonempty=sum(r["有值"] for r in rows),
                varying_expression=sum(r["非恒定"] * r["表达式可用"] for r in rows),
                distinct_varying_expression=len(
                    {
                        r.get("同值参照") or r["字段"]
                        for r in rows
                        if r["非恒定"] and r["表达式可用"]
                    }
                )
                if not scores or "同值参照" in scores[0]
                else None,
                cross_section=sum(
                    r["表达式可用"] for r in rows if r["足20只有差异日数"] >= 60
                ),
                recent_cross_section=sum(
                    r["表达式可用"] for r in rows if r["近252日足20只有差异日数"] >= 60
                ),
                tiers=dict(Counter(r["筛选层"] for r in rows)),
                groups=dict(Counter(r["分组"] for r in rows)),
                flags=dict(Counter(k for r in rows for k in r["质量标记"].split("、"))),
            )
    if names_only:
        result["items"] = [item["name"] for item in result["items"]]
    if "items" in result and (limit is not None or offset > 0):
        total = len(result["items"])
        end = offset + limit if limit is not None else None
        result["items"] = result["items"][offset:end]
        result["total"] = total
        result["offset"] = offset
        result["limit"] = limit
        result["truncated"] = offset + len(result["items"]) < total
    if output:
        out_path = Path(output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        suffix = out_path.suffix.lower()
        if "items" in result and suffix == ".csv":
            rows = result["items"]
            with out_path.open("w", newline="", encoding="utf-8") as stream:
                if names_only:
                    writer = csv.writer(stream)
                    writer.writerow(["name"])
                    for name in rows:
                        writer.writerow([name])
                else:
                    cols = [
                        "name",
                        "dataset",
                        "unit",
                        "dtype",
                        "known_at",
                        "available",
                        "coverage",
                        "nonempty",
                    ]
                    writer = csv.DictWriter(
                        stream, fieldnames=cols, extrasaction="ignore"
                    )
                    writer.writeheader()
                    for row in rows:
                        writer.writerow(row)
        elif "items" in result and names_only and suffix == ".txt":
            out_path.write_text("\n".join(result["items"]) + "\n", encoding="utf-8")
        else:
            out_path.write_text(dumps(result) + "\n", encoding="utf-8")
        compact = {
            "output": str(out_path),
            "count": len(result["items"])
            if "items" in result
            else result.get("count", 0),
        }
        if "version" in result:
            compact["version"] = result["version"]
        if "total" in result:
            compact["total"] = result["total"]
        return compact
    return result


def field(args):
    for item in fields(include_research=True)["items"]:
        if item["name"] == args.name:
            return item
    raise CLIError(
        "没有这个字段", hint="运行 ashare data fields --include-research --json"
    )


def search(args):
    from ashare.platform.language import FIELD_LABELS

    limit = getattr(args, "limit", None)
    if limit is not None and limit < 1:
        raise CLIError("--limit 必须大于 0")
    query = args.query.casefold()
    items = [
        r | {"label": FIELD_LABELS.get(r["name"], r["name"])}
        for r in fields(include_research=True)["items"]
    ]
    _, meta = metadata(False)
    matched_fields = [
        r for r in items if query in json.dumps(r, ensure_ascii=False).casefold()
    ]
    matched_symbols = [
        s for s in (meta or {}).get("symbols", []) if query in s.casefold()
    ]
    if limit is not None:
        return {
            "fields": matched_fields[:limit],
            "symbols": matched_symbols[:limit],
            "total_fields": len(matched_fields),
            "total_symbols": len(matched_symbols),
            "truncated": len(matched_fields) > limit or len(matched_symbols) > limit,
        }
    return {
        "fields": matched_fields,
        "symbols": matched_symbols,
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
