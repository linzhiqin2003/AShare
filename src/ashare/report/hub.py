"""统一报告中心：CLI 与 Web 报告查看器共用的本地存储目录。

目录布局（默认位于 ``platform_dir(service=True) / "reports"``，可用 ``ASHARE_REPORTS_DIR`` 覆盖）::

    <reports_root>/
      <report_id>/
        meta.json     # 轻量索引：标题、类型、核心指标、诊断告警、资产标志
        index.html    # 自包含离线 HTML 报告（可直接浏览器打开或由 Web 查看器内嵌）
        summary.png   # 可选高清 PNG 总览图
        data.json     # 可选精简结构化数据
"""

from __future__ import annotations

import json
import math
import os
import re
import secrets
import shutil
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

VALID_KINDS = ("factor", "compare", "backtest")
ALLOWED_ASSETS = ("index.html", "summary.png", "data.json", "meta.json")
ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_SLUG_RE = re.compile(r"[^A-Za-z0-9]+")


def reports_root(base: str | Path | None = None) -> Path:
    """解析报告中心根目录，CLI 与常驻 Web 服务默认指向同一位置。"""
    if base is not None:
        return Path(base)
    override = os.environ.get("ASHARE_REPORTS_DIR")
    if override:
        return Path(override).expanduser()
    from ashare.platform.config import platform_dir

    return platform_dir(service=True) / "reports"


def _clean_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean_json(v) for v in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item") and callable(value.item):
        try:
            return _clean_json(value.item())
        except Exception:
            return value
    return value


def validate_report_id(report_id: str) -> str:
    if not isinstance(report_id, str) or not ID_RE.fullmatch(report_id):
        raise ValueError("报告编号格式无效")
    if report_id in (".", "..") or ".." in report_id:
        raise ValueError("报告编号格式无效")
    return report_id


def make_report_id(kind: str, label: str | None = None) -> str:
    if kind not in VALID_KINDS:
        raise ValueError(f"不支持的报告类型：{kind}")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    token = secrets.token_hex(3)
    slug = ""
    if label:
        raw = _SLUG_RE.sub("-", str(label)).strip("-").lower()
        slug = raw[:24].strip("-")
    parts = [kind, stamp]
    if slug:
        parts.append(slug)
    parts.append(token)
    rid = "-".join(parts)[:80]
    return validate_report_id(rid)


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _atomic_write_json(path: Path, payload: Any) -> None:
    text = json.dumps(_clean_json(payload), ensure_ascii=False, allow_nan=False)
    _atomic_write_bytes(path, (text + "\n").encode("utf-8"))


def _resolve_dir(report_id: str, root: str | Path | None = None) -> Path:
    rid = validate_report_id(report_id)
    base = reports_root(root).resolve()
    target = (base / rid).resolve()
    if target.parent != base:
        raise ValueError("报告路径超出允许范围")
    return target


def save_report(
    *,
    kind: str,
    title: str,
    html: str,
    subtitle: str = "",
    png_bytes: bytes | None = None,
    data: dict[str, Any] | None = None,
    metrics: dict[str, Any] | None = None,
    alerts: list[dict[str, Any]] | None = None,
    expression: str | None = None,
    entries: list[str] | None = None,
    tags: list[str] | None = None,
    source_path: str | Path | None = None,
    report_id: str | None = None,
    root: str | Path | None = None,
) -> dict[str, Any]:
    """原子写入一份报告到报告中心，并返回元数据及本地文件路径。"""
    if kind not in VALID_KINDS:
        raise ValueError(f"不支持的报告类型：{kind}")
    clean_title = str(title).strip() or "未命名报告"
    rid = (
        validate_report_id(report_id)
        if report_id
        else make_report_id(kind, clean_title)
    )
    base = reports_root(root)
    base.mkdir(parents=True, exist_ok=True)
    target = _resolve_dir(rid, base)
    target.mkdir(parents=True, exist_ok=True)

    html_bytes = html.encode("utf-8")
    html_path = target / "index.html"
    _atomic_write_bytes(html_path, html_bytes)

    png_path: Path | None = None
    if png_bytes is not None:
        png_path = target / "summary.png"
        _atomic_write_bytes(png_path, png_bytes)

    data_path: Path | None = None
    if data is not None:
        data_path = target / "data.json"
        _atomic_write_json(data_path, data)

    meta: dict[str, Any] = _clean_json(
        {
            "id": rid,
            "kind": kind,
            "title": clean_title,
            "subtitle": str(subtitle or "").strip(),
            "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "expression": expression,
            "entries": list(entries or []),
            "tags": [str(t).strip() for t in (tags or []) if str(t).strip()],
            "metrics": metrics or {},
            "alerts": list(alerts or []),
            "has_html": True,
            "has_png": png_bytes is not None,
            "has_data": data is not None,
            "html_bytes": len(html_bytes),
            "png_bytes": len(png_bytes) if png_bytes is not None else 0,
            "source_path": str(source_path) if source_path else None,
        }
    )
    _atomic_write_json(target / "meta.json", meta)
    return {
        **meta,
        "dir": str(target),
        "html_path": str(html_path),
        "png_path": str(png_path) if png_path is not None else None,
        "data_path": str(data_path) if data_path is not None else None,
        "viewer_url": f"/#/reports?id={rid}",
    }


def _read_meta(folder: Path) -> dict[str, Any] | None:
    meta_file = folder / "meta.json"
    if not meta_file.is_file():
        return None
    try:
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(meta, dict) or meta.get("id") != folder.name:
        return None
    if meta.get("kind") not in VALID_KINDS:
        return None
    meta["has_html"] = (folder / "index.html").is_file()
    meta["has_png"] = (folder / "summary.png").is_file()
    meta["has_data"] = (folder / "data.json").is_file()
    return meta


def list_reports(
    *,
    kind: str | None = None,
    query: str = "",
    limit: int = 50,
    root: str | Path | None = None,
) -> dict[str, Any]:
    """列出报告中心的报告，返回同源计数与按时间倒序的结果。"""
    if kind is not None and kind not in VALID_KINDS:
        raise ValueError(f"不支持的报告类型：{kind}")
    if limit < 1 or limit > 500:
        raise ValueError("limit 必须在 1 到 500 之间")
    base = reports_root(root)
    rows: list[dict[str, Any]] = []
    if base.is_dir():
        for child in base.iterdir():
            if not child.is_dir() or not ID_RE.fullmatch(child.name):
                continue
            meta = _read_meta(child)
            if meta is not None and meta.get("has_html"):
                rows.append(meta)
    rows.sort(
        key=lambda item: (str(item.get("created_at") or ""), item["id"]), reverse=True
    )

    needle = (query or "").strip().casefold()
    if needle:

        def _matches(item: dict[str, Any]) -> bool:
            haystack = " ".join(
                str(part)
                for part in (
                    item.get("id", ""),
                    item.get("title", ""),
                    item.get("subtitle", ""),
                    item.get("expression") or "",
                    " ".join(item.get("tags") or ()),
                    " ".join(item.get("entries") or ()),
                )
            ).casefold()
            return needle in haystack

        rows = [item for item in rows if _matches(item)]

    counts = {k: 0 for k in VALID_KINDS}
    for item in rows:
        counts[item["kind"]] += 1
    counts["all"] = len(rows)

    filtered = [item for item in rows if kind is None or item["kind"] == kind]
    return {
        "items": filtered[:limit],
        "total": len(filtered),
        "counts": counts,
    }


def get_report(report_id: str, *, root: str | Path | None = None) -> dict[str, Any]:
    target = _resolve_dir(report_id, root)
    meta = _read_meta(target)
    if meta is None:
        raise FileNotFoundError(f"报告不存在：{report_id}")
    return meta


def report_asset(
    report_id: str, filename: str, *, root: str | Path | None = None
) -> Path:
    if filename not in ALLOWED_ASSETS:
        raise ValueError(f"不支持的报告资产：{filename}")
    target = _resolve_dir(report_id, root)
    path = (target / filename).resolve()
    if path.parent != target or not path.is_file():
        raise FileNotFoundError(f"报告资产不存在：{report_id}/{filename}")
    return path


def delete_report(report_id: str, *, root: str | Path | None = None) -> bool:
    target = _resolve_dir(report_id, root)
    if not target.is_dir() or not (target / "meta.json").is_file():
        raise FileNotFoundError(f"报告不存在：{report_id}")
    shutil.rmtree(target)
    return True
