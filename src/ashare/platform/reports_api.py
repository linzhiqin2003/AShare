"""报告中心只读查看与删除 API：面向 Web 报告查看器，直读统一报告目录。"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse, Response

from ashare.report import hub

router = APIRouter()


def _root(request: Request) -> Path:
    override = os.environ.get("ASHARE_REPORTS_DIR")
    if override:
        return Path(override).expanduser()
    return request.app.state.store.root / "reports"


@router.get("/api/reports")
def list_reports_route(
    request: Request,
    kind: Literal["factor", "compare", "backtest"] | None = None,
    query: str = Query("", max_length=200),
    limit: int = Query(50, ge=1, le=200),
):
    return hub.list_reports(
        kind=kind,
        query=query,
        limit=limit,
        root=_root(request),
    )


@router.get("/api/reports/{report_id}")
def get_report_route(report_id: str, request: Request):
    try:
        return hub.get_report(report_id, root=_root(request))
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(404, "没有找到这份报告") from exc


@router.get("/api/reports/{report_id}/html")
def get_report_html_route(report_id: str, request: Request):
    try:
        path = hub.report_asset(report_id, "index.html", root=_root(request))
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(404, "报告页面不存在") from exc
    return Response(
        path.read_bytes(),
        media_type="text/html; charset=utf-8",
        headers={
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
        },
    )


@router.get("/api/reports/{report_id}/png")
def get_report_png_route(report_id: str, request: Request):
    try:
        path = hub.report_asset(report_id, "summary.png", root=_root(request))
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(404, "该报告未生成静态图") from exc
    return FileResponse(
        path,
        media_type="image/png",
        headers={"Cache-Control": "no-store"},
    )


@router.delete("/api/reports/{report_id}")
def delete_report_route(report_id: str, request: Request):
    try:
        hub.delete_report(report_id, root=_root(request))
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(404, "没有找到这份报告") from exc
    return {"deleted": report_id}
