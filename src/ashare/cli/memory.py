"""面向 Agent 的轻量探索记忆台账：记录试验次数、字段组覆盖与经济学假设。

存储在 ``result_root() / "exploration_memory.sqlite3"``，与因子库和任务台账共享结果目录，
每次 ``alpha sweep`` 自动写入轻量汇总，防止多轮探索反复撞车并实时给出多重检验 t 阈值。
"""

from __future__ import annotations

import json
import secrets
import sqlite3
from collections import defaultdict
from contextlib import closing
from datetime import datetime
from pathlib import Path
from statistics import NormalDist
from typing import Any

from .core import CLIError, result_root

HYPOTHESIS_STATUSES = ("open", "validated", "rejected", "promoted")


def memory_db_path(root: str | Path | None = None) -> Path:
    base = Path(root) if root is not None else result_root()
    base.mkdir(parents=True, exist_ok=True)
    return base / "exploration_memory.sqlite3"


def _connect(root: str | Path | None = None) -> sqlite3.Connection:
    path = memory_db_path(root)
    conn = sqlite3.connect(path, timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=15000")
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS sweep_sessions (
            id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL,
            hypothesis TEXT NOT NULL,
            family TEXT NOT NULL,
            field_groups TEXT NOT NULL,
            fields_used TEXT NOT NULL,
            total_sims INTEGER NOT NULL,
            passed_count INTEGER NOT NULL,
            survivor_count INTEGER NOT NULL,
            best_sharpe REAL,
            best_expr TEXT,
            mode TEXT NOT NULL,
            job_id TEXT
        );
        CREATE TABLE IF NOT EXISTS tested_expressions (
            digest TEXT PRIMARY KEY,
            expr TEXT NOT NULL,
            family TEXT NOT NULL,
            field_groups TEXT NOT NULL,
            first_seen TEXT NOT NULL,
            last_seen TEXT NOT NULL,
            times_tested INTEGER NOT NULL,
            best_sharpe REAL,
            status TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS hypotheses (
            id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            title TEXT NOT NULL,
            family TEXT NOT NULL,
            status TEXT NOT NULL,
            notes TEXT NOT NULL,
            entries TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_sweep_created ON sweep_sessions(created_at DESC);
        CREATE INDEX IF NOT EXISTS idx_hyp_updated ON hypotheses(updated_at DESC);
        """
    )
    return conn


def infer_field_groups(field_names: set[str] | list[str]) -> list[str]:
    """根据公开字段登记表推断表达式涉及的字段分组（不读取大面板）。"""
    from ashare.data import field_specs, research_field

    base = set(field_specs())
    groups: set[str] = set()
    for name in field_names:
        if name in base:
            groups.add("base")
            continue
        try:
            info = research_field(name)
        except KeyError:
            groups.add("other")
            continue
        kind = info.get("group") or info.get("table") or info.get("kind") or "research"
        if name.startswith("mf_"):
            groups.add("moneyflow")
        elif name.startswith(("fi_", "fin_")):
            groups.add("financial")
        else:
            groups.add(str(kind))
    return sorted(groups) or ["base"]


def record_sweep(
    *,
    variants: dict[str, Any],
    total_sims: int,
    passed_count: int,
    survivors: list[dict[str, Any]],
    mode: str,
    job_id: str | None = None,
    hypothesis: str = "",
    family: str = "",
    root: str | Path | None = None,
) -> str:
    """在每次 alpha sweep 结束时登记探索记录与试验计数。"""
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    sid = f"swp-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(3)}"

    all_fields: set[str] = set()
    for variant in variants.values():
        all_fields.update(getattr(variant.expression, "fields", ()))
    session_groups = infer_field_groups(all_fields)
    fam = (family or "").strip() or (
        session_groups[0] if len(session_groups) == 1 else "+".join(session_groups[:2])
    )
    hyp = (hypothesis or "").strip()

    best_by_expr: dict[str, float] = {}
    for row in survivors:
        sh = (row.get("is") or {}).get("sharpe")
        if sh is not None:
            expr = row.get("expr", "")
            prev = best_by_expr.get(expr)
            if prev is None or float(sh) > prev:
                best_by_expr[expr] = float(sh)

    best_expr = None
    best_sharpe = None
    if best_by_expr:
        best_expr, best_sharpe = max(best_by_expr.items(), key=lambda kv: kv[1])

    with closing(_connect(root)) as conn:
        with conn:
            conn.execute(
                """
                INSERT INTO sweep_sessions
                (id, created_at, hypothesis, family, field_groups, fields_used,
                 total_sims, passed_count, survivor_count, best_sharpe, best_expr, mode, job_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sid,
                    now,
                    hyp,
                    fam,
                    json.dumps(session_groups, ensure_ascii=False),
                    json.dumps(sorted(all_fields), ensure_ascii=False),
                    int(total_sims),
                    int(passed_count),
                    len(survivors),
                    best_sharpe,
                    best_expr,
                    mode,
                    job_id,
                ),
            )
            for digest, variant in variants.items():
                expr = variant.source
                v_groups = infer_field_groups(getattr(variant.expression, "fields", ()))
                sh = best_by_expr.get(expr)
                st = "passed" if sh is not None else "rejected"
                existing = conn.execute(
                    "SELECT times_tested, best_sharpe, status FROM tested_expressions WHERE digest=?",
                    (digest,),
                ).fetchone()
                if existing is None:
                    conn.execute(
                        """
                        INSERT INTO tested_expressions
                        (digest, expr, family, field_groups, first_seen, last_seen,
                         times_tested, best_sharpe, status)
                        VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?)
                        """,
                        (
                            digest,
                            expr,
                            fam,
                            json.dumps(v_groups, ensure_ascii=False),
                            now,
                            now,
                            sh,
                            st,
                        ),
                    )
                else:
                    merged_sh = existing["best_sharpe"]
                    if sh is not None and (merged_sh is None or sh > merged_sh):
                        merged_sh = sh
                    merged_status = (
                        "passed"
                        if existing["status"] == "passed" or st == "passed"
                        else st
                    )
                    conn.execute(
                        """
                        UPDATE tested_expressions
                        SET last_seen=?, times_tested=times_tested+1,
                            best_sharpe=?, status=?
                        WHERE digest=?
                        """,
                        (now, merged_sh, merged_status, digest),
                    )
    return sid


def status(args=None, *, root: str | Path | None = None) -> dict[str, Any]:
    """返回紧凑的全局探索地图：累计试验数、Bonferroni t 门槛、各字段组与家族战绩。"""
    with closing(_connect(root)) as conn:
        totals = conn.execute(
            """
            SELECT count(*) AS sessions,
                   coalesce(sum(total_sims), 0) AS sims,
                   coalesce(sum(passed_count), 0) AS passed
            FROM sweep_sessions
            """
        ).fetchone()
        expr_rows = conn.execute(
            "SELECT family, field_groups, best_sharpe, status, last_seen FROM tested_expressions"
        ).fetchall()
        session_rows = conn.execute(
            "SELECT family, field_groups, best_sharpe, created_at FROM sweep_sessions"
        ).fetchall()
        hyp_rows = conn.execute(
            """
            SELECT id, title, family, status, notes, entries, updated_at
            FROM hypotheses ORDER BY updated_at DESC LIMIT 10
            """
        ).fetchall()

    unique_exprs = len(expr_rows)
    passed_exprs = sum(1 for r in expr_rows if r["status"] == "passed")
    bonferroni_t = round(
        NormalDist().inv_cdf(1.0 - 0.05 / (2.0 * max(1, unique_exprs))), 3
    )

    by_group: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "sessions": 0,
            "unique_exprs": 0,
            "passed": 0,
            "best_sharpe": None,
            "last_seen": None,
        }
    )
    for row in session_rows:
        for grp in json.loads(row["field_groups"]):
            slot = by_group[grp]
            slot["sessions"] += 1
            if slot["last_seen"] is None or row["created_at"] > slot["last_seen"]:
                slot["last_seen"] = row["created_at"]
    for row in expr_rows:
        for grp in json.loads(row["field_groups"]):
            slot = by_group[grp]
            slot["unique_exprs"] += 1
            if row["status"] == "passed":
                slot["passed"] += 1
            sh = row["best_sharpe"]
            if sh is not None and (
                slot["best_sharpe"] is None or sh > slot["best_sharpe"]
            ):
                slot["best_sharpe"] = round(float(sh), 3)

    by_family: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"sessions": 0, "unique_exprs": 0, "passed": 0, "best_sharpe": None}
    )
    for row in session_rows:
        by_family[row["family"]]["sessions"] += 1
    for row in expr_rows:
        slot = by_family[row["family"]]
        slot["unique_exprs"] += 1
        if row["status"] == "passed":
            slot["passed"] += 1
        sh = row["best_sharpe"]
        if sh is not None and (slot["best_sharpe"] is None or sh > slot["best_sharpe"]):
            slot["best_sharpe"] = round(float(sh), 3)

    return {
        "total_sessions": int(totals["sessions"]),
        "total_sims": int(totals["sims"]),
        "unique_expressions": unique_exprs,
        "passed_expressions": passed_exprs,
        "bonferroni_t_threshold": bonferroni_t,
        "by_group": [
            {"group": g, **info}
            for g, info in sorted(
                by_group.items(),
                key=lambda kv: (-kv[1]["unique_exprs"], kv[0]),
            )
        ],
        "by_family": [
            {"family": f, **info}
            for f, info in sorted(
                by_family.items(),
                key=lambda kv: (-kv[1]["unique_exprs"], kv[0]),
            )
        ],
        "recent_hypotheses": [
            {
                "id": r["id"],
                "title": r["title"],
                "family": r["family"],
                "status": r["status"],
                "notes": r["notes"],
                "entries": json.loads(r["entries"]),
                "updated_at": r["updated_at"],
            }
            for r in hyp_rows
        ],
    }


def log(args, *, root: str | Path | None = None) -> dict[str, Any]:
    """分页查询历史 sweep 探索记录，可按家族或字段组过滤。"""
    limit = getattr(args, "limit", 30)
    if not 1 <= limit <= 200:
        raise CLIError("--limit 必须在 1 到 200 之间")
    family_filter = (getattr(args, "family", None) or "").strip()
    group_filter = (getattr(args, "group", None) or "").strip()

    with closing(_connect(root)) as conn:
        rows = conn.execute(
            """
            SELECT id, created_at, hypothesis, family, field_groups, fields_used,
                   total_sims, passed_count, survivor_count, best_sharpe, best_expr, mode
            FROM sweep_sessions
            ORDER BY created_at DESC
            """
        ).fetchall()

    matched = []
    for r in rows:
        groups = json.loads(r["field_groups"])
        if family_filter and r["family"] != family_filter:
            continue
        if group_filter and group_filter not in groups:
            continue
        matched.append(
            {
                "id": r["id"],
                "created_at": r["created_at"],
                "hypothesis": r["hypothesis"],
                "family": r["family"],
                "field_groups": groups,
                "fields_used": json.loads(r["fields_used"]),
                "total_sims": r["total_sims"],
                "passed_count": r["passed_count"],
                "survivor_count": r["survivor_count"],
                "best_sharpe": round(float(r["best_sharpe"]), 3)
                if r["best_sharpe"] is not None
                else None,
                "best_expr": r["best_expr"],
                "mode": r["mode"],
            }
        )
    return {"items": matched[:limit], "total": len(matched)}


def note(args, *, root: str | Path | None = None) -> dict[str, Any]:
    """登记或更新一条研究假设、结论或死胡同，供跨会话复用。"""
    title = (args.title or "").strip()
    if not title or len(title) > 160:
        raise CLIError("假设标题须为 1–160 个字符")
    st = args.status
    if st not in HYPOTHESIS_STATUSES:
        raise CLIError(f"--status 仅支持 {', '.join(HYPOTHESIS_STATUSES)}")
    family = (args.family or "general").strip() or "general"
    notes = (args.notes or "").strip()
    entries = sorted({str(e).strip() for e in (args.entry or []) if str(e).strip()})
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    hid = f"hyp-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(3)}"

    with closing(_connect(root)) as conn:
        with conn:
            conn.execute(
                """
                INSERT INTO hypotheses
                (id, created_at, updated_at, title, family, status, notes, entries)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    hid,
                    now,
                    now,
                    title,
                    family,
                    st,
                    notes,
                    json.dumps(entries, ensure_ascii=False),
                ),
            )
    return {
        "id": hid,
        "title": title,
        "family": family,
        "status": st,
        "notes": notes,
        "entries": entries,
        "updated_at": now,
    }
