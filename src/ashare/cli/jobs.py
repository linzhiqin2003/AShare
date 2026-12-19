"""CLI 跨进程 FIFO 队列；计算在当前进程执行，不使用 multiprocessing.spawn。"""

import _thread
import ctypes
import fcntl
import json
import os
import sqlite3
import sys
import threading
import time
import uuid
from contextlib import contextmanager

from .core import SCHEMA, CLIError, dumps, readonly_uri, result_root


@contextmanager
def connect(write=False):
    root = result_root()
    if write:
        root.mkdir(parents=True, exist_ok=True)
    path = root / "platform.sqlite3"
    db = sqlite3.connect(
        path if write else readonly_uri(path), uri=not write, timeout=30
    )
    try:
        db.row_factory = sqlite3.Row
        if write:
            # CL1 回归：先切 WAL 再启心跳，避免 Store 初始化被心跳读锁阻塞。
            db.execute("PRAGMA journal_mode=WAL")
        with db:
            if write:
                db.execute(
                    "CREATE TABLE IF NOT EXISTS cli_jobs (id TEXT PRIMARY KEY, command TEXT NOT NULL, status TEXT NOT NULL, created REAL NOT NULL, updated REAL NOT NULL, pid INTEGER NOT NULL, cancel_requested INTEGER NOT NULL DEFAULT 0, result TEXT, error TEXT)"
                )
            yield db
    finally:
        db.close()


def _has_jobs(db):
    return (
        db.execute("SELECT 1 FROM sqlite_master WHERE name='cli_jobs'").fetchone()
        is not None
    )


def read_jobs(limit=50):
    if not (result_root() / "platform.sqlite3").exists():
        return []
    with connect() as db:
        if not _has_jobs(db):
            return []
        return [
            dict(r)
            for r in db.execute(
                "SELECT id,command,status,created,updated,cancel_requested FROM cli_jobs ORDER BY created DESC LIMIT ?",
                (limit,),
            )
        ]


def list_jobs(args):
    if not 1 <= args.limit <= 1000:
        raise CLIError("--limit 须在 1–1000 之间")
    return {"items": read_jobs(args.limit)}


def show(args):
    if not (result_root() / "platform.sqlite3").exists():
        raise CLIError("没有这个 CLI 任务")
    with connect() as db:
        if not _has_jobs(db):
            raise CLIError("没有这个 CLI 任务")
        # 按主键读详情。历史超过原查询上限时才检查最近十万条，保留时间并列时的顺序。
        limit = 100_000
        record = db.execute(
            """
            SELECT * FROM cli_jobs WHERE id=?1 AND (
                (SELECT count(*) FROM cli_jobs) <= ?2 OR
                EXISTS (
                    SELECT 1 FROM (
                        SELECT id FROM cli_jobs ORDER BY created DESC LIMIT ?2
                    ) WHERE id=?1
                )
            )
            """,
            (args.job, limit),
        ).fetchone()
        if record is None or record["id"] != args.job:
            raise CLIError("没有这个 CLI 任务")
        row = dict(record)
    row.pop("pid")
    row["result"] = json.loads(row["result"]) if row["result"] else None
    return row


def cancel(args):
    show(args)
    with connect(True) as db:
        changed = db.execute(
            "UPDATE cli_jobs SET cancel_requested=1,updated=? WHERE id=? AND status IN ('queued','running')",
            (time.time(), args.job),
        ).rowcount
    return {"id": args.job, "cancel_requested": bool(changed)}


def lower_priority():
    priority = {"nice": False, "qos": False}
    try:
        os.nice(max(0, 15 - os.nice(0)))
        priority["nice"] = True
    except OSError:
        pass
    if sys.platform == "darwin":
        try:
            priority["qos"] = (
                ctypes.CDLL(None).pthread_set_qos_class_self_np(0x09, 0) == 0
            )
        except (OSError, AttributeError):
            pass
    return priority


def _update(key, state, *, result=None, error=None):
    with connect(True) as db:
        db.execute(
            "UPDATE cli_jobs SET status=?,updated=?,result=?,error=? WHERE id=?",
            (
                state,
                time.time(),
                dumps(result) if result is not None else None,
                error,
                key,
            ),
        )


def _cancelled(key):
    with connect() as db:
        return bool(
            db.execute(
                "SELECT cancel_requested FROM cli_jobs WHERE id=?", (key,)
            ).fetchone()[0]
        )


def _touch(db, key, stage):
    # 机器休眠时排队进程与心跳一起停顿。恢复原队列位置，不能覆盖取消请求和终态。
    db.execute(
        "UPDATE cli_jobs SET updated=?,"
        "status=CASE WHEN status='interrupted' THEN ? ELSE status END "
        "WHERE id=? AND pid=? AND cancel_requested=0 "
        "AND status IN ('queued','running','interrupted')",
        (time.time(), stage, key, os.getpid()),
    )


def _reap(db):
    # 遇到被 SIGKILL 的队首不永久阻塞。僵尸/重用 PID 由心跳超时兜底。
    for row in db.execute(
        "SELECT id,pid,updated FROM cli_jobs WHERE status IN ('queued','running')"
    ):
        try:
            os.kill(row["pid"], 0)
            stale = time.time() - row["updated"] > 60
        except ProcessLookupError:
            stale = True
        except PermissionError:
            stale = False
        if stale:
            db.execute(
                "UPDATE cli_jobs SET status='interrupted' WHERE id=? AND updated=? "
                "AND status IN ('queued','running')",
                (row["id"], row["updated"]),
            )


def execute(args, handler):
    key, stamp = uuid.uuid4().hex, time.time()
    args.job_id = key
    args.priority = (
        lower_priority() if not args.foreground else {"nice": False, "qos": False}
    )
    with connect(True) as db:
        db.execute(
            "INSERT INTO cli_jobs (id,command,status,created,updated,pid) VALUES (?,?,?,?,?,?)",
            (key, args.command, "queued", stamp, stamp, os.getpid()),
        )
    watcher = stop = None
    try:
        print(
            dumps({"schema": SCHEMA, "event": "job", "id": key, "status": "queued"})
            if args.json
            else f"任务 {key}，等待计算槽位",
            file=getattr(args, "progress_stream", sys.__stderr__),
            flush=True,
        )
        stop = threading.Event()
        stage = "queued"

        def heartbeat():
            while not stop.wait(0.2):
                if _cancelled(key):
                    _thread.interrupt_main()
                    return
                with connect(True) as db:
                    _touch(db, key, stage)

        watcher = threading.Thread(target=heartbeat, daemon=True)
        watcher.start()
        with (result_root() / ".cli-compute.lock").open("a") as handle:
            while True:
                if _cancelled(key):
                    raise KeyboardInterrupt
                with connect(True) as db:
                    _touch(db, key, stage)
                    _reap(db)
                    first = db.execute(
                        "SELECT id FROM cli_jobs WHERE status='queued' ORDER BY created,id LIMIT 1"
                    ).fetchone()
                if first and first[0] == key:
                    try:
                        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        pass
                time.sleep(0.1)
            stage = "running"
            _update(key, stage)
            result = handler(args)
            _update(key, "complete", result=result)
            return result
    except BaseException as error:
        from .core import classify

        _update(
            key,
            "cancelled" if isinstance(error, KeyboardInterrupt) else "failed",
            error=classify(error).category,
        )
        raise
    finally:
        if stop is not None:
            stop.set()
        # 构造或启动失败时没有线程可等待，也不能让 join 覆盖原来的异常。
        if watcher is not None and watcher.ident is not None:
            watcher.join(timeout=2)
