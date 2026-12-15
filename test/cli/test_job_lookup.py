"""查询和取消单个 CLI 任务时不把十万条摘要搬进 Python。"""

import json
import sqlite3
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from ashare.cli import jobs
from ashare.cli.core import CLIError


@pytest.fixture
def root(tmp_path, monkeypatch):
    path = tmp_path / "results"
    monkeypatch.setattr(jobs, "result_root", lambda: path)
    return path


def populate(size):
    with jobs.connect(True) as db:
        db.executemany(
            "INSERT INTO cli_jobs(id, command, status, created, updated, pid, result) "
            "VALUES(?, 'cmd', 'complete', ?, 7, 1, ?)",
            ((str(i), i // 5, '{"x":[1,-0.0]}') for i in range(size)),
        )


def test_show_missing_does_not_create_database_or_table(root):
    for stage in ("missing", "empty"):
        if stage == "empty":
            root.mkdir()
            sqlite3.connect(root / "platform.sqlite3").close()
        with pytest.raises(CLIError, match="没有这个 CLI 任务"):
            jobs.show(SimpleNamespace(job="absent"))
        if stage == "missing":
            assert not root.exists()
        else:
            with jobs.connect() as db:
                assert db.execute("select name from sqlite_master").fetchall() == []


def test_single_job_does_not_fetch_other_records(root, monkeypatch):
    populate(128)
    seen = []
    connect = jobs.connect

    @contextmanager
    def trace(write=False):
        with connect(write) as db:

            def row_factory(cursor, row):
                if cursor.description[0][0] == "id":
                    seen.append(row[0])
                return sqlite3.Row(cursor, row)

            db.row_factory = row_factory
            yield db

    monkeypatch.setattr(jobs, "connect", trace)
    row = jobs.show(SimpleNamespace(job="17"))
    assert row["id"] == "17" and "pid" not in row
    assert json.dumps(row["result"]) == '{"x": [1, -0.0]}'
    assert seen == ["17"]


def test_lookup_respects_original_limit_and_ties(root):
    populate(100003)
    # 最早的五个任务创建时间完全相同，十万条边界穿过这一组。
    with jobs.connect() as db:
        rows = db.execute(
            "SELECT id,command,status,created,updated,cancel_requested "
            "FROM cli_jobs ORDER BY created DESC LIMIT 100000"
        )
        allowed = {r[0] for r in rows if int(r[0]) < 5}
    assert len(allowed) == 2
    for i in range(5):
        args = SimpleNamespace(job=str(i))
        if args.job in allowed:
            assert jobs.show(args)["id"] == args.job
        else:
            with pytest.raises(CLIError, match="没有这个 CLI 任务"):
                jobs.show(args)
            with pytest.raises(CLIError, match="没有这个 CLI 任务"):
                jobs.cancel(args)
    assert jobs.show(SimpleNamespace(job="100002"))["id"] == "100002"


def test_cancel_only_updates_target_and_preserves_completed_tasks(root):
    populate(8)
    with jobs.connect(True) as db:
        db.execute(
            "UPDATE cli_jobs SET status='queued', result=NULL WHERE id IN ('2','4')"
        )
    for key, changed in (("2", True), ("7", False)):
        assert jobs.cancel(SimpleNamespace(job=key)) == {
            "id": key,
            "cancel_requested": changed,
        }
    assert [r["id"] for r in jobs.read_jobs() if r["cancel_requested"]] == ["2"]
    with pytest.raises(CLIError, match="没有这个 CLI 任务"):
        jobs.show(SimpleNamespace(job="no such job"))
