"""持有真实连接对象，确保调用结束时已关闭，不依赖循环引用回收的时机。"""

import importlib
import sqlite3
from contextlib import closing

import pytest

from ashare.cli import jobs
from ashare.data.spec import build, check
from ashare.paper.ops.accounts import BacktestRecords
from ashare.platform.storage import Store
from docs.examples.generate_datapackage import SyntheticAdapter


def observe(monkeypatch, fail_on=None):
    connect = sqlite3.connect
    opened = []

    class Connection(sqlite3.Connection):
        def execute(self, sql, *args):
            if fail_on and sql.startswith(fail_on):
                raise sqlite3.OperationalError("测试连接设置失败")
            return super().execute(sql, *args)

    def tracked(*args, **kwargs):
        db = connect(*args, **kwargs, factory=Connection)
        opened.append(db)
        return db

    monkeypatch.setattr(sqlite3, "connect", tracked)
    return opened


def assert_closed(opened):
    assert len(opened) == 1
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        opened[0].execute("SELECT 1")


@pytest.mark.parametrize("interrupted", [False, True])
def test_spec_disposes_temporary_key_database(tmp_path, monkeypatch, interrupted):
    root = tmp_path / "sample"
    build(SyntheticAdapter(), root)
    opened = observe(monkeypatch)
    if interrupted:

        def stop(*args):
            raise RuntimeError("中断校验")

        monkeypatch.setattr(
            importlib.import_module("ashare.data.spec.check"), "declarations", stop
        )
        with pytest.raises(RuntimeError, match="中断校验"):
            check(root)
    else:
        assert check(root)["ok"]
    assert_closed(opened)


@pytest.mark.parametrize("missing", [False, True])
def test_backtest_lookup_closes_reader_on_return(tmp_path, monkeypatch, missing):
    records = BacktestRecords(tmp_path)
    records.path.parent.mkdir()
    with closing(sqlite3.connect(records.path)) as db:
        if not missing:
            db.execute("CREATE TABLE backtests (id TEXT)")
    opened = observe(monkeypatch)
    assert records._query("SELECT COUNT(*) AS n FROM backtests") == (
        [] if missing else [{"n": 0}]
    )
    assert_closed(opened)


@pytest.mark.parametrize("source", ["cli", "platform"])
def test_close_when_connection_setup_fails(tmp_path, monkeypatch, source):
    with closing(Store(tmp_path)) as store:
        monkeypatch.setattr(jobs, "result_root", lambda: tmp_path)
        opened = observe(monkeypatch, "PRAGMA")
        context = jobs.connect(write=True) if source == "cli" else store.connect()
        with pytest.raises(sqlite3.OperationalError, match="测试连接设置失败"), context:
            pytest.fail("设置失败的连接不应交给调用方")
        assert_closed(opened)


def test_backtest_reader_preserves_legacy_column_lookup(tmp_path):
    records = BacktestRecords(tmp_path)
    records.path.parent.mkdir()
    with closing(sqlite3.connect(records.path)) as db, db:
        db.execute(
            "CREATE TABLE backtests(id, name, source, settings, status,"
            " DATA_VERSION, FINISHED)"
        )
        db.execute(
            "INSERT INTO backtests VALUES"
            " ('key', '名称', 'expr', 'invalid', 'complete', 'v1', 77)"
        )
    expected = dict(
        id="key",
        name="名称",
        source="expr",
        settings=None,
        status="complete",
        data_version=None,
        finished=None,
    )
    assert records.completed() == [expected]
    assert records.get("key") == expected
    assert records._query("SELECT 1 AS n, 2 AS n") == [{"n": 1}]
