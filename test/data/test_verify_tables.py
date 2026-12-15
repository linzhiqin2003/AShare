"""原始库独立校验只在同一次调用内复用稳定的分区。"""

import asyncio
from collections import Counter

import polars as pl
import pytest
from futures_fixtures import DAYS
from test_fund_data import fake_stock_closes
from test_fund_fixtures import FakeFundTushare

from ashare.data import _verify_tables, cb_panel
from ashare.data._verify_tables import read_table
from ashare.data.fund_panel import build_funds
from ashare.data.fund_sync import sync_funds
from ashare.data.fund_verify import verify_funds
from ashare.data.store import Store


def _synced(tmp_path):
    store = Store(tmp_path)
    asyncio.run(sync_funds(FakeFundTushare(), store, DAYS[0], DAYS[-1]))
    return store


def test_decode_each_raw_partition_once_per_report(tmp_path, monkeypatch):
    store = _synced(tmp_path)
    monkeypatch.setattr(cb_panel, "stock_closes", fake_stock_closes)
    build_funds(store)
    files = {
        store.root / e["file"]: e["dataset"]
        for e in store.manifest().values()
        if e.get("status") == "complete" and e["rows"]
    }
    # 可转债发行和股本变动只核对文件哈希，原校验没有解析这两张表。
    expected = Counter(
        path for path, name in files.items() if name not in {"cb_issue", "cb_share"}
    )
    assert expected
    calls = Counter()
    read = pl.read_parquet

    def counted(path, *args, **kwargs):
        if path in files:
            calls[path] += 1
        return read(path, *args, **kwargs)

    monkeypatch.setattr(pl, "read_parquet", counted)
    for _ in range(2):
        calls.clear()
        report = verify_funds(store, known={}, write=False)
        manifest = report["checks"]["manifest_files"]
        assert manifest["checked"] == len(store.manifest())
        assert manifest["verdict"] == "pass"
        assert calls == expected


def test_changed_order_revision_and_file_replacement(tmp_path, monkeypatch):
    store = Store(tmp_path)
    name = "fund_daily"
    for i in (1, 2):
        path = store.root / f"{i}.parquet"
        pl.DataFrame({"row": [i]}).write_parquet(path)
        store.mark(
            f"{name}/{i}",
            {
                "dataset": name,
                "status": "complete",
                "rows": 1,
                "partition": str(i),
                "file": path.name,
                "file_hash": str(i),
            },
        )
    snapshot = store.snapshot()
    tables = {}

    def rows():
        return read_table(snapshot, name, tables)["row"].to_list()

    assert rows() == [1, 2]
    manifest = snapshot.manifest()
    read = pl.read_parquet
    calls = []

    def counted(path):
        calls.append(path.name)
        return read(path)

    monkeypatch.setattr(pl, "read_parquet", counted)
    assert rows() == [1, 2]
    assert calls == []
    manifest[f"{name}/2"]["content_hash"] = "changed"
    assert rows() == [1, 2]
    assert calls == ["1.parquet", "2.parquet"]
    manifest[f"{name}/1"] = manifest.pop(f"{name}/1")
    assert rows() == [2, 1]
    manifest[f"{name}/1"]["status"] = "pending"
    assert rows() == [2]
    path = store.root / "2.parquet"
    replacement = store.root / "new.parquet"
    pl.DataFrame({"row": [3]}).write_parquet(replacement)
    replacement.replace(path)
    assert rows() == [3]
    path.unlink()
    assert read_table(snapshot, name, tables).is_empty()
    assert not tables
    pl.DataFrame({"row": [4]}).write_parquet(path)
    assert rows() == [4]


def test_partial_read_is_retried_and_projection_does_not_poison_full_read(
    tmp_path, monkeypatch
):
    store = _synced(tmp_path)
    tables = {}
    name = "fund_daily"
    expected = read_table(store, name)
    read = pl.read_parquet
    attempts = 0

    def fail_once(path):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise OSError("临时读取错误")
        return read(path)

    monkeypatch.setattr(pl, "read_parquet", fail_once)
    keys = ("ts_code", "trade_date")
    assert 0 < len(read_table(store, name, tables)) < len(expected)
    assert not tables
    assert read_table(store, name, tables, retain=keys).equals(expected)
    n = attempts
    assert read_table(store, name, tables, columns=keys).equals(expected.select(keys))
    assert attempts == n
    assert read_table(store, name, tables).equals(expected)
    assert attempts == n + len([e for e in store.entries(name).values() if e["rows"]])


@pytest.mark.parametrize(
    ("dates", "split"),
    [
        (["d"] * 5 + ["b"] * 4 + ["a"] * 6, True),
        (["d"] * 5 + [None] * 4 + ["a"] * 6, True),
        (["d"] * 5 + ["b"] * 4 + ["d"] * 2, False),
        ([None] * 5 + ["b"] * 4 + [None] * 2, False),
        (["a"] * 9 + ["z"], False),
        (list("abacdefghijk"), True),
    ],
)
def test_duplicate_keys_only_split_disjoint_days(monkeypatch, dates, split):
    monkeypatch.setattr(_verify_tables, "_BATCH", 8)
    frame = pl.DataFrame(
        {"trade_date": dates, "extra": range(len(dates)), "ts_code": ["x"] * len(dates)}
    )
    keys = ("ts_code", "trade_date")
    assert bool(_verify_tables._day_blocks(frame["trade_date"])) == split
    expected = frame.filter(pl.struct(keys).is_duplicated()).select(keys)
    assert _verify_tables.duplicate_keys(frame, keys).equals(expected)


def test_duplicate_keys_preserve_every_example_in_order(monkeypatch):
    monkeypatch.setattr(_verify_tables, "_BATCH", 7)
    keys = ("ts_code", "trade_date")
    for dates in (["d", "a", "c", None], [4, 1, 3, None]):
        frame = pl.DataFrame(
            {
                "trade_date": [day for day in dates for _ in range(5)],
                "ts_code": [None, "z", "a", "z", None] * len(dates),
            }
        )
        expected = frame.filter(pl.struct(keys).is_duplicated()).select(keys)
        assert _verify_tables.duplicate_keys(frame, keys).equals(expected)
        assert len(expected) == 16
