"""清单按需读取的回归：打开句柄的内存、索引查询范围、修订与旧格式兼容。"""

import json
import sqlite3
import tracemalloc
from concurrent.futures import ThreadPoolExecutor

import polars as pl
import pytest

import ashare.data as ad
from ashare.data.aliases import CanonicalStore, alias_context
from ashare.data.manifest import Manifest
from ashare.data.panel import build
from ashare.data.sources.base import FetchResult
from ashare.data.store import Store


def write_bar(store, code, month, day, value, *, partition=None):
    frame = pl.DataFrame({"ts_code": [code], "trade_date": [day], "close": [value]})
    return store.write(
        "index_daily", partition or f"{code}_{month}", {}, FetchResult(frame, "now", 1)
    )


def forbid_full_read(self):
    pytest.fail("局部操作读取了整份清单")


def test_reader_uses_only_requested_manifest_rows(tables, make_store, monkeypatch):
    store = make_store(tables)
    build(store)
    futures_panel = store.root / "futures_panel"
    (futures_panel / "fixture").mkdir(parents=True)
    (futures_panel / "current.json").write_text(json.dumps({"version": "fixture"}))
    (futures_panel / "fixture" / "metadata.json").write_text(
        json.dumps({"version": "fixture", "dates": ["20260105"], "blocks": {}})
    )
    code = "000300.SH"
    write_bar(store, code, "202601", "20260105", 2.0)
    write_bar(store, "000001.SH", "202601", "20260105", 3.0)
    monkeypatch.setattr(Manifest, "read", forbid_full_read)
    reader = ad.open(store.data_root)
    manifest = reader._store._manifest
    statements = []
    manifest.db.set_trace_callback(statements.append)
    assert manifest.cache is None
    assert reader.panel("close")["close"][0, 0] == 10
    assert manifest.cache is None
    assert reader.calendar().collect().height == 4
    assert manifest.cache is None
    assert reader.securities().collect().height == 3
    assert manifest.cache is None
    assert reader.futures().version == "fixture"
    assert manifest.cache is None
    assert not statements

    decoded = []
    original_loads = json.loads

    def track(body, *args, **kwargs):
        entry = original_loads(body, *args, **kwargs)
        if isinstance(entry, dict) and "partition" in entry:
            decoded.append((entry["dataset"], entry["partition"]))
        return entry

    monkeypatch.setattr(json, "loads", track)
    assert reader.table("index_daily", symbols=[code]).collect()["close"].to_list() == [
        2.0
    ]
    assert decoded == [("index_daily", f"{code}_202601")]
    assert manifest.cache is None
    selection = statements[-1]
    plan = [row[-1] for row in manifest.db.execute("EXPLAIN QUERY PLAN " + selection)]
    assert any("SEARCH p USING" in step and "key>? AND key<?" in step for step in plan)
    decoded.clear()
    empty = reader.table("index_daily", symbols=["absent"]).collect()
    assert empty.is_empty() and empty.schema["close"] == pl.Float64
    assert decoded == [("index_daily", f"{code}_202601")]
    decoded.clear()
    assert reader.indexes()["symbol"].to_list() == ["000001.SH", code]
    assert sorted(decoded) == [
        ("index_daily", "000001.SH_202601"),
        ("index_daily", f"{code}_202601"),
    ]
    assert manifest.cache is None
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        manifest.db.execute("CREATE TABLE forbidden (x)")


@pytest.mark.parametrize("market", ["cn", "hk", "us"])
def test_open_heap_is_bounded(tmp_path, market):
    store = Store(tmp_path, market)
    db = store._manifest.db
    body = json.dumps({"dataset": "daily", "padding": "x" * 2048})
    with db:
        db.executemany(
            "INSERT INTO partitions VALUES (?, ?)",
            ((f"daily/{i}", body) for i in range(4096)),
        )
    # 首次导入境外读取模块的开销与清单大小无关。
    ad.open(tmp_path / "empty", market=market)
    tracemalloc.start()
    try:
        reader = ad.open(tmp_path, market=market)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 1024 * 1024
    assert reader._store._manifest.cache is None


def test_prefix_and_point_lookup_parity(tmp_path):
    names = (
        "daily",
        "daily_basic",
        "index_member",
        "index_member_all",
        "fut_daily",
        "futures_daily",
        "index_daily",
    )
    store = Store(tmp_path)
    for name in names:
        for part in ("A_02", "AA_01", "A_01"):
            store.mark(f"{name}/{part}", {"dataset": name, "partition": part})
    store.mark("daily/wrong", {"dataset": "unrelated"})
    assert store._manifest.cache is None
    expected = Store(tmp_path, readonly=True).manifest()
    for source in (Store(tmp_path, readonly=True), store.snapshot()):
        for name in names:
            entries = {k: v for k, v in expected.items() if v.get("dataset") == name}
            assert list(source.entries(name).items()) == list(entries.items())
            for key, value in entries.items():
                assert source.get(key) == value
        assert source.get("missing/key") is None
        assert source.entries("missing") == {}
        if source._snapshot is None:
            assert source._manifest.cache is None
        assert source.entries() == expected

    cold = Store(tmp_path, readonly=True)._manifest
    subset = {k: v for k, v in expected.items() if k.startswith("index_daily/A_")}
    assert cold.entries("index_daily", prefix="A_") == subset
    assert cold.entries("index_daily", prefix="index_daily/A_") == subset
    assert cold.cache is None
    cold.read()
    assert cold.entries("index_daily", prefix="A_") == subset


def test_literal_partition_prefixes(tmp_path):
    manifest = Store(tmp_path)._manifest
    for prefix in ("a_%", "A_%", "中", "\ud7ff", "\ue000", "\U0010ffff"):
        key = "daily/" + prefix + "x"
        manifest.put(key, {"dataset": "daily", "key": key})
    for prefix in ("a_%", "A_%", "中", "\ud7ff", "\ue000", "\U0010ffff"):
        assert list(manifest.entries("daily", prefix)) == ["daily/" + prefix + "x"]
    assert manifest.cache is None


@pytest.mark.parametrize("closed", [False, True])
def test_snapshot_and_lazy_reader_pin_revisions(tmp_path, closed):
    writer = Store(tmp_path)
    key = "index_daily/000300.SH_202601"
    before = write_bar(writer, "000300.SH", "202601", "20260105", 1.0)
    frozen = writer.snapshot()
    version = frozen.version
    if closed:
        writer._manifest.db.close()
    files = set(writer.root.iterdir())
    reader = ad.open(tmp_path)
    assert reader._store._manifest.cache is None
    assert set(writer.root.iterdir()) == files
    writer = Store(tmp_path)
    after = write_bar(writer, "000300.SH", "202601", "20260105", 2.0)
    write_bar(writer, "000001.SH", "202602", "20260202", 3.0)
    writer._manifest.db.execute("PRAGMA wal_checkpoint(PASSIVE)")
    assert writer.get(key) == after
    for view in (frozen, reader._store):
        assert view.get(key) == before
        assert view.get("index_daily/000001.SH_202602") is None
        assert list(view.entries("index_daily")) == [key]
        assert view.read("index_daily")["close"].to_list() == [1.0]
        assert view.version == version
    assert reader.version == version != writer.version
    assert ad.open(tmp_path).version == writer.version


def test_legacy_json(tmp_path):
    root = tmp_path / "cn"
    root.mkdir()
    entries = {
        "daily/x": {"dataset": "daily", "status": "complete", "content_hash": "old"},
        "daily_basic/x": {"dataset": "daily_basic", "status": "pending"},
    }
    path = root / "manifest.json"
    path.write_text(json.dumps(entries))
    reader = ad.open(tmp_path)
    assert reader._store._manifest.db is None
    assert reader._store.get("daily/x") == entries["daily/x"]
    assert reader._store.get("daily/missing") is None
    assert list(reader._store.entries("daily")) == ["daily/x"]
    assert reader._store.manifest() == entries
    assert list(root.iterdir()) == [path]
    assert Store(tmp_path).version == reader.version


def test_cached_and_cold_writers_see_external_commits(tmp_path, monkeypatch):
    a, b = Store(tmp_path), Store(tmp_path)
    key = "index_daily/000300.SH_202601"
    with monkeypatch.context() as ctx:
        ctx.setattr(Manifest, "read", forbid_full_read)
        first = write_bar(a, "000300.SH", "202601", "20260105", 1.0)
        assert b.get(key) == first
        assert b.complete(key)
        b.confirm(key, "已核对")
        assert a.get(key)["quality_state"] == "confirmed"
        assert a._manifest.cache is b._manifest.cache is None
    assert a.manifest()[key]["quality_state"] == "confirmed"
    b.mark(key, {"note": "修订"})
    assert a.get(key)["note"] == "修订"
    b.mark(key, {"note": "再次修订"})
    assert a.entries("index_daily")[key]["note"] == "再次修订"
    b.mark("daily/other", {"dataset": "daily"})
    a.mark(key, {"local": True})
    assert a.manifest()["daily/other"] == b.get("daily/other")
    assert a.manifest()[key] == b.get(key)


@pytest.mark.parametrize("legacy", [False, True])
def test_monthly_selection_keeps_order_and_mixed_legacy_partitions(tmp_path, legacy):
    store = Store(tmp_path)
    for part, code, day, close in [
        ("B_202602", "B", "20260202", 1.0),
        ("mixed", "A", "20260105", 2.0),
        ("A_202601", "A", "20260105", 3.0),
        ("BA_202601", "BA", "20260105", 4.0),
        ("B_202601", "B", "20260105", 5.0),
    ]:
        write_bar(store, code, "", day, close, partition=part)
    if legacy:
        # 旧格式以 JSON 对象中的键顺序拼表，夹具与上面的 SQLite 行序相同。
        (store.root / "manifest.json").write_text(json.dumps(store.manifest()))
        store._manifest.db.close()
        store.manifest_path.unlink()
    reader = ad.open(tmp_path)
    for codes, values in [(["B", "A", "B"], [1, 2, 3, 5]), (["A"], [2, 3])]:
        assert (
            reader.table("index_daily", symbols=codes).collect()["close"].to_list()
            == values
        )
    for codes in ([], ["absent"]):
        empty = reader.table("index_daily", symbols=codes).collect()
        assert not len(empty)
        assert empty.schema == reader.table("index_daily").collect_schema()
    assert (reader._store._manifest.cache is None) == (not legacy)


def test_concurrent_point_and_range_reads(tmp_path):
    stores = [Store(tmp_path), Store(tmp_path)]
    key = "daily/day"
    stores[0].mark(key, {"dataset": "daily"})

    def update(i):
        store = stores[i % 2]
        field = f"field_{i}"
        store.mark(key, {field: i})
        assert store.get(key)[field] == i
        assert store.entries("daily")[key][field] == i

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(update, range(20)))
    assert stores[0].get(key) == {"dataset": "daily"} | {
        f"field_{i}": i for i in range(20)
    }
    assert all(store._manifest.cache is None for store in stores)


def test_replacement_preserves_live_dictionary_order(tmp_path):
    store = Store(tmp_path)
    for code, value in (("A", 1), ("B", 2), ("A", 3)):
        write_bar(store, code, "202601", "20260105", value)
    # 原写者在字典中替换 A，位置不变；新句柄按 SQLite REPLACE 后的磁盘行序读。
    assert store.scan("index_daily", codes={"A", "B"}).collect()["close"].to_list() == [
        3,
        2,
    ]
    assert store._manifest.cache is None
    assert list(store.entries("index_daily")) == [
        "index_daily/A_202601",
        "index_daily/B_202601",
    ]
    assert store.snapshot().read("index_daily")["close"].to_list() == [3, 2]
    assert ad.open(tmp_path).table("index_daily").collect()["close"].to_list() == [2, 3]


def test_alias_context_and_canonical_scan(tables, make_store, monkeypatch):
    import ashare.data.aliases as aliases

    alias = dict(old="OLD", new="000003.SZ", old_last="20260105", switch="20260106")
    monkeypatch.setattr(aliases, "SYMBOL_ALIASES", [alias])
    for name in ("daily", "adj_factor"):
        old = (pl.col("trade_date") < alias["switch"]) & (
            pl.col("ts_code") == alias["new"]
        )
        if name == "adj_factor":
            tables[name] = tables[name].with_columns(
                pl.when(old)
                .then(pl.col("adj_factor") / 2)
                .otherwise(pl.col("adj_factor"))
            )
        tables[name] = tables[name].with_columns(
            pl.when(old)
            .then(pl.lit(alias["old"]))
            .otherwise(pl.col("ts_code"))
            .alias("ts_code")
        )
    store = make_store(tables)
    monkeypatch.setattr(Manifest, "read", forbid_full_read)
    assert alias_context(store) == [
        alias | {"factor_scale": 2, "old_close": 10, "new_previous_close": 10}
    ]
    canonical = CanonicalStore(store)
    factors = canonical.scan("adj_factor", alias["old_last"], alias["switch"]).collect()
    assert factors.filter(pl.col("ts_code") == alias["new"])[
        "adj_factor"
    ].to_list() == [1.0, 1.0]
    assert alias["old"] not in factors["ts_code"]
    assert store._manifest.cache is None


def test_last_reader_releases_wal_without_cyclic_gc(tmp_path):
    """短命读者不得把读事务留给 SQLite 连接的下一轮循环回收。"""
    writer = Store(tmp_path)
    writer.mark("daily/a", {"idx": 1})
    reader = Store.open_reader(tmp_path, "cn")
    alias = reader.snapshot()
    writer.mark("daily/a", {"idx": 2})
    del reader
    assert alias._manifest.get("daily/a") == {"idx": 1}
    db = writer._manifest.db
    _, pages, done = db.execute("PRAGMA wal_checkpoint(PASSIVE)").fetchone()
    assert pages > done
    # 即使还有连接对象的外部引用，最后一个清单持有者释放后也应关闭。
    connection = alias._manifest.db
    del alias
    _, pages, done = db.execute("PRAGMA wal_checkpoint(PASSIVE)").fetchone()
    assert pages == done
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        connection.execute("SELECT 1")
    assert writer.get("daily/a") == {"idx": 2}


@pytest.mark.parametrize("mode", ["writer", "readonly", "pinned"])
def test_manifest_closes_owned_connection(tmp_path, mode):
    store = Store(tmp_path)
    if mode != "writer":
        store._manifest.db.close()
        store = (
            Store(tmp_path, readonly=True)
            if mode == "readonly"
            else Store.open_reader(tmp_path, "cn")
        )
    db = store._manifest.db
    assert db.execute("SELECT 1").fetchone() == (1,)
    del store
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        db.execute("SELECT 1")
