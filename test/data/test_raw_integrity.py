"""原始分区不能以坏文件的新哈希确认完整，也不能重写健康历史修订。"""

import hashlib
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import polars as pl
import pytest

from ashare.data.sources.base import FetchResult
from ashare.data.store import Store

DAY = "20260102"
KEY = f"daily/{DAY}"


def _result(price=10.0, when="first", day=DAY):
    table = pl.DataFrame(
        dict(
            ts_code=["A", "B", "C"],
            trade_date=[day] * 3,
            close=[price, None, -0.0],
            note=["一条超过十二字节的记录", None, "C"],
        )
    )
    return FetchResult(table, when, 1)


def _write(store, price=10.0, when="first", day=DAY):
    return store.write("daily", day, {"day": day}, _result(price, when, day))


def _check(store, price):
    assert store.complete(KEY)
    entry = store.get(KEY)
    path = store.root / entry["file"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["file_hash"]
    table = store.read("daily").sort("ts_code")
    assert table.drop("_fetched_at").equals(_result(price).table)
    assert np.signbit(table["close"][2])
    return table


@pytest.mark.parametrize("historical", [False, True])
@pytest.mark.parametrize("damage", ["short", "wrong", "sign", "no_timestamp"])
def test_refetch_repairs_wrong_revision(tmp_path, historical, damage):
    store = Store(tmp_path)
    first = _write(store)
    path = store.root / first["file"]
    if historical:
        other = _write(store, 12.0, "second")
        pinned = store.snapshot()
        other_bytes = (store.root / other["file"]).read_bytes()

    if damage == "short":
        path.write_bytes(b"broken")
    else:
        frame = pl.read_parquet(path)
        if damage == "wrong":
            frame = frame.with_columns(pl.lit(88.0).alias("close"))
        if damage == "sign":
            frame = frame.with_columns(pl.col("close").abs())
        if damage == "no_timestamp":
            frame = frame.drop("_fetched_at")
        frame.write_parquet(path)
    damaged = path.read_bytes()
    if not historical:
        assert not store.complete(KEY)
    refreshed = _write(store, when="third")
    assert refreshed["content_hash"] == first["content_hash"]
    assert refreshed["file"] == first["file"]
    assert path.read_bytes() != damaged
    assert _check(store, 10.0)["_fetched_at"].to_list() == ["third"] * 3
    if historical:
        _check(pinned, 12.0)
        assert (store.root / other["file"]).read_bytes() == other_bytes


def test_healthy_old_revision_keeps_first_file_and_frozen_view(tmp_path):
    store = Store(tmp_path)
    first = _write(store)
    path = store.root / first["file"]
    pinned = store.snapshot()
    blob = path.read_bytes()
    _write(store, 12.0, "second")
    restored = _write(store, when="third")
    assert restored["file_hash"] == first["file_hash"]
    assert restored["fetched_at"] == "third"
    assert path.read_bytes() == blob
    assert _check(store, 10.0)["_fetched_at"].to_list() == ["first"] * 3
    _check(pinned, 10.0)
    assert len(list(path.parent.glob("*.parquet"))) == 2


def test_failed_repair_preserves_bad_evidence_and_manifest(tmp_path, monkeypatch):
    store = Store(tmp_path)
    entry = _write(store)
    path = store.root / entry["file"]
    path.write_bytes(b"torn")
    before = store.get(KEY)

    def fail(self, destination):
        destination.write_bytes(b"incomplete")
        raise OSError("interrupted write")

    monkeypatch.setattr(pl.DataFrame, "write_parquet", fail)
    with pytest.raises(OSError, match="interrupted write"):
        _write(store, when="retry")
    assert store.get(KEY) == before
    assert path.read_bytes() == b"torn"
    assert not store.complete(KEY)
    assert not list(path.parent.glob("*.tmp"))


def test_writers_share_only_healthy_objects(tmp_path, monkeypatch):
    left, right = Store(tmp_path), Store(tmp_path)
    entered, release = threading.Event(), threading.Event()
    write = pl.DataFrame.write_parquet
    calls = []

    def pause(self, path, **kw):
        calls.append(self["_fetched_at"][0])
        if calls[-1] == "first":
            entered.set()
            assert release.wait(10)
        return write(self, path, **kw)

    monkeypatch.setattr(pl.DataFrame, "write_parquet", pause)
    with ThreadPoolExecutor(3) as executor:
        first = executor.submit(_write, left)
        try:
            assert entered.wait(10)
            again = executor.submit(_write, right, 10.0, "again")
            other = executor.submit(_write, left, 11.0, "other", "20260103")
            assert other.result(timeout=10)["status"] == "complete"
        finally:
            release.set()
        entries = first.result(), again.result()
    assert sorted(calls) == ["first", "other"]
    assert entries[0]["file_hash"] == entries[1]["file_hash"]
    assert left.complete(KEY) and right.complete(KEY)
    assert left.complete("daily/20260103")


def test_read_only_handle_never_writes_a_replacement(tmp_path):
    store = Store(tmp_path)
    entry = _write(store)
    path = store.root / entry["file"]
    path.write_bytes(b"torn")
    before = store.get(KEY)
    reader = Store(tmp_path, readonly=True)
    with pytest.raises(PermissionError):
        _write(reader, when="retry")
    assert path.read_bytes() == b"torn"
    assert store.get(KEY) == before
    with pytest.raises(PermissionError):
        _write(reader, 88.0, "other")
    assert list(path.parent.glob("*.parquet")) == [path]


@pytest.mark.parametrize(
    "changed", ["none", "sign", "value", "missing", "column", "bytes"]
)
def test_untracked_parquet_must_match_on_first_reuse(tmp_path, changed):
    # 旧清单和崩溃后遗留的文件都可能还没有历史摘要。
    old = Store(tmp_path / "source")
    first = _write(old)
    source = old.root / first["file"]
    store = Store(tmp_path / "target")
    path = store.root / first["file"]
    path.parent.mkdir(parents=True)
    frame = pl.read_parquet(source)
    if changed == "sign":
        frame = frame.with_columns(pl.col("close").abs())
    if changed == "value":
        frame = frame.with_columns(pl.lit(12.0).alias("close"))
    if changed == "missing":
        frame = frame.drop("_fetched_at")
    if changed == "column":
        frame = frame.with_columns(pl.lit(None).alias("note"))
    if changed == "bytes":
        path.write_bytes(b"truncated")
    else:
        frame.write_parquet(path)
    original = path.read_bytes()
    _write(store, when="new")
    data = _check(store, 10.0)
    if changed == "none":
        assert path.read_bytes() == original
        assert data["_fetched_at"][0] == "first"
    else:
        assert path.read_bytes() != original
        assert data["_fetched_at"][0] == "new"


def test_verified_historical_revision_reopens_without_decoding(tmp_path, monkeypatch):
    store = Store(tmp_path)
    initial = _write(store)
    _write(store, price=11.0)
    _write(store, price=21.0)
    reopened = Store(tmp_path)

    def unexpected(*args, **kwargs):
        pytest.fail("已验证的旧修订应只核对摘要，不需要解码或重新写入")

    with monkeypatch.context() as patch:
        patch.setattr(pl, "read_parquet", unexpected)
        patch.setattr(pl.DataFrame, "write_parquet", unexpected)
        result = _write(reopened, when="later")
    assert result["file_hash"] == initial["file_hash"]
    assert _check(reopened, 10.0)["_fetched_at"][0] == "first"


@pytest.mark.parametrize("invalid", [None, ""])
def test_incomplete_checksum_does_not_pass_as_verified(tmp_path, invalid):
    store = Store(tmp_path)
    entry = _write(store)
    path = store.root / entry["file"]
    store.mark(KEY, {"file_hash": invalid})
    path.write_bytes(b"wrong")
    assert not store.complete(KEY)
    _write(store, when="fixed")
    _check(store, 10.0)

    # 旧清单可能完全没有摘要字段。
    frozen = store.snapshot()
    frozen._snapshot[KEY] = dict(store.get(KEY))
    del frozen._snapshot[KEY]["file_hash"]
    assert not frozen.complete(KEY)


def test_frozen_writer_cannot_refresh_a_different_live_revision(tmp_path):
    store = Store(tmp_path)
    _write(store)
    frozen = store.snapshot()
    live = _write(store, 11.0, "second")
    with pytest.raises(PermissionError):
        _write(frozen, when="stale")
    with pytest.raises(PermissionError):
        frozen.mark(KEY, {"rows": 0})
    assert store.get(KEY) == live
    _check(store, 11.0)
    _check(frozen, 10.0)


def test_computed_update_records_departing_revision(tmp_path):
    from ashare.data.manifest import Manifest

    manifest = Manifest(tmp_path)
    first = {"file": "old.parquet", "file_hash": hashlib.sha256(b"old").hexdigest()}
    second = {"file": "new.parquet", "file_hash": hashlib.sha256(b"new").hexdigest()}
    manifest.put(KEY, first)

    def change(current):
        assert current == first
        return second

    assert manifest.put(KEY, change) == second
    reopened = Manifest(tmp_path)
    assert reopened.revision_hash(first["file"]) == first["file_hash"]
    assert reopened.revision_hash(second["file"]) is None
    assert reopened.get(KEY) == second


def test_replacement_and_historical_checksum_commit_together(tmp_path):
    import sqlite3

    store = Store(tmp_path)
    entry = _write(store)
    manifest = store._manifest
    assert manifest.revision_hash(entry["file"]) is None
    manifest.db.execute(
        "CREATE TEMP TRIGGER stop BEFORE INSERT ON partitions "
        "BEGIN SELECT RAISE(ABORT, 'write failed'); END"
    )
    with pytest.raises(sqlite3.IntegrityError, match="write failed"):
        _write(store, 22.0, "interrupted")
    assert manifest.revision_hash(entry["file"]) is None
    assert store.get(KEY) == entry
    _check(Store(tmp_path), 10.0)
    manifest.db.execute("DROP TRIGGER stop")
    _write(store, 22.0, "retry")
    assert manifest.revision_hash(entry["file"]) == entry["file_hash"]
    _check(store, 22.0)


@pytest.mark.parametrize(
    "dtype, bits", [(np.uint32, 0x7FC00051), (np.uint64, 0x7FF8000000000051)]
)
@pytest.mark.parametrize("damaged", [False, True])
def test_untracked_reordered_nan_payload(tmp_path, dtype, bits, damaged):
    store = Store(tmp_path / "old")
    target = Store(tmp_path / "new")
    float_type = np.float32 if dtype == np.uint32 else np.float64

    def frame(payload):
        values = np.array([payload, 0, 0], dtype=dtype).view(float_type)
        return _result().table.with_columns(pl.Series("high", values))

    result = FetchResult(frame(bits), "first", 1)
    first = store.write("daily", DAY, {}, result)
    path = target.root / first["file"]
    path.parent.mkdir(parents=True)
    old = (
        frame(bits + int(damaged))
        .reverse()
        .with_columns(pl.lit("old").alias("_fetched_at"))
    )
    old.write_parquet(path)
    original = path.read_bytes()
    target.write("daily", DAY, {}, result)
    saved = target.read("daily").sort("ts_code")
    assert target.complete(KEY)
    assert saved["high"].to_numpy().view(dtype)[0] == bits
    assert saved["_fetched_at"][0] == ("first" if damaged else "old")
    assert (path.read_bytes() == original) is (not damaged)


def test_directory_is_not_accepted_or_removed_as_a_revision(tmp_path):
    store = Store(tmp_path)
    entry = _write(store)
    path = store.root / entry["file"]
    path.unlink()
    path.mkdir()
    assert not store.complete(KEY)
    assert not store.complete(KEY, verify_hash=False)
    with pytest.raises(OSError):
        _write(store)
    assert path.is_dir()
    assert store.get(KEY) == entry
    assert not list(path.parent.glob("*.tmp"))


def test_checked_fetch_time_cannot_leave_a_private_file(tmp_path, monkeypatch):
    from uuid import uuid4

    store = Store(tmp_path)
    stamp = uuid4().hex
    monkeypatch.setenv("TUSHARE_TOKEN", stamp)
    with pytest.raises(ValueError, match="鉴权"):
        _write(store, when=stamp)
    assert store.get(KEY) is None
    assert not list((store.root / "raw").rglob("*.parquet"))


def test_gc_lock_keeps_existing_file_and_releases_after_error(tmp_path):
    from ashare.locks import lock

    path = tmp_path / "new" / "parent" / ".raw.lock"
    with lock(path, shared=True):
        with lock(path, shared=True, blocking=False):
            with pytest.raises(BlockingIOError):
                with lock(path, blocking=False):
                    pytest.fail("写入期间 GC 不应获得排他锁")
    path.write_bytes(b"keep")
    with pytest.raises(RuntimeError):
        with lock(path, blocking=False):
            with pytest.raises(BlockingIOError):
                with lock(path, shared=True, blocking=False):
                    pytest.fail("GC 期间不能发布分区")
            raise RuntimeError
    with lock(path, blocking=False):
        assert path.read_bytes() == b"keep"
