"""复核跨版本的 IPC 内容指纹，包含空表、多块和非标准浮点值。"""

import hashlib
import io

import numpy as np
import polars as pl
import pytest

from ashare.data.crypto.dataset import write_panel
from ashare.data.crypto.storage import encoded
from ashare.data.futures_foreign import content_name
from ashare.data.sources.base import FetchResult
from ashare.data.store import Store


def serialized(frame):
    buffer = io.BytesIO()
    frame.write_ipc(buffer)
    return buffer.getvalue()


def table(n=7):
    x = np.linspace(-2, 2, n)
    if n:
        x[0] = -0.0
        x.view(np.uint64)[-1] = 0xFFF8000000000145
    return pl.DataFrame(
        dict(
            time=np.arange(n, dtype=np.int64) * 3600000,
            instrument=["spot:中文"] * n,
            close=x,
            quality=np.arange(n, dtype=np.uint16),
            active=np.arange(n) % 2 == 0,
            end=pl.Series([None] * n, dtype=pl.Float64),
        )
    )


def test_no_whole_ipc_buffer_for_large_frame(tmp_path, monkeypatch):
    frame = table(512 * 512).with_columns(
        time=pl.Series(np.repeat(np.arange(512, dtype=np.int64) * 3600000, 512)),
        instrument=pl.Series([f"spot:T{i:03d}" for i in range(512)] * 512),
    )
    inputs = dict(
        profiles=[], events=[], data={}, notes=[], raw_version=None, exceptions=[]
    )
    expected = hashlib.sha256(encoded(inputs) + serialized(frame)).hexdigest()
    original = pl.DataFrame.write_ipc

    def checked(self, target, **kwargs):
        assert target is not None and not isinstance(target, io.BytesIO)
        return original(self, target, **kwargs)

    monkeypatch.setattr(pl.DataFrame, "write_ipc", checked)
    ds = write_panel(tmp_path, frame, **inputs)
    assert ds.version == expected
    assert ds.inputs() == inputs


@pytest.mark.parametrize("n", [0, 1, 7, 257, 65000])
def test_foreign_hash_covers_names_and_all_ipc_bytes(n):
    frame = table(n)
    blocks = pl.concat([frame[: n // 2], frame[n // 2 :]], rechunk=False)
    values = {"日线": blocks, "minute": frame, "empty": frame.head(0)}
    expected = hashlib.sha256()
    for key in sorted(values):
        expected.update(key.encode())
        expected.update(serialized(values[key]))
    assert content_name("test", values) == f"test {expected.hexdigest()[:12]}"


def test_daily_identity_stays_sorted_and_excludes_fetch_time(tmp_path):
    store = Store(tmp_path)
    frame = pl.DataFrame(
        dict(ts_code=["Z", "B"], trade_date=["20260102"] * 2, close=[-0.0, 4.0])
    )
    try:
        first = store.write("daily", "20260102", {}, FetchResult(frame, "first", 1))
        second = store.write(
            "daily", "20260102", {}, FetchResult(frame.reverse(), "second", 1)
        )
        assert (
            first["content_hash"]
            == second["content_hash"]
            == hashlib.sha256(serialized(frame.sort("ts_code"))).hexdigest()
        )
        assert first["file"] == second["file"]
    finally:
        store._manifest.db.close()


@pytest.mark.parametrize("n", [0, 1, 7, 1234])
def test_stream_matches_buffer_for_nullable_multichunk_and_padded_slices(
    n, monkeypatch
):
    from ashare.data import _ipc

    original = table(n + 2)
    f = pl.concat([original[:4], original[4:]], rechunk=False).slice(1, n)
    prefix = "已有元数据".encode()
    expected = hashlib.sha256(prefix + serialized(f)).digest()
    monkeypatch.setattr(pl.DataFrame, "estimated_size", lambda self: 8 * 1024 * 1024)
    actual = hashlib.sha256(prefix)
    _ipc.update_ipc_hash(actual, f)
    assert actual.digest() == expected
