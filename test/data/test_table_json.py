"""分块的表格 JSON 必须完整覆盖所有行，尤其是过滤后夹有空块的表。"""

import asyncio
import uuid
from types import SimpleNamespace

import polars as pl
import pytest

from ashare.data import store as storage
from ashare.data.sources import Tushare
from ashare.data.sources.base import FetchResult


def _filtered(last):
    rows = pl.DataFrame(
        {
            "ts_code": ["A"] * 39 + [last],
            "trade_date": ["20250102"] * 40,
            "close": list(range(40)),
        }
    )
    return pl.concat(rows.iter_slices(4)).filter(
        pl.Series([True] * 4 + [False] * 4 + [True] * 32)
    )


def test_filtered_tail_checked_before_partition_write(tmp_path, monkeypatch):
    sentinel = uuid.uuid4().hex
    monkeypatch.setenv("TUSHARE_TOKEN", sentinel)
    store = storage.Store(tmp_path)
    table = _filtered(sentinel)
    assert len(table) == 36

    def unexpected(*args):
        pytest.fail("未在计算内容版本前拒绝分区")

    monkeypatch.setattr(storage, "update_ipc_hash", unexpected)
    with pytest.raises(ValueError, match="鉴权"):
        store.write("daily", "20250102", {}, FetchResult(table, "now", 1))
    assert store.get("daily/20250102") is None


def test_pages_with_same_prefix_are_distinct():
    a, b = _filtered("B"), _filtered("C")
    pages = iter([a, b, a.clear()])

    async def page(*args):
        return next(pages), 0

    result = asyncio.run(
        Tushare._fetch(SimpleNamespace(_page=page), "example", {}, page_size=len(a))
    )
    assert result.table.equals(pl.concat([a, b]))
    assert result.calls == 3


@pytest.mark.parametrize("cells", [1, 7, 64, 8192])
def test_complete_json_bytes_and_scan(monkeypatch, cells):
    import hashlib

    from ashare.data.sources import _table_json

    monkeypatch.setattr(_table_json, "_BATCH_CELLS", cells)
    mixed = pl.DataFrame(
        {
            "标签": ["", "中文", "🌙", 'x"y', "a\nb", None, "末尾"],
            "value": [float("nan"), float("inf"), -0.0, None, 1e-88, 0.2, 1e308],
            "day": list(range(7)),
        }
    )
    for table in (mixed, mixed.head(1), mixed.clear(), _filtered("Z"), pl.DataFrame()):
        encoded = table.rechunk().write_json()
        assert b"".join(_table_json.chunks(table)) == encoded.encode()
        assert _table_json.digest(table) == hashlib.sha256(encoded.encode()).hexdigest()
        queries = ["", None, "缺失", encoded, encoded[1:-1], "Z", "A", "🌙"]
        queries.extend(encoded[i : i + 20] for i in range(0, len(encoded), 23))
        for q in queries:
            assert _table_json.contains(table, q) == bool(q and q in encoded)
