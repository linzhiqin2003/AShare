"""跨批主键的存储字节、顺序与定位信息。"""

import json
import sqlite3
from contextlib import closing
from datetime import UTC, date, datetime

import polars as pl
import pytest

from ashare.data.spec.check import _keys
from ashare.data.spec.report import Report


@pytest.fixture(params=["", " WITHOUT ROWID"])
def keys(request):
    with closing(sqlite3.connect(":memory:")) as db, db:
        db.execute(
            "CREATE TABLE seen (k TEXT PRIMARY KEY, file TEXT, row INTEGER)"
            + request.param
        )
        db.execute("CREATE TEMP TABLE batch (k TEXT, file TEXT, row INTEGER)")
        yield db


@pytest.mark.parametrize(
    "key",
    [
        ["行一\n二", '"甲"/\\', "🙂"],
        [date(2024, 2, 29), date(2025, 1, 1), date(2025, 1, 2)],
        [datetime(2024, 1, 1, microsecond=us, tzinfo=UTC) for us in (1, 123, 456789)],
        [-0.0, 1.0000000000000002, 1.2e100],
        [-2147483649, 0, 2**63 - 1],
    ],
)
def test_key_bytes_match_dumps(keys, key):
    frame = pl.DataFrame({"symbol": ["品种"] * 3, "v": key}).with_row_index("_row", 9)
    report = Report()
    last = _keys(frame, ["symbol", "v"], "甲", None, keys, report)
    expected = [
        (json.dumps(("品种", v), default=str, ensure_ascii=False), "甲", i)
        for i, v in enumerate(key, 9)
    ]
    assert last == ("品种", key[-1])
    assert keys.execute("SELECT * FROM batch ORDER BY rowid").fetchall() == expected
    assert keys.execute("SELECT * FROM seen ORDER BY k").fetchall() == sorted(expected)


def test_null_batch_order_and_cross_partition_examples(keys):
    report = Report()

    def add(values, first, file, last):
        frame = pl.DataFrame({"id": values}).with_row_index("_row", first)
        return _keys(frame, ["id"], file, last, keys, report)

    last = add([2, 4], 1, "a", None)
    assert last == (4,)
    assert add([1, None, 8], 3, "a", last) is None
    assert add([2, 3], 6, "a", last) == (3,)
    assert add([3, 4, 8], 1, "b", None) == (8,)
    assert keys.execute("SELECT * FROM seen ORDER BY k").fetchall() == [
        ("[2]", "a", 1),
        ("[3]", "a", 7),
        ("[4]", "a", 2),
        ("[8]", "b", 3),
    ]
    for code, expected in {
        "sorted": [("a", 6, [2])],
        "primary_key": [("a", 6, [2])],
        "cross_partition": [("b", 1, [3]), ("b", 2, [4])],
    }.items():
        item = report.items[code]
        assert item["status"] == "fail"
        assert item["count"] == len(expected)
        assert item["examples"] == [
            dict(file=f, row=i, value=value) for f, i, value in expected
        ]
