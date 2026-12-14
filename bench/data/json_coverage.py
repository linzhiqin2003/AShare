"""合成包含空块、异构列分块、Unicode 及嵌套列的表，按完整 JSON 逐字节验证。"""

import hashlib
import json
import random
from datetime import date, timedelta
from unittest.mock import patch

import polars as pl

from ashare.data.sources import _table_json


def make_table(i, rng):
    n = rng.randrange(25, 440)
    size = rng.randrange(2, min(n // 4, 48))
    last = f"marker-{i}-{rng.getrandbits(48):x}"
    options = ["abc", "ø", "中文", "Z\\T", '"XYZ', "🌙", "C\nY", None]
    text = [rng.choice(options) for _ in range(n - 1)] + [last]
    match i % 5:
        case 0:
            extra = [j % 3 == 1 for j in range(n)]
        case 1:
            extra = [date(2026, 1, 1) + timedelta(days=j) for j in range(n)]
        case 2:
            extra = [[j, None, j + 1] for j in range(n)]
        case 3:
            extra = [{"label": v, "id": j} for j, v in enumerate(text)]
        case _:
            extra = [j - 100 for j in range(n)]
    values = [
        rng.choice([rng.random(), None, -0.0, 1e-205, float("inf")]) for _ in range(n)
    ]
    table = pl.DataFrame({"k": range(n), "文": text, "float": values, "extra": extra})
    table = pl.concat(table.iter_slices(size))
    if i % 4 < 3:
        mask = [j // size not in (1, 3) for j in range(n)]
        mask[-1] = True
        table = table.filter(pl.Series(mask))
    if i % 7 == 4:
        table = table.with_columns(table["文"].rechunk())
    return table, last


def compare(count=512):
    rng = random.Random(20261213)
    h = hashlib.sha256()
    truncated = 0
    for i in range(count):
        table, last = make_table(i, rng)
        reference = table.rechunk().write_json()
        assert len(json.loads(reference)) == len(table)
        raw = reference.encode()
        with patch.object(_table_json, "_BATCH_CELLS", rng.randrange(13, 411)):
            assert b"".join(_table_json.chunks(table)) == raw
            assert _table_json.digest(table) == hashlib.sha256(raw).hexdigest()
            assert _table_json.contains(table, last)
            assert not _table_json.contains(table, last + "-missing")
            start = rng.randrange(len(reference))
            text = reference[start : start + rng.randrange(1, 400)]
            assert _table_json.contains(table, text)
        baseline = table.write_json()
        if baseline != reference:
            assert len(json.loads(baseline)) < len(table)
            truncated += 1
        h.update(raw)
    return dict(
        polars=pl.__version__,
        tables=count,
        truncated_before=truncated,
        sha256=h.hexdigest(),
    )


if __name__ == "__main__":
    print(json.dumps(compare()))
