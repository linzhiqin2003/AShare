"""合成数据包跨批主键检查。比较行序、键字节、首见位置和完整校验报告。"""

import gc
import hashlib
import json
import resource
import sqlite3
import subprocess
import sys
import tempfile
import time
import tracemalloc
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path

import polars as pl

from ashare.data.spec import build, check
from ashare.data.spec.check import _keys
from ashare.data.spec.report import Report
from docs.examples.generate_datapackage import SyntheticAdapter

CASES = ("small", "daily", "duplicates", "full")


class WideAdapter(SyntheticAdapter):
    def __init__(self):
        self.codes = [f"{k:06d}.SZ" for k in range(1, 4097)]
        self.days = [date(2024, 1, 2) + timedelta(days=n) for n in range(64)]

    def describe(self):
        manifest = super().describe()
        manifest["resources"][1]["schema"]["fields"].append(
            {"name": "list_date", "type": "date"}
        )
        return manifest

    def read(self, table, partition):
        if table == "bars":
            return (
                pl.DataFrame({"symbol": self.codes})
                .join(pl.DataFrame({"date": self.days}), how="cross")
                .with_columns(
                    open=pl.lit(10.0),
                    high=pl.lit(11.0),
                    low=pl.lit(9.0),
                    close=pl.lit(10.5),
                    volume=pl.lit(1000.0),
                )
            )
        if table == "instruments":
            return pl.DataFrame({"symbol": self.codes}).with_columns(
                asset_type=pl.lit("stock"),
                currency=pl.lit("CNY"),
                list_date=pl.lit(self.days[0]),
            )
        return super().read(table, partition)


def batch(name):
    count = {"small": 16, "daily": 65536, "duplicates": 32768}[name]
    days = [date(2024, 1, 2) + timedelta(days=i) for i in range(16)]
    return pl.DataFrame(
        {
            "symbol": [f"合成{i // 16:04d}" for i in range(count)],
            "date": days * (count // 16),
        }
    ).with_row_index("_row", 1)


def full(root):
    subprocess.run(
        [sys.executable, "-P", __file__, "build", str(root / "spec")], check=True
    )
    gc.collect()
    c, t = time.process_time_ns(), time.perf_counter_ns()
    result = check(root / "spec")
    ms = (time.perf_counter_ns() - t) / 1e6
    cpu = (time.process_time_ns() - c) / 1e6
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    assert result["ok"]
    return dict(
        name="full",
        ms=ms,
        cpu_ms=cpu,
        rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
        sha256=hashlib.sha256(json.dumps(result, allow_nan=False).encode()).hexdigest(),
    )


def one(root, name, traced):
    loops = 100 if name == "small" and not traced else 1
    frame = batch(name)
    report = Report()
    with closing(sqlite3.connect(str(root / "keys.sqlite"))) as db, db:
        db.execute("PRAGMA journal_mode=OFF")
        db.execute("PRAGMA synchronous=OFF")
        db.execute("CREATE TABLE seen (k TEXT PRIMARY KEY, file TEXT, row INTEGER)")
        db.execute("CREATE TEMP TABLE batch (k TEXT, file TEXT, row INTEGER)")
        if name == "duplicates":
            _keys(frame, ["symbol", "date"], "a", None, db, report)
        gc.collect()
        if traced:
            tracemalloc.start()
        c, t = time.process_time_ns(), time.perf_counter_ns()
        for i in range(loops):
            if i:
                db.execute("DELETE FROM seen")
            last = _keys(frame, ["symbol", "date"], "b", None, db, report)
        ms = (time.perf_counter_ns() - t) / (1e6 * loops)
        cpu = (time.process_time_ns() - c) / (1e6 * loops)
        if traced:
            peak = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
            return peak
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        digest = hashlib.sha256()
        result = report.result()
        assert last == tuple(frame.select("symbol", "date").row(-1))
        for sql in (
            "SELECT * FROM seen ORDER BY rowid",
            "SELECT * FROM batch ORDER BY rowid",
        ):
            for row in db.execute(sql):
                digest.update(json.dumps(row, ensure_ascii=False).encode())
        if name == "duplicates":
            assert report.items["cross_partition"]["count"] == frame.height
        else:
            assert result["ok"]
        digest.update(json.dumps(result, allow_nan=False).encode())
        return dict(
            name=name,
            ms=ms,
            cpu_ms=cpu,
            rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
            sha256=digest.hexdigest(),
        )


if __name__ == "__main__":
    if len(sys.argv) == 3:
        destination = Path(sys.argv[2]).resolve()
        if sys.argv[1] != "build" or destination.parent.parent != Path("tmp").resolve():
            raise ValueError("只能在临时基准目录生成样例")
        build(WideAdapter(), destination)
    elif len(sys.argv) == 2:
        name = sys.argv[1]
        Path("tmp").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir="tmp") as temp:
            root = Path(temp)
            if name == "full":
                result = full(root)
            else:
                result = one(root, name, False)
                traced = root / "traced"
                traced.mkdir()
                result["peak_bytes"] = one(traced, name, True)
            print(json.dumps(result))
    else:
        print(
            json.dumps(
                [
                    json.loads(
                        subprocess.check_output([sys.executable, "-P", __file__, case])
                    )
                    for case in CASES
                ]
            )
        )
