"""合成响应下逐页判重、写前校验与分区写入的进程独立对照。"""

import gc
import hashlib
import importlib.util
import json
import os
import resource
import statistics
import subprocess
import sys
import tempfile
import time
import tracemalloc
import uuid
from pathlib import Path

import numpy as np
import polars as pl

from ashare.data.sources.base import FetchResult
from ashare.data.store import Store, assert_no_secret

if importlib.util.find_spec("ashare.data.sources._table_json"):
    from ashare.data.sources._table_json import contains, digest
else:

    def digest(table):
        return hashlib.sha256(table.write_json().encode()).hexdigest()

    def contains(table, text):
        assert_no_secret(table.write_json())
        return False


# 行数、数值列数、码表文本、计时次数。
CASES = {
    "small": (32, 4, "A", 401),
    "daily": (6000, 11, "stock", 9),
    "wide": (6000, 120, "报表", 3),
    "long": (65536, 20, "测量基金🌙", 3),
}


def fixture(name):
    n, cols, label, _ = CASES[name]
    data = np.arange(n)
    return pl.DataFrame(
        {
            "ts_code": [f"{i:06d}.SZ" for i in data],
            "trade_date": ["20261102"] * n,
            "label": [label] * n,
            **{f"x{i}": data * 0.125 + i for i in range(cols)},
        }
    )


def measure(case, base):
    name, kind = case.split("-")
    table = fixture(name)
    sentinel = uuid.uuid4().hex
    os.environ["TUSHARE_TOKEN"] = sentinel
    repeat = CASES[name][-1]
    if kind == "write":
        store = Store(base)
        fetched = FetchResult(table, "2026-11-02", 1)
        repeat = 1

    def run():
        if kind == "digest":
            return digest(table)
        if kind == "scan":
            return contains(table, os.environ.get("TUSHARE_TOKEN"))
        store.write("daily", "20261102", {}, fetched)
        return store.get("daily/20261102")

    def timed():
        gc.collect()
        cpu, wall = time.process_time_ns(), time.perf_counter_ns()
        for _ in range(repeat):
            value = run()
        elapsed = (time.perf_counter_ns() - wall) / (repeat * 1e6)
        used = (time.process_time_ns() - cpu) / (repeat * 1e6)
        return value, elapsed, used

    results = [timed() for _ in range(1 if kind == "write" else 3)]
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if kind == "write":
        store = Store(base.parent / "traced")
    gc.collect()
    tracemalloc.start()
    extra = run()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert all(out == extra for out, _, _ in results)
    if kind == "digest":
        assert (
            extra == hashlib.sha256(table.rechunk().write_json().encode()).hexdigest()
        )
    elif kind == "scan":
        assert extra is False
        extra = hashlib.sha256(table.rechunk().write_json().encode()).hexdigest()
    else:
        assert extra["rows"] == len(table)
        assert store.complete("daily/20261102")
        extra = (extra["content_hash"], extra["file_hash"])
    return {
        "name": case,
        "ms": statistics.median(r[1] for r in results),
        "cpu_ms": statistics.median(r[2] for r in results),
        "rss_bytes": rss if sys.platform == "darwin" else rss * 1024,
        "peak_bytes": peak,
        "sha256": hashlib.sha256(json.dumps(extra).encode()).hexdigest(),
    }


if __name__ == "__main__":
    if len(sys.argv) == 2:
        Path("tmp").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir="tmp") as d:
            print(json.dumps(measure(sys.argv[1], Path(d) / "timed")))
    else:
        print(
            json.dumps(
                [
                    json.loads(
                        subprocess.check_output(
                            [sys.executable, "-P", __file__, f"{name}-{kind}"]
                        )
                    )
                    for name in CASES
                    for kind in ("scan", "digest", "write")
                ]
            )
        )
