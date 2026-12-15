"""合成原始分区的冷写、复用、验证和修订切换。始终使用临时库。"""

import gc
import hashlib
import json
import resource
import subprocess
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path
from statistics import median

import numpy as np
import polars as pl

from ashare.data.sources.base import FetchResult
from ashare.data.store import Store

CASES = {
    "tiny": 12,
    "repeat": 5500,
    "write": 5500,
    "revert": 5500,
    "verify": 5500,
    "verify_large": 120_000,
    "repeat_large": 120_000,
}
DAY = "20260102"
KEY = "daily/" + DAY


def _measure(name):
    n = CASES[name]
    rng = np.random.default_rng(101)
    data = pl.DataFrame(
        dict(
            ts_code=[f"S{i:06d}" for i in range(n)],
            trade_date=[DAY] * n,
            close=rng.normal(size=n),
            low=rng.normal(size=n),
            high=rng.normal(size=n),
            vol=rng.integers(100, 1_000_000, size=n),
        )
    )
    with tempfile.TemporaryDirectory(dir="tmp") as root:
        store = Store(Path(root))
        objects = [
            data.with_columns(pl.col("close") + x)
            for x in range(8 if name == "write" else 2)
        ]
        first = store.write("daily", DAY, {}, FetchResult(objects[0], "first", 1))
        if name == "revert":
            store.write("daily", DAY, {}, FetchResult(objects[1], "second", 1))

        def run(index):
            if name.startswith("verify"):
                return store.complete(KEY)
            frame = objects[
                index if name == "write" else index % 2 if name == "revert" else 0
            ]
            return store.write("daily", DAY, {}, FetchResult(frame, f"t{index}", 1))

        loops = 40 if name == "verify" else 1
        wall, cpu = [], []
        for i in range(8):
            gc.collect()
            if i == 7:
                tracemalloc.start()
            start_cpu, start = time.process_time_ns(), time.perf_counter_ns()
            for _ in range(loops):
                value = run(i)
            elapsed = (time.perf_counter_ns() - start) / loops / 1e6
            used = (time.process_time_ns() - start_cpu) / loops / 1e6
            if i == 7:
                peak = tracemalloc.get_traced_memory()[1]
                tracemalloc.stop()
            elif i:
                wall.append(elapsed)
                cpu.append(used)
            if i == 6:
                rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            assert value
        assert store.complete(KEY)
        entry = store.get(KEY)
        if name not in ("write", "revert"):
            assert entry["file_hash"] == first["file_hash"]
        actual = store.read("daily").sort("ts_code")
        expected = objects[7 if name == "write" else 1 if name == "revert" else 0]
        assert actual.drop("_fetched_at").equals(expected)
        digest = hashlib.sha256(json.dumps(entry, sort_keys=True).encode())
        for path in sorted((store.root / "raw").rglob("*.parquet")):
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
        return dict(
            name=name,
            file_bytes=(store.root / entry["file"]).stat().st_size,
            ms=median(wall),
            cpu_ms=median(cpu),
            peak_bytes=peak,
            rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
            sha256=digest.hexdigest(),
        )


if __name__ == "__main__":
    Path("tmp").mkdir(exist_ok=True)
    if len(sys.argv) == 2:
        print(json.dumps(_measure(sys.argv[1])))
    else:
        print(
            json.dumps(
                [
                    json.loads(
                        subprocess.check_output([sys.executable, "-P", __file__, name])
                    )
                    for name in CASES
                ]
            )
        )
