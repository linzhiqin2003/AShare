"""合成数据的内容版本、重复发布、新建月档、原始分区复核。"""

import argparse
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

from ashare.data.crypto.dataset import write_panel
from ashare.data.crypto.storage import encoded
from ashare.data.futures_foreign import content_name
from ashare.data.sources.base import FetchResult
from ashare.data.store import Store

# 场景、行数、数值列数
CASES = {
    "foreign_small": ("foreign", 256, 8),
    "foreign": ("foreign", 280000, 10),
    "fragmented": ("foreign", 160000, 12),
    "daily": ("daily", 5500, 10),
    "snapshot": ("daily", 5800, 200),
    "tiny_repeat": ("repeat", 720, 12),
    "repeat": ("repeat", 230400, 18),
    "publish": ("new", 230400, 18),
}


def build(name, root):
    kind, n, width = CASES[name]
    rng = np.random.default_rng(110)
    cols = {f"v{i}": rng.random(n) for i in range(width)}
    if kind == "daily":
        table = pl.DataFrame(
            dict(
                ts_code=[f"S{i:05d}" for i in range(n)][::-1],
                trade_date=["20260102"] * n,
                **cols,
            )
        )
        store = Store(root)
        fetched = FetchResult(table, "synthetic", 1)

        def run(_):
            entry = store.write("daily", "20260102", {}, fetched)
            return (entry["content_hash"], entry["file_hash"], entry["rows"])

        # 复核已存在的原始分区，排除第一笔新建的压缩及文件同步。
        run(0)
        return run
    if kind == "foreign":
        frame = pl.DataFrame(dict(time=np.arange(n), symbol=["B"] * n, **cols))
        if name == "fragmented":
            frame = pl.concat(list(frame.iter_slices(4000)), rechunk=False)
        tables = dict(daily=frame.head(100), minute=frame, calendar=frame.head(8))
        return lambda _: content_name("synthetic", tables)
    width = n // 720
    frame = pl.DataFrame(
        dict(
            time=np.repeat(np.arange(720) * 3600000, width),
            instrument=[f"spot:S{i:03d}" for i in range(width)] * 720,
            **cols,
        )
    )

    def publish(i):
        target = root / str(i if kind == "new" else 0)
        panel = write_panel(
            target, frame, profiles=[], events=[], data={}, notes=["合成"]
        )
        return (panel.version, panel.meta)

    if kind == "repeat":
        publish(0)
    return publish


def measure(name, root):
    run = build(name, root)
    times, cpus, hashes = [], [], set()
    for i in range(5):
        gc.collect()
        if i == 4:
            tracemalloc.start()
        start = time.perf_counter_ns()
        before = time.process_time_ns()
        value = run(i)
        used = (time.process_time_ns() - before) / 1e6
        elapsed = (time.perf_counter_ns() - start) / 1e6
        if i == 4:
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
        elif i:
            times.append(elapsed)
            cpus.append(used)
        hashes.add(hashlib.sha256(encoded(value)).hexdigest())
        del value
    assert len(hashes) == 1
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(
        name=name,
        shape=CASES[name][1:],
        ms=median(times),
        cpu_ms=median(cpus),
        peak_bytes=peak,
        rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
        sha256=hashes.pop(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=CASES)
    args = parser.parse_args()
    if args.case:
        Path("tmp").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir="tmp") as work:
            result = [measure(args.case, Path(work).resolve())]
    else:
        result = []
        for case in CASES:
            cmd = [sys.executable, "-P", str(Path(__file__).resolve()), "--case", case]
            result.extend(json.loads(subprocess.check_output(cmd)))
    print(json.dumps(result))
