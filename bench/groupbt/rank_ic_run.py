"""只读样本内窗口，复测启用 Rank IC 的分组回测和嵌套股票池。"""

import argparse
import gc
import hashlib
import json
import resource
import sys
import time
import tracemalloc
from pathlib import Path
from statistics import median

import numpy as np

from ashare.factor import groupbt
from ashare.factor.windows import IS
from bench.groupbt.common import Panel, snapshot


def fingerprint(result):
    h = hashlib.sha256()
    fields = snapshot(result)
    for prefix, item in [("main", result), *result.subs.items()]:
        for name, values in item.rank_ic.items():
            fields[f"{prefix}/rank_ic/{name}"] = values
    for key, value in fields.items():
        h.update(repr((key, value.shape, value.dtype.str)).encode())
        h.update(np.ascontiguousarray(value))
    return h.hexdigest()


def measure(path, days):
    meta = json.loads((path / "metadata.json").read_text())
    dates = np.asarray(meta["dates"])
    lo, hi = np.searchsorted(dates, IS)
    window = slice(max(lo, hi - days), hi)
    arrays = {
        k: np.load(path / f"{k}.npy", mmap_mode="r")[window] for k in groupbt.FIELDS
    }
    panel = Panel(arrays, dates[window], np.asarray(meta["symbols"]))
    factor = np.asarray(panel["close"], dtype=np.float64)
    times, cpus = [], []
    for i in range(5):
        gc.collect()
        if i == 4:
            tracemalloc.start()
        start = time.perf_counter_ns()
        before = time.process_time_ns()
        result = groupbt.run(factor, panel, "ALL", rank_ic=True)
        cpu = (time.process_time_ns() - before) / 1e6
        elapsed = (time.perf_counter_ns() - start) / 1e6
        if i == 4:
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
        else:
            if i:
                times.append(elapsed)
                cpus.append(cpu)
            del result
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(
        name="run",
        shape=panel.shape,
        subs=len(result.subs),
        ms=median(times),
        cpu_ms=median(cpus),
        peak_bytes=peak,
        rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
        sha256=fingerprint(result),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument("--days", type=int, default=384)
    args = parser.parse_args()
    print(json.dumps([measure(args.panel, args.days)]))
