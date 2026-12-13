"""按真实分组权重的稀疏数组格式合成持仓记录，只比较持有天数归约。"""

import argparse
import gc
import hashlib
import json
import resource
import sys
import time
import tracemalloc
from statistics import median

import numpy as np

from ashare.platform.holdings import mean_days

CASES = {
    "tiny": (3, 8, 128),
    "monthly": (105, 984, 5929),
    "daily": (2187, 984, 5929),
    "narrow": (2187, 10, 5929),
    "repeated": (409, 1000, 64),
}


def make(name):
    t, held, n = CASES[name]
    rng = np.random.default_rng(105)
    days = np.arange(t, dtype=np.uintp) * (21 if name == "monthly" else 1)
    offsets = np.arange(t + 1, dtype=np.uintp) * held
    columns = np.empty((t, held), np.uint32)
    weights = np.empty((t, held), np.float64)
    for row in range(t):
        columns[row] = np.sort(rng.choice(n, held, replace=held > n))
        weights[row] = rng.choice([-0.01, 0.01], held)
    if name == "repeated":
        columns[::3, ::19] = np.iinfo(np.uint32).max
        weights[::7, ::5] = 0.0
    return dict(
        days=days, offsets=offsets, columns=columns.ravel(), weights=weights.ravel()
    )


def measure(name):
    data = make(name)
    stop = int(data["days"][-1]) + 1
    repeat = 500 if name == "tiny" else 1
    hashes, wall, cpu = set(), [], []
    for i in range(6):
        before = time.process_time_ns()
        start = time.perf_counter_ns()
        for _ in range(repeat):
            value = mean_days(data, stop)
        ms = (time.perf_counter_ns() - start) / repeat / 1e6
        used = (time.process_time_ns() - before) / repeat / 1e6
        if i:
            wall.append(ms)
            cpu.append(used)
        hashes.add(
            hashlib.sha256(
                json.dumps([None if x is None else x.hex() for x in value]).encode()
            ).hexdigest()
        )
    gc.collect()
    tracemalloc.start()
    assert mean_days(data, stop) == value
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    assert len(hashes) == 1
    return dict(
        name=name,
        ms=median(wall),
        cpu_ms=median(cpu),
        peak_bytes=peak,
        rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
        sha256=hashes.pop(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=CASES, action="append")
    parser.add_argument(
        "--standalone", action="store_true", help="只读归档，未加载分组引擎"
    )
    args = parser.parse_args()
    if args.standalone:
        assert "panelbt._core" not in sys.modules
    else:
        # 平台在 groupbt.run 返回后才统计持有期。两边都加载同一组模块。
        import panelbt

        assert panelbt._core is not None
    print(json.dumps([measure(c) for c in args.case or CASES]))
