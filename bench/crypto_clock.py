"""只计小时标签转日频、日频目标移位，不含读盘或因子计算。"""

import gc
import hashlib
import json
import pickle
import resource
import statistics
import subprocess
import sys
import time
import tracemalloc

import numpy as np

from ashare.backtest.crypto_schedule import daily_targets
from ashare.data.crypto.timeutil import DAY, HOUR
from ashare.factor.crypto import daily_factor

CASES = {
    "hourly": (70_080, 2, 1),
    "targets": (2_920, 8, 7),
    "pipeline": (26_280, 4, 1),
    "strided": (8_760, 2, 3),
    "short": (24, 2, 91),
    "tiny": (1, 2, 141),
    "dates": (512, 2, 2),
}


def series(name):
    if name == "market":
        from ashare.data.crypto import btc5m

        bars = btc5m.load_spot_bars("2024-01-01", "2026-12-01", interval="5m")
        assert len(bars) == 306720 and np.all(
            np.diff(bars["time"].to_numpy()) == 300000
        )
        return (
            bars["time"].to_numpy()[11::12] + 300000,
            bars["close"].to_numpy()[11::12, None],
            1,
        )
    n, k, loops = CASES[name]
    offset = 2 if name == "strided" else 1
    step = DAY if name == "targets" else HOUR
    ticks = np.arange(offset * n, dtype=np.int64)[::offset]
    if name != "strided":
        ticks *= step
    else:
        ticks *= step // offset
    if name == "dates":
        ticks = ticks.astype("datetime64[ms]")
    values = np.random.default_rng(142).normal(size=(n, k))
    values[::7, 0] = np.nan
    return ticks, values, loops


def measure(name):
    ticks, x, loops = series(name)
    ticks.flags.writeable = x.flags.writeable = False

    def run():
        if name == "targets":
            return daily_targets((ticks, x), 11)
        days, factors = daily_factor((ticks, x), 0)
        if name in ("market", "pipeline"):
            return days, factors, daily_targets((days, factors), 0)
        return days, factors

    def digest(value):
        return hashlib.sha256(pickle.dumps(value, protocol=5)).hexdigest()

    wall, cpu, hashes = [], [], set()
    for _ in range(7):
        gc.collect()
        c, t = time.process_time_ns(), time.perf_counter_ns()
        for _ in range(loops):
            result = run()
        wall.append((time.perf_counter_ns() - t) / loops / 1e6)
        cpu.append((time.process_time_ns() - c) / loops / 1e6)
        hashes.add(digest(result))
        del result
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    gc.collect()
    tracemalloc.start()
    try:
        result = run()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    hashes.add(digest(result))
    assert len(hashes) == 1
    return dict(
        name=name,
        shape=x.shape,
        loops=loops,
        ms=statistics.median(wall),
        cpu_ms=statistics.median(cpu),
        peak_bytes=peak,
        rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
        sha256=hashes.pop(),
    )


if __name__ == "__main__":
    if len(sys.argv) == 1:
        output = [
            json.loads(subprocess.check_output([sys.executable, "-P", __file__, case]))
            for case in CASES
        ]
    elif sys.argv[1] == "--market":
        output = [measure("market")]
    else:
        output = measure(sys.argv[1])
    print(json.dumps(output))
