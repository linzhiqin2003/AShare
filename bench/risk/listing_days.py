"""上市日数累计与收益归因，合成面板按负载分进程测量。"""

import gc
import hashlib
import json
import resource
import statistics
import subprocess
import sys
import time
import tracemalloc

import numpy as np

from ashare.analysis import FactorHistory
from ashare.risk.data import MemoryPanel, _listing_ages
from ashare.risk.model import RiskModel

# 日期数、证券数、收集的末尾模型数（0 表示单独测上市日数）、单进程计时次数。
CASES = {
    "market": (4847, 5929, 0, 3),
    "boundary": (512, 2048, 0, 9),
    "narrow": (768, 128, 0, 17),
    "short": (48, 5500, 0, 17),
    "collect": (1280, 5500, 16, 3),
    "continuous": (512, 2048, 512, 3),
    "small": (96, 64, 96, 7),
}


def make_job(days, symbols, last):
    rng = np.random.default_rng(130)
    shape = days, symbols
    mask = rng.integers(0, 16, shape, dtype="u1") != 0
    if not last:
        return lambda: _listing_ages({"is_listed": mask}, days)
    panel = MemoryPanel(
        np.arange(10000, 10000 + days),
        tuple(map(str, range(symbols))),
        "synthetic",
        {
            "is_listed": mask,
            "is_suspended": np.broadcast_to(False, shape),
            "close": rng.uniform(5, 50, shape).astype("f4"),
            "adj_factor": np.broadcast_to(np.float32(1), shape),
            "total_mv": np.broadcast_to(
                rng.uniform(1, 20, symbols).astype("f4"), shape
            ),
        },
    )
    b = np.ones((symbols, 1))
    f, d = np.eye(1), np.ones(symbols)
    models = [
        RiskModel(panel.symbols, b, ("market",), f, d, date=date)
        for date in panel.dates[-last:]
    ]
    return lambda: FactorHistory.collect(models, panel, columns=panel.symbols[:32])


def digest(result):
    h = hashlib.sha256()
    if isinstance(result, FactorHistory):
        h.update(json.dumps([result.symbols, result.factors, result.groups]).encode())
        arrays = (
            result.dates,
            result.exposures,
            result.factor_returns,
            result.covariance,
            result.specific_variance,
        )
    else:
        arrays = (result,)
    for a in arrays:
        h.update(repr((a.shape, a.dtype.str, a.strides, a.flags.writeable)).encode())
        h.update(memoryview(a).cast("B"))
    return h.hexdigest()


def measure(name):
    days, symbols, last, repeat = CASES[name]
    run = make_job(days, symbols, last)
    elapsed, cpu = [], []
    hashes = set()
    for _ in range(repeat):
        gc.collect()
        c, t = time.process_time_ns(), time.perf_counter_ns()
        result = run()
        elapsed.append((time.perf_counter_ns() - t) / 1e6)
        cpu.append((time.process_time_ns() - c) / 1e6)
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
        days=days,
        symbols=symbols,
        last=last,
        repeat=repeat,
        ms=statistics.median(elapsed),
        cpu_ms=statistics.median(cpu),
        rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
        peak_bytes=peak,
        sha256=hashes.pop(),
    )


if __name__ == "__main__":
    if len(sys.argv) == 2:
        print(json.dumps(measure(sys.argv[1])))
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
