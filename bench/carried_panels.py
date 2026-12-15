"""复权估值、事件收益及同行业市值分位组的完整入口对照。"""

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

from ashare.analysis.inputs import total_returns
from ashare.events.study import daily_returns, size_industry_groups

# 每个负载独立进程。包含上市前长缺口、报价中断、宽面板和窄面板。
CASES = {
    "analysis": (1024, 4096, 0.02, 3),
    "event": (1024, 4096, 0.02, 3),
    "unlisted": (768, 2800, 0.35, 3),
    "groups": (512, 2048, 0.02, 3),
    "narrow": (2048, 32, 0.05, 9),
    "small": (60, 16, 0.1, 31),
    "column": (256, 768, 0.2, 9),
}


def make_job(name):
    t, n, rate, _ = CASES[name]
    rng = np.random.default_rng(131)
    close = rng.uniform(3, 90, (t, n)).astype("f4")
    listed = np.arange(t)[:, None] >= rng.integers(0, max(t // 2, 1), size=n)
    quote = (rng.random((t, n)) >= rate) & listed
    close[~quote] = np.nan
    if name == "groups":
        industry = np.broadcast_to(rng.integers(0, 35, n), (t, n))
        return lambda: size_industry_groups(industry, close, listed=listed)
    factor = np.ones_like(close)
    factor[t // 2 :, ::4] = 1.25
    if name in ("event", "unlisted", "narrow"):
        return lambda: daily_returns(close, factor, quote, listed)
    if name == "column":
        close = np.asfortranarray(close)
        factor = np.asfortranarray(factor)
    panel = {"close": close, "adj_factor": factor}
    return lambda: total_returns(panel)


def digest(a):
    h = hashlib.sha256()
    h.update(
        repr(
            (a.shape, a.strides, a.dtype.str, a.flags.writeable, a.flags.owndata)
        ).encode()
    )
    h.update(memoryview(a.ravel(order="K")).cast("B"))
    return h.hexdigest()


def measure(name, run, repeat):
    elapsed, cpu = [], []
    hashes = set()
    for _ in range(repeat):
        gc.collect()
        c, t = time.process_time_ns(), time.perf_counter_ns()
        result = run()
        elapsed.append((time.perf_counter_ns() - t) / 1e6)
        cpu.append((time.process_time_ns() - c) / 1e6)
        hashes.add(digest(result))
        shape = result.shape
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
        shape=shape,
        repeat=repeat,
        ms=statistics.median(elapsed),
        cpu_ms=statistics.median(cpu),
        peak_bytes=peak,
        rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
        sha256=hashes.pop(),
    )


if __name__ == "__main__":
    if len(sys.argv) == 2:
        key = sys.argv[1]
        print(json.dumps(measure(key, make_job(key), CASES[key][-1])))
    else:
        print(
            json.dumps(
                [
                    json.loads(
                        subprocess.check_output([sys.executable, "-P", __file__, key])
                    )
                    for key in CASES
                ]
            )
        )
