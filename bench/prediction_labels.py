"""分钟收益标签，按价格、资金费、缺失和输入布局分别测量。"""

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

from ashare.factor.prediction import forward_returns

# 形状、持有期、进程内重复次数。
CASES = {
    "spot": ((315360,), 3, 9),
    "perpetual": ((315360,), 96, 9),
    "log": ((131072, 16), 12, 3),
    "missing": ((262144, 4), 7, 3),
    "sparse": ((65536, 8), 3, 5),
    "column": ((4096, 64), 12, 5),
    "small": ((288,), 4, 51),
}


def make_job(name):
    shape, h, _ = CASES[name]
    rng = np.random.default_rng(133)
    prices = rng.lognormal(4.2, 0.01, shape)
    if name in ("spot", "small"):
        return lambda: forward_returns(prices, horizon=h)
    rates = np.zeros_like(prices)
    rates[95::96] = rng.normal(0.0001, 0.0002, rates[95::96].shape)
    if name == "missing":
        rates[::1093] = np.nan
        prices[1::97] = np.nan
    if name == "column":
        prices = np.asfortranarray(prices)
        rates = np.asfortranarray(rates)
    valid = rng.random(shape) > (0.92 if name == "sparse" else 0.01)
    return lambda: forward_returns(
        prices,
        horizon=h,
        execution="close" if name == "column" else "open",
        log_return=name in ("log", "sparse"),
        funding_rate=rates,
        valid=valid,
    )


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
