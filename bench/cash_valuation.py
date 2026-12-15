"""现金估值的分块实测，覆盖有无公司行为及不同内存布局。"""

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

from ashare.analysis import cash_returns, reference_close

CASES = {
    "cash": (1024, 4096, 3),
    "no_actions": (1024, 4096, 3),
    "prices": (1024, 4096, 3),
    "default": (1024, 4096, 3),
    "column": (384, 1120, 5),
    "narrow": (2048, 32, 7),
    "small": (80, 18, 19),
    "first": (1, 5929, 29),
}


def make_job(name):
    t, n, _ = CASES[name]
    rng = np.random.default_rng(134)
    close = rng.uniform(3, 60, (t, n))
    close[rng.random(close.shape) < 0.12] = np.nan
    close[54:303, ::4] = np.nan
    panel = {"close": close}
    if name not in ("no_actions", "default"):
        div = np.zeros_like(close)
        div[3::29, ::7] = 0.15
        scale = np.ones_like(close)
        scale[5::113, ::8] = 1.25
        scale[::151, 1::11] = np.nan
        panel.update(cash_dividend=div, split=scale)
    if name == "column":
        panel = {k: np.asfortranarray(a, dtype="f4") for k, a in panel.items()}
    for a in panel.values():
        a.flags.writeable = False
    if name in ("prices", "default"):
        return lambda: reference_close(panel)
    return lambda: cash_returns(panel)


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
