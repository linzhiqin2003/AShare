"""方向价格限制和一字板判定。独立进程计时并核对掩码字节和内存布局。"""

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
from panelbt.markets.ashare import price_permissions, tradability

CASES = {
    "open": (768, 4096, 5),
    "direction": (768, 4096, 5),
    "medium": (256, 2048, 11),
    "tall": (32768, 16, 11),
    "edge": (257, 512, 17),
    "boundary": (513, 1024, 11),
    "small": (45, 73, 21),
    "column": (257, 1024, 11),
    "infinite": (768, 4096, 5),
}


def job(name, data):
    p, h, lo, up, down, stop = data
    if name == "direction":
        return lambda: price_permissions(p, up, down, stop)
    return lambda: tradability(p, h, lo, up, down, stop)


def synthetic(name):
    t, n, _ = CASES[name]
    rng = np.random.default_rng(138)
    p = rng.uniform(1, 50, (t, n))
    up = 1.1 * p
    down = 0.9 * p
    h = p + 0.2
    lo = p - 0.2
    h[1::11, ::17] = lo[1::11, ::17] = up[1::11, ::17]
    h[2::11, ::17] = lo[2::11, ::17] = down[2::11, ::17]
    up[3::19] = np.nan
    down[4::23] = np.nan
    p[::16] = np.nan
    stop = rng.random((t, n)) < 0.03
    if name == "infinite":
        up[:, ::17] = np.inf
        down[:, 1::23] = -np.inf
    arrays = (p, h, lo, up, down, stop)
    if name == "column":
        arrays = tuple(np.asfortranarray(a) for a in arrays)
    for a in arrays:
        a.flags.writeable = False
    return job(name, arrays)


def digest(mask):
    h = hashlib.sha256()
    for a in mask:
        h.update(
            repr(
                (a.shape, a.strides, a.dtype.str, a.flags.writeable, a.flags.owndata)
            ).encode()
        )
        h.update(memoryview(a.ravel(order="K")))
    return h.hexdigest()


def measure(name, run, repeat):
    elapsed, cpu, hashes = [], [], set()
    for _ in range(repeat):
        gc.collect()
        c, t = time.process_time_ns(), time.perf_counter_ns()
        result = run()
        elapsed.append((time.perf_counter_ns() - t) / 1e6)
        cpu.append((time.process_time_ns() - c) / 1e6)
        hashes.add(digest(result))
        shape = result[0].shape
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
    if len(sys.argv) == 1:
        output = [
            json.loads(subprocess.check_output([sys.executable, "-P", __file__, case]))
            for case in CASES
        ]
    else:
        name = sys.argv[1]
        output = measure(name, synthetic(name), CASES[name][2])
    print(json.dumps(output))
