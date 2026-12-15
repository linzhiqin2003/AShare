"""行业市值分组及留一基准的内存和计时对照。"""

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

from ashare.events.study import group_benchmark, size_industry_groups

CASES = {
    "peers": (768, 4096, 3),
    "groups": (512, 2048, 3),
    "joint": (768, 3072, 1),
    "sparse": (16, 256, 5),
    "narrow": (1024, 87, 7),
    "small": (32, 64, 37),
    "column": (256, 641, 7),
}


def make_job(name):
    t, n, _ = CASES[name]
    rng = np.random.default_rng(132)
    r = rng.normal(0, 0.03, (t, n))
    member = rng.random((t, n)) > 0.10
    r[~member] = 0.0
    r[::9, ::4] = np.nan
    if name in ("joint", "groups"):
        codes = np.arange(34, dtype="u4") * 24000
        industry = rng.choice(codes, size=(t, n))
        cap = rng.uniform(1, 100, size=(t, n))
        cap[~member] = np.nan
        listed = rng.random((t, n)) > 0.05

        def groups():
            return size_industry_groups(industry, cap, 5, listed)

        if name == "groups":
            return groups
        return lambda: group_benchmark(r, groups(), member=member)
    g = rng.integers(-3, 175, size=(t, n))
    if name == "sparse":
        g[g > 6] += 300000
    elif name == "column":
        g = np.asfortranarray(g)
        r = np.asfortranarray(r)
    return lambda: group_benchmark(r, g, member=member)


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
