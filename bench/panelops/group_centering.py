"""按组去均值，分别覆盖稠密、远距离、唯一组号和高缺失率。"""

import argparse
import gc
import hashlib
import json
import resource
import sys
import time
from statistics import median

import numpy as np
import panelops

CASES = {
    "industry": (384, 5929),
    "offset": (384, 5929),
    "sparse": (256, 2048),
    "unique": (128, 2048),
    "shuffled": (128, 2048),
    "thin": (2000, 32),
    "masked": (384, 5929),
    "wide": (8, 131072),
}


def arrays(name):
    shape = t, n = CASES[name]
    rng = np.random.default_rng(101)
    x = rng.standard_normal(shape)
    x[::5, ::11] = np.nan
    g = rng.integers(0, 31, shape, dtype=np.int64)
    if name == "offset":
        g *= 10
        g += 801010
    if name == "sparse":
        g *= 1 << 47
    if name == "unique":
        g[:] = np.arange(n) * (1 << 37)
    if name == "shuffled":
        for row in g:
            row[:] = rng.permutation(n) * (1 << 37)
    if name == "thin":
        g %= 4
    g[::2, ::9] = -1
    mask = np.empty(shape, dtype=bool)
    for i in range(t):
        mask[i] = rng.random(n) > (0.98 if name == "masked" else 0.15)
    return x, g, mask


def measure(name):
    x, groups, mask = arrays(name)
    hashes = set()
    wall, cpu = [], []
    gc.collect()
    for i in range(6):
        start = time.process_time_ns()
        before = time.perf_counter_ns()
        output = panelops.cs_group_demean(x, groups=groups, mask=mask, backend="rust")
        elapsed = (time.perf_counter_ns() - before) / 1e6
        used = (time.process_time_ns() - start) / 1e6
        if i:
            wall.append(elapsed)
            cpu.append(used)
        hashes.add(hashlib.sha256(output).hexdigest())
        del output
    assert len(hashes) == 1
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(
        name=name,
        shape=x.shape,
        ms=median(wall),
        cpu_ms=median(cpu),
        peak_bytes=peak if sys.platform == "darwin" else peak * 1024,
        sha256=hashes.pop(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=CASES, action="append")
    args = parser.parse_args()
    panelops.set_num_threads(4)
    print(json.dumps([measure(c) for c in args.case or CASES]))
