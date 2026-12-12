"""在独立进程中测量线程数变化后的常驻资源和热态耗时。"""

import hashlib
import json
import os
import platform
import subprocess
import time
from statistics import median

import numpy as np
import panelops
import portopt


def resident():
    time.sleep(0.2)
    pid = str(os.getpid())
    if platform.system() == "Darwin":
        count = len(subprocess.check_output(["ps", "-M", "-p", pid]).splitlines()) - 1
    else:
        count = len(os.listdir("/proc/self/task"))
    return count, int(subprocess.check_output(["ps", "-o", "rss=", "-p", pid]))


def measure(name, x):
    def call(n):
        if name == "panelops":
            panelops.set_num_threads(n)
            r = panelops.targets(x, k=10, backend="rust")
            return r.days, r.indptr, r.cols, r.weights
        return (portopt.ew_variance(x, threads=n),)

    def sample(widths):
        start = time.perf_counter()
        for n in widths:
            call(n)
        return (time.perf_counter() - start) * 1000 / len(widths)

    def digest(width):
        return hashlib.sha256(b"".join(a.tobytes() for a in call(width))).hexdigest()

    key = digest(1)
    initial = resident()
    widths = range(1, 11)
    for n in widths:
        assert digest(n) == key
    for _ in range(20):
        assert digest(1) == key
    end = resident()
    sweep = median(sample(widths) for _ in range(7))
    call(4)
    fixed = median(sample([4] * 20) for _ in range(9))
    print(
        json.dumps(
            dict(
                lib=name,
                shape=x.shape,
                sha=key,
                threads=end[0] - initial[0],
                rss_kib=end[1] - initial[1],
                fixed_ms=fixed,
                sweep_ms=sweep,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    x = np.random.default_rng(193).normal(size=(768, 512))
    for name in ("panelops", "portopt"):
        measure(name, x)
