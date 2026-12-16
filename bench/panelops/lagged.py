"""逐场景在独立进程中测因子自相关和分组换手，不把合成输入生成算进计时。"""

import gc
import hashlib
import json
import resource
import statistics
import subprocess
import sys
import time
from functools import partial

import numpy as np
import panelops as po

# 日期数、证券数、滞后期、面板模式、线程数。
INPUTS = {
    "daily": (384, 5929, 1, "daily", 4),
    "sparse": (192, 5929, 5, "sparse", 4),
    "ties": (384, 2048, 7, "ties", 1),
    "zero": (192, 2048, 0, "ties", 4),
    "near": (192, 5929, 191, "daily", 4),
    "boundary": (132, 1024, 32, "daily", 4),
    "history": (320, 8192, 32, "daily", 4),
    "narrow": (2048, 24, 1, "daily", 4),
    "long": (192, 2048, 33, "ties", 4),
}
CASES = [
    f"{kind}-{name}"
    for name in INPUTS
    for kind in ("rank", "groups", "raw")
    if kind != "raw" or name in ("daily", "sparse", "near", "narrow")
]


def fixture(name):
    _, which = name.split("-")
    t, n, periods, mode, threads = INPUTS[which]
    rng = np.random.default_rng(169)
    scores = rng.standard_normal((t, n))
    mask = None
    if mode != "daily":
        mask = np.zeros(scores.shape, dtype=bool)
        for row in mask:
            row[:] = rng.random(n) < (0.15 if mode == "sparse" else 0.91)
        mask[::17] = False
        mask.flags.writeable = False
    if mode == "ties":
        np.round(scores, 1, out=scores)
        scores[::4, ::3] = -0.0
    scores[::7, ::5] = np.nan
    scores[::11, ::13] = np.inf
    scores.flags.writeable = False
    return scores, mask, periods, threads


def bind(module, name, args):
    x, mask, periods, threads = args
    module.set_num_threads(threads)
    if name.startswith("groups-"):
        return partial(module.group_turnover, x, q=10, periods=periods, mask=mask)
    return partial(
        module.factor_autocorr,
        x,
        periods=periods,
        rank=name.startswith("rank-"),
        mask=mask,
    )


def digest(result):
    h = hashlib.sha256()
    h.update(repr((result.dtype.str, result.shape, result.strides)).encode())
    h.update(result.tobytes())
    return h.hexdigest()


def measure(name):
    args = fixture(name)
    run = bind(po, name, args)
    repeats = 5 if name.endswith(("history", "daily")) else 9
    outputs, wall, cpu = set(), [], []
    for i in range(repeats + 1):
        gc.collect()
        c, t = time.process_time_ns(), time.perf_counter_ns()
        result = run()
        elapsed, used = time.perf_counter_ns() - t, time.process_time_ns() - c
        if i:
            wall.append(elapsed * 1e-6)
            cpu.append(used * 1e-6)
        outputs.add(digest(result))
        del result
    assert len(outputs) == 1
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(
        name=name,
        shape=args[0].shape,
        periods=args[2],
        threads=args[3],
        sha256=outputs.pop(),
        ms=statistics.median(wall),
        cpu_ms=statistics.median(cpu),
        rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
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
