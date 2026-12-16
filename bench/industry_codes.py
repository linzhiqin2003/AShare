"""计时公式取数和模拟盘派生行业字段，峰值与计时分开测量。"""

import argparse
import hashlib
import json
import resource
import statistics
import sys
import time
import tracemalloc

import numpy as np

from ashare.factor.formula.inputs import PublicSource
from ashare.paper.ops.strategy import LivePanel


def prepare(case, root):
    if case == "live":
        panel = LivePanel(root)

        def run():
            panel.arrays.clear()
            panel.ensure({"industry_l1"})
            return panel["industry_l1"]

        return run
    if case == "formula":
        import ashare.data

        data = ashare.data.open(root)
        raw = data.panel(["industry"], include_actions=False)["industry"][-1010:]
    else:
        shape = {"tiny": (3, 12), "wide": (1024, 5929), "int64": (512, 2048)}[case]
        dtype = np.int64 if case == "int64" else np.uint32
        raw = np.random.default_rng(162).integers(0, 33, shape, dtype=dtype)
        raw[:, ::4] = 0
        raw.flags.writeable = False
    source = PublicSource(
        np.arange(len(raw)), np.arange(raw.shape[1]), {"industry": raw}, "bench"
    )
    return lambda: source["industry_l1"]


def measure(case, root):
    run = prepare(case, root)
    count, repeats = (2000, 11) if case == "tiny" else (1, 5)
    out = run()
    assert out.dtype == np.int64 and out.flags.c_contiguous
    digest = hashlib.sha256(memoryview(out).cast("B")).hexdigest()
    shape = out.shape
    readonly = not out.flags.writeable
    del out
    samples = []
    for _ in range(repeats):
        cpu, wall = time.process_time_ns(), time.perf_counter_ns()
        for _ in range(count):
            run()
        samples.append(
            (
                (time.perf_counter_ns() - wall) / count / 1e6,
                (time.process_time_ns() - cpu) / count / 1e6,
            )
        )
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    tracemalloc.start()
    out = run()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert digest == hashlib.sha256(memoryview(out).cast("B")).hexdigest()
    return dict(
        name=case,
        shape=shape,
        readonly=readonly,
        sha256=digest,
        ms=statistics.median(s[0] for s in samples),
        cpu_ms=statistics.median(s[1] for s in samples),
        rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
        peak_bytes=peak,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["tiny", "wide", "int64", "formula", "live"])
    parser.add_argument("--root")
    args = parser.parse_args()
    if args.case in ("formula", "live") and not args.root:
        parser.error("真实面板需要 --root")
    print(json.dumps([measure(args.case, args.root)]))
