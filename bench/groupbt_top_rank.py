"""分组回测的全池和头部 Rank IC。可选面板只以只读模式打开样本内区间。"""

import argparse
import gc
import hashlib
import json
import resource
import subprocess
import sys
import time
import tracemalloc
from pathlib import Path
from statistics import median

import numpy as np

from ashare.factor.groupbt.api import _adjusted, _forward_return
from ashare.factor.groupbt.rank_ic import series
from ashare.factor.windows import IS

CASES = {
    "small": (16, 64),
    "narrow": (252, 300),
    "broad": (384, 5929),
    "ties": (384, 3200),
    "ordered": (384, 3200),
    "sparse": (384, 5929),
    "strided": (384, 2048),
}


def inputs(name, panel):
    first = 3
    if name == "market":
        dates = json.loads((panel / "metadata.json").read_text())["dates"]
        lo, hi = np.searchsorted(dates, IS)
        window = slice(max(lo, hi - 768), hi)
        fields = {
            key: np.load(panel / f"{key}.npy", mmap_mode="r")[window]
            for key in ("open", "close", "has_quote", "is_suspended", "adj_factor")
        }
        ret = _forward_return(_adjusted(fields, "open"))
        x = np.asarray(fields["close"][first:], dtype=np.float64)
        pool = fields["has_quote"][first:].astype(bool) & ~fields["is_suspended"][
            first:
        ].astype(bool)
    else:
        rows, cols = CASES[name]
        rng = np.random.default_rng(304)
        x = rng.normal(size=(rows, cols))
        ret = rng.normal(size=(rows + first, cols))
        pool = rng.random(x.shape) > (0.95 if name == "sparse" else 0.1)
        if name == "ties":
            x.round(1, out=x)
        if name == "ordered":
            x.sort(axis=1)
        x[::4, ::11] = np.nan
        ret[::3, ::7] = np.nan
        if name == "strided":
            x, pool, ret = x[:, ::-1], pool[:, ::-1], ret[:, ::-1]
    for arr in (x, pool, ret):
        arr.flags.writeable = False
    return x, pool, ret, first


def measure(name, panel):
    args = inputs(name, panel)
    times, cpus, hashes = [], [], set()
    for i in range(5):
        gc.collect()
        if i == 4:
            tracemalloc.start()
        start = time.perf_counter_ns()
        before = time.process_time_ns()
        output = series(*args)
        cpu = (time.process_time_ns() - before) / 1e6
        elapsed = (time.perf_counter_ns() - start) / 1e6
        if i == 4:
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
        elif i:
            times.append(elapsed)
            cpus.append(cpu)
        h = hashlib.sha256()
        for a in output:
            h.update(repr((a.dtype.str, a.shape)).encode())
            h.update(a)
        hashes.add(h.hexdigest())
        del output
    assert len(hashes) == 1
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(
        name=name,
        shape=args[0].shape,
        ms=median(times),
        cpu_ms=median(cpus),
        peak_bytes=peak,
        rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
        sha256=hashes.pop(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=(*CASES, "market"))
    parser.add_argument("--panel", type=Path)
    args = parser.parse_args()
    if args.case:
        if args.case == "market" and not args.panel:
            parser.error("market 需要 --panel")
        results = [measure(args.case, args.panel)]
    else:
        results = []
        for case in CASES:
            cmd = [sys.executable, "-P", str(Path(__file__).resolve()), "--case", case]
            results.extend(json.loads(subprocess.check_output(cmd)))
    print(json.dumps(results))
