"""时点成分股票池的构造成本。默认合成全市场布尔表，也可读指定面板代。"""

import argparse
import hashlib
import json
import resource
import sys
import time
import tracemalloc
from pathlib import Path
from statistics import median

import numpy as np

from ashare.factor.groupbt.api import UNIVERSES
from ashare.platform.backtest.engine import universe_mask


class Panel(dict):
    def __init__(self, directory=None, size=(4848, 5929)):
        fields = ("is_listed", *UNIVERSES["TOP1800"])
        if directory:
            for field in fields:
                self[field] = np.load(directory / f"{field}.npy", mmap_mode="r")
            self.dates = np.asarray(
                json.loads((directory / "metadata.json").read_text())["dates"]
            )
        else:
            t, n = size
            self.dates = np.char.replace(
                np.busday_offset("2007-01-04", np.arange(t)).astype(str), "-", ""
            )
            for k, field in enumerate(fields):
                a = np.zeros(size, bool)
                if k:
                    a[:, k - 1 :: 7] = True
                    a[:: 11 + k] = False
                else:
                    a[:, n // 8 :] = True
                a.flags.writeable = False
                self[field] = a


def measure(panel, name, repeat=7):
    def digest(a):
        h = hashlib.sha256(str((a.shape, a.strides, a.dtype.str)).encode())
        h.update(memoryview(a))
        return h.hexdigest()

    expected = digest(universe_mask(panel, name))
    times, cpus = [], []
    for _ in range(repeat):
        cpu, t = time.process_time_ns(), time.perf_counter_ns()
        result = universe_mask(panel, name)
        times.append((time.perf_counter_ns() - t) / 1e6)
        cpus.append((time.process_time_ns() - cpu) / 1e6)
        assert digest(result) == expected
        del result
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    tracemalloc.start()
    result = universe_mask(panel, name)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert digest(result) == expected
    return dict(
        name=name,
        shape=result.shape,
        cells=int(result.sum()),
        sha256=expected,
        reps=repeat,
        ms=median(times),
        cpu_ms=median(cpus),
        rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
        peak_bytes=peak,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, help="只读面板版本目录")
    parser.add_argument("--pools", nargs="+", default=["csi300", "TOP800", "TOP1800"])
    args = parser.parse_args()
    panel = Panel(args.panel)
    print(json.dumps([measure(panel, name) for name in args.pools]))


if __name__ == "__main__":
    main()
