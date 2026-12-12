"""未来收益标签的独立进程基准，仅输出时间、分配量与逐位摘要。"""

import argparse
import gc
import hashlib
import json
import resource
import sys
import time
import tracemalloc
from pathlib import Path
from statistics import median

import numpy as np
import panelops

from ashare.factor.windows import IS
from ashare.labels import Label, compute

CASES = {
    "price": Label(),
    "drop": Label(sell_blocked="drop"),
    "carry1": Label(sell_blocked="carry", max_carry=1),
    "carry10": Label(sell_blocked="carry"),
    "carry60": Label(sell_blocked="carry", max_carry=60),
    "market_rank": Label(relative="market", rank=True),
    "industry_zscore": Label(relative="industry", zscore=True),
}


class Panel(dict):
    def __init__(self, path, days, symbols):
        if path is None:
            rng = np.random.default_rng(3271)
            shape = days, symbols
            self["open"] = rng.uniform(1, 200, shape)
            self["open"][rng.random(shape) < 0.05] = np.nan
            self["adj_factor"] = rng.uniform(0.5, 2, shape)
            self["can_buy_open"] = rng.random(shape) > 0.04
            self["can_sell_open"] = rng.random(shape) > 0.08
            self["industry"] = rng.integers(0, 40, shape, dtype=np.uint32)
            self.universe = rng.random(shape) > 0.1
        else:
            meta = json.loads((path / "metadata.json").read_text())
            start, stop = np.searchsorted(meta["dates"], IS)
            window = slice(max(start, stop - days), stop)

            def load(name):
                return np.load(path / f"{name}.npy", mmap_mode="r")[window]

            for field in Label(relative="industry").fields():
                self[field] = load(field)
            self.universe = (
                load("is_listed")
                & ~load("is_st")
                & (load("listing_age") >= 120)
                & load("has_quote")
            )
        self.dates, self.symbols = map(range, self.universe.shape)


def digest(result, universe):
    h = hashlib.sha256()
    for x in (
        result.raw,
        result.target,
        result.end,
        result.buyable,
        result.trainable(universe),
    ):
        h.update(str((x.shape, x.dtype.str)).encode())
        h.update(memoryview(x).cast("B"))
    return h.hexdigest()


def measure(panel, name, repeats):
    spec = CASES[name]
    mask = panel.universe
    samples = []
    cpu_samples = []
    expected = digest(compute(panel, spec, mask), mask)
    for _ in range(repeats):
        cpu_start = time.process_time_ns()
        start = time.perf_counter_ns()
        result = compute(panel, spec, mask)
        samples.append((time.perf_counter_ns() - start) / 1e6)
        cpu_samples.append((time.process_time_ns() - cpu_start) / 1e6)
        assert digest(result, mask) == expected
        del result
    gc.collect()
    tracemalloc.start()
    result = compute(panel, spec, mask)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert digest(result, mask) == expected
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(
        name=name,
        shape=mask.shape,
        ms=median(samples),
        cpu_ms=median(cpu_samples),
        peak_bytes=peak,
        cumulative_rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
        sha256=expected,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--panel", type=Path, help="只读面板目录，默认使用合成数据")
    p.add_argument("--days", type=int, default=1024)
    p.add_argument("--symbols", type=int, default=1024, help="合成面板列数")
    p.add_argument("--case", choices=CASES, action="append")
    p.add_argument("--repeats", type=int, default=3)
    args = p.parse_args()
    panelops.set_num_threads(4)
    panel = Panel(args.panel, args.days, args.symbols)
    cases = args.case or CASES
    print(json.dumps([measure(panel, case, args.repeats) for case in cases]))
