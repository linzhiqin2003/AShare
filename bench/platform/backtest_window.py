"""只读样本内面板。对两个版本分别运行，逐字段摘要覆盖目标、账本和报告。"""

import argparse
import hashlib
import json
import resource
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import panelbt
import panelops
import polars as pl

from ashare.platform.backtest import engine as bt
from ashare.platform.backtest.settings import DEFAULTS


def digest(*items):
    h = hashlib.sha256()

    def add(item):
        if isinstance(item, np.ndarray):
            h.update(str((item.shape, item.dtype.str)).encode())
            h.update(item.tobytes())
        elif isinstance(item, panelbt.SparsePositions):
            for array in (item.indptr, item.cols, item.shares):
                add(array)
        elif isinstance(item, panelbt.TradesTable):
            add(item.to_dict())
        elif isinstance(item, dict):
            for key, value in sorted(item.items()):
                h.update(key.encode())
                add(value)
        else:
            h.update(repr(item).encode())

    for item in items:
        add(item)
    return h.hexdigest()


def measure(name, fn, repeat):
    fn()
    samples = []
    for i in range(repeat):
        start = perf_counter()
        ref = fn()
        samples.append((perf_counter() - start) * 1000)
        if i < repeat - 1:
            del ref
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    divisor = 2**20 if sys.platform == "darwin" else 1024
    if isinstance(ref, panelbt.Targets):
        sha = digest(vars(ref))
    else:
        output, _, plan, report = ref
        sha = digest(vars(plan), vars(output), json.dumps(report, allow_nan=False))
    print(
        json.dumps(
            dict(
                name=name,
                ms=median(samples),
                samples=samples,
                peak_mib=peak / divisor,
                sha256=sha,
            )
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "panel", type=Path, help="包含 metadata.json 的只读面板版本目录"
    )
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument(
        "--mode", choices=["window", "targets", "shift", "dense"], default="window"
    )
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat 必须为正整数")
    panelops.set_num_threads(4)
    if args.mode == "dense":
        weights = np.full((1000, 1000), 0.0008)
        measure("dense", lambda: bt.execution_targets(weights), args.repeat)
        return
    if args.mode == "shift":
        weights = np.full((4846, 5929), np.nan)
        days = np.arange(0, len(weights), 21)
        weights[days] = 0
        weights[
            days[:, None], (days[:, None] * 31 + np.arange(100)) % weights.shape[1]
        ] = 0.01
        measure("shift", lambda: bt.execution_targets(weights), args.repeat)
        return
    from types import SimpleNamespace

    path = args.panel
    meta = json.loads((path / "metadata.json").read_text())
    window = bt.WINDOWS["is"]
    dates = np.asarray(meta["dates"])
    dates = dates[dates < bt.WINDOWS["validation"][1]]
    fields = bt.fields(DEFAULTS) | {"turnover"}
    panel = SimpleNamespace(
        dates=dates,
        symbols=meta["symbols"],
        arrays={
            key: np.load(path / (key + ".npy"), mmap_mode="r")[: len(dates)]
            for key in fields
        },
    )
    alpha = panel.arrays["turnover"]
    if args.mode == "targets":
        start, stop = np.searchsorted(dates, window)
        view = bt.WindowPanel(panel, start, stop)
        pool = bt.universe_mask(view, "ALL")
        days = bt.signal_days(panel, start, stop, "day")
        measure(
            "targets",
            lambda: bt.build_targets(alpha[start:stop], pool, days, 100, stop - start),
            args.repeat,
        )
        return
    sec = pl.read_parquet(path / "securities.parquet").select(
        pl.col("ts_code").alias("symbol"), pl.col("market").alias("board")
    )
    context = dict(
        markets={}, names={}, industry_names={}, boards=bt.boards(sec, panel.symbols)
    )
    for universe, cycle, n in [
        ("csi300", "month", 30),
        ("ALL", "month", 100),
        ("ALL", "day", 100),
    ]:
        settings = dict(DEFAULTS, universe=universe, rebalance=cycle, top_n=n)
        measure(
            f"{universe}-{cycle}",
            lambda cfg=settings: bt.run_window(panel, alpha, cfg, window, context),
            args.repeat,
        )


if __name__ == "__main__":
    main()
