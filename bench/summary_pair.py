"""Compare two release builds of panelbt on deterministic warm summary workloads."""

import argparse
import importlib.util
import sys
from dataclasses import fields
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
import panelbt


def workload(bt, t, n, k, perpetual):
    rng = np.random.default_rng(965)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.0003, (t, n)), axis=0))
    opening = np.vstack([close[0], close[:-1]])
    tradable = np.ones(close.shape, bool)
    futures = None
    if perpetual:
        futures = bt.Futures(
            np.ones(n, bool),
            np.ones(n),
            0.1,
            close,
            np.full(n, t),
            exec_at_open=True,
            maint_rate=0.004,
            fee_rate=0.0004,
            funding=np.where(np.arange(t)[:, None] % 96 == 0, 0.00001, 0.0),
            liquidation=bt.Liquidation(
                opening,
                np.maximum(close, opening) * 1.003,
                np.minimum(close, opening) * 0.997,
                0.0125,
                50_000,
            ),
        )
    market = bt.Market(opening, close, tradable, tradable, futures=futures)
    plans = []
    step = 12 if n == 1 else 21
    held = min(n, 32)
    for i in range(k):
        days = np.arange(i % step, t, step)
        rows = np.arange(len(days))[:, None]
        cols = np.sort((np.arange(held) + rows * 3) % n, axis=1)
        weights = np.broadcast_to((0.48 + 0.2 * (rows % 2)) / held, cols.shape)
        plans.append(
            bt.Targets(
                days, np.arange(len(days) + 1) * held, cols.ravel(), weights.ravel()
            )
        )
    config = bt.Config(initial_cash=1e5, min_qty=0.0, qty_step=0.0)
    return lambda: bt.run_batch_summary(market, plans, config=config, threads=4)


def check_equal(old, new):
    for field in fields(old):
        a, b = getattr(old, field.name), getattr(new, field.name)
        if isinstance(a, dict):
            assert a.keys() == b.keys(), field.name
            pairs = ((a[key], b[key]) for key in a)
        elif isinstance(a, np.ndarray):
            pairs = [(a, b)]
        else:
            assert a == b, field.name
            continue
        for left, right in pairs:
            assert left.dtype == right.dtype and left.shape == right.shape, field.name
            assert left.tobytes() == right.tobytes(), field.name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "baseline",
        type=Path,
        help="baseline panelbt package directory including its extension",
    )
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location(
        "panelbt_before", args.baseline / "__init__.py"
    )
    before = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = before
    spec.loader.exec_module(before)
    print(
        "Rust source digests", before._core.SOURCE_SHA256, panelbt._core.SOURCE_SHA256
    )
    for label, shape in (
        ("wide spot", (2_000, 300, 32, False)),
        ("long spot", (150_000, 1, 16, False)),
        ("long perpetual", (150_000, 1, 16, True)),
    ):
        runs = [workload(bt, *shape) for bt in (before, panelbt)]
        check_equal(runs[0](), runs[1]())
        samples = [[], []]
        for r in range(10):
            for i in (1, 0) if r % 2 else (0, 1):
                start = perf_counter_ns()
                result = runs[i]()
                samples[i].append((perf_counter_ns() - start) / 1e6)
                del result
        old, new = samples
        ratio = median(a / b for a, b in zip(old, new, strict=True))
        print(f"{label}: {median(old):.2f} → {median(new):.2f} ms, paired {ratio:.2f}×")


if __name__ == "__main__":
    main()
