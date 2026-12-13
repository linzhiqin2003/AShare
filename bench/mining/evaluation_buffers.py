"""用合成行情或只读样本内面板对比因子评估的准备、基准和完整报告。"""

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
import panelbt
import panelops

from ashare.backtest.market import market_inputs
from ashare.factor.evaluate import (
    FactorEvaluator,
    default_universe,
    equal_weight_benchmark,
)
from ashare.factor.mining.synthetic import SyntheticPanel, dates
from ashare.factor.windows import IS

CASES = (
    "prepare",
    "close",
    "size",
    "prices",
    "monthly",
    "daily",
    "signal",
    "empty",
    "study",
)


def inputs(t, n):
    rng = np.random.default_rng(7378)
    shape = t, n
    price = rng.uniform(9.0, 10.0, shape)
    close = rng.uniform(9.0, 10.0, shape)
    can = rng.random(shape) > 0.07
    cap = rng.integers(1, 10000, shape).astype(float)
    cap[::7, ::5] = np.nan
    panel = SyntheticPanel(
        dict(
            open=price,
            close=close,
            total_market_cap=cap,
            adj_factor=np.ones(shape),
            can_buy_open=can,
            can_sell_open=can,
        ),
        dates(t, 2018),
        np.arange(n).astype(str),
        version="synthetic",
    )
    market = panelbt.Market(price.copy(), close, can, can)
    mask = rng.random(shape) > 0.18
    mask[::53] = False
    return panel, market, mask


def read_inputs(path, days):
    metadata = json.loads((path / "metadata.json").read_text())
    lo, hi = np.searchsorted(metadata["dates"], IS)
    window = slice(max(lo, hi - days), hi)
    fields = FactorEvaluator.required_fields()
    arrays = {
        field: np.load(path / f"{field}.npy", mmap_mode="r")[window] for field in fields
    }
    p = SyntheticPanel(
        arrays, metadata["dates"][window], metadata["symbols"], version="readonly"
    )
    m = panelbt.Market(**market_inputs(p, sparse_actions=True))
    return p, m, default_universe(p)


def hash_result(result):
    h = hashlib.sha256()

    def add(value):
        if isinstance(value, dict):
            for k, v in value.items():
                add(k)
                add(v)
        elif isinstance(value, (list, tuple)):
            for v in value:
                add(v)
        elif isinstance(value, np.ndarray):
            h.update(str((value.shape, value.dtype.str)).encode())
            h.update(np.ascontiguousarray(value))
        else:
            h.update(repr(value).encode())
        h.update(b"\x00")

    add(result)
    return h.hexdigest()


def measure(name, path, days):
    shape = (384, 1536) if name == "study" else (768, 2048)
    p, m, mask = inputs(*shape) if path is None else read_inputs(path, days)
    shape = mask.shape
    fees, config = panelbt.Costs(), panelbt.Config(initial_cash=1e10)

    def setup():
        return FactorEvaluator(
            p,
            market=m,
            universe=mask,
            costs=fees,
            config=config,
            horizons=(1, 5, 20),
            rebalance=5,
            threads=4,
        )

    def prepare():
        f = setup()
        return f.returns, f._size_masks

    def study():
        f = setup()
        report = f.evaluate(p["total_market_cap"])
        return f.returns, f._size_masks, f.benchmark, report.to_dict(), report.series

    # 单独测量时跳过其他准备步骤；实际回测和费用在 study 中核验。
    f = object.__new__(FactorEvaluator)
    f.panel, f.universe, f.shape = p, mask, shape
    f.size_buckets, f.lag, f.exec = 3, 1, "open"
    f.rebalance = 1 if name == "daily" else 21
    captured = []

    def receive(targets):
        captured.extend(targets)
        return [{"returns": np.zeros(shape[0])}]

    def benchmark():
        f._benchmark = None
        result = f.benchmark
        target = captured.pop()
        return target.days, target.indptr, target.cols, target.weights, result

    f.run_long = receive
    scores = p["total_market_cap"]
    if name in {"signal", "empty"}:
        scores = scores.copy()
        scores[: 37 if name == "signal" else shape[0]] = np.nan
    run = dict(
        prepare=prepare,
        close=lambda: equal_weight_benchmark(p, mask),
        size=lambda: f._size(p),
        prices=lambda: f._backtest_inputs(m, fees, config)[0].exec_price,
        monthly=benchmark,
        daily=benchmark,
        signal=lambda: f.rebalance_days(scores),
        empty=lambda: f.rebalance_days(scores),
        study=study,
    )[name]
    wall, cpu, hashes = [], [], set()
    repeats = 3 if name in {"study", "prepare"} else 5
    for i in range(repeats + 2):
        gc.collect()
        if i > repeats:
            tracemalloc.start()
        before = time.process_time_ns()
        start = time.perf_counter_ns()
        result = run()
        ms = (time.perf_counter_ns() - start) / 1e6
        used = (time.process_time_ns() - before) / 1e6
        if i > repeats:
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
        elif i:
            wall.append(ms)
            cpu.append(used)
        hashes.add(hash_result(result))
        del result
    assert len(hashes) == 1
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(
        name=name,
        shape=shape,
        ms=median(wall),
        cpu_ms=median(cpu),
        peak_bytes=peak,
        rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
        sha256=hashes.pop(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=CASES, action="append")
    parser.add_argument("--panel", type=Path, help="只读目录，限定样本内")
    parser.add_argument("--days", type=int, default=768)
    args = parser.parse_args()
    panelops.set_num_threads(4)
    print(
        json.dumps(
            [measure(name, args.panel, args.days) for name in args.case or CASES]
        )
    )
