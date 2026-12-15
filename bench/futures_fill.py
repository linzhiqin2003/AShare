"""合成结算价前向填充，另计含交易窗口和缺失费率的完整 FuturesBook 构造。"""

import gc
import hashlib
import json
import pickle
import resource
import subprocess
import sys
import time
import tracemalloc

import numpy as np
import panelbt as bt
from panelbt.futures_book import _ffill

CASES = ("dense", "holes", "staggered", "late", "tiny", "book", "previous")


def fixture(name):
    shape = (
        (7, 3)
        if name == "tiny"
        else ((1500, 384) if name in ("book", "previous") else (2048, 640))
    )
    t, n = shape
    rng = np.random.default_rng(20261213)
    x = rng.uniform(90, 100, shape)
    if name in ("tiny", "holes", "book", "previous"):
        x[rng.random(shape) < 0.08] = np.nan
    if name == "staggered":
        start = rng.integers(0, t - 100, n)
        row = np.arange(t)[:, None]
        x[(row < start) | (row >= start + 100)] = np.nan
    if name == "late":
        x[:-16] = np.nan
    if name not in ("book", "previous"):
        return lambda: _ffill(x)
    x[0] = 100.0
    price = np.where(np.isfinite(x), x, 101.0)
    margin = np.broadcast_to(np.array(0.15), shape).copy()
    fee = np.zeros(shape)
    if name == "previous":
        margin[1::2] = np.nan
        fee[1::3] = np.nan
    return lambda: bt.FuturesBook(
        settlement=x,
        close=price,
        exec_price=price,
        expiry=np.full(n, t),
        multiplier=np.full(n, 10.0),
        margin_rate=margin,
        fee_rate=fee,
        config=bt.Config(initial_cash=1e7, record_trades=True, record_positions=True),
        missing="previous",
    )


def signature(value):
    if isinstance(value, np.ndarray):
        return hashlib.sha256(value).hexdigest()
    target = np.full(value.shape, np.nan)
    target[0, :4] = 1.0
    target[-1, :4] = 0.0
    result = value.run(target, "lots")
    assert result.diagnostics["trades"] > 0
    digest = hashlib.sha256()

    class Sink:
        def write(self, data):
            digest.update(data)

    pickle.dump((value, result), Sink(), protocol=5)
    return digest.hexdigest()


def measure(name):
    run = fixture(name)
    gc.collect()
    repeat = 256 if name == "tiny" else (1 if name in ("book", "previous") else 3)
    start, cpu = time.perf_counter_ns(), time.process_time_ns()
    for _ in range(repeat - 1):
        run()
    result = run()
    cpu_ms = (time.process_time_ns() - cpu) / 1e6 / repeat
    ms = (time.perf_counter_ns() - start) / 1e6 / repeat
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    sha = signature(result)
    del result
    gc.collect()
    tracemalloc.start()
    again = run()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert signature(again) == sha
    return dict(
        name=name,
        ms=ms,
        cpu_ms=cpu_ms,
        peak_bytes=peak,
        rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
        sha256=sha,
    )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        result = measure(sys.argv[1])
    else:
        result = [
            json.loads(subprocess.check_output([sys.executable, "-P", __file__, name]))
            for name in CASES
        ]
    print(json.dumps(result, allow_nan=False))
