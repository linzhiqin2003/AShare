"""波动率、冲击系数和完整容量计算的独立进程测量。"""

import gc
import hashlib
import json
import pickle
import resource
import statistics
import subprocess
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np

from ashare.analysis import capacity, impact_coefficients, total_returns, volatility

CASES = {
    "volatility": (768, 4096, 4),
    "impact": (768, 4096, 3),
    "edge": (257, 512, 9),
    "tall": (32768, 12, 7),
    "short": (35, 5000, 9),
    "column": (1024, 1024, 5),
    "small": (65, 50, 17),
    "capacity": (256, 768, 2),
}


class Panel(dict):
    """只提供容量计算读取的字段。"""


def synthetic(t, n):
    rng = np.random.default_rng(140)
    r = rng.normal(0, 0.017, (t, n))
    r[:30, ::3] = np.nan
    r[::17, 8::11] = np.nan
    r[1::23, 4::13] = -np.inf
    return r


def panel_data(root):
    folder = Path(root) / "panel"
    path = folder / json.loads((folder / "current.json").read_text())["version"]
    meta = json.loads((path / "metadata.json").read_text())
    panel = Panel()
    fields = (
        "open",
        "close",
        "can_buy_open",
        "can_sell_open",
        "volume",
        "adj_factor",
        "split",
        "cash_dividend",
        "amount",
        "delist",
    )
    for key in fields:
        panel[key] = np.load(path / f"{key}.npy", mmap_mode="r")[-384:]
    panel.dates = np.array(meta["dates"][-384:])
    panel.symbols = np.array(meta["symbols"])
    return panel


def synthetic_panel(t, n):
    r = synthetic(t, n)
    close = np.cumprod(1 + np.where(np.isfinite(r), r, 0.0), axis=0) * 10
    volume = np.full_like(close, 1e6)
    panel = Panel(
        open=close,
        close=close,
        adj_factor=np.ones_like(close),
        volume=volume,
        amount=volume * close,
    )
    start = np.datetime64("2020-01-01")
    panel.dates = np.char.replace((start + np.arange(t)).astype("U10"), "-", "")
    panel.symbols = np.array([f"{j:06d}.SH" for j in range(n)])
    return panel


def study(panel):
    t, n = panel["close"].shape
    targets = np.full((t, n), np.nan)
    for i in range(20, t, 20):
        selected = np.flatnonzero(np.isfinite(panel["close"][i - 1]))[:80]
        targets[i] = 0
        targets[i, selected] = (0.75 + 0.1 * ((i // 20) % 2)) / len(selected)
    return lambda: capacity(targets, panel, aum=[1e7, 1e8, 1e9], gross_excess=0.06)


def job(name, root=None):
    t, n, repeat = CASES[name]
    if name == "capacity":
        p = panel_data(root) if root else synthetic_panel(t, n)
        return study(p), p["close"].shape, 1 if root else repeat
    if root:
        p = panel_data(root)
        r = total_returns(p)
    else:
        r = synthetic(t, n)
        if name == "column":
            r = np.asfortranarray(r)
    r.flags.writeable = False
    fn = impact_coefficients if name == "impact" else volatility
    return lambda: fn(None, returns=r), r.shape, repeat


def digest(result):
    if isinstance(result, np.ndarray):
        h = hashlib.sha256(
            repr((result.shape, result.strides, result.dtype.str)).encode()
        )
        h.update(memoryview(result).cast("B"))
        return h.hexdigest()
    return hashlib.sha256(pickle.dumps(result, protocol=5)).hexdigest()


def measure(name, run, shape, repeat):
    elapsed, cpu, hashes = [], [], set()
    for _ in range(repeat):
        gc.collect()
        c, t = time.process_time_ns(), time.perf_counter_ns()
        result = run()
        elapsed.append((time.perf_counter_ns() - t) / 1e6)
        cpu.append((time.process_time_ns() - c) / 1e6)
        hashes.add(digest(result))
        del result
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    gc.collect()
    tracemalloc.start()
    try:
        result = run()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    hashes.add(digest(result))
    assert len(hashes) == 1
    return dict(
        name=name,
        shape=shape,
        repeat=repeat,
        ms=statistics.median(elapsed),
        cpu_ms=statistics.median(cpu),
        peak_bytes=peak,
        rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
        sha256=hashes.pop(),
    )


def run_all(names, *args):
    return [
        json.loads(
            subprocess.check_output([sys.executable, "-P", __file__, name, *args])
        )
        for name in names
    ]


if __name__ == "__main__":
    if len(sys.argv) == 1:
        output = run_all(CASES)
    elif sys.argv[1] == "--root":
        output = run_all(("volatility", "impact", "capacity"), sys.argv[2])
    else:
        output = measure(sys.argv[1], *job(*sys.argv[1:]))
    print(json.dumps(output))
