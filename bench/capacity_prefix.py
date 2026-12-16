"""容量模型的除权累计和变现速度。计时不含构造输入和摘要。"""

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

from ashare.analysis.capacity import MarketArrays, _liquidation

CASES = {
    "market": (768, 4096, 4),
    "liquidation": (768, 4096, 5),
    "edge": (257, 512, 7),
    "tall": (2048, 128, 4),
    "small": (60, 40, 15),
    "column": (257, 1024, 7),
}


def panel_data(name, root=None):
    if root:
        folder = Path(root) / "panel"
        version = json.loads((folder / "current.json").read_text())["version"]
        names = (
            ["amount"]
            if name == "liquidation"
            else [
                "open",
                "close",
                "can_buy_open",
                "can_sell_open",
                "volume",
                "split",
                "cash_dividend",
                "delist",
            ]
        )
        return {
            k: np.load(folder / version / f"{k}.npy", mmap_mode="r")[-1536:]
            for k in names
        }
    t, n, _ = CASES[name]
    rng = np.random.default_rng(141)
    if name == "liquidation":
        amount = rng.uniform(1e4, 1e6, (t, n))
        amount[::11, ::4] = np.nan
        panel = dict(amount=amount)
    else:
        price = rng.uniform(10, 15, (t, n))
        price[3::19, 1::5] = np.nan
        split = np.ones_like(price)
        split[30::129, 8::11] = 1.1
        split[::79, 1::4] = np.nan
        cash = np.zeros_like(price)
        cash[30::129, ::3] = 0.13
        cash[::43, 1::11] = np.nan
        panel = dict(
            open=price,
            close=price,
            can_buy_open=price > 0,
            can_sell_open=price > 0,
            volume=np.full_like(price, 1e6),
            split=split,
            cash_dividend=cash,
            delist=np.zeros_like(price, dtype=bool),
        )
    if name == "column":
        panel = {k: np.asfortranarray(a) for k, a in panel.items()}
    for a in panel.values():
        a.flags.writeable = False
    return panel


def operation(panel, name):
    if name != "liquidation":
        return lambda: MarketArrays.from_panel(panel)
    t, n = panel["amount"].shape
    days = np.arange(20, t, 20)
    rows = np.zeros((len(days), n))
    rows[:, :80] = 1 / 80
    return lambda: _liquidation(days, rows, panel, [1e7, 1e8, 1e9], 0.1, 20)


def digest(result):
    if not isinstance(result, MarketArrays):
        return hashlib.sha256(pickle.dumps(result, protocol=5)).hexdigest()
    h = hashlib.sha256()
    for a in (result.close_cf, result.split_cum, result.div_cum, result.first_delist):
        h.update(repr((a.shape, a.strides, a.dtype.str, a.flags.owndata)).encode())
        h.update(memoryview(a.ravel(order="K")).cast("B"))
    return h.hexdigest()


def measure(name, root=None):
    panel = panel_data(name, root)
    run = operation(panel, name)
    repeat = 3 if root else CASES[name][2]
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
        shape=next(iter(panel.values())).shape,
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
        output = run_all(("market", "liquidation"), sys.argv[2])
    else:
        output = measure(*sys.argv[1:])
    print(json.dumps(output))
