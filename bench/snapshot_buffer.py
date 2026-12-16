"""测量 sim.snapshot() 本身，另核对 CRC、恢复后字节和续跑结果。"""

import gc
import hashlib
import json
import resource
import statistics
import subprocess
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import panelbt as bt

# 天数、宽度、是否记录持仓、调仓间隔、最多持有列数、单次计时的调用数。
CASES = {
    "tiny": (12, 6, True, 5, 6, 128),
    "wide": (252, 5500, False, 5, 20, 4),
    "below": (128, 993, True, 5, 20, 4),
    "edge": (128, 994, True, 5, 20, 4),
    "daily": (8192, 2, False, 11, 2, 3),
    "sparse": (5000, 8, "sparse", 21, 4, 3),
    "trades": (256, 1024, True, 1, 256, 1),
    "dense": (1024, 2048, True, 5, 20, 1),
}


def published(root):
    from ashare.backtest import market_inputs

    panel = Path(root) / "panel"
    folder = panel / json.loads((panel / "current.json").read_text())["version"]
    fields = (
        "open",
        "close",
        "can_buy_open",
        "can_sell_open",
        "volume",
        "split",
        "cash_dividend",
        "delist",
    )
    arrays = {k: np.load(folder / f"{k}.npy", mmap_mode="r")[-1024:] for k in fields}
    return bt.Market(**market_inputs(arrays, sparse_actions=True))


def measure(name, root=None):
    if root is not None:
        market = published(root)
        days, n = market.shape
        record, stride, columns, loops = True, 5, 20, 1
    else:
        days, n, record, stride, columns, loops = CASES[name]
        prices = np.full((days, n), 10.0)
        flags = prices > 0
        market = bt.Market(prices, prices, flags, flags)

    config = bt.Config(initial_cash=1e7, record_positions=record, record_trades=True)
    sim = bt.Simulator(market, config=config)
    cols = np.arange(columns, dtype=np.int64)
    weights = np.full(columns, 0.8 / columns)
    for i in range(days - 2):
        sim.step((cols, weights * (1 - 0.25 * (i % 2))) if i % stride == 0 else None)

    wall, cpu, hashes = [], [], set()
    for i in range(10):
        gc.collect()
        c, t = time.process_time_ns(), time.perf_counter_ns()
        for _ in range(loops - 1):
            sim.snapshot()
        blob = sim.snapshot()
        ms = (time.perf_counter_ns() - t) / 1e6 / loops
        cpu_ms = (time.process_time_ns() - c) / 1e6 / loops
        if i:
            wall.append(ms)
            cpu.append(cpu_ms)
        assert zlib.crc32(memoryview(blob)[:-4]) == int.from_bytes(blob[-4:], "little")
        hashes.add(hashlib.sha256(blob).hexdigest())
        del blob
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    assert len(hashes) == 1
    blob = sim.snapshot()
    assert hashlib.sha256(blob).hexdigest() == hashes.pop()
    restored = bt.Simulator.restore(blob, market, config=config)
    assert restored.snapshot() == blob
    digest = hashlib.sha256(blob)
    for _ in range(2):
        sim.step()
        restored.step()
    after = restored.snapshot()
    assert sim.snapshot() == after
    digest.update(after)
    return dict(
        name=name,
        shape=market.shape,
        loops=loops,
        ms=statistics.median(wall),
        cpu_ms=statistics.median(cpu),
        rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
        snapshot_bytes=len(blob),
        sha256=digest.hexdigest(),
    )


if __name__ == "__main__":
    if len(sys.argv) == 1:
        output = [
            json.loads(subprocess.check_output([sys.executable, "-P", __file__, case]))
            for case in CASES
        ]
    elif sys.argv[1] == "--root":
        output = [measure("market", sys.argv[2])]
    else:
        output = measure(sys.argv[1])
    print(json.dumps(output))
