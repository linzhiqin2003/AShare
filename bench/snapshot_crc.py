"""逐进程测量模拟器保存和恢复，独立用 zlib 校验快照的 CRC-32。"""

import gc
import hashlib
import json
import resource
import subprocess
import sys
import time
import zlib
from statistics import median

import numpy as np
import panelbt as bt

CASES = {
    "empty": (1, 1, False),
    "small": (12, 6, True),
    "wide": (252, 5500, False),
    "sparse": (1024, 2048, "sparse"),
    "dense": (1024, 2048, True),
}


def _measure(name, action):
    days, n, record = CASES[name]
    prices = np.full((days, n), 10.0)
    flags = prices > 0
    market = bt.Market(prices, prices, flags, flags)
    config = bt.Config(initial_cash=1e6, record_positions=record, record_trades=True)
    sim = bt.Simulator(market, config=config)
    cols = np.arange(min(20, n), dtype=np.int64)
    weights = np.full(len(cols), 0.8 / len(cols))
    for i in range(days - 2):
        sim.step((cols, weights * (1 - 0.25 * (i % 2))) if i % 5 == 0 else None)

    blob = sim.snapshot()
    assert zlib.crc32(memoryview(blob)[:-4]) == int.from_bytes(blob[-4:], "little")

    def restore():
        return bt.Simulator.restore(blob, market, config=config)

    fn = sim.snapshot if action == "save" else restore

    loops = 64 if days <= 12 else 1
    wall, cpu = [], []
    for i in range(9):
        gc.collect()
        t, c = time.perf_counter_ns(), time.process_time_ns()
        for _ in range(loops):
            fn()
        elapsed = (time.perf_counter_ns() - t) / loops / 1e6
        used = (time.process_time_ns() - c) / loops / 1e6
        if i:
            wall.append(elapsed)
            cpu.append(used)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if action == "save":
        assert fn() == blob
    restored = bt.Simulator.restore(blob, market, config=config)
    assert restored.snapshot() == blob
    digest = hashlib.sha256(blob)
    while restored.day < days:
        restored.step()
        sim.step()
    assert restored.snapshot() == sim.snapshot()
    digest.update(restored.snapshot())
    return dict(
        name=f"{name}-{action}",
        ms=median(wall),
        cpu_ms=median(cpu),
        rss_bytes=rss * (1024 if sys.platform.startswith("linux") else 1),
        snapshot_bytes=len(blob),
        sha256=digest.hexdigest(),
    )


if __name__ == "__main__":
    if len(sys.argv) == 3:
        print(json.dumps(_measure(*sys.argv[1:])))
    else:
        print(
            json.dumps(
                [
                    json.loads(
                        subprocess.check_output(
                            [sys.executable, "-P", __file__, name, action]
                        )
                    )
                    for name in CASES
                    for action in ("save", "restore")
                ]
            )
        )
