"""策略快照端到端计时，每个规模与读写方向分别在独立进程测量。"""

import gc
import hashlib
import json
import resource
import subprocess
import sys
import time
import tracemalloc
from statistics import median

import numpy as np
import panelbt as bt

CASES = {
    "tiny": (12, 6, 0),
    "fragments": (12, 6, 1024),
    "positions": (960, 768, 0),
    "rolling": (32, 1024, 320),
}


class Rolling(bt.Strategy):
    def on_bar(self, ctx):
        ctx.order_target_percent(ctx.day % ctx.n_securities, 0.01)


def _case(name, action):
    days, width, rows = CASES[name]
    rng = np.random.default_rng(102)
    p = rng.uniform(9, 11, size=(days, width))
    flags = np.ones(p.shape, dtype=bool)
    market = bt.Market(p, p, flags, flags)
    cfg = bt.Config(initial_cash=1e6, record_positions=True, record_trades=True)
    runner = bt.StrategyRunner(market, Rolling(), config=cfg)
    if name == "fragments":
        runner.strategy.series = [rng.normal(size=width) for _ in range(rows)]
    elif rows:
        runner.strategy.window = rng.normal(size=(rows, width))
    for _ in range(days - 2):
        runner.step()
    if action == "restore":
        original = runner.snapshot()

        def operation():
            return bt.StrategyRunner.restore(original, market, Rolling(), config=cfg)
    else:
        operation = runner.snapshot

    loops = 48 if name == "tiny" else 1
    wall, cpu = [], []
    for i in range(8):
        gc.collect()
        if i == 7:
            tracemalloc.start()
        t0, t1 = time.perf_counter_ns(), time.process_time_ns()
        for _ in range(loops):
            result = operation()
            if i < 7:
                del result
        elapsed = (time.perf_counter_ns() - t0) / 1e6 / loops
        used = (time.process_time_ns() - t1) / 1e6 / loops
        if i == 7:
            peak = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
        elif i:
            wall.append(elapsed)
            cpu.append(used)
        if i == 6:
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if action == "restore":
        resumed = result
        saved = original
    else:
        saved = result
        resumed = bt.StrategyRunner.restore(saved, market, Rolling(), config=cfg)
    assert resumed.snapshot() == saved == runner.snapshot()
    resumed.run()
    runner.run()
    after = resumed.snapshot()
    assert runner.snapshot() == after
    h = hashlib.sha256(saved)
    h.update(after)
    return dict(
        name=name + "_" + action,
        ms=median(wall),
        cpu_ms=median(cpu),
        snapshot_bytes=len(saved),
        peak_bytes=peak,
        rss_bytes=rss,
        sha256=h.hexdigest(),
    )


if __name__ == "__main__":
    if len(sys.argv) == 3:
        print(json.dumps(_case(*sys.argv[1:])))
    else:
        print(
            json.dumps(
                [
                    json.loads(
                        subprocess.check_output(
                            [sys.executable, "-P", __file__, key, action]
                        )
                    )
                    for key in CASES
                    for action in ("save", "restore")
                ]
            )
        )
