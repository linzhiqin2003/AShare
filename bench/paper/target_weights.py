"""按目标权重调仓，包含全部撤单及下单，不包含准备账户和读取结果。"""

import argparse
import gc
import hashlib
import json
import resource
import subprocess
import sys
import time
import tracemalloc
from pathlib import Path
from statistics import median

from paperbroker import Broker, Costs, Lots, MarketConfig, money
from paperbroker.journal import canonical

from bench.paper.benchmark import quotes

# 名称、标的总数、每侧目标数
CASES = {
    "small": (8, 4),
    "no_quotes": (1024, 0),
    "wide": (1024, 40),
    "dense": (128, 128),
    "compatible": (1024, 128),
    "rotate": (512, 32),
    "minimum": (1, 1),
}


def prepare(name):
    n, k = CASES[name]
    symbols = [f"S{i}" for i in range(n)]
    batch = quotes(n)
    target = dict.fromkeys(symbols[:k], 0.002)
    if name == "minimum":
        cfg = MarketConfig(costs=Costs(0, money(500), 0), lots=Lots(1, 0), tick=1)
        b = Broker(symbols, initial_cash=1000, config=cfg)
        batch[:, 2:7] = batch[:, 9] = batch[:, 11] = money(0.01)
        batch[:, 13] = batch[:, 14] = money(0.01)
        target = {symbols[0]: 1.0}
    else:
        cfg = MarketConfig(t_plus_one=False, participation_ppm=1_000_000)
        b = Broker(symbols, config=cfg)
    b.session(0, 1, "continuous")
    if name != "no_quotes":
        b.feed(batch, received_at=1)
    if name == "compatible":
        results = b.target_weights(2, target)
        assert len(results) == k and all(r["accepted"] for r in results)
    if name == "rotate":
        for i in range(k):
            assert b.order(2, i, "buy", 1000, 11)["accepted"]
        for tick in (3, 4):
            batch[:, 1] = tick
            batch[:, 7] = (tick - 3) * 1000
            batch[:, 8] = batch[:, 7] * batch[:, 2]
            b.feed(batch, received_at=tick)
        for i in range(k):
            assert b.order(5, i, "sell", 500, 9)["accepted"]
        # 只需卖掉 200 股，原先挂卖的 500 股必须先撤单再按新的目标下单。
        target = dict.fromkeys(symbols[:k], 0.0081)
        target.update(dict.fromkeys(symbols[k : 2 * k], 0.01))
    b.events()
    return b, target


def measure(name):
    n, k = CASES[name]
    wall, cpu = [], []
    for i in range(5):
        b, target = prepare(name)
        gc.collect()
        if i == 4:
            tracemalloc.start()
        before = time.process_time_ns()
        start = time.perf_counter_ns()
        results = b.target_weights(6, target, protection_ticks=0)
        ms = (time.perf_counter_ns() - start) / 1e6
        used = (time.process_time_ns() - before) / 1e6
        if i == 4:
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
        elif i:
            wall.append(ms)
            cpu.append(used)
        expected = {"rotate": 3 * k, "compatible": 0}.get(name, k)
        assert len(results) == expected and all(r["accepted"] for r in results)
        if name == "rotate":
            assert sum(e["type"] == "ended" for r in results for e in r["events"]) == k
        if i != 4:
            del b, results
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    h = hashlib.sha256(b.dump())
    h.update(
        canonical(
            [
                results,
                b.events(),
                b.history,
                b.account(),
                b.request_id,
                [(s, str(v)) for s, v in b.last_target_shares.items()],
            ]
        )
    )
    return dict(
        name=name,
        symbols=n,
        targets=len(target),
        requests=len(results),
        ms=median(wall),
        cpu_ms=median(cpu),
        peak_bytes=peak,
        rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
        sha256=h.hexdigest(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=CASES)
    args = parser.parse_args()
    if args.case:
        results = [measure(args.case)]
    else:
        results = []
        for case in CASES:
            cmd = [sys.executable, "-P", str(Path(__file__).resolve()), "--case", case]
            results.extend(json.loads(subprocess.check_output(cmd)))
    print(json.dumps(results))
