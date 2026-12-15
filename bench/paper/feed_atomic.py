"""行情原子回滚的公有接口对照。每个场景一个独立进程，只用合成账户和行情。"""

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

from paperbroker import Broker
from paperbroker.journal import canonical

from bench.paper.benchmark import quotes

# 注册证券数、更新行数、挂单数、计时轮内批数
CASES = {
    "tiny": (4, 4, 1, 200),
    "unrelated": (5500, 4, 1, 40),
    "subset": (5500, 4, 8, 40),
    "full": (5500, 5500, 8, 12),
    "break": (5500, 5500, 8, 12),
    "partial": (5500, 5500, 32, 3),
    "dense": (256, 256, 256, 40),
    "empty": (5500, 5500, 0, 30),
    "closed": (5500, 5500, 8, 30),
}


def measure(name):
    n, rows, orders, loops = CASES[name]
    b = Broker([f"S{i}" for i in range(n)], initial_cash=100_000_000)
    b.session(0, 20261111, "continuous")
    batch = quotes(n)
    b.feed(batch, received_at=1)
    for i in range(orders):
        order = b.order(2, i, "buy", 1000, 11 if name == "partial" else 9)
        assert order["accepted"]
        if name == "closed":
            assert b.cancel(2, order["order_id"])["accepted"]
    if name == "break":
        assert b.session(2, 20261111, "break")["accepted"]
    batch[:, 1] = 2
    b.feed(batch, received_at=2)
    batch = batch[-rows:] if name == "unrelated" else batch[:rows]
    digest = hashlib.sha256(canonical(b.events()))
    t = 2
    wall, cpu = [], []
    for i in range(7):
        gc.collect()
        if i == 6:
            tracemalloc.start()
        c = time.process_time_ns()
        start = time.perf_counter_ns()
        for _ in range(loops):
            t += 1
            batch[:, 1] = t
            batch[:, 7] = (t - 2) * 10
            b.feed(batch, received_at=t)
        ms = (time.perf_counter_ns() - start) / (1e6 * loops)
        used = (time.process_time_ns() - c) / (1e6 * loops)
        if i == 6:
            peak = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
        elif i:
            wall.append(ms)
            cpu.append(used)
        events = b.events()
        assert sum(e["type"] == "fill" for e in events) == (
            loops * orders if name == "partial" else 0
        )
        digest.update(canonical(events))
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    digest.update(b.dump())
    digest.update(canonical([b.history, b.account(), b.request_id]))
    return dict(
        name=name,
        symbols=n,
        rows=rows,
        orders=orders,
        batches=loops,
        ms=median(wall),
        cpu_ms=median(cpu),
        peak_bytes=peak,
        rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
        sha256=digest.hexdigest(),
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
