"""独立进程度量实时报告与结算摘要，比较原生账本、未消费事件和报告字节。"""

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

from ashare.paper.runner import report
from bench.paper.benchmark import quotes

# 注册数、在盘委托数、生成方式
CASES = {
    "small": (4, 2, "live"),
    "small_daily": (4, 2, "daily"),
    "preopen": (5500, 0, "empty"),
    "full": (5500, 0, "live"),
    "orders": (5500, 160, "live"),
    "status": (5500, 160, "status"),
    "daily": (5500, 160, "daily"),
    "active": (256, 256, "daily"),
}


def measure(name):
    n, count, kind = CASES[name]
    broker = Broker([f"证券{i}" for i in range(n)], initial_cash=10_000_000)
    assert broker.session(0, 20261111, "preopen" if kind == "empty" else "continuous")[
        "accepted"
    ]
    if kind != "empty":
        batch = quotes(n)
        broker.feed(batch, received_at=1)
        for i in range(count):
            assert broker.order(2, i, "buy", 200, 11)["accepted"]
        if count:
            batch[:, 1] = 2
            broker.feed(batch, received_at=2)
            batch[:, 1] = 3
            batch[:, 7] = 1000
            broker.feed(batch, received_at=3)
            assert sum(e["type"] == "fill" for e in broker.history) == count
    if kind == "daily":
        assert broker.session(4, 20261111, "closed")["accepted"]
        assert broker.settle(5, 20261111)["accepted"]

    def read():
        if kind == "daily":
            return broker.summary()
        result = report(broker, broker.history)
        return canonical(result) if kind == "status" else result

    loops = 100 if n <= 4 else 1
    wall, cpu = [], []
    for i in range(7):
        gc.collect()
        if i == 6:
            tracemalloc.start()
        c = time.process_time_ns()
        t = time.perf_counter_ns()
        for _ in range(loops):
            read()
        ms = (time.perf_counter_ns() - t) / (1e6 * loops)
        used = (time.process_time_ns() - c) / (1e6 * loops)
        if i == 6:
            peak = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
        elif i:
            wall.append(ms)
            cpu.append(used)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    output = read()
    digest = hashlib.sha256(
        output if isinstance(output, bytes) else json.dumps(output).encode()
    )
    digest.update(broker.dump())
    digest.update(
        canonical(
            [broker.account(), broker.events(), broker.history, broker.daily_states]
        )
    )
    return dict(
        name=name,
        symbols=n,
        orders=count,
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
