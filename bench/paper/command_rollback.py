"""账本命令的预防性备份开销。测公有接口，包含输出队列与事件处理。"""

import argparse
import gc
import hashlib
import json
import resource
import subprocess
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path
from statistics import median

from paperbroker import Broker
from paperbroker.journal import canonical

from bench.paper.benchmark import quotes

# 证券数、每批命令数（买后撤为两条）、是否使用写前日志
CASES = {
    "small": (8, 8, False),
    "wide": (5500, 32, False),
    "cancel": (1024, 32, False),
    "reject": (5500, 16, False),
    "transfer": (5500, 16, False),
    "durable": (512, 6, True),
    "session": (1024, 8, False),
}


def commands(b, name, t, count):
    if name == "session":
        return [
            b.session(t, 1, "break" if i % 2 == 0 else "continuous")
            for i in range(count)
        ]
    if name == "transfer":
        return [b.transfer(t, 1 if i % 2 == 0 else -1) for i in range(count)]
    if name == "reject":
        return [b.order(t, i, "buy", 1, 10) for i in range(count)]
    results = []
    for i in range(count if name == "wide" else count // 2):
        order = b.order(t, i, "buy", 100, 10)
        results.append(order)
        if name != "wide":
            results.append(b.cancel(t, order["order_id"]))
    return results


def measure(name, directory):
    n, count, durable = CASES[name]
    symbols = [f"S{i}" for i in range(n)]
    digest = hashlib.sha256()
    wall, cpu = [], []
    with Broker(symbols, journal=directory if durable else None) as b:
        b.session(0, 1, "continuous")
        b.feed(quotes(n), received_at=1)
        b.events()
        for i in range(7):
            gc.collect()
            if i == 6:
                tracemalloc.start()
            before = time.process_time_ns()
            start = time.perf_counter_ns()
            result = commands(b, name, i + 2, count)
            ms = (time.perf_counter_ns() - start) / 1e6
            used = (time.process_time_ns() - before) / 1e6
            if i == 6:
                _, peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()
            elif i:
                wall.append(ms)
                cpu.append(used)
            assert len(result) == count
            assert all(r["accepted"] == (name != "reject") for r in result)
            digest.update(canonical([result, b.events()]))
            del result
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        state = b.dump()
        digest.update(state)
        digest.update(canonical([b.account(), b.history, b.request_id]))
        if durable:
            digest.update((directory / "events.jsonl").read_bytes())
    if durable:
        with Broker(symbols, journal=directory, read_only=True) as restored:
            assert restored.dump() == state
    return dict(
        name=name,
        symbols=n,
        commands=count,
        durable=durable,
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
        Path("tmp").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir="tmp") as tmp:
            results = [measure(args.case, Path(tmp))]
    else:
        results = []
        for case in CASES:
            cmd = [sys.executable, "-P", str(Path(__file__).resolve()), "--case", case]
            results.extend(json.loads(subprocess.check_output(cmd)))
    print(json.dumps(results))
