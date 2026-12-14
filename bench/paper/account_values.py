"""估值与事件的普通账户开销，检查原始 JSON 的字段次序和整数精度。"""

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
from paperbroker._core import BrokerCore

from bench.paper.benchmark import quotes

# 计量 Python 端真实入口及原生 JSON 边界
CASES = {
    "tiny": (4, 300),
    "account": (5500, 3),
    "native": (5500, 5),
    "orders": (32, 64),
    "fills": (64, 1),
    "restore": (5500, 3),
    "settle": (5500, 1),
    "dump": (5500, 4),
}


def measure(name):
    n, loops = CASES[name]
    b = Broker([f"S{i}" for i in range(n)])
    b.session(0, 20261111, "continuous")
    batch = quotes(n)
    b.feed(batch, received_at=1)
    if name == "fills":
        for i in range(n):
            assert b.order(2, i, "buy", 100, 11)["accepted"]
        batch[:, 1] = 2
        b.feed(batch, received_at=2)
        batch[:, 1] = 3
        batch[:, 7] = 10000
    if name == "settle":
        b.session(2, 20261111, "closed")
    image = b.dump().decode()
    digest = hashlib.sha256()
    wall, cpu = [], []
    for i in range(7):
        core = BrokerCore.restore(image)
        parts = []
        if name == "orders":
            commands = [
                json.dumps(
                    dict(
                        type="order",
                        time=2,
                        symbol=j % n,
                        side="buy",
                        kind="limit",
                        qty=100,
                        price=100000,
                    )
                )
                for j in range(loops)
            ]
        gc.collect()
        if i == 6:
            tracemalloc.start()
        c = time.process_time_ns()
        start = time.perf_counter_ns()
        for j in range(loops):
            if name == "native":
                output = core.account()
            elif name == "orders":
                core.apply(commands[j])
                output = core.events()
                parts.append(output)
            elif name == "fills":
                core.feed(batch, 3)
                output = core.events()
            elif name == "settle":
                core.apply(
                    '{"type":"settle","time":3,"day":20261111,"actions":[],"interest":0}'
                )
                output = core.events()
            elif name == "restore":
                core = BrokerCore.restore(image)
                output = ""
            elif name == "dump":
                output = core.dump()
            else:
                output = b.account()
        ms = (time.perf_counter_ns() - start) / (1e6 * loops)
        used = (time.process_time_ns() - c) / (1e6 * loops)
        if i == 6:
            peak = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
        elif i:
            wall.append(ms)
            cpu.append(used)
        digest.update(
            (output if isinstance(output, str) else json.dumps(output)).encode()
        )
        for piece in parts:
            digest.update(piece.encode())
        digest.update(core.dump().encode())
        digest.update(core.events().encode())
        del output, core
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(
        name=name,
        symbols=n,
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
