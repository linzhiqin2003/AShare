"""合成盘中输入从预检到提交的耗时和峰值。每种规模独立起进程。"""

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
from contextlib import nullcontext
from pathlib import Path
from statistics import median
from unittest.mock import patch

from paperbroker import Broker
from paperbroker.journal import canonical

from bench.paper.benchmark import quotes

# 名称、账户宽度、每批行情行数（0 为资金转入）、是否实际同步磁盘
CASES = {
    "small": (8, 8, False),
    "unclocked": (1024, 10, False),
    "order": (1024, 1024, False),
    "transfer": (5500, 0, False),
    "subset": (5500, 4, False),
    "durable": (5500, 5500, True),
}


def fingerprint(b, directory):
    h = hashlib.sha256(b.dump())
    h.update(
        canonical(
            [
                b.events(),
                b.history,
                b.daily_states,
                b.request_id,
                b.journal.sequence,
                b.journal.digest,
            ]
        )
    )
    h.update((directory / "events.jsonl").read_bytes())
    return h.hexdigest()


def measure(name, directory):
    n, rows, durable = CASES[name]
    symbols = [f"S{i}" for i in range(n)]
    batch = quotes(rows)
    context = (
        nullcontext()
        if durable
        else patch("paperbroker.journal.sync_file", lambda _fd: None)
    )
    wall, cpu = [], []
    with context, Broker(symbols, journal=directory) as b:
        b.session(0, 1, "continuous")
        b.feed(quotes(n), received_at=1)
        if name == "order":
            assert b.order(2, 0, "buy", 100, 10)["accepted"]
        for i in range(7):
            t = i + 3
            batch[:, 1] = t
            batch[:, 7] = i * 1000
            clock = None if name == "unclocked" else t
            gc.collect()
            if i == 6:
                tracemalloc.start()
            before = time.process_time_ns()
            start = time.perf_counter_ns()
            if rows:
                b.feed(batch, received_at=clock)
            else:
                b.transfer(t, 1)
            ms = (time.perf_counter_ns() - start) / 1e6
            used = (time.process_time_ns() - before) / 1e6
            if i == 6:
                _, peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()
            elif i:
                wall.append(ms)
                cpu.append(used)
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if name == "order":
            assert any(e["type"] == "fill" for e in b.history)
        digest = fingerprint(b, directory)
    with Broker(symbols, journal=directory, read_only=True) as recovered:
        assert digest == fingerprint(recovered, directory)
    return dict(
        name=name,
        symbols=n,
        rows=rows,
        durable=durable,
        ms=median(wall),
        cpu_ms=median(cpu),
        peak_bytes=peak,
        rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
        sha256=digest,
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
