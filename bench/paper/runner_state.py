"""盘中轮询的完整单步开销。合成时钟和行情，无网络或真实账户。"""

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
from datetime import datetime, timedelta
from pathlib import Path
from statistics import median

from paperbroker import Broker
from paperbroker.journal import canonical

from ashare.paper.market import timestamp
from ashare.paper.runner import LiveRunner
from ashare.paper.schedule import Schedule
from ashare.paper.source import Batch
from bench.paper.benchmark import quotes

# 注册证券数、每次更新条数、是否写日志和状态文件
CASES = {
    "small": (8, 8, False),
    "subset": (5500, 4, False),
    "full": (5500, 5500, False),
    "handler": (1024, 12, False),
    "break": (5500, 0, False),
    "journal": (1024, 16, True),
    "status": (1024, 16, True),
}


class Stream:
    def __init__(self, rows, lunch):
        self.offset = 0
        self.start = datetime.fromisoformat(
            "2026-11-11T12:00:00+08:00" if lunch else "2026-11-11T10:00:00+08:00"
        )
        self.rows = quotes(rows)

    def now(self):
        return self.start + timedelta(seconds=self.offset)

    def monotonic(self):
        return self.offset

    def poll(self):
        t = timestamp(self.now())
        self.rows[:, 1] = t
        self.rows[:, 7] = self.offset * 1000
        self.rows[:, 8] = self.rows[:, 2] * self.rows[:, 7]
        return Batch(t, self.rows, "synthetic")


def measure(name, directory):
    n, rows, durable = CASES[name]
    clock = Stream(rows, name == "break")
    symbols = [f"S{i}" for i in range(n)]
    day = clock.now().strftime("%Y%m%d")
    schedule = Schedule([dict(cal_date=day, is_open=1)])
    outputs = []
    callback = outputs.append if name == "handler" else None
    targets = dict(at="09:30", weights={}, rebalance_seconds=1) if callback else None
    digest = hashlib.sha256()
    wall, cpu = [], []
    with Broker(symbols, journal=directory if durable else None) as b:
        now = timestamp(clock.now())
        assert b.session(now, int(day), schedule.phase(clock.now()))["accepted"]
        batch = quotes(n)
        batch[:, 1] = now
        b.feed(batch, received_at=now)
        runner = LiveRunner(
            b,
            clock,
            schedule,
            clock,
            None,
            targets,
            order_handler=callback,
            status_interval=1 if name == "status" else 30,
        )
        runner.metadata_day = day
        for i in range(7):
            clock.offset += 1
            gc.collect()
            if i == 6:
                tracemalloc.start()
            before = time.process_time_ns()
            start = time.perf_counter_ns()
            polled = runner.step()
            ms = (time.perf_counter_ns() - start) / 1e6
            used = (time.process_time_ns() - before) / 1e6
            if i == 6:
                _, peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()
            elif i:
                wall.append(ms)
                cpu.append(used)
            assert polled == bool(rows)
            if callback:
                assert len(outputs) == 1 and len(outputs[0]) == n
                digest.update(canonical(outputs.pop()))
            digest.update(
                canonical([runner.phase, runner.events, b.history, b.request_id])
            )
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        state = b.dump()
        digest.update(state)
        digest.update(canonical([b.account(), b.events()]))
        if durable:
            for filename in ("status.json", "events.jsonl"):
                digest.update((directory / filename).read_bytes())
    if durable:
        with Broker(symbols, journal=directory, read_only=True) as restored:
            assert restored.dump() == state
    return dict(
        name=name,
        symbols=n,
        rows=rows,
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
