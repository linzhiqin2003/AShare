"""包含文件落盘、回读和恢复验证的模拟盘检查点基准。"""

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

CASES = {"small": 8, "orders": 32, "wide": 5500, "settled": 5500}


def _fingerprint(broker, root):
    result = hashlib.sha256(broker.dump())
    result.update(canonical([broker.events(), broker.daily_states, broker.request_id]))
    for file in sorted(root.glob("state-*.json")) + [root / "events.jsonl"]:
        result.update(file.read_bytes())
    return result.hexdigest()


def _run(name, root):
    n = CASES[name]
    symbols = [f"S{i}" for i in range(n)]
    wall, cpu = [], []
    with Broker(symbols, journal=root) as b:
        b.session(0, 1, "continuous")
        b.feed(quotes(n), received_at=1)
        if name == "orders":
            for i in range(256):
                assert b.order(i + 2, i % n, "buy", 100, 10)["accepted"]
        if name == "settled":
            b.session(2, 1, "closed")
            b.settle(3, 1)
        for i in range(9):
            gc.collect()
            if i == 8:
                tracemalloc.start()
            t0, start = time.process_time_ns(), time.perf_counter_ns()
            b.checkpoint()
            elapsed = (time.perf_counter_ns() - start) / 1e6
            used = (time.process_time_ns() - t0) / 1e6
            if i == 8:
                peak = tracemalloc.get_traced_memory()[1]
                tracemalloc.stop()
            elif i:
                wall.append(elapsed)
                cpu.append(used)
            if i == 7:
                rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        digest = _fingerprint(b, root)
    with Broker(symbols, journal=root, read_only=True) as recovered:
        assert _fingerprint(recovered, root) == digest
    return dict(
        name=name,
        ms=median(wall),
        cpu_ms=median(cpu),
        peak_bytes=peak,
        rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
        size_bytes=sum(p.stat().st_size for p in root.glob("state-*.json")),
        sha256=digest,
    )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        Path("tmp").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir="tmp") as folder:
            print(json.dumps(_run(sys.argv[1], Path(folder))))
    else:
        print(
            json.dumps(
                [
                    json.loads(
                        subprocess.check_output([sys.executable, "-P", __file__, name])
                    )
                    for name in CASES
                ]
            )
        )
