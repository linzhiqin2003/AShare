"""原生模拟器恢复，生成快照与测量分进程，进程 RSS 包含原生堆。"""

import gc
import hashlib
import json
import resource
import subprocess
import sys
import tempfile
import time
import tracemalloc
import zlib
from pathlib import Path
from statistics import median

import numpy as np
import panelbt as bt

CASES = {
    "tiny": (12, 6, True),
    "wide": (252, 5500, False),
    "sparse": (1024, 2048, "sparse"),
    "dense": (1024, 2048, True),
    "checksum": (1024, 2048, True),
    "trailing": (1024, 2048, True),
}


def _inputs(name):
    t, n, record = CASES[name]
    p = np.full((t, n), 10.0)
    flag = p > 0
    return bt.Market(p, p, flag, flag), bt.Config(
        initial_cash=1e6, record_positions=record, record_trades=True
    )


def _save(path, name):
    market, cfg = _inputs(name)
    sim = bt.Simulator(market, config=cfg)
    cols = np.arange(min(20, sim.n_securities), dtype=np.int64)
    weights = np.full(len(cols), 0.8 / len(cols))
    for i in range(sim.n_days - 2):
        sim.step((cols, weights * (1 - 0.25 * (i % 2))) if i % 5 == 0 else None)
    blob = sim.snapshot()
    if name == "checksum":
        blob = blob[:-1] + bytes([blob[-1] ^ 1])
    elif name == "trailing":
        body = blob[:-4] + b"!"
        blob = body + zlib.crc32(body).to_bytes(4, "little")
    path.write_bytes(blob)


def _measure(name, path):
    market, cfg = _inputs(name)
    blob = path.read_bytes()
    failure = {"checksum": "checksum mismatch", "trailing": "trailing bytes"}.get(name)

    def restore():
        try:
            sim = bt.Simulator.restore(blob, market, config=cfg)
        except ValueError as exc:
            if not failure or failure not in str(exc):
                raise
            return str(exc)
        assert not failure
        return sim

    loops = 32 if name == "tiny" else 1
    wall, cpu = [], []
    for i in range(8):
        gc.collect()
        if i == 7:
            tracemalloc.start()
        t0, t1 = time.perf_counter_ns(), time.process_time_ns()
        for _ in range(loops):
            value = restore()
            if i < 7:
                del value
        elapsed = (time.perf_counter_ns() - t0) / loops / 1e6
        cost = (time.process_time_ns() - t1) / loops / 1e6
        if i == 7:
            peak = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
        elif i:
            wall.append(elapsed)
            cpu.append(cost)
        if i == 6:
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    digest = hashlib.sha256(blob)
    if failure:
        digest.update(value.encode())
    else:
        assert value.snapshot() == blob
        while value.day < value.n_days:
            value.step()
        digest.update(value.snapshot())
    return dict(
        name=name,
        ms=median(wall),
        cpu_ms=median(cpu),
        peak_bytes=peak,
        rss_bytes=rss * (1024 if sys.platform.startswith("linux") else 1),
        snapshot_bytes=len(blob),
        sha256=digest.hexdigest(),
    )


def main():
    if len(sys.argv) == 3:
        print(json.dumps(_measure(sys.argv[1], Path(sys.argv[2]))))
        return
    Path("tmp").mkdir(exist_ok=True)
    results = []
    with tempfile.TemporaryDirectory(dir="tmp") as tmp:
        path = Path(tmp) / "checkpoint"
        for name in CASES:
            _save(path, name)
            results.append(
                json.loads(
                    subprocess.check_output(
                        [sys.executable, "-P", __file__, name, path]
                    )
                )
            )
    print(json.dumps(results))


if __name__ == "__main__":
    main()
