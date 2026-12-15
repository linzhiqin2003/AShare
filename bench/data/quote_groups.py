"""只读核查基金面板中的重复报价。默认运行合成样例，不导出任何行情或报告正文。"""

import gc
import hashlib
import json
import os
import resource
import subprocess
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path

import numpy as np

from ashare.data.fund_verify import check_duplicate_quotes

CASES = {
    "small": (8, 6),
    "unique": (512, 512),
    "sparse": (512, 512),
    "crowded": (512, 512),
    "repeated": (273, 40),
    "mixed": (257, 313),
}


def fixture(path, name):
    rows, cols = shape = CASES[name]
    rng = np.random.default_rng(20261213)
    has = rng.random(shape) > 0.05
    np.save(path / "has_quote.npy", has)
    for field in ("open", "high", "low", "close", "volume", "amount"):
        data = rng.random(shape)
        if name == "sparse":
            data[:, 1:3] = data[:, :1]
        if name == "crowded" and field == "amount":
            data = rng.integers(0, 25, shape).astype(float)
        if name == "mixed" and field == "amount":
            data = rng.integers(1, 300, shape)
        if name == "repeated":
            data[:] = 1.0
        np.save(path / f"{field}.npy", data)
    return dict(
        symbols=[f"{i:06d}.SH" for i in range(cols)],
        dates=list(map(str, range(rows))),
    )


def measure(name, path, meta):
    def run():
        return check_duplicate_quotes(path, meta, "基金")

    repeat = 21 if name == "small" else 1
    gc.collect()
    start, cpu = time.perf_counter_ns(), time.process_time_ns()
    for _ in range(repeat):
        result = run()
    ms = (time.perf_counter_ns() - start) / (repeat * 1e6)
    cpu_ms = (time.process_time_ns() - cpu) / (repeat * 1e6)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    payload = json.dumps(result, ensure_ascii=False, separators=(",", ":")).encode()
    gc.collect()
    tracemalloc.start()
    again = run()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert (
        payload == json.dumps(again, ensure_ascii=False, separators=(",", ":")).encode()
    )
    return dict(
        name=name,
        ms=ms,
        cpu_ms=cpu_ms,
        peak_bytes=peak,
        rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
        sha256=hashlib.sha256(payload).hexdigest(),
    )


def main():
    if root := os.environ.get("FUND_PANEL_DIR"):
        path = Path(root)
        meta = json.loads((path / "metadata.json").read_text())
        return [measure("fund", path, meta)]
    if len(sys.argv) == 2:
        name = sys.argv[1]
        Path("tmp").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir="tmp") as d:
            path = Path(d)
            return measure(name, path, fixture(path, name))
    return [
        json.loads(subprocess.check_output([sys.executable, "-P", __file__, name]))
        for name in CASES
    ]


if __name__ == "__main__":
    print(json.dumps(main(), allow_nan=False))
