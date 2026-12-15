"""只读核查本地基金面板中的全部报价对，也可使用合成输入。只输出统计与摘要。"""

import hashlib
import json
import os
import resource
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path

import numpy as np
import polars as pl

from ashare.data import fund_verify as verify


def measure(name, path, meta, known):
    register = verify.Register(known)
    tracemalloc.start()
    start, cpu = time.perf_counter_ns(), time.process_time_ns()
    report = verify.check_fund_events(path, meta, register)
    cpu_ms = (time.process_time_ns() - cpu) / 1e6
    ms = (time.perf_counter_ns() - start) / 1e6
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    data = json.dumps((report, sorted(register.used)), sort_keys=True, default=str)
    return dict(
        name=name,
        ms=ms,
        cpu_ms=cpu_ms,
        peak_bytes=peak,
        rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
        sha256=hashlib.sha256(data.encode()).hexdigest(),
    )


def fixture(path, name):
    shape = (513, 512)
    has = np.ones(shape, dtype=bool)
    if name == "long":
        has[1:-1, 0] = False
    elif name == "regular":
        has[1::2, :] = False
    elif name == "mixed":
        has = np.random.default_rng(56).random(shape) > 0.03
        has[1:-1, ::32] = False
    np.save(path / "has_quote.npy", has)
    for field in ("adj_factor", "split", "close", "previous_close", "cash_dividend"):
        np.save(
            path / (field + ".npy"), np.full(shape, float(field != "cash_dividend"))
        )
    meta = dict(dates=list(range(shape[0])), symbols=[str(i) for i in range(shape[1])])
    pl.DataFrame(
        {"symbol": meta["symbols"], "fund_class": ["normal"] * shape[1]}
    ).write_parquet(path / "securities.parquet")
    return meta


def main():
    if root := os.environ.get("FUND_PANEL_DIR"):
        path = Path(root)
        meta = json.loads((path / "metadata.json").read_text())
        return [measure("fund", path, meta, verify.load_known())]
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder)
        return [
            measure(name, path, fixture(path, name), {})
            for name in ("adjacent", "long", "regular", "mixed")
        ]


if __name__ == "__main__":
    print(json.dumps(main(), allow_nan=False))
