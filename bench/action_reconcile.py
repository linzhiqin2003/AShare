"""构建期对账：私有输出，可选择用已发布的原始事件缓存和只读面板复核。"""

import gc
import hashlib
import json
import pickle
import resource
import statistics
import subprocess
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np
import polars as pl

from ashare.data.aliases import canonical
from ashare.data.panel_actions import reconcile

CASES = {
    "sparse": (2176, 512, 2),
    "none": (2176, 512, 2),
    "many": (96, 128, 3),
    "small": (45, 12, 11),
}
OUTPUTS = ("split", "cash_dividend", "action_source")


def make_job(name):
    t, n, repeat = CASES[name]
    dates = np.char.replace(
        (np.datetime64("2010-01-01") + np.arange(t)).astype("U10"), "-", ""
    )
    symbols = np.array([f"C{j}" for j in range(n)])
    close = np.full((t, n), 25.0)
    close[11:184, ::3] = np.nan
    factor = np.ones_like(close)
    listed = np.ones_like(close, bool)
    listed[:10, ::5] = False
    records = []
    step = 4 if name == "many" else 173
    if name != "none":
        for j, code in enumerate(symbols):
            for i in range(15 + j % 4, t, step):
                factor[i:, j] *= 1.92
                records.append(
                    (str(code), str(dates[i]), str(dates[i - 1]), "实施", 1.0, 0.0)
                )
        factor[t // 2 :, 1::11] *= 1.125
    table = pl.DataFrame(
        records,
        schema={
            "ts_code": pl.String,
            "ex_date": pl.String,
            "imp_ann_date": pl.String,
            "div_proc": pl.String,
            "stk_div": pl.Float64,
            "cash_div_tax": pl.Float64,
        },
        orient="row",
    )
    arrays = dict(
        close=close,
        adj_factor=factor,
        is_listed=listed,
        split=np.ones_like(close),
        cash_dividend=np.zeros_like(close),
        action_source=np.zeros_like(close, "u1"),
    )
    return arrays, dates, symbols, table, {}, repeat


def load_job(root):
    panel = Path(root) / "panel"
    path = panel / json.loads((panel / "current.json").read_text())["version"]
    meta = json.loads((path / "metadata.json").read_text())
    arrays = {}
    for key in ("close", "adj_factor", "is_listed", *OUTPUTS):
        value = np.load(path / f"{key}.npy", mmap_mode="r")
        arrays[key] = value.copy() if key in OUTPUTS else value
    raw = pl.read_parquet(path / "_events_dividend.parquet").drop("_partition_key")
    table = canonical(raw, "dividend", meta["aliases"])
    options = dict(
        tolerance=meta["action_tolerance"], dilution_min=meta["action_k_min"]
    )
    return arrays, np.array(meta["dates"]), np.array(meta["symbols"]), table, options, 1


def digest(result, arrays):
    h = hashlib.sha256(pickle.dumps(result, protocol=5))
    for key in OUTPUTS:
        a = arrays[key]
        h.update(repr((a.shape, a.dtype.str, a.strides)).encode())
        h.update(memoryview(a).cast("B"))
    return h.hexdigest()


def measure(name, args):
    arrays, dates, symbols, table, options, repeat = args
    for key in arrays:
        if key not in OUTPUTS:
            arrays[key].flags.writeable = False
    elapsed, cpu, hashes = [], [], set()

    def run():
        return reconcile(arrays, dates, symbols, table, **options)

    for _ in range(repeat):
        gc.collect()
        c, t = time.process_time_ns(), time.perf_counter_ns()
        result = run()
        elapsed.append((time.perf_counter_ns() - t) / 1e6)
        cpu.append((time.process_time_ns() - c) / 1e6)
        hashes.add(digest(result, arrays))
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    gc.collect()
    tracemalloc.start()
    try:
        result = run()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    hashes.add(digest(result, arrays))
    assert len(hashes) == 1
    return dict(
        name=name,
        shape=arrays["close"].shape,
        repeat=repeat,
        ms=statistics.median(elapsed),
        cpu_ms=statistics.median(cpu),
        peak_bytes=peak,
        rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
        sha256=hashes.pop(),
    )


if __name__ == "__main__":
    if len(sys.argv) == 1:
        output = [
            json.loads(subprocess.check_output([sys.executable, "-P", __file__, case]))
            for case in CASES
        ]
    elif sys.argv[1] == "--root":
        output = [measure("market", load_job(sys.argv[2]))]
    else:
        output = measure(sys.argv[1], make_job(sys.argv[1]))
    print(json.dumps(output))
