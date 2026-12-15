"""已发布面板的独立核验，默认在临时目录构造数据，可显式给只读数据根目录。"""

import gc
import hashlib
import json
import pickle
import resource
import statistics
import subprocess
import sys
import tempfile
import time
import tracemalloc
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ashare.data.verify_panel import audit_open_masks, audit_panel

CASES = ("actions", "masks", "faults", "short", "narrow")


def save(root, name):
    days, n = {"short": (3, 2048), "narrow": (257, 64)}.get(name, (257, 2048))
    folder = root / "panel" / "snapshot"
    folder.mkdir(parents=True)
    (folder.parent / "current.json").write_text('{"version":"snapshot"}')
    dates = [
        (date(2020, 1, 1) + timedelta(days=i)).strftime("%Y%m%d") for i in range(days)
    ]
    specs = {
        "close": 10.0,
        "is_listed": True,
        "adj_factor": 1.0,
        "cash_dividend": 0.0,
        "split": 1.0,
        "action_source": np.uint8(0),
        "open": 10.0,
        "high": 10.5,
        "low": 9.5,
        "upper_limit": 11.0,
        "lower_limit": 9.0,
        "is_suspended": False,
        "has_quote": True,
        "can_buy_open": True,
        "can_sell_open": True,
    }
    for key, value in specs.items():
        a = np.full((days, n), value)
        if key == "close":
            a[8:181, ::5] = np.nan
        if key == "adj_factor":
            a[66:, ::5] = 2.0
            if name == "faults":
                a[1::2, 1::5] = 1.2
        if key == "cash_dividend":
            a[66:67, ::5] = 5
        if key == "action_source":
            a[66:67, ::5] = 1
        if key == "can_buy_open" and name == "faults":
            a[::2] = False
        np.save(folder / key, a)
    (folder / "metadata.json").write_text(
        json.dumps(
            dict(dates=dates, symbols=[str(i) for i in range(n)], fields=list(specs))
        )
    )
    return dates[1:]


def measure(root, dates, name):
    store = SimpleNamespace(root=root)
    functions = {
        "actions": [audit_panel],
        "masks": [audit_open_masks],
    }.get(name, [audit_panel, audit_open_masks])

    def run():
        return [f(store, dates) for f in functions]

    def digest(value):
        return hashlib.sha256(pickle.dumps(value, protocol=5)).hexdigest()

    elapsed, cpu, hashes = [], [], set()
    repeat = 7 if name in ("narrow", "short") else 3
    for _ in range(repeat):
        gc.collect()
        c, t = time.process_time_ns(), time.perf_counter_ns()
        result = run()
        elapsed.append((time.perf_counter_ns() - t) / 1e6)
        cpu.append((time.process_time_ns() - c) / 1e6)
        hashes.add(digest(result))
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    gc.collect()
    tracemalloc.start()
    try:
        result = run()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    hashes.add(digest(result))
    assert len(hashes) == 1
    return dict(
        name=name,
        days=len(dates),
        repeat=repeat,
        ms=statistics.median(elapsed),
        cpu_ms=statistics.median(cpu),
        peak_bytes=peak,
        rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
        sha256=hashes.pop(),
    )


def bench(name, *args):
    if args:
        root = Path(args[0])
        panel = root / "panel"
        version = json.loads((panel / "current.json").read_text())["version"]
        dates = json.loads((panel / version / "metadata.json").read_text())["dates"]
        days = [d for d in dates if d.startswith("2025")]
        assert days
        return measure(root, days, name)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        return measure(root, save(root, name), name)


def run_all(cases, *args):
    return [
        json.loads(
            subprocess.check_output([sys.executable, "-P", __file__, case, *args])
        )
        for case in cases
    ]


if __name__ == "__main__":
    if len(sys.argv) == 1:
        output = run_all(CASES)
    elif sys.argv[1] == "--root":
        output = run_all(("actions", "masks", "both"), sys.argv[2])
    else:
        output = bench(*sys.argv[1:])
    print(json.dumps(output))
