"""短期 SQLite 连接。耗时用默认 GC，句柄和分配在延迟循环回收时另测。"""

import gc
import hashlib
import json
import os
import resource
import sqlite3
import subprocess
import sys
import tempfile
import time
import tracemalloc
from contextlib import closing
from pathlib import Path
from statistics import median

from ashare.data.spec import build, check
from ashare.paper.ops.accounts import BacktestRecords
from ashare.platform.backtest.jobs import SCHEMA
from docs.examples.generate_datapackage import SyntheticAdapter


def prepare(name, root):
    if name == "check":
        build(SyntheticAdapter(), root / "spec")
        return lambda: check(root / "spec"), 16
    records = BacktestRecords(root)
    records.path.parent.mkdir()
    with closing(sqlite3.connect(records.path)) as db, db:
        db.execute(SCHEMA)
        db.executemany(
            "INSERT INTO backtests (id, name, source, settings, status, created, finished)"
            " VALUES (?, ?, 'rank(close)', '{}', 'complete', ?, ?)",
            [(f"{i:024x}", f"样例{i}", i, i) for i in range(40)],
        )
    if name == "invalid":
        return lambda: records._query("SELECT * FROM missing"), 64
    if name == "one":
        return lambda: records.get(f"{11:024x}"), 64
    return records.completed, 64


def measure(name, root):
    call, loops = prepare(name, root)
    expected = call()
    if name == "check":
        assert expected["ok"]
    elif name == "one":
        assert expected["name"] == "样例11"
    elif name == "invalid":
        assert expected == []
    else:
        assert len(expected) == 40
    # 短批计时止于调用返回，另记加上年轻代回收的时间。长批保留自动回收。
    short_ms, short_cpu, cleanup_cpu, wall, cpu = [], [], [], [], []
    sustained = loops if name == "check" else 10 * loops
    for _ in range(5):
        gc.collect()
        c, t = time.process_time_ns(), time.perf_counter_ns()
        for _ in range(loops):
            result = call()
        short_ms.append((time.perf_counter_ns() - t) / (1e6 * loops))
        short_cpu.append((time.process_time_ns() - c) / (1e6 * loops))
        gc.collect(0)
        cleanup_cpu.append((time.process_time_ns() - c) / (1e6 * loops))
        assert result == expected
        if sustained == loops:
            wall.append(short_ms[-1])
            cpu.append(short_cpu[-1])
            continue
        c, t = time.process_time_ns(), time.perf_counter_ns()
        for _ in range(sustained):
            result = call()
        wall.append((time.perf_counter_ns() - t) / (1e6 * sustained))
        cpu.append((time.process_time_ns() - c) / (1e6 * sustained))
        assert result == expected

    # 单进程隔离，不计入前面的耗时。清理前持有的描述符包含已取消链接的库。
    gc.collect()
    gc.disable()
    directory = "/dev/fd" if sys.platform == "darwin" else "/proc/self/fd"
    before = len(os.listdir(directory))
    tracemalloc.start()
    try:
        for _ in range(loops):
            assert call() == expected
        current, peak = tracemalloc.get_traced_memory()
        residual = len(os.listdir(directory)) - before
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    finally:
        tracemalloc.stop()
        gc.enable()
        gc.collect()
    return dict(
        name=name,
        calls=loops,
        sustained=sustained,
        short_ms=median(short_ms),
        short_cpu_ms=median(short_cpu),
        cleanup_cpu_ms=median(cleanup_cpu),
        ms=median(wall),
        cpu_ms=median(cpu),
        open_fds=residual,
        retained_bytes=current,
        peak_bytes=peak,
        rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
        sha256=hashlib.sha256(
            json.dumps(expected, allow_nan=False).encode()
        ).hexdigest(),
    )


if __name__ == "__main__":
    if len(sys.argv) == 2:
        Path("tmp").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir="tmp") as temp:
            print(json.dumps(measure(sys.argv[1], Path(temp))))
    else:
        print(
            json.dumps(
                [
                    json.loads(
                        subprocess.check_output([sys.executable, "-P", __file__, case])
                    )
                    for case in ("check", "completed", "one", "invalid")
                ]
            )
        )
