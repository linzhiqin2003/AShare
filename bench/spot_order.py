"""只对照现货归档加载中的拼接、保留末条和聚合。外部归档通过只读参数选用。"""

import gc
import hashlib
import json
import resource
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import polars as pl

from ashare.data.crypto import btc5m
from ashare.data.crypto.timeutil import millis

# 使用相同的加载入口，合成对照只替换解压和 CSV 解析。
CASES = {
    "monthly": ("1m", 525600),
    "minutes": ("5m", 525600),
    "seconds": ("5s", 259200),
    "overlap": ("1m", 262144),
    "disorder": ("5m", 262144),
    "short": ("1m", 3780),
    "day": ("1m", 1440),
    "tiny": ("1m", 200),
}
MARKET = {
    "bars": ("1m", "2024-01-01", "2026-12-01"),
    "five": ("5m", "2024-01-01", "2026-12-01"),
    "ticks": ("1s", "2026-11-24", "2026-12-01"),
    "ticks5": ("5s", "2026-11-24", "2026-12-01"),
}


def make_frames(case, root):
    interval, rows = CASES[case]
    unit = "1s" if interval.endswith("s") else "1m"
    step = 1000 if unit == "1s" else 60000
    ts = millis("2024-01-01") + step * np.arange(rows, dtype="i8")
    if case == "overlap":
        ts[-8192:] = ts[-16384:-8192]
    elif case == "disorder":
        ts[-2], ts[-1] = ts[-1], ts[-2]
    rng = np.random.default_rng(135)
    frame = pl.DataFrame(
        {
            "open_time": ts,
            "open": rng.uniform(25, 30, rows),
            "high": rng.uniform(30, 32, rows),
            "low": rng.uniform(23, 25, rows),
            "close": rng.uniform(25, 30, rows),
            "volume": rng.uniform(1, 10, rows),
            "close_time": ts + step - 1,
            "quote_volume": rng.uniform(10, 250, rows),
            "count": rng.integers(3, 50, rows),
            "taker_buy_volume": rng.random(rows),
            "taker_buy_quote_volume": rng.uniform(5, 10, rows),
        }
    )
    frames = {}
    for i in range(12):
        name = root / f"BTCUSDT-{unit}-2024-{i + 1:02d}.zip"
        name.touch()
        frames[name.resolve()] = frame[rows * i // 12 : rows * (i + 1) // 12]
    return frames


def digest(frame):
    h = hashlib.sha256()
    h.update(repr((frame.schema, frame.flags, frame.n_chunks())).encode())
    h.update(frame.write_ipc(None).getbuffer())
    return h.hexdigest()


def measure(case, run, repeat):
    elapsed, cpu, hashes = [], [], set()
    for _ in range(repeat):
        gc.collect()
        c, t = time.process_time_ns(), time.perf_counter_ns()
        answer = run()
        elapsed.append((time.perf_counter_ns() - t) / 1e6)
        cpu.append((time.process_time_ns() - c) / 1e6)
        if len(cpu) == 1:
            # 后续写 IPC 本身会占空间，取第一次加载结束时的进程高水位。
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        hashes.add(digest(answer))
        size = answer.shape
        del answer
    assert len(hashes) == 1
    return dict(
        name=case,
        shape=size,
        repeat=repeat,
        ms=statistics.median(elapsed),
        cpu_ms=statistics.median(cpu),
        rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
        sha256=hashes.pop(),
    )


def bench(case):
    if case in MARKET:
        interval, start, end = MARKET[case]
        return measure(
            case, lambda: btc5m.load_spot_bars(start, end, interval=interval), 1
        )
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        frames = make_frames(case, root)

        def read(path, *, verify_checksum=False):
            return frames[path]

        with patch.object(btc5m, "_read_vision_zip", read):
            return measure(
                case,
                lambda: btc5m.load_spot_bars(root=root, interval=CASES[case][0]),
                21 if case in ("tiny", "short", "day") else 7,
            )


def run_all(cases):
    return [
        json.loads(subprocess.check_output([sys.executable, "-P", __file__, case]))
        for case in cases
    ]


if __name__ == "__main__":
    if len(sys.argv) == 1:
        results = run_all(CASES)
    elif sys.argv[1] == "--market":
        results = run_all(MARKET)
    else:
        results = bench(sys.argv[1])
    print(json.dumps(results))
