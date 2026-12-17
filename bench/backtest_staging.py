"""组合回测保存与失败后遗留文件。目录和输入均为临时合成。"""

import gc
import hashlib
import json
import resource
import statistics
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ashare.platform.backtest import jobs


def sample(n):
    rng = np.random.default_rng(153)
    days = 512 if n else 1
    dates = np.datetime64("2020-05-01") + np.arange(days)
    return dict(
        document={
            "name": "组合保存检查",
            "series": {"nav": (1 + np.arange(days) / days).tolist()},
        },
        trades=dict(
            day=rng.integers(0, days, n, dtype=np.int32),
            symbol=np.full(n, "999999.XY"),
            qty=rng.integers(1, 100, n) * 100,
            price=rng.uniform(0.1, 200, n),
            commission=rng.random(n),
            tax=rng.random(n),
            other=rng.random(n),
            slippage=rng.random(n),
        ),
        dates=dates,
        rebalances=[
            {"date": str(date), "targets": 16, "turnover": 0.125} for date in dates[::5]
        ],
    )


def failures(folder):
    def interrupted(path, **arrays):
        Path(path).write_bytes(arrays["trade_price"].tobytes())
        raise OSError("incomplete archive")

    errors = 0
    output = sample(65536)
    with patch.object(jobs.np, "savez", interrupted):
        for key in range(24):
            try:
                jobs.write_part(folder, str(key), "is", output)
            except OSError as exc:
                assert str(exc) == "incomplete archive"
                errors += 1
    try:
        jobs.write_part(
            folder, "other", "validation", dict(output, rebalances=[np.inf])
        )
    except ValueError as exc:
        assert "JSON" in str(exc)
        errors += 1
    assert errors == 25
    sizes = jobs.Backtests.usage(SimpleNamespace(folder=folder))
    assert not sizes
    files = list(folder.iterdir())
    return dict(
        errors=errors,
        files=len(files),
        leftover_bytes=sum(p.stat().st_size for p in files),
    )


def measure(folder, n):
    folder.mkdir()
    output = sample(n)

    def save():
        jobs.write_part(folder, "item", "validation", output)

    def check():
        paths = sorted(folder.iterdir())
        assert [p.name for p in paths] == [
            "item.validation.json",
            "item.validation.npz",
        ]
        digest = hashlib.sha256()
        for path in paths:
            with path.open("rb") as stream:
                digest.update(hashlib.file_digest(stream, "sha256").digest())
        return digest.hexdigest()

    save()
    expected = check()
    wall, cpu = [], []
    gc.collect()
    for _ in range(11):
        c, t = time.process_time_ns(), time.perf_counter_ns()
        save()
        wall.append((time.perf_counter_ns() - t) / 1e6)
        cpu.append((time.process_time_ns() - c) / 1e6)
        assert check() == expected
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    gc.collect()
    tracemalloc.start()
    try:
        save()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert check() == expected
    return dict(
        name="trades" if n else "empty",
        trades=n,
        ms=statistics.median(wall),
        cpu_ms=statistics.median(cpu),
        peak_bytes=peak,
        rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
        sha256=expected,
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        records = [measure(folder / str(n), n) for n in (0, 65536)]
        failed = folder / "failed"
        failed.mkdir()
        records[-1].update(failures(failed))
        print(json.dumps(records))
