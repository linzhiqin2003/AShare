"""数据页统计线程启动与重试，用独立目录中的合成股票面板。"""

import gc
import hashlib
import json
import resource
import statistics
import sys
import tempfile
import threading
import time
import tracemalloc
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ashare.platform.datastatus import DataStatus


def panel(root):
    folder = root / "cn" / "panel" / "sample"
    folder.mkdir(parents=True)
    (folder.parent / "current.json").write_text(json.dumps({"version": "sample"}))
    days = np.arange("2022-01-01", "2023-01-01", dtype="datetime64[D]")
    meta = {
        "dates": [str(d).replace("-", "") for d in days],
        "fields": {name: {} for name in ("close", "is_listed", "industry")},
    }
    (folder / "metadata.json").write_text(json.dumps(meta))
    rng = np.random.default_rng(147)
    shape = (len(days), 128)
    price = rng.random(shape)
    price[::3, ::7] = np.nan
    np.save(folder / "close.npy", price)
    np.save(folder / "is_listed.npy", rng.random(shape) > 0.17)
    np.save(folder / "industry.npy", rng.integers(0, 17, shape, dtype="i2"))


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False).encode()).hexdigest()


def failures(root, reference):
    start = threading.Thread.start
    recovered = stuck = stale = 0
    errors = []

    def deny(thread):
        if thread.name == "datastatus":
            raise RuntimeError("start denied")
        return start(thread)

    for _ in range(16):
        service = DataStatus(root)
        with patch.object(threading.Thread, "start", deny):
            try:
                service.stats(wait=True)
            except RuntimeError as exc:
                errors.append(str(exc))
        stale += len(service._computing)
        for _ in range(4):
            version, value = service.stats(wait=True)
            assert version == "sample"
            if value is None:
                stuck += 1
            else:
                assert digest(value) == reference
                recovered += 1
    assert errors == ["start denied"] * 16
    return dict(errors=len(errors), stale=stale, ready=recovered, stuck=stuck)


def measure(root):
    service = DataStatus(root)
    version, first = service.stats(wait=True)
    assert version == "sample" and len(first["fields"]) == 3
    reference = digest(first)
    wall, cpu = [], []
    for _ in range(11):
        fresh = DataStatus(root)
        gc.collect()
        c, t = time.process_time_ns(), time.perf_counter_ns()
        version, value = fresh.stats(wait=True)
        wall.append((time.perf_counter_ns() - t) / 1e6)
        cpu.append((time.process_time_ns() - c) / 1e6)
        assert digest(value) == reference
        assert fresh.stats()[1] is value and not fresh._computing
    gc.collect()
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    tracemalloc.start()
    try:
        value = DataStatus(root).stats(wait=True)[1]
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert digest(value) == reference
    return dict(
        name="cold",
        ms=statistics.median(wall),
        cpu_ms=statistics.median(cpu),
        peak_bytes=peak,
        rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
        sha256=reference,
        **failures(root, reference),
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        panel(Path(tmp))
        print(json.dumps([measure(Path(tmp))]))
