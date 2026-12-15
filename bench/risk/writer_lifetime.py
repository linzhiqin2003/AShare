"""合成前缀索引，比较反复启停和同一批连续写入的资源使用。"""

import gc
import hashlib
import json
import resource
import subprocess
import sys
import tempfile
import threading
import time
import tracemalloc
import weakref
from pathlib import Path

import numpy as np

from ashare.risk.cache import ModelCache


def write(cache, cycles, batch):
    rows = np.arange(256, dtype=np.uint8).reshape(8, 32)
    writers = []
    for _ in range(cycles):
        with cache:
            for i in range(batch):
                cache.save_index(rows, rows + i)
            writers.append(weakref.ref(cache._writer))
    gc.collect()
    still_alive = sum(ref() is not None for ref in writers)
    return still_alive


def measure(root, name):
    cycles, batch = (128, 1) if name == "reopen" else (1, 128)
    write(ModelCache(root / "warm"), 2, 1)
    gc.collect()
    cache = ModelCache(root / "timed")
    cpu, start = time.process_time_ns(), time.perf_counter_ns()
    still_alive = write(cache, cycles, batch)
    elapsed = (time.perf_counter_ns() - start) / 1e6
    cpu_ms = (time.process_time_ns() - cpu) / 1e6
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rows, prefixes = cache.load_index()
    np.testing.assert_array_equal(rows, np.arange(256, dtype=np.uint8).reshape(8, 32))
    np.testing.assert_array_equal(prefixes, rows + (batch - 1))
    digest = hashlib.sha256((cache.directory / ".prefix-index").read_bytes())
    digest.update(rows.tobytes())
    digest.update(prefixes.tobytes())
    del cache
    other = ModelCache(root / "traced")
    gc.collect()
    tracemalloc.start()
    try:
        assert write(other, cycles, batch) == still_alive
        gc.collect()
        retained, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert (other.directory / ".prefix-index").read_bytes() == (
        root / "timed" / ".prefix-index"
    ).read_bytes()
    assert not any(t.name == "risk-cache-writer" for t in threading.enumerate())
    return dict(
        name=name,
        cycles=cycles,
        writes=cycles * batch,
        alive=still_alive,
        ms=elapsed,
        cpu_ms=cpu_ms,
        retained_bytes=retained,
        peak_bytes=peak,
        rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
        sha256=digest.hexdigest(),
    )


if __name__ == "__main__":
    if len(sys.argv) == 2:
        Path("tmp").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir="tmp") as path:
            print(json.dumps(measure(Path(path), sys.argv[1])))
    else:
        print(
            json.dumps(
                [
                    json.loads(
                        subprocess.check_output([sys.executable, "-P", __file__, case])
                    )
                    for case in ("reopen", "batch")
                ]
            )
        )
