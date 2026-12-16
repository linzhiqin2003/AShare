"""让最后一个检查点写失败，缓存关闭后继续持有对象，检查异常与快照副本。"""

import errno
import gc
import hashlib
import json
import resource
import sys
import tempfile
import threading
import time
import traceback
import tracemalloc
import weakref
from pathlib import Path
from unittest.mock import patch

from ashare.risk import cache as storage
from ashare.risk.cache import ModelCache
from bench.risk.checkpoint_memory import build, fingerprint
from test.risk.test_series import source


def failed(cache, panel, refs, expected):
    original = storage._savez

    replace = storage.os.replace

    def track(stream, arrays):
        if "rolling_cmra_prefix" in arrays:
            refs.extend((a.nbytes, weakref.ref(a)) for a in arrays.values())
        original(stream, arrays)

    def disk_full(src, dst):
        if dst == cache.directory / ".checkpoint.cache":
            raise expected
        replace(src, dst)

    # 改名在按序发布的临界点，失败前的日快照均已写完。
    with (
        patch.object(storage, "_savez", track),
        patch.object(storage.os, "replace", disk_full),
    ):
        for action in (lambda: build(panel, cache, 0, 8), cache.close, cache.flush):
            try:
                action()
            except RuntimeError as exc:
                assert exc.__cause__ is expected
                assert str(exc) == "风险模型缓存写入失败"
            else:
                raise AssertionError("写入失败却没有向调用方报告")
    assert refs and cache._writer is None
    assert traceback.extract_tb(expected.__traceback__)[-1].name == "disk_full"
    assert not (cache.directory / ".checkpoint.cache").exists()
    assert not list(cache.directory.glob("*.tmp"))


def measure(folder, fail):
    panel = source(8, 5500)
    digest = hashlib.sha256()
    held = []
    for traced in (False, True):
        cache = ModelCache(folder / ("traced" if traced else "timed"))
        error = OSError(errno.ENOSPC, "disk full")
        refs = []
        gc.collect()
        if traced:
            tracemalloc.start()
        start, cpu = time.perf_counter_ns(), time.process_time_ns()
        if fail:
            failed(cache, panel, refs, error)
            models = []
        else:
            with cache:
                models = build(panel, cache, 0, 8)
        if not traced:
            cpu_ms = (time.process_time_ns() - cpu) / 1e6
            ms = (time.perf_counter_ns() - start) / 1e6
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        gc.collect()
        if traced:
            retained, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
        assert not any(t.name == "risk-cache-writer" for t in threading.enumerate())
        held.append(
            (
                len(refs),
                sum(r() is not None for _, r in refs),
                sum(n for n, r in refs if r() is not None),
            )
        )
        digest.update(fingerprint(models, cache.directory).encode())
        del error, models, cache, refs
    assert held[0] == held[1]
    n, live, size = held[0]
    return dict(
        name="disk_full" if fail else "normal",
        cpu_ms=cpu_ms,
        ms=ms,
        rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
        peak_bytes=peak,
        retained_bytes=retained,
        inputs=n,
        alive=live,
        held_bytes=size,
        sha256=digest.hexdigest(),
    )


if __name__ == "__main__":
    Path("tmp").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir="tmp") as tmp:
        print(json.dumps([measure(Path(tmp) / str(v), v) for v in (True, False)]))
