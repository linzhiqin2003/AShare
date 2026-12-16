"""让检查点发布或前缀索引写入和关闭失败，缓存关闭后检查异常与数组。"""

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

import numpy as np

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


def nested(cache, refs, expected, digest):
    """前缀索引写到中途报错，ZIP 收尾继续失败，底层流关闭时再报错。"""
    original = Path.open

    class Full:
        def __init__(self, file):
            self.file = file

        def __getattr__(self, key):
            return getattr(self.file, key)

        def write(self, data):
            if self.file.tell() > 256:
                raise OSError(errno.ENOSPC, "write")
            return self.file.write(data)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.file.close()
            raise expected

    def open_file(path, *args, **kwargs):
        stream = original(path, *args, **kwargs)
        if path.parent == cache.directory and path.suffix == ".tmp":
            return Full(stream)
        return stream

    rows, prefixes = (np.full((65_536, 32), n, np.uint8) for n in (1, 2))
    refs.extend((a.nbytes, weakref.ref(a)) for a in (rows, prefixes))
    with patch.object(Path, "open", open_file):
        cache.save_index(rows, prefixes)
        del rows, prefixes
        for action in (cache.flush, cache.close, cache.flush):
            try:
                action()
            except RuntimeError as exc:
                assert exc.__cause__ is expected
                assert str(exc) == "风险模型缓存写入失败"
            else:
                raise AssertionError("索引写入故障未传递给调用方")
    assert not list(cache.directory.iterdir())
    assert cache._writer is None
    error = expected
    messages = []
    while error is not None:
        assert isinstance(error, OSError) and error.errno == errno.ENOSPC
        messages.append(error.strerror)
        error = error.__context__
    assert (
        messages[0] == "disk full" and messages[1:] and set(messages[1:]) == {"write"}
    )
    digest.update(json.dumps(messages).encode())


def measure(folder, mode):
    panel = None if mode == "nested" else source(8, 5500)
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
        if mode == "nested":
            nested(cache, refs, error, digest)
            models = []
        elif mode == "disk_full":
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
        name=mode,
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
        cases = ("disk_full", "normal", "nested")
        print(json.dumps([measure(Path(tmp) / mode, mode) for mode in cases]))
