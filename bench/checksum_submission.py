"""校验线程启动异常与正常路径对照。只操作合成临时文件。"""

import gc
import hashlib
import json
import os
import resource
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import tracemalloc
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from ashare.factor import engine


def failures(path, count):
    """先拒绝首次启动，随后让同一线程池处理排在队尾的标志任务。"""
    errors = []
    seen = []
    start = threading.Thread.start

    def reject(thread):
        if thread.name.startswith("hash-reject"):
            raise RuntimeError("injected startup failure")
        return start(thread)

    def record(fd, offset, length):
        # 不再读取文件，仅记录是否仍试图使用已经关闭的资源。
        try:
            os.fstat(fd)
        except OSError:
            seen.append("closed")
        else:
            seen.append("reused")
        return bytes(32)

    with (
        ThreadPoolExecutor(1, thread_name_prefix="hash-reject") as pool,
        patch.object(engine, "_hash_pool", lambda: pool),
        patch.object(engine, "_chunk_digest", record),
    ):
        with patch.object(threading.Thread, "start", reject):
            for _ in range(count):
                try:
                    engine._checksum(path)
                except RuntimeError as exc:
                    errors.append(str(exc))
        assert errors == ["injected startup failure"] * count
        pool.submit(lambda: None).result(timeout=30)
    return dict(rejected=len(errors), late=len(seen), closed=seen.count("closed"))


CASES = {"short": 256 << 10, "two": (8 << 20) + 1, "eight": 64 << 20, "wide": 192 << 20}


def measure(name):
    size = CASES[name]
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "block.bin"
        block = bytes(range(256)) * 4096
        with path.open("wb") as f:
            for pos in range(0, size, len(block)):
                f.write(block[: size - pos])
        header = f"ashare-factor-cache:{engine.CACHE_FORMAT}:{size}:"
        digest = hashlib.sha256(header.encode())
        with path.open("rb") as f:
            while chunk := f.read(engine._CHUNK):
                digest.update(hashlib.sha256(chunk).digest())
        ref = digest.hexdigest()
        outcomes = failures(path, 32) if name == "two" else {}
        assert engine._checksum(path) == ref
        wall, cpu = [], []
        for _ in range(7):
            c, t = time.process_time_ns(), time.perf_counter_ns()
            value = engine._checksum(path)
            wall.append((time.perf_counter_ns() - t) / 1e6)
            cpu.append((time.process_time_ns() - c) / 1e6)
            assert value == ref
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        gc.collect()
        tracemalloc.start()
        try:
            assert engine._checksum(path) == ref
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        return dict(
            name=name,
            size=size,
            ms=statistics.median(wall),
            cpu_ms=statistics.median(cpu),
            rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
            peak_bytes=peak,
            sha256=ref,
            **outcomes,
        )


def hits():
    """使每个表达式的缓存都跨越 8 MiB，核对首次求值与每次命中。"""
    import numpy as np

    from ashare.factor import Evaluator, field
    from bench.panelops.factor_cache import Source
    from bench.panelops.factor_cache import measure as timed

    source = Source(1152, 1024)
    source.x = np.random.default_rng(145).normal(size=(1152, 1024))
    source.x[::83, 1::19] = np.nan
    mask = source.x > -1
    expressions = [field("x") + i for i in range(6)]
    with tempfile.TemporaryDirectory() as folder:
        ev = Evaluator(Path(folder))

        def consume():
            h = hashlib.sha256()
            for i, values in ev.evaluate_many(expressions, source, mask=mask):
                h.update(str(i).encode())
                h.update(memoryview(values).cast("B"))
            return h.hexdigest()

        cold = consume()
        assert not ev.cache_hit
        assert consume() == cold and ev.cache_hit
        row = timed("hits", consume)
        assert ev.cache_hit and ev.last_batch["cache_hits"] == len(expressions)
        assert cold == row["sha256"]
        return row


if __name__ == "__main__":
    if len(sys.argv) == 1:
        result = [
            json.loads(subprocess.check_output([sys.executable, "-P", __file__, name]))
            for name in CASES
        ]
    elif sys.argv[1] == "--hits":
        result = [hits()]
    else:
        result = measure(sys.argv[1])
    print(json.dumps(result))
