"""批量缓存键、校验和按序交付，使用合成面板与临时缓存目录。"""

import gc
import hashlib
import json
import tempfile
import time
import tracemalloc
import weakref
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np

from ashare.factor import Evaluator, engine, field


class Source:
    version = "v1"

    def __init__(self, t, n):
        self.dates = np.arange(t)
        self.symbols = np.arange(n)

    def __getitem__(self, key):
        assert key == "x"
        return self.x


class Paths(Evaluator):
    """只测 evaluate_many 的准备阶段，收集交给惰性迭代器的缓存路径。"""

    def _many(self, items, paths, source, shape, mask, memory_limit):
        return paths


def measure(name, run):
    samples, cpu_samples, digests = [], [], set()
    for _ in range(5):
        cpu = time.process_time_ns()
        start = time.perf_counter_ns()
        value = run()
        samples.append((time.perf_counter_ns() - start) / 1e6)
        cpu_samples.append((time.process_time_ns() - cpu) / 1e6)
        digests.add(value)
    gc.collect()
    tracemalloc.start()
    digests.add(run())
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert len(digests) == 1
    return dict(
        name=name,
        ms=median(samples),
        cpu_ms=median(cpu_samples),
        peak_bytes=peak,
        sha256=digests.pop(),
    )


def keys(root):
    src = Source(2187, 5929)
    mask = np.ones((len(src.dates), len(src.symbols)), bool)
    mask[::7, ::3] = False
    exprs = [field("x") + i for i in range(48)]
    ev = Paths(root)
    version = engine._implementation_id

    def pinned_version():
        # 实际读取和哈希实现文件，固定返回值以便跨提交核对全部文件名。
        version()
        return "fixed-for-path-comparison"

    def plan(mask):
        paths = ev.evaluate_many(exprs, src, mask=mask)
        return hashlib.sha256("".join(p.name for p in paths).encode()).hexdigest()

    with patch.object(engine, "_implementation_id", pinned_version):
        yield measure("keys_masked", lambda: plan(mask))
        yield measure("keys_axes", lambda: plan(None))


def hits(root, n):
    src = Source(256, n)
    src.x = np.random.default_rng(n).normal(size=(len(src.dates), n))
    mask = src.x > -1
    exprs = [field("x") + i for i in range(48)]
    ev = Evaluator(root)
    for _ in ev.evaluate_many(exprs, src, mask=mask):
        pass
    assert not ev.cache_hit

    def consume():
        digest = hashlib.sha256()
        for index, result in ev.evaluate_many(exprs, src, mask=mask):
            digest.update(str(index).encode())
            digest.update(memoryview(result).cast("B"))
            del result
        assert ev.cache_hit and ev.last_batch["cache_hits"] == len(exprs)
        return digest.hexdigest()

    consume()
    row = measure(f"hits_{n}", consume)
    # 消费完最后一个结果、尚未请求迭代结束时，检查还有多少文件映射被持有。
    iterator = ev.evaluate_many(exprs, src, mask=mask)
    refs = [weakref.ref(next(iterator)[1]) for _ in exprs]
    gc.collect()
    row["retained"] = sum(ref() is not None for ref in refs)
    assert list(iterator) == []
    return row


if __name__ == "__main__":
    Path("tmp").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir="tmp") as tmp:
        root = Path(tmp)
        print(json.dumps([*keys(root), hits(root / "a", 32), hits(root / "b", 512)]))
