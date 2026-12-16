"""测量权重输入的借用成本，在独立进程内检查异常后的引用释放。"""

import gc
import hashlib
import json
import mmap
import resource
import statistics
import subprocess
import sys
import time
import tracemalloc
import weakref

import numpy as np
import panelbt
from panelbt import _readonly

CASES = ("owned", "readonly", "buffer", "mapped", "readonly_owner", "slice", "tiny")
RECOVERY = ("control", "stride", "dlpack")


def fixture(kind):
    shape = (5, 12) if kind == "tiny" else (384, 4096)
    size = np.prod(shape).item() * 8
    rng = np.random.default_rng(170)
    if kind == "buffer":
        ret = np.ndarray(shape, float, buffer=bytearray(size))
    elif kind == "mapped":
        ret = np.ndarray(shape, float, buffer=mmap.mmap(-1, size))
    elif kind == "slice":
        ret = np.empty((shape[0] + 1, shape[1]))[1:]
    else:
        ret = np.empty(shape)
    rng.standard_normal(out=ret)
    ret *= 0.01
    ret[0, 0] = -0.0
    ret[1, 1] = np.nan
    if kind == "readonly":
        ret.flags.writeable = False
    if kind == "readonly_owner":
        owner = ret
        ret = owner.view()
        owner.flags.writeable = False
    target = rng.random(shape)
    target /= target.sum(axis=1, keepdims=True)
    return target, ret


def digest(out):
    h = hashlib.sha256()
    for value in (out.pnl, out.turnover, out.weights):
        if value is not None:
            h.update(repr((value.shape, value.dtype.str)).encode())
            h.update(memoryview(value).cast("B"))
    return h.hexdigest()


def peak_rss():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss if sys.platform == "darwin" else rss * 1024


def measure(kind):
    args = fixture(kind)
    count = 401 if kind == "tiny" else 1
    hashes = set()
    cpu, wall = [], []
    for trial in range(8):
        gc.collect()
        c, t = time.process_time_ns(), time.perf_counter_ns()
        for _ in range(count - 1):
            panelbt.run_weights(*args, keep_weights=False)
        result = panelbt.run_weights(*args, keep_weights=False)
        elapsed = (time.perf_counter_ns() - t) / (1e6 * count)
        used = (time.process_time_ns() - c) / (1e6 * count)
        if trial:
            cpu.append(used)
            wall.append(elapsed)
        hashes.add(digest(result))
        del result
    rss = peak_rss()
    gc.collect()
    tracemalloc.start()
    result = panelbt.run_weights(*args, keep_weights=False)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    hashes.add(digest(result))
    assert len(hashes) == 1 and not _readonly._borrowed
    return dict(
        name=kind,
        sha256=hashes.pop(),
        cpu_ms=statistics.median(cpu),
        ms=statistics.median(wall),
        peak_bytes=peak,
        rss_bytes=rss,
    )


def recovery(kind):
    """首轮使用待测视图，后 128 轮只传普通数组。每轮都创建两块新内存。"""
    shape = (64, 256)
    ref = digest(panelbt.run_weights(np.full(shape, 1 / 256), np.full(shape, 0.01)))
    refs, failures = [], 0
    for i in range(129):
        target, ret = np.full(shape, 1 / 256), np.full(shape, 0.01)
        if i == 0:
            if kind == "stride":
                ret = np.lib.stride_tricks.as_strided(ret)
            elif kind == "dlpack":
                ret = np.from_dlpack(ret)
        refs.extend((weakref.ref(target), weakref.ref(ret)))
        try:
            assert digest(panelbt.run_weights(target, ret)) == ref
        except ValueError as exc:
            if "WRITEABLE" not in str(exc):
                raise
            failures += 1
        del target, ret
    gc.collect()
    return dict(
        name=kind,
        reference=ref,
        failures=failures,
        entries=len(_readonly._borrowed),
        retained=sum(r() is not None for r in refs),
        rss_bytes=peak_rss(),
    )


if __name__ == "__main__":
    if len(sys.argv) == 2:
        case = sys.argv[1]
        print(json.dumps(recovery(case) if case in RECOVERY else measure(case)))
    else:
        for case in (*CASES, *RECOVERY):
            subprocess.run([sys.executable, __file__, case], check=True)
