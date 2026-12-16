"""滚动偏差的逐进程计时。内核、校验摘要同用原有日序和窗口。"""

import gc
import hashlib
import json
import pickle
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import portopt

# 日期、证券、窗口、线程、计时次数。
CASES = {
    "wide": (4000, 5500, 252, 4, 3),
    "serial": (768, 2048, 63, 1, 5),
    "parallel": (768, 2048, 63, 4, 5),
    "edge": (128, 512, 2, 4, 13),
    "single_window": (512, 1024, 512, 4, 9),
    "empty_columns": (1024, 1025, 63, 4, 7),
    "valid": (1024, 1025, 63, 4, 7),
    "narrow": (3000, 13, 252, 4, 11),
    "tiny": (72, 8, 20, 1, 21),
}


def panels(name, root):
    if root is not None:
        from ashare.risk.data import adjusted_returns

        folder = Path(root) / "panel"
        path = folder / json.loads((folder / "current.json").read_text())["version"]
        data = {
            key: np.load(path / f"{key}.npy", mmap_mode="r")[-1536:]
            for key in ("close", "adj_factor", "is_listed")
        }
        r = adjusted_returns(data, len(data["close"]) - 1)
        return r, np.full_like(r, 0.02), 252, 4, 3
    t, n, window, threads, repeat = CASES[name]
    rng = np.random.default_rng(143)
    r = rng.normal(0.0003, 0.025, (t, n))
    if name == "empty_columns":
        r.fill(np.nan)
    elif name == "valid":
        return r, np.full_like(r, 0.02), window, threads, repeat
    r[::101, ::7] = np.nan
    p = np.full_like(r, 0.02)
    p[::47, 1::17] = 0
    p[::83, 2::23] = np.nan
    return r, p, window, threads, repeat


def digest(value):
    if isinstance(value, np.ndarray):
        h = hashlib.sha256(repr((value.shape, value.strides, value.dtype.str)).encode())
        h.update(memoryview(value).cast("B"))
        return h.hexdigest()
    return hashlib.sha256(pickle.dumps(value, protocol=5)).hexdigest()


def measure(name, root=None):
    r, p, window, threads, repeat = panels(name, root)
    r.flags.writeable = p.flags.writeable = False
    portopt.set_num_threads(threads)
    if name == "summary":
        from ashare.risk.validate import bias_summary

        fn = bias_summary
    else:
        fn = portopt.rolling_bias
    wall, cpu, hashes = [], [], set()
    for i in range(repeat + 1):
        gc.collect()
        c, t = time.process_time_ns(), time.perf_counter_ns()
        result = fn(r, p, window)
        elapsed = (time.perf_counter_ns() - t) / 1e6
        used = (time.process_time_ns() - c) / 1e6
        if i:
            wall.append(elapsed)
            cpu.append(used)
        hashes.add(digest(result))
        del result
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    assert len(hashes) == 1
    return dict(
        name=name,
        shape=r.shape,
        window=window,
        threads=threads,
        repeat=repeat,
        ms=statistics.median(wall),
        cpu_ms=statistics.median(cpu),
        rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
        sha256=hashes.pop(),
    )


def run_all(names, *args):
    return [
        json.loads(
            subprocess.check_output([sys.executable, "-P", __file__, name, *args])
        )
        for name in names
    ]


if __name__ == "__main__":
    if len(sys.argv) == 1:
        output = run_all(CASES)
    elif sys.argv[1] == "--root":
        output = run_all(("market", "summary"), sys.argv[2])
    else:
        output = measure(*sys.argv[1:])
    print(json.dumps(output))
