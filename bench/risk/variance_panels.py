"""指数加权方差的逐进程计时。分别比较无滞后、带滞后与三种特质方差。"""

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

# 日期、证券、滞后、线程、计时次数。
CASES = {
    "wide": (4000, 5500, 0, 4, 3),
    "serial": (1008, 2048, 0, 1, 7),
    "parallel": (1008, 2048, 0, 4, 7),
    "edge": (128, 512, 0, 4, 21),
    "lagged": (1008, 2048, 5, 4, 5),
    "empty_columns": (1024, 1025, 0, 4, 7),
    "valid": (1024, 1025, 0, 4, 7),
    "narrow": (1008, 13, 0, 4, 17),
    "tiny": (72, 8, 0, 1, 31),
}


def panels(name, root):
    if root is not None:
        from ashare.risk.data import adjusted_returns

        folder = Path(root) / "panel"
        path = folder / json.loads((folder / "current.json").read_text())["version"]
        data = {
            key: np.load(path / f"{key}.npy", mmap_mode="r")[-1009:]
            for key in ("close", "adj_factor", "is_listed")
        }
        r = adjusted_returns(data, len(data["close"]) - 1)
        return r[-1008:], 0, 4, 5
    t, n, lags, threads, repeat = CASES[name]
    rng = np.random.default_rng(144)
    r = rng.normal(0.0003, 0.025, (t, n))
    if name == "empty_columns":
        r.fill(np.nan)
    elif name == "valid":
        return r, lags, threads, repeat
    r[::101, ::7] = np.nan
    r[: t // 2, ::23] = np.nan
    r[:, ::167] = np.nan
    return r, lags, threads, repeat


def digest(value):
    if isinstance(value, np.ndarray):
        h = hashlib.sha256(repr((value.shape, value.strides, value.dtype.str)).encode())
        h.update(memoryview(value).cast("B"))
        return h.hexdigest()
    return hashlib.sha256(pickle.dumps(value, protocol=5)).hexdigest()


def measure(name, root=None):
    r, lags, threads, repeat = panels(name, root)
    r.flags.writeable = False
    portopt.set_num_threads(threads)
    if name == "direct":
        from ashare.risk.fundamental import FundamentalConfig
        from ashare.risk.specific import direct_variances

        fn = direct_variances
        args = (r, FundamentalConfig())
    else:
        fn = portopt.ew_variance
        args = (r, 84.0, lags)
    wall, cpu, hashes = [], [], set()
    for i in range(repeat + 1):
        gc.collect()
        c, t = time.process_time_ns(), time.perf_counter_ns()
        result = fn(*args)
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
        lags=lags if name != "direct" else [0, 0, args[1].specific_lags],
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
        output = run_all(("market", "direct"), sys.argv[2])
    else:
        output = measure(*sys.argv[1:])
    print(json.dumps(output))
