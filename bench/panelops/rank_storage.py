"""重复日度秩相关的建序、复用和流式调用。在独立进程中运行每个场景。"""

import argparse
import gc
import hashlib
import json
import resource
import subprocess
import sys
import time
from pathlib import Path
from statistics import median

import numpy as np
import panelops as po

CASES = {
    "daily": (384, 5929),
    "ties": (384, 2048),
    "sparse": (384, 5929),
    "narrow": (4096, 32),
    "wide": (12, 65536),
    "stream": (384, 5929),
}


def panels(name):
    shape = CASES[name]
    rng = np.random.default_rng(828)
    scores = rng.standard_normal(shape)
    returns = rng.standard_normal(shape)
    mask = rng.random(shape) < (0.11 if name == "sparse" else 0.93)
    if name == "ties":
        returns = rng.integers(-10, 11, shape).astype(float)
        returns[::3, ::5] = -0.0
        returns[::3, 1::5] = 0.0
        scores = np.round(scores, decimals=1)
    scores[::3, 1::5] = np.nan
    scores[::17, 2::11] = np.inf
    returns[::7, ::3] = np.nan
    returns[::17] = np.nan
    return scores, returns, mask


def rss():
    n = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return n if sys.platform == "darwin" else n * 1024


def measure(name, threads):
    po.set_num_threads(threads)
    scores, returns, mask = panels(name)
    core = po.api._core
    samples = {}
    digests = set()
    for i in range(5):
        gc.collect()
        times = {}
        if name == "stream":
            cpu, wall = time.process_time_ns(), time.perf_counter_ns()
            outputs = po.rank_ic_many(
                (scores + offset for offset in range(5)), returns, mask=mask
            )
        else:
            # 同时保留四个排序结果，模拟评估器复用多个持有期。输入固定以隔离缓存开销。
            cpu, wall = time.process_time_ns(), time.perf_counter_ns()
            orders = [core.return_order(returns, mask, threads) for _ in range(4)]
            times["build_ms"] = (time.perf_counter_ns() - wall) / 1e6
            times["build_cpu_ms"] = (time.process_time_ns() - cpu) / 1e6
            cpu, wall = time.process_time_ns(), time.perf_counter_ns()
            outputs = [core.rank_ic_ordered(scores, order, threads) for order in orders]
        times["apply_ms"] = (time.perf_counter_ns() - wall) / 1e6
        times["apply_cpu_ms"] = (time.process_time_ns() - cpu) / 1e6
        if name != "stream":
            del orders
        times["ms"] = times.get("build_ms", 0) + times["apply_ms"]
        times["cpu_ms"] = times.get("build_cpu_ms", 0) + times["apply_cpu_ms"]
        if i:
            for key, value in times.items():
                samples.setdefault(key, []).append(value)
        digests.add(hashlib.sha256(np.stack(outputs).tobytes()).hexdigest())
    peak = rss()
    assert len(digests) == 1
    for i, output in enumerate(outputs):
        x = scores + i if name == "stream" else scores
        expected = po.rank_ic(x, returns, mask=mask)
        assert output.tobytes() == expected.tobytes()
    return dict(
        name=name,
        shape=CASES[name],
        threads=threads,
        **{k: median(v) for k, v in samples.items()},
        rss_bytes=peak,
        sha256=digests.pop(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.case:
        results = [measure(args.case, args.threads)]
    else:
        results = []
        for case in CASES:
            cmd = [
                sys.executable,
                "-P",
                str(Path(__file__).resolve()),
                "--case",
                case,
                "--threads",
                str(args.threads),
            ]
            results.extend(json.loads(subprocess.check_output(cmd)))
    print(json.dumps(results))
