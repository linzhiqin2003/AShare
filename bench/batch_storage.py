"""用独立进程测量批量归档或变长批次的耗时、空间和逐字段摘要。"""

import argparse
import hashlib
import json
import os
import resource
import subprocess
import sys
from io import BytesIO
from statistics import median
from time import perf_counter

import numpy as np
import panelbt as bt


def checksum(results):
    h = hashlib.sha256()

    def visit(item):
        if isinstance(item, np.ndarray):
            h.update(str((item.shape, item.dtype.str)).encode())
            h.update(item.tobytes())
        elif isinstance(item, dict):
            for key in sorted(item):
                h.update(key.encode())
                visit(item[key])
        else:
            h.update(repr(item).encode())

    for result in results:
        visit(vars(result))
    return h.hexdigest()


def archive(compact, repeat):
    t, n, k = 4000, 64, 128
    rng = np.random.default_rng(82)
    prices = 10 * np.exp(rng.normal(0, 0.01, (t, n)).cumsum(axis=0))
    market = bt.Market(prices, prices, prices > 0, prices > 0)
    days = np.arange(0, t, 21)
    plans = [
        bt.Targets(
            days,
            np.arange(len(days) + 1),
            rng.integers(0, n, len(days)),
            np.full(len(days), 0.8),
        )
        for _ in range(k)
    ]
    original = bt.run_batch(market, plans, threads=4)
    expected = checksum([original])
    writes = []
    reads = []
    kwargs = {"compact": True} if compact else {}
    for i in range(repeat + 1):
        stream = BytesIO()
        start = perf_counter()
        original.to_npz(stream, **kwargs)
        writes.append((perf_counter() - start) * 1000)
        size = stream.tell()
        stream.seek(0)
        start = perf_counter()
        loaded = bt.Result.from_npz(stream)
        reads.append((perf_counter() - start) * 1000)
        if i < repeat:
            del loaded
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    assert checksum([loaded]) == expected
    buffers = sum(
        a.nbytes
        for a in vars(loaded).values()
        if isinstance(a, np.ndarray) and any(a.strides)
    )
    return dict(
        sha256=expected,
        peak_mib=peak / (2**20 if sys.platform == "darwin" else 1024),
        read_ms=median(reads[1:]),
        write_ms=median(writes[1:]),
        result_mib=buffers / 2**20,
        archive_mib=size / 2**20,
    )


def resources():
    pid = str(os.getpid())
    if sys.platform == "darwin":
        threads = len(subprocess.check_output(["ps", "-M", "-p", pid]).splitlines()) - 1
    else:
        threads = len(os.listdir(f"/proc/{pid}/task"))
    rss = int(subprocess.check_output(["ps", "-o", "rss=", "-p", pid]))
    return threads, rss / 1024


def pools(repeat):
    prices = np.full((1000, 16), 10.0)
    market = bt.Market(prices, prices, prices > 0, prices > 0)
    plan = bt.Targets([0], [0, 1], [1], [0.8])

    def sweep():
        return [bt.run_batch_summary(market, [plan] * k) for k in range(2, 15)]

    bt.run_batch_summary(market, [plan] * 15)
    threads, rss = resources()
    start = perf_counter()
    results = sweep()
    first = (perf_counter() - start) * 1000
    samples = []
    for _ in range(repeat):
        start = perf_counter()
        sweep()
        samples.append((perf_counter() - start) * 1000)
    end_threads, end_rss = resources()
    return dict(
        sha256=checksum(results),
        initial_threads=threads,
        threads=end_threads,
        rss_mib=end_rss,
        delta_mib=end_rss - rss,
        first_ms=first,
        warm_ms=median(samples),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["pools", "archive", "compact"])
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat 必须为正整数")
    output = (
        pools(args.repeat)
        if args.mode == "pools"
        else archive(args.mode == "compact", args.repeat)
    )
    print(json.dumps(output))
