"""在静止的本地原始库上只读运行一次校验，仅输出计数、耗时、峰值和报告摘要。"""

import argparse
import hashlib
import json
import resource
import sys
import time
from pathlib import Path
from unittest.mock import patch

import polars as pl

from ashare.data.fund_verify import verify_funds
from ashare.data.futures_verify import verify_futures
from ashare.data.store import Store


def manifest_state(root):
    db = root / "manifest.sqlite3"
    if db.with_suffix(".sqlite3-wal").exists():
        raise RuntimeError("检测到 WAL，请改用无并发写入的静止副本")
    info = db.stat()
    return info.st_ino, info.st_size, info.st_mtime_ns


def measure(root, kind):
    before = manifest_state(root / "cn")
    store = Store(root, market="cn", readonly=True)
    if store.root.resolve() != (root / "cn").resolve():
        raise ValueError("请直接指定包含 cn 的数据根目录")
    verify = {"fund": verify_funds, "futures": verify_futures}[kind]
    read = pl.read_parquet
    calls = 0

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return read(*args, **kwargs)

    with patch.object(pl, "read_parquet", counted):
        start, cpu = time.perf_counter_ns(), time.process_time_ns()
        report = verify(store, write=False)
        cpu_ms = (time.process_time_ns() - cpu) / 1e6
        ms = (time.perf_counter_ns() - start) / 1e6
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if manifest_state(store.root) != before:
        raise RuntimeError("校验期间清单已改变，作废此次测量")
    del report["generated_at"], report["elapsed_seconds"]
    payload = json.dumps(report, default=str, sort_keys=True, separators=(",", ":"))
    return dict(
        name=kind,
        calls=calls,
        ms=ms,
        cpu_ms=cpu_ms,
        rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
        sha256=hashlib.sha256(payload.encode()).hexdigest(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("kind", choices=["fund", "futures"])
    args = parser.parse_args()
    print(json.dumps([measure(args.root, args.kind)], allow_nan=False))
