"""只测期货合约的日线覆盖核查，输入用合成面板或静止的本地只读原始库。"""

import hashlib
import json
import os
import resource
import sys
import time
import tracemalloc
from pathlib import Path

import polars as pl

from ashare.data import futures_verify as verify
from ashare.data.store import Store


def measure(name, contracts, daily, calendar, last, known):
    register = verify.Register(known)
    tracemalloc.start()
    start, cpu = time.perf_counter_ns(), time.process_time_ns()
    report = verify.check_contract_coverage(contracts, daily, calendar, last, register)
    cpu_ms = (time.process_time_ns() - cpu) / 1e6
    ms = (time.perf_counter_ns() - start) / 1e6
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    payload = json.dumps([report, sorted(register.used)], default=str).encode()
    return dict(
        name=name,
        ms=ms,
        cpu_ms=cpu_ms,
        peak_bytes=peak,
        rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
        sha256=hashlib.sha256(payload).hexdigest(),
    )


def local(root):
    if (root / "cn/manifest.sqlite3-wal").exists():
        raise RuntimeError("请用无并发写入的静止副本")
    store = Store(root, market="cn", readonly=True)
    if store.root.resolve() != (root / "cn").resolve():
        raise ValueError("请直接指定包含 cn 的数据根目录")
    days = verify.open_days(verify._read(store, "futures_calendar"))
    keep = ~pl.col("ts_code").str.starts_with("SCTAS")
    contracts = verify.parse_contracts(verify._read(store, "futures_contracts")).filter(
        keep
    )
    daily = verify._read(store, "futures_daily").filter(keep)
    return measure(
        "futures",
        contracts,
        daily,
        days,
        daily["trade_date"].max(),
        verify.load_known(),
    )


def fixture(name, count, sessions, lifetime):
    days = [f"{i:08d}" for i in range(sessions)]
    codes = [f"AG{i:04d}.SHF" for i in range(count)]
    starts = [(i * 31) % (sessions - lifetime + 1) for i in range(count)]
    contracts = pl.DataFrame(
        {
            "ts_code": codes,
            "exchange": ["SHFE"] * count,
            "list_date": [days[i] for i in starts],
            "delist_date": [days[i + lifetime - 1] for i in starts],
        }
    )
    daily = pl.DataFrame(
        {
            "ts_code": codes,
            "trade_date": [days[i : i + lifetime] for i in starts],
        }
    ).explode("trade_date", empty_as_null=True)
    if name == "reversed":
        daily = daily.reverse()
    return measure(name, contracts, daily, {"SHFE": days}, days[-1], {})


if __name__ == "__main__":
    if root := os.environ.get("COVERAGE_DATA_ROOT"):
        data = [local(Path(root))]
    else:
        data = [
            fixture("tiny", 24, 64, 20),
            fixture("long_calendar", 2500, 7000, 180),
            fixture("full_window", 150, 800, 800),
            fixture("reversed", 150, 800, 800),
        ]
    print(json.dumps(data, allow_nan=False))
