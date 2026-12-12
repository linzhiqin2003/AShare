"""用合成账户比较日志恢复。造数和核对状态均在计时区间外。"""

import gc
import hashlib
import json
import tempfile
import time
import tracemalloc
from pathlib import Path
from statistics import median
from unittest.mock import patch

from paperbroker import Broker
from paperbroker.journal import canonical

from bench.paper.benchmark import quotes


def digest(broker):
    return hashlib.sha256(
        canonical(
            [
                broker.dump().decode(),
                broker.events(),
                broker.history,
                broker.daily_states,
                broker.request_id,
                broker.journal.sequence,
                broker.journal.digest,
            ]
        )
    ).hexdigest()


def measure(directory, symbols, expected, name, *, read_only=True):
    times = []
    for i in range(6):
        gc.collect()
        if i == 5:
            tracemalloc.start()
        start = time.perf_counter_ns()
        with Broker(symbols, journal=directory, read_only=read_only) as broker:
            ms = (time.perf_counter_ns() - start) / 1e6
            if i == 5:
                _, peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()
            else:
                times.append(ms)
            assert digest(broker) == expected
        del broker
    return dict(name=name, ms=median(times), peak_bytes=peak, sha256=expected)


def run(root):
    symbols = ["A"]
    # 只在写合成夹具时省略设备刷盘，文件格式、快照和日志由生产入口生成。
    with patch("paperbroker.journal.sync_file", lambda fd: None):
        with Broker(symbols, journal=root) as broker:
            broker.session(0, 1, "continuous")
            for i in range(1, 1501):
                broker.transfer(i, 1)
                if i % 500 == 0:
                    broker.checkpoint()
            at_head = digest(broker)
    yield measure(root, symbols, at_head, "head")
    with Broker(symbols, journal=root) as broker:
        with patch("paperbroker.journal.sync_file", lambda fd: None):
            for i in range(1501, 1521):
                broker.transfer(i, 1)
        after = digest(broker)
    yield measure(root, symbols, after, "suffix", read_only=False)
    paths = sorted(root.glob("state-*.json"))
    paths[-1].write_bytes(b'{"payload":')
    yield measure(root, symbols, after, "fallback")
    for path in paths:
        path.unlink()
    yield measure(root, symbols, after, "no_snapshot")

    directory = root / "wide"
    symbols = [f"S{i}" for i in range(1200)]
    batch = quotes(len(symbols))
    with patch("paperbroker.journal.sync_file", lambda fd: None):
        with Broker(symbols, journal=directory) as broker:
            broker.session(0, 1, "continuous")
            for i in range(1, 8):
                batch[:, 1], batch[:, 7] = i, i * 1000
                broker.feed(batch, received_at=i)
                if i % 2 == 0:
                    broker.checkpoint()
            expected = digest(broker)
    yield measure(directory, symbols, expected, "quotes")


if __name__ == "__main__":
    Path("tmp").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir="tmp") as tmp:
        print(json.dumps(list(run(Path(tmp)))))
