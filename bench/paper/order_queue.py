"""用合成的活动订单队列测试原生撮合。恢复、构造行情、序列化均独立于计时。"""

import hashlib
import json
import resource
import statistics
import subprocess
import sys
import time

import numpy as np
from paperbroker import Broker, MarketConfig, money
from paperbroker._core import BrokerCore

# 名称、同标的排队单数、快照行数、单次采样重复数。
CASES = {
    "empty": (0, 512, 16),
    "rest-1": (1, 512, 16),
    "rest-16": (16, 512, 4),
    "rest-256": (256, 512, 1),
    "flat-1024": (1024, 256, 1),
    "partial-512": (512, 256, 1),
    "fill-1": (1, 1, 32),
    "fill-16": (16, 1, 8),
    "fill-2048": (2048, 1, 1),
    "expire-16": (16, 0, 8),
    "expire-2048": (2048, 0, 1),
}


def _setup(name, count, rows):
    config = MarketConfig(t_plus_one=False, participation_ppm=1_000_000)
    broker = Broker(["A"], initial_cash=10_000_000, config=config)
    broker.session(0, 1, "continuous")
    q = np.zeros((1, 18), dtype=np.int64)
    q[0, 1] = 1
    q[0, 2:7] = money(10)
    q[0, 9:15] = [money(10), 500000, money(10), 500000, money(11), money(9)]
    broker.feed(q, received_at=1)
    if count:
        limit = 9 if name.startswith("rest") else 11
        assert broker.order(2, 0, "buy", 100, limit)["accepted"]
    q[0, 1] = 2
    broker.feed(q, received_at=2)
    if not rows:
        broker.session(2, 1, "closed")
    state = json.loads(broker.dump())
    if count > 1:
        # 复制一笔已被正式接受的订单，逐项还原其余相同委托的冻结额和序号。
        (first,) = state["orders"]
        state["orders"] = [dict(first, id=i + 1) for i in range(count)]
        frozen = first["reserve"] * (count - 1)
        state["cash"] -= frozen
        state["frozen"] += frozen
        state["event_sequence"] += 2 * (count - 1)
        assert state["cash"] > 0
    raw = json.dumps(state, separators=(",", ":"))
    if not rows:
        event = json.dumps(dict(type="settle", time=3, day=1, actions=[], interest=0))
        return raw, lambda core: core.apply(event)
    quotes = np.repeat(q, rows, axis=0)
    quotes[:, 1] = np.arange(3, 3 + rows)
    if not name.startswith("flat"):
        step = 17 if name.startswith("partial") else max(100, count * 100)
        quotes[:, 7] = step * np.arange(1, rows + 1)
    return raw, lambda core: core.feed(quotes)


def _worker(name):
    count, rows, repeats = CASES[name]
    raw, action = _setup(name, count, rows)
    samples, cpu_samples = [], []
    for i in range(12):
        cores = [BrokerCore.restore(raw) for _ in range(repeats)]
        cpu, wall = time.process_time_ns(), time.perf_counter_ns()
        for core in cores:
            action(core)
        ms = (time.perf_counter_ns() - wall) / repeats / 1e6
        cpu_ms = (time.process_time_ns() - cpu) / repeats / 1e6
        if i:
            samples.append(ms)
            cpu_samples.append(cpu_ms)
        del cores
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform != "darwin":
        rss *= 1024
    state = core.dump()
    events = core.events()
    decoded = json.loads(events)
    fills = [e for e in decoded if e["type"] == "fill"]
    expected = (
        count * 100
        if name.startswith("fill")
        else 17 * rows
        if name.startswith("partial")
        else 0
    )
    assert sum(e["qty"] for e in fills) == expected
    ended = [e["id"] for e in decoded if e["type"] == "ended"]
    assert ended == list(range(1, (count if not rows else expected // 100) + 1))
    return dict(
        name=name,
        ms=statistics.median(samples),
        cpu_ms=statistics.median(cpu_samples),
        rss_bytes=rss,
        sha256=hashlib.sha256((state + "\n" + events).encode()).hexdigest(),
    )


if __name__ == "__main__":
    if len(sys.argv) == 2:
        print(json.dumps(_worker(sys.argv[1])))
    else:
        print(
            json.dumps(
                [
                    json.loads(
                        subprocess.check_output([sys.executable, "-P", __file__, name])
                    )
                    for name in CASES
                ]
            )
        )
