"""正常订单布局的恢复与内存试算，分别测空账本、小账户和大量挂单。"""

import gc
import hashlib
import json
import resource
import subprocess
import sys
import time
import tracemalloc
from statistics import median

from paperbroker import Broker, money
from paperbroker._core import BrokerCore

from bench.paper.benchmark import quotes


def _measure(name, run, loops, state):
    assert run().dump() == state
    wall, cpu = [], []
    for i in range(9):
        gc.collect()
        start_cpu, start = time.process_time_ns(), time.perf_counter_ns()
        for _ in range(loops):
            run()
        elapsed = time.perf_counter_ns() - start
        used = time.process_time_ns() - start_cpu
        if i:
            wall.append(elapsed / loops / 1e6)
            cpu.append(used / loops / 1e6)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    tracemalloc.start()
    result = run()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert result.dump() == state and json.loads(result.events()) == []
    return dict(
        name=name,
        ms=median(wall),
        cpu_ms=median(cpu),
        peak_bytes=peak,
        rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
        sha256=hashlib.sha256(result.dump().encode()).hexdigest(),
    )


def _case(n):
    with Broker(["A"], initial_cash=10_000_000) as broker:
        broker.session(0, 1, "continuous")
        broker.feed(quotes(1), received_at=1)
        core = broker._core
        encoded = json.dumps(
            dict(
                type="order",
                time=2,
                symbol=0,
                side="buy",
                kind="limit",
                qty=100,
                price=money(10),
            )
        )
        for _ in range(n):
            core.apply(encoded)
            core.events()
        state = core.dump()
        assert len(json.loads(state)["orders"]) == n
        return [
            _measure(
                f"trial_{n}", lambda: core._trial()[0], max(24, 2400 // (1 + n)), state
            ),
            _measure(
                f"restore_{n}",
                lambda: BrokerCore.restore(state),
                max(6, 600 // (1 + n)),
                state,
            ),
        ]


if __name__ == "__main__":
    if len(sys.argv) == 2:
        print(json.dumps(_case(int(sys.argv[1]))))
    else:
        results = []
        for n in (0, 16, 1024):
            results.extend(
                json.loads(
                    subprocess.check_output([sys.executable, "-P", __file__, str(n)])
                )
            )
        print(json.dumps(results))
