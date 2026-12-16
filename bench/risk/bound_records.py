"""对照个股边界、独立核验和含全部放宽明细的完整求解。"""

import gc
import hashlib
import json
import pickle
import resource
import statistics
import sys
import time
import tracemalloc

import numpy as np

import ashare.portfolio as portfolio
from ashare.risk import RiskModel


def problem(n, frozen):
    rng = np.random.default_rng(180)
    risk = RiskModel(
        tuple(map(str, range(n))),
        rng.normal(size=(n, 4)),
        tuple("abcd"),
        np.eye(4) * 0.0001,
        rng.uniform(0.0001, 0.0006, n),
    )
    benchmark = np.full(n, 1 / n)
    current = benchmark.copy()
    current[:frozen] = np.tile([1.75 / n, 0.25 / n], frozen // 2)
    trade = np.arange(n) >= frozen
    return portfolio.PortfolioProblem(
        rng.normal(0, 0.0001, n),
        risk,
        benchmark,
        current,
        can_buy=trade,
        can_sell=trade,
        constraints=portfolio.Constraints(max_weight=1.2 / n, active_bound=0.2 / n),
    )


def operation(kind, p, module=portfolio):
    if kind == "solve":
        return lambda: module.optimize(p)
    if kind == "bounds":
        return lambda: module.problem.weight_bounds(p)
    if kind == "check":
        return lambda: module.violations(p, p.current)
    if kind == "records":
        return lambda: module.problem.box_limits(p)
    raise ValueError(kind)


def digest(result):
    if hasattr(result, "weights"):
        assert result.success
        result = vars(result)
    return hashlib.sha256(pickle.dumps(result, protocol=5)).hexdigest()


def measure(kind, p, reps):
    run = operation(kind, p)
    expected = digest(run())
    wall, cpu = [], []
    gc.collect()
    for _ in range(reps):
        c, t = time.process_time_ns(), time.perf_counter_ns()
        out = run()
        wall.append((time.perf_counter_ns() - t) / 1e6)
        cpu.append((time.process_time_ns() - c) / 1e6)
        assert digest(out) == expected
        del out
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    gc.collect()
    tracemalloc.start()
    try:
        out = run()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert digest(out) == expected
    return dict(
        name=f"{kind}-{len(p.alpha)}-{np.count_nonzero(~p.can_sell)}",
        reps=reps,
        ms=statistics.median(wall),
        cpu_ms=statistics.median(cpu),
        peak_bytes=peak,
        rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
        sha256=expected,
    )


if __name__ == "__main__":
    rows = []
    for n, count in [(32, 0), (4096, 0), (4096, 40), (4096, 4096)]:
        p = problem(n, count)
        for kind in ("bounds", "check", "records", "solve"):
            reps = 5 if kind == "solve" else 11 if count == n else 51
            rows.append(measure(kind, p, reps))
    print(json.dumps(rows, separators=(",", ":")))
