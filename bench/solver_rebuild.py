"""连续求解及改变问题形状后的建模成本。时间样本与分配跟踪相互独立。"""

import argparse
import gc
import hashlib
import json
import pickle
import resource
import statistics
import sys
import time
import tracemalloc
from dataclasses import replace

import numpy as np

from ashare.portfolio import Constraints, PortfolioProblem, SolverSession, optimize
from ashare.risk import RiskModel


def problem(n, seed):
    rng = np.random.default_rng(seed)
    factors = tuple("abcd")
    risk = RiskModel(
        tuple(map(str, range(n))),
        rng.normal(size=(n, 4)),
        factors,
        np.diag(np.arange(1, 5) * 0.0001),
        rng.uniform(0.0001, 0.0006, n),
    )
    weights = np.full(n, 1 / n)
    return PortfolioProblem(
        rng.normal(0, 0.001, n),
        risk,
        weights,
        weights,
        constraints=Constraints(max_weight=5 / n),
    )


def scenarios(backend, switch):
    n = 256 if backend == "osqp" else 64
    first = problem(n, 163)
    second = problem(n + 7, 164) if switch else replace(first, alpha=first.alpha * 0.8)
    return first, second


def measure(backend, switch):
    a, b = scenarios(backend, switch)
    session = SolverSession(backend)
    assert optimize(a, session=session).success
    samples = []
    h = hashlib.sha256()
    for _ in range(3):
        for p in (b, a):
            gc.collect()
            c, t = time.process_time_ns(), time.perf_counter_ns()
            out = optimize(p, session=session)
            samples.append(
                (
                    (time.perf_counter_ns() - t) / 1e6,
                    (time.process_time_ns() - c) / 1e6,
                )
            )
            assert out.success
            out.diagnostics.pop("solve_time", None)
            h.update(pickle.dumps(out, protocol=5))
            del out
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    gc.collect()
    tracemalloc.start()
    out = optimize(b, session=session)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert out.success
    out.diagnostics.pop("solve_time", None)
    h.update(pickle.dumps(out, protocol=5))
    return dict(
        name=backend + ("-rebuild" if switch else "-reuse"),
        sha256=h.hexdigest(),
        ms=statistics.median(row[0] for row in samples),
        cpu_ms=statistics.median(row[1] for row in samples),
        rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
        peak_bytes=peak,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("osqp", "cvxpy_clarabel", "cvxpy_osqp"))
    parser.add_argument("--switch", action="store_true")
    args = parser.parse_args()
    print(json.dumps([measure(args.backend, args.switch)]))
