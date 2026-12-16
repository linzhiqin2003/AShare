"""逐个容差求解同一截面，再倒序重访并更新线性目标。"""

import argparse
import hashlib
import json
import pickle
import resource
import sys
import time
from dataclasses import replace

import numpy as np

from ashare.portfolio import Constraints, PortfolioProblem, SolverSession, optimize
from ashare.risk import RiskModel


def problem(n):
    rng = np.random.default_rng(811)
    model = RiskModel(
        tuple(map(str, range(n))),
        rng.normal(size=(n, 4)),
        tuple("abcd"),
        np.diag([0.0001, 0.0002, 0.0003, 0.0004]),
        rng.uniform(0.0001, 0.0006, n),
    )
    return PortfolioProblem(
        rng.normal(0, 0.001, n),
        model,
        np.full(n, 1 / n),
        np.full(n, 1 / n),
        constraints=Constraints(max_weight=0.3),
    )


def measure(mode="sweep", n=384, count=32, passes=3):
    p = problem(n)
    session = SolverSession("clarabel")
    digest = hashlib.sha256()
    scale = 1 if sys.platform == "darwin" else 1024
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale
    cpu, wall = [], []
    for step in range(passes):
        tolerances = np.linspace(3e-8, 9e-8, count)
        if mode == "fixed":
            tolerances.fill(1e-7)
        if step % 2:
            tolerances = tolerances[::-1]
        elapsed = used = 0
        for i, tol in enumerate(tolerances):
            value = 1.0 if not step and mode != "change" else 0.6 + i / count
            current = replace(p, alpha=p.alpha * value)
            start, c = time.perf_counter_ns(), time.process_time_ns()
            result = optimize(current, session=session, tolerance=float(tol))
            used += time.process_time_ns() - c
            elapsed += time.perf_counter_ns() - start
            assert result.success
            digest.update(pickle.dumps(result, protocol=5))
        cpu.append(used / 1e6)
        wall.append(elapsed / 1e6)

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale
    return {
        "name": mode,
        "size": n,
        "solves": passes * count,
        "configs": len(session.clarabel_solvers),
        "instances": len(set(map(id, session.clarabel_solvers.values()))),
        "cpu_ms": sum(cpu),
        "ms": sum(wall),
        "first_cpu_ms": cpu[0],
        "later_cpu_ms": sum(cpu[1:]),
        "rss_bytes": peak,
        "extra_bytes": peak - before,
        "sha256": digest.hexdigest(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["sweep", "fixed", "change"], default="sweep")
    parser.add_argument("--size", type=int, default=384)
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--passes", type=int, default=3)
    args = parser.parse_args()
    if min(args.size, args.count, args.passes) < 1:
        parser.error("规模、容差数和轮数均须为正")
    print(json.dumps([measure(args.mode, args.size, args.count, args.passes)]))
