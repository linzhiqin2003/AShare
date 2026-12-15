"""行业和风格约束的列匹配、锥形式建模和首次求解，使用合成数据。"""

import gc
import hashlib
import json
import resource
import statistics
import subprocess
import sys
import time
import tracemalloc

import numpy as np

from ashare.portfolio import Constraints, PortfolioProblem, SolverSession
from ashare.portfolio.canonical import canonicalize
from ashare.portfolio.problem import factor_indices
from ashare.risk import RiskModel

CASES = {
    "both": (5500, 40, 9),
    "external": (5500, 40, 9),
    "wide": (5500, 128, 5),
    "small": (128, 12, 19),
    "canonical": (5500, 40, 3),
    "solve": (1500, 40, 3),
}


def make_problem(name):
    n, k, _ = CASES[name]
    rng = np.random.default_rng(127)
    industry = k - 8
    b = rng.normal(size=(n, k))
    b[:, :industry] = np.arange(industry)[None, :] == (np.arange(n) % industry)[:, None]
    risk = RiskModel(
        tuple(map(str, range(n))),
        b,
        tuple(map(str, range(k))),
        np.eye(k) * 0.0001,
        rng.uniform(0.0001, 0.0006, n),
    )
    problem = PortfolioProblem(
        rng.normal(0, 0.001, n),
        risk,
        np.full(n, 1 / n),
        np.full(n, 1 / n),
        constraints=Constraints(industry_bound=0.025, style_bound=0.15),
        industry_factors=range(industry),
        style_factors=range(industry, k),
    )
    if name == "external":
        problem.industries[-1, -1] = 0.25
    if name in ("canonical", "solve"):
        problem.can_buy[::13] = False
        problem.can_sell[::13] = False
    return problem


def run(p, name):
    if name == "canonical":
        return canonicalize(p)
    if name == "solve":
        return SolverSession().solve(p)
    return factor_indices(p, p.industries), factor_indices(p, p.styles)


def checksum(value, name):
    h = hashlib.sha256()

    def update(array):
        h.update(repr((array.shape, array.dtype.str, array.strides)).encode())
        h.update(array.tobytes())

    if name == "solve":
        weights, status, info = value
        assert status == "optimal"
        update(weights)
        h.update(json.dumps([status, info], sort_keys=True, allow_nan=False).encode())
    elif name == "canonical":
        for matrix in (value.A, value.P):
            h.update(repr(matrix.shape).encode())
            for a in (matrix.indptr, matrix.indices, matrix.data):
                update(a)
        for a in (value.q, value.b, value.free_idx, value.fixed_idx):
            update(a)
        h.update(repr(value.cones).encode())
    else:
        assert (value[0] is None) == (name == "external")
        for a in value:
            if a is None:
                h.update(b"None")
            else:
                update(a)
    return h.hexdigest()


def measure(name):
    n, k, reps = CASES[name]
    p = make_problem(name)
    digest = checksum(run(p, name), name)
    gc.collect()
    elapsed, cpus = [], []
    for _ in range(reps):
        start_cpu, start = time.process_time_ns(), time.perf_counter_ns()
        out = run(p, name)
        elapsed.append((time.perf_counter_ns() - start) / 1e6)
        cpus.append((time.process_time_ns() - start_cpu) / 1e6)
        assert checksum(out, name) == digest
        del out
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    gc.collect()
    tracemalloc.start()
    try:
        out = run(p, name)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert checksum(out, name) == digest
    return dict(
        name=name,
        shape=[n, k],
        reps=reps,
        ms=statistics.median(elapsed),
        cpu_ms=statistics.median(cpus),
        peak_bytes=peak,
        rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
        sha256=digest,
    )


if __name__ == "__main__":
    if len(sys.argv) == 2:
        print(json.dumps(measure(sys.argv[1])))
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
