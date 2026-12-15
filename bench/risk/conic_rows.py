"""对照组合优化的稀疏约束矩阵和完整首次求解，使用合成暴露与日频风险。"""

import gc
import hashlib
import json
import resource
import statistics
import subprocess
import sys
import time
import tracemalloc
from dataclasses import replace

from ashare.portfolio import Constraints, SolverSession
from ashare.portfolio.canonical import canonicalize
from bench.risk.exposure_match import checksum, make_problem

CASES = {
    "base": ("both", 7),
    "external": ("external", 7),
    "soc": ("canonical", 7),
    "wide": ("wide", 5),
    "small": ("small", 11),
    "fixed": ("small", 11),
    "solve": ("solve", 3),
}


def problem(name):
    p = make_problem(CASES[name][0])
    if name == "base":
        return replace(
            p,
            constraints=Constraints(),
            industries=None,
            styles=None,
            industry_factors=None,
            style_factors=None,
        )
    if name == "fixed":
        p.can_buy.fill(False)
        p.can_sell.fill(False)
    if name in ("soc", "fixed"):
        p.constraints = replace(p.constraints, tracking_error=0.03, turnover=0.1)
    return p


def digest(value, solve):
    if solve:
        return checksum(value, "solve")
    h = hashlib.sha256()

    def update(a):
        if a is None:
            h.update(b"None")
        else:
            h.update(repr((a.shape, a.dtype.str, a.strides)).encode())
            h.update(a.tobytes())

    for matrix in (value.P, value.A):
        h.update(repr((matrix.shape, matrix.format)).encode())
        for a in (matrix.indptr, matrix.indices, matrix.data):
            update(a)
    for a in (value.q, value.b, value.free_idx, value.fixed_idx):
        update(a)
    h.update(repr((value.n, value.scale, value.cones)).encode())
    return h.hexdigest()


def measure(name, p, reps, *, solve=False):
    def run():
        return SolverSession().solve(p) if solve else canonicalize(p)

    expected = digest(run(), solve)
    wall, cpu = [], []
    gc.collect()
    for _ in range(reps):
        c, t = time.process_time_ns(), time.perf_counter_ns()
        out = run()
        wall.append((time.perf_counter_ns() - t) / 1e6)
        cpu.append((time.process_time_ns() - c) / 1e6)
        assert digest(out, solve) == expected
        del out
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    gc.collect()
    tracemalloc.start()
    try:
        out = run()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert digest(out, solve) == expected
    return dict(
        name=name,
        shape=p.risk.B.shape,
        reps=reps,
        ms=statistics.median(wall),
        cpu_ms=statistics.median(cpu),
        peak_bytes=peak,
        rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
        sha256=expected,
    )


if __name__ == "__main__":
    if len(sys.argv) == 2:
        name = sys.argv[1]
        result = measure(name, problem(name), CASES[name][1], solve=name == "solve")
    else:
        result = [
            json.loads(subprocess.check_output([sys.executable, "-P", __file__, name]))
            for name in CASES
        ]
    print(json.dumps(result))
