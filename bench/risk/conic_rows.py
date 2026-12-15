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


def market(root):
    """使用最近 400 日的风险模型，只在最后一个截面构建和求解。"""
    import numpy as np
    import portopt

    import ashare.data
    from ashare.portfolio import PortfolioProblem
    from ashare.risk import RiskModel, model_series
    from bench.e2e.risk_adapter import load

    portopt.set_num_threads(4)
    source, config = load(root, 400)
    last = None
    for model in model_series(source, config=config, threads=4):
        last = model
    if last is None:
        raise ValueError("没有可用的风险模型")
    symbols = tuple(source.symbols)
    panel = ashare.data.open(root).panel(["total_market_cap", "close"])
    assert symbols == tuple(panel.symbols)
    cap = np.asarray(panel["total_market_cap"][-1])
    valid = (
        (cap > 0)
        & np.isfinite(cap)
        & np.isfinite(last.D)
        & np.isfinite(last.B).all(axis=1)
    )
    prices = panel["close"]
    with np.errstate(all="ignore"):
        alpha = np.nan_to_num(
            (np.asarray(prices[-21])[valid] / np.asarray(prices[-1])[valid] - 1)
            * 0.001,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
    size = cap[valid]
    risk = RiskModel(
        tuple(np.asarray(symbols)[valid]),
        last.B[valid],
        last.factors,
        last.F,
        last.D[valid],
    )
    p = PortfolioProblem(alpha, risk, size / size.sum(), np.zeros_like(size))
    del panel, source, last, model, cap, prices
    gc.collect()
    return [measure("market", p, 11), measure("portfolio", p, 3, solve=True)]


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--root":
        result = market(sys.argv[2])
    elif len(sys.argv) == 2:
        name = sys.argv[1]
        result = measure(name, problem(name), CASES[name][1], solve=name == "solve")
    else:
        # 以模块方式运行时，让子进程从同一仓库加载基准。
        entry = ["-m", __spec__.name] if __spec__ else ["-P", __file__]
        result = [
            json.loads(subprocess.check_output([sys.executable, *entry, name]))
            for name in CASES
        ]
    print(json.dumps(result))
