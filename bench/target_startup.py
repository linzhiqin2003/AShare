"""分别在独立进程测量首次完整工作和导入后的首次调用。"""

import hashlib
import json
import pickle
import resource
import statistics
import subprocess
import sys
import time

CASES = ("platform", "paper", "targets", "auto", "cvxpy_clarabel", "fallback")


def fixture(p, n=128, seed=160):
    import numpy as np

    from ashare.risk import RiskModel

    rng = np.random.default_rng(seed)
    b = rng.normal(size=(n, 4))
    f = np.diag([0.0001, 0.0002, 0.0003, 0.0004])
    risk = RiskModel(
        tuple(map(str, range(n))), b, tuple("abcd"), f, rng.uniform(0.0001, 0.0006, n)
    )
    return p.PortfolioProblem(
        rng.normal(0, 0.001, n),
        risk,
        np.full(n, 1 / n),
        np.full(n, 1 / n),
        constraints=p.Constraints(max_weight=4 / n),
    )


def prepare(name):
    import numpy as np

    if name in ("platform", "paper", "targets"):
        scores = np.random.default_rng(160).normal(size=(32, 5929))
        ok = np.isfinite(scores)
        days = np.arange(32)
        if name == "platform":
            from ashare.platform import runner
            from ashare.platform.backtest import engine

            assert runner.PanelCache and engine.WINDOWS
            return lambda: engine.build_targets(scores, ok, days, 50, len(days))
        if name == "paper":
            from ashare.paper.ops.strategy import target_weights

            symbols = tuple(map(str, range(scores.shape[1])))
            return lambda: target_weights(scores[0], ok[0], 50, symbols)
        from ashare.portfolio import top_equal_targets

        return lambda: top_equal_targets(scores, ok, days, 50)
    from ashare import portfolio as p

    problem = fixture(p)
    solver = p.SolverSession("auto" if name == "fallback" else name)
    if name == "fallback":
        solver.primary = p.SolverSession("clarabel")
        solver.primary.solve = lambda *args: (None, "NumericalError", {})
    return lambda: p.optimize(problem, session=solver)


def checked(out, name):
    if hasattr(out, "diagnostics"):
        assert out.success
        if name == "fallback":
            assert out.diagnostics["fallback_backend"] == "cvxpy_clarabel"
        # 求解器报告的本次耗时随运行而变。其余诊断及返回权重均保留。
        out.diagnostics.pop("solve_time", None)
    return pickle.dumps(out, protocol=5)


def measure(name):
    c, t = time.process_time_ns(), time.perf_counter_ns()
    run = prepare(name)
    ready = time.process_time_ns()
    first = run()
    ms = (time.perf_counter_ns() - t) / 1e6
    end = time.process_time_ns()
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    loaded = "cvxpy" in sys.modules
    h = hashlib.sha256(checked(first, name))
    samples = []
    for _ in range(7):
        start = time.process_time_ns()
        result = run()
        samples.append((time.process_time_ns() - start) / 1e6)
        h.update(checked(result, name))
    return dict(
        name=name,
        ms=ms,
        cpu_ms=(end - c) / 1e6,
        setup_cpu_ms=(ready - c) / 1e6,
        first_cpu_ms=(end - ready) / 1e6,
        warm_cpu_ms=statistics.median(samples),
        rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
        loaded=loaded,
        sha256=h.hexdigest(),
    )


if __name__ == "__main__":
    if sys.argv[1:2] == ["--case"]:
        print(json.dumps(measure(sys.argv[2])))
    else:
        print(
            json.dumps(
                [
                    json.loads(
                        subprocess.check_output(
                            [sys.executable, "-P", __file__, "--case", name]
                        )
                    )
                    for name in (sys.argv[1:] or CASES)
                ]
            )
        )
