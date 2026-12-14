"""只用合成分数及临时试验台账，测指纹、两两相关性与已有因子对照。"""

import gc
import hashlib
import importlib
import json
import tempfile
import time
import tracemalloc
from pathlib import Path
from statistics import median

import numpy as np
import panelops

from ashare.factor import call, field
from ashare.factor.mining.synthetic import market, planted_expression
from test.factor.test_mining_search import Fixed, _run

search = importlib.import_module("ashare.factor.mining.search")


def measure(name, fn, check, repeats=11):
    wall, cpu, hashes = [], [], set()
    for i in range(repeats + 2):
        gc.collect()
        if i > repeats:
            tracemalloc.start()
        before = time.process_time_ns()
        start = time.perf_counter_ns()
        result = fn()
        elapsed = (time.perf_counter_ns() - start) / 1e6
        used = (time.process_time_ns() - before) / 1e6
        if i > repeats:
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
        elif i:
            wall.append(elapsed)
            cpu.append(used)
        hashes.add(hashlib.sha256(check(result)).hexdigest())
        del result
    assert len(hashes) == 1
    return dict(
        name=name,
        ms=median(wall),
        cpu_ms=median(cpu),
        peak_bytes=peak,
        sha256=hashes.pop(),
    )


def primitives():
    rng = np.random.default_rng(43)
    scores = rng.standard_normal((1024, 5929))
    scores[::5, ::4] = np.nan
    universe = rng.random(scores.shape) > 0.1
    rows = np.linspace(0, 1023, 16).astype(int)

    def sampled():
        if hasattr(search, "_fingerprint"):
            return search._fingerprint(scores, rows, universe)
        masked = np.ascontiguousarray(
            np.where(universe & np.isfinite(scores), scores, np.nan)
        )
        return search.fingerprint(masked, rows)

    packed = np.packbits(universe)
    yield measure("identity", lambda: search._obj_digest(packed), str.encode)
    yield measure("existing", sampled, memoryview)
    yield measure("candidate", lambda: search.fingerprint(scores, rows), memoryview)
    fp = sampled()
    other = rng.normal(size=(32, *fp.shape)).astype(np.float16)

    def correlate():
        if hasattr(search, "_correlations"):
            return np.array([v for _, v in search._correlations(fp, enumerate(other))])
        return np.array([search.fingerprint_corr(fp, item) for item in other])

    def independent():
        return np.array(
            [
                search.fingerprint_corr(a, b)
                for a, b in zip(other, other[::-1], strict=True)
            ]
        )

    yield measure("correlation_32", correlate, memoryview)
    yield measure("independent_32", independent, memoryview)


def resume(root):
    panel = market(t=420, n=120, seed=3, strength=0.003)
    expressions = [planted_expression(), field("volume"), call("negate", field("high"))]
    existing = {str(w): call("ts_mean", field("close"), window=w) for w in range(2, 14)}

    def run():
        return _run(
            panel,
            root,
            "synthetic",
            strategy=Fixed(expressions),
            existing=existing,
            screen_t=-100,
            dedup_threshold=1.5,
            threads=1,
        )

    def check(result):
        assert result.summary["cache_hits"] == 3
        assert len(result.summary["existing_correlation"]) == 3
        data = result.to_dict()
        for name in ("seconds", "per_second"):
            data["summary"].pop(name)
        return json.dumps(data, sort_keys=True, default=str).encode()

    run()
    yield measure("cached_search", run, check, repeats=3)


if __name__ == "__main__":
    panelops.set_num_threads(4)
    Path("tmp").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir="tmp") as temp:
        print(json.dumps([*primitives(), *resume(Path(temp))]))
