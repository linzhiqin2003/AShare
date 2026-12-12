"""用合成的研究结果测量各视图，工作目录下临时创建并自动清理 SQLite 和 NPZ。"""

import gc
import hashlib
import json
import tempfile
import time
import tracemalloc
import uuid
from itertools import count
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from ashare.platform.analysis import run_variant
from ashare.platform.app import create_app
from ashare.platform.compare import compare
from ashare.platform.config import DEFAULTS
from ashare.platform.language import parse
from ashare.platform.storage import dumps
from bench.platform.synthetic import panel


def measure(name, func, *, repeats=5):
    """时间与 tracemalloc 额外分配分开测，均包含返回对象。"""
    samples = []
    hashes = set()
    for _ in range(repeats):
        start = time.perf_counter_ns()
        result = func()
        samples.append((time.perf_counter_ns() - start) / 1e6)
        hashes.add(hashlib.sha256(dumps(result).encode()).hexdigest())
        del result
    gc.collect()
    tracemalloc.start()
    result = func()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    hashes.add(hashlib.sha256(dumps(result).encode()).hexdigest())
    assert len(hashes) == 1
    return dict(name=name, ms=median(samples), peak_bytes=peak, sha256=hashes.pop())


def run(root):
    app = create_app(root / "results", data_root=root / "synthetic")
    with TestClient(
        app, base_url="http://127.0.0.1", headers={"Accept-Encoding": "identity"}
    ) as client:
        store = app.state.store
        expr = parse("rank(close)", factors={})[0]
        cfg = DEFAULTS | {"weights_portfolio": True, "universe": "ALL"}
        summary, arrays = run_variant(expr.expression, panel(full=True), cfg)
        arrays = {k: v for k, v in arrays.items() if ".holdings." not in k}
        jobs = []
        rng = np.random.default_rng(6602)
        variants = [(expr, cfg | {"decay": i}) for i in range(8)]
        serial = count(1)
        for _ in range(2):
            # 对比响应中含试验 ID，用确定的本地 ID 一并核对响应字节。
            with patch(
                "ashare.platform.storage.uuid.uuid4",
                side_effect=lambda: uuid.UUID(int=next(serial)),
            ):
                job, runs = store.begin("tab", "fixture", variants, {})
            jobs.append((job, runs))
            for r in runs:
                payload = arrays | {
                    "is.pnl.long_short": rng.normal(0, 0.01, len(arrays["is.dates"]))
                }
                assert store.save(r["id"], dict(summary), payload, 1, "synthetic")
        target, test = store.begin(
            "other", "query", [(parse("rank(open)", factors={})[0], DEFAULTS)], {}
        )
        ids = [r["entry"] for r in runs]
        trials = store.job(job)["runs"]
        # 只测读取和计算，指数价格的检索在计时外。
        benchmarks = app.state.benchmarks
        benchmarks.items = [dict(symbol="000001.SH", name="synthetic")]
        daily = {
            str(day): 0.0001
            for part in ("is", "validation")
            for day in arrays[f"{part}.dates"]
        }
        benchmarks.daily = lambda symbol, trade_at: daily

        def relative():
            data = benchmarks.comparison(store, trials)
            return data

        def query():
            return store.correlations(
                test[0]["entry"],
                arrays["is.dates"],
                arrays["is.pnl.long_short"],
                target,
            )

        # 每次使用新运行 ID，排除缓存命中。时间包含 TestClient 请求、响应和解码。
        fresh = iter(r["id"] for _, batch in jobs for r in batch)

        def views():
            key = next(fresh)
            # 采用同一份输入的视图。多空收益因试验而异，单独与完整读取逐字节比较。
            result = []
            for view in ("ic", "subs", "groups", "long"):
                response = client.get(f"/api/runs/{key}/series?view={view}")
                response.raise_for_status()
                result.append(response.text)
            return result

        def finish():
            key, _ = jobs.pop(0)
            store.finish(key, "complete", 1)
            return [r["summary"] for r in store.job(key)["runs"]]

        return [
            measure("views", views),
            measure("benchmark", relative),
            measure("compare", lambda: compare(store, ids)),
            measure("matrix", lambda: store.correlation_matrix(ids)),
            measure("correlations", query),
            measure("finish", finish, repeats=1),
        ]


if __name__ == "__main__":
    Path("tmp").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir="tmp") as tmp:
        print(json.dumps(run(Path(tmp).resolve())))
