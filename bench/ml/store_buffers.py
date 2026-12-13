"""使用合成数据和临时目录，比较特征索引、列、增量与元数据的原始字节。"""

import argparse
import gc
import hashlib
import json
import tempfile
import time
import tracemalloc
from pathlib import Path
from statistics import median

import numpy as np
import panelops

from ashare.factor import field
from ashare.ml import store
from test.ml.synthetic import SynthPanel


def arrays(items):
    h = hashlib.sha256()
    for value in items:
        h.update(str((value.shape, value.dtype.str)).encode())
        h.update(value)
    return h.hexdigest()


def store_digest(result):
    h = hashlib.sha256()
    h.update(arrays([result.day_ptr, result.rows, result.cols]).encode())
    h.update(arrays(result.column(key) for key in result.names).encode())
    h.update(json.dumps(result.digests, sort_keys=True).encode())
    if result.path:
        for path in sorted(result.path.iterdir()):
            if path.name == "lock":
                continue
            h.update(path.name.encode())
            with path.open("rb") as f:
                while data := f.read(1 << 20):
                    h.update(data)
    return h.hexdigest()


def measure(name, run, digest, prepare=lambda: None, repeats=5):
    times = []
    hashes = set()
    for i in range(repeats + 2):
        arg = prepare()
        gc.collect()
        if i > repeats:
            tracemalloc.start()
        cpu = time.process_time_ns()
        start = time.perf_counter_ns()
        result = run(arg)
        ms = (time.perf_counter_ns() - start) / 1e6
        cpu_ms = (time.process_time_ns() - cpu) / 1e6
        if i > repeats:
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
        elif i:
            times.append((ms, cpu_ms))
        hashes.add(digest(result))
        del result
    assert len(hashes) == 1
    return dict(
        name=name,
        ms=median(t[0] for t in times),
        cpu_ms=median(t[1] for t in times),
        peak_bytes=peak,
        sha256=hashes.pop(),
    )


def run(root):
    rng = np.random.default_rng(618)
    t, n = 1024, 2048
    x = rng.standard_normal((t, n))
    u = rng.random(x.shape)
    for prob in (0.01, 0.25, 0.95):
        mask = u < prob
        yield measure(
            f"index_{int(prob * 100)}",
            lambda _, mask=mask: store._positions(mask),
            arrays,
        )
    yield measure(
        "digest", lambda _: store.feature_digest(x), lambda s: s.split(":")[1]
    )

    def source(days):
        return SynthPanel({"x": x[:days]}, range(days), range(n), version=f"v{days}")

    all_days, prefix = source(t), source(t - 32)
    universe = u < 0.82
    opts = dict(incremental=True, universe_id="test")
    features = {"x": field("x"), "avg": field("x") * 0.5}
    pre = store.Preprocess(winsor=None)
    count = 0

    def fresh():
        nonlocal count
        count += 1
        return root / str(count)

    def head():
        path = fresh()
        store.build(features, prefix, universe[:-32], pre, root=path, **opts)
        return path

    def build(path):
        return store.build(features, all_days, universe, pre, root=path, **opts)

    yield measure(
        "memory",
        lambda _: store.build(features, all_days, universe, pre, memory=True),
        store_digest,
    )
    yield measure("new", build, store_digest, fresh, repeats=3)
    yield measure("warm", build, store_digest, lambda: root / "warm")
    yield measure("append_32", build, store_digest, head, repeats=3)


def compare_primitives():
    """短操作在同一进程内交替，排除进程切换时核心类型与机器负载的影响。"""

    def old_positions(mask):
        ptr = np.zeros(len(mask) + 1, dtype=np.int64)
        np.cumsum(mask.sum(axis=1), out=ptr[1:])
        i, j = np.nonzero(mask)
        return ptr, i.astype(np.int32), j.astype(np.int32)

    def old_digest(values):
        a = np.ascontiguousarray(values, dtype=np.float64)
        return "array:" + store._sha(a.shape, hashlib.sha256(a.tobytes()).hexdigest())

    rng = np.random.default_rng(618)
    x = rng.standard_normal((1024, 2048))
    u = rng.random(x.shape)
    masks = [u < p for p in (0.01, 0.25, 0.95)]
    for i in range(9):
        outputs = {"A": [], "B": []}
        for case in ("index_1", "index_25", "index_95", "digest"):
            for side in "AB" if i % 2 == 0 else "BA":
                if case == "digest":
                    fn = old_digest if side == "A" else store.feature_digest
                    result = measure(case, fn, lambda s: s.split(":")[1], lambda: x)
                else:
                    pos = old_positions if side == "A" else store._positions
                    mask = masks[len(outputs[side])]
                    result = measure(case, pos, arrays, lambda mask=mask: mask)
                outputs[side].append(result)
        for side in "AB" if i % 2 == 0 else "BA":
            print(json.dumps(dict(pair=i + 1, version=side, results=outputs[side])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--primitives", action="store_true")
    args = parser.parse_args()
    panelops.set_num_threads(4)
    if args.primitives:
        compare_primitives()
    else:
        Path("tmp").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir="tmp") as temp:
            print(json.dumps(list(run(Path(temp)))))
