"""后台持仓写入的启动失败、预算恢复和正常吞吐。在临时目录内使用合成数据。"""

import gc
import hashlib
import json
import resource
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import tracemalloc
import weakref
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ashare.platform.storage import Store


def rejected_writes(folder, count):
    store = Store(folder)
    start = threading.Thread.start
    refs = []
    errors = []

    def reject(thread):
        if thread.name.startswith("holdings"):
            raise RuntimeError("injected startup failure")
        return start(thread)

    try:
        with patch.object(threading.Thread, "start", reject):
            for i in range(count):
                values = np.full(131072, float(i))
                refs.append(weakref.ref(values))
                try:
                    store._write_holdings_later(f"failed-{i}", {"weights": values})
                except RuntimeError as exc:
                    errors.append(str(exc))
                del values
        assert errors == ["injected startup failure"] * count
        gc.collect()
        retained = sum(ref() is not None for ref in refs)
        store._writer.submit(lambda: None).result(timeout=60)
    finally:
        store.close()
    return dict(
        rejected=len(errors),
        late=len(list((folder / "holdings").glob("failed-*.npz"))),
        retained_bytes=retained << 20,
        pending_bytes=store._pending_bytes,
    )


CASES = {"small": (32, 16), "daily": (65536, 4), "wide": (262144, 3)}


def measure(name):
    n, count = CASES[name]
    rng = np.random.default_rng(146)
    arrays = {
        "dates": np.arange(n, dtype="i4"),
        "weights": rng.normal(size=n),
        "columns": rng.integers(0, 5500, size=n, dtype="i4"),
    }
    arrays["weights"][::53] = np.nan
    arrays["weights"][1::53] = -0.0
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        store = Store(folder)
        ids = [f"normal-{i}" for i in range(count)]

        def save():
            for key in ids:
                store._write_holdings_later(key, arrays)
            assert store.wait_holdings(timeout=60)
            assert not store._pending and store._pending_bytes == 0

        def check():
            h = hashlib.sha256()
            for key in ids:
                with np.load(
                    folder / "holdings" / f"{key}.npz", allow_pickle=False
                ) as f:
                    assert f.files == list(arrays)
                    for k, expected in arrays.items():
                        x = f[k]
                        assert x.dtype == expected.dtype and x.shape == expected.shape
                        assert x.tobytes() == expected.tobytes()
                        h.update(x)
            return h.hexdigest()

        wall, cpu = [], []
        try:
            save()
            ref = check()
            for _ in range(7):
                c, t = time.process_time_ns(), time.perf_counter_ns()
                save()
                wall.append((time.perf_counter_ns() - t) / 1e6)
                cpu.append((time.process_time_ns() - c) / 1e6)
                assert check() == ref
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            gc.collect()
            tracemalloc.start()
            try:
                save()
                peak = tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()
            assert check() == ref
        finally:
            store.close()
        faults = rejected_writes(folder / "fault", 24) if name == "small" else {}
        return dict(
            name=name,
            entries=n,
            writes=count,
            ms=statistics.median(wall),
            cpu_ms=statistics.median(cpu),
            rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
            peak_bytes=peak,
            sha256=ref,
            **faults,
        )


if __name__ == "__main__":
    if len(sys.argv) == 1:
        output = [
            json.loads(subprocess.check_output([sys.executable, "-P", __file__, name]))
            for name in CASES
        ]
    else:
        output = measure(sys.argv[1])
    print(json.dumps(output))
