"""暂停两名写入者，测量同等数量待写持仓任务的登记时间和内存。"""

import gc
import hashlib
import json
import resource
import sys
import tempfile
import threading
import time
import tracemalloc
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ashare.platform import storage


def measure(count=512):
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        store = storage.Store(folder)
        entered = threading.Barrier(3, timeout=30)
        gate = threading.Event()
        write = storage.write_archive

        def stalled(path, arrays):
            if path.stem.startswith("wait"):
                entered.wait()
                assert gate.wait(60)
            write(path, arrays)

        names = [f"run-{i}" for i in range(2 * count)]
        data = np.arange(64.0)
        data[1:4] = [-0.0, np.inf, np.nan]
        data.flags.writeable = False
        holdings = {"weights": data}
        with patch.object(storage, "write_archive", stalled):
            try:
                for key in ("wait-a", "wait-b"):
                    store._write_holdings_later(key, holdings)
                entered.wait()
                gc.collect()
                cpu, start = time.process_time_ns(), time.perf_counter_ns()
                for i in range(count):
                    store._write_holdings_later(names[i], holdings)
                ms = (time.perf_counter_ns() - start) / 1e6
                cpu_ms = (time.process_time_ns() - cpu) / 1e6
                gc.collect()
                tracemalloc.start()
                try:
                    for i in range(count, 2 * count):
                        store._write_holdings_later(names[i], holdings)
                    live, peak = tracemalloc.get_traced_memory()
                finally:
                    tracemalloc.stop()
                rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                assert len(store._pending) == len(names) + 2
                assert store._pending_bytes == (len(names) + 2) * data.nbytes
            finally:
                gate.set()
                store.close()
        assert store._pending_bytes == 0 and not store._pending
        digest = hashlib.sha256()
        for key in ["wait-a", "wait-b", *names]:
            with np.load(folder / "holdings" / f"{key}.npz", allow_pickle=False) as f:
                x = f["weights"]
                assert x.dtype == data.dtype and x.shape == data.shape
                assert x.tobytes() == data.tobytes()
                digest.update(key.encode())
                digest.update(x)
        return dict(
            name="queued",
            count=count,
            ms=ms,
            cpu_ms=cpu_ms,
            alive_bytes=live,
            peak_bytes=peak,
            rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
            sha256=digest.hexdigest(),
        )


if __name__ == "__main__":
    print(json.dumps([measure()]))
