"""对比原始库修订写入。不触碰真实数据，保留 SQLite 同步与内容寻址落盘。"""

import gc
import hashlib
import json
import resource
import subprocess
import sys
import tempfile
import time
import tracemalloc
from contextlib import closing
from pathlib import Path

from ashare.data.crypto.storage import RawStore, digest, encoded

# 额外键、待写次数、预热清单、复用逻辑键、写后是否冻结全库。
CASES = {
    "new": (0, 24, False, False, False),
    "replace": (32, 24, True, True, False),
    "cold-12k": (12000, 1, False, True, False),
    "append-12k": (12000, 24, False, False, False),
    "freeze-12k": (12000, 1, False, True, True),
}


def _prepare(root, n):
    with closing(RawStore(root)) as store:
        ref = store.put("sample", b"old", source="archive")
        db = store.manifest.db
        with db:
            body = json.dumps(ref, ensure_ascii=False)
            db.executemany(
                "INSERT INTO partitions VALUES (?, ?)",
                ((f"key{i}", body) for i in range(n)),
            )


def _run(root, name, trace):
    extra, count, warm, same, freeze = CASES[name]
    _prepare(root, extra)
    inputs = [
        ("sample" if same else f"new{i}", str(i).encode().ljust(16384, b"x"))
        for i in range(count)
    ]
    with closing(RawStore(root)) as store:
        if warm:
            store.manifest.read()
        gc.collect()
        if trace:
            tracemalloc.start()
        cpu, start = time.process_time_ns(), time.perf_counter_ns()
        for k, payload in inputs:
            entry = store.put(k, payload, source="archive")
        version = store.freeze() if freeze else None
        ms = (time.perf_counter_ns() - start) / 1e6
        cpu_ms = (time.process_time_ns() - cpu) / 1e6
        if trace:
            peak = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
            return peak
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform != "darwin":
            rss *= 1024
        assert len(entry["revisions"]) == (count + 1 if same else 1)
        for k, payload in inputs:
            assert store.get(k, sha=digest(payload)) == payload
        h = hashlib.sha256(encoded([name, version, entry, list(store.manifest.read())]))
        for key, body in store.manifest.db.execute(
            "SELECT key, body FROM partitions ORDER BY rowid"
        ):
            h.update(encoded([key, body]))
        return dict(
            name=name, ms=ms, cpu_ms=cpu_ms, rss_bytes=rss, sha256=h.hexdigest()
        )


if __name__ == "__main__":
    if len(sys.argv) == 2:
        Path("tmp").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir="tmp") as path:
            result = _run(Path(path) / "timed", sys.argv[1], False)
            result["peak_bytes"] = _run(Path(path) / "traced", sys.argv[1], True)
            print(json.dumps(result))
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
