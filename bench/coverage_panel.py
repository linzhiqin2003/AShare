"""统计同一版本的全部字段，核对按原顺序写出的 JSON 内容。"""

import gc
import hashlib
import json
import resource
import statistics
import subprocess
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path

import numpy as np

from ashare.platform.datastatus import DataStatus

# 行、列、字段。最后两个样本分别检查无上市掩码和单字段面板。
FLOAT = ("open", "close", "low", "high", "volume", "amount")
OTHER = (
    "is_listed",
    "is_st",
    "listing_age",
    "industry",
    "industry_source",
    "action_source",
)
CASES = {
    "mixed": (1536, 2048, FLOAT + OTHER),
    "codes": (768, 2048, OTHER),
    "tiny": (16, 8, ("close", "is_listed", "industry")),
    "unlisted": (257, 191, FLOAT + OTHER),
    "prices": (768, 2048, FLOAT),
    "single": (256, 63, ("close",)),
}


def build(root, name):
    t, n, fields = CASES[name]
    panel = root / "cn" / "panel" / "v1"
    panel.mkdir(parents=True)
    rng = np.random.default_rng(148)
    date = np.arange(t) + np.datetime64("2014-03-12")
    meta = {
        "fields": {k: {"unit": "test"} for k in fields},
        "dates": [str(d).replace("-", "") for d in date],
    }
    (panel / "metadata.json").write_text(json.dumps(meta))
    (panel.parent / "current.json").write_text(json.dumps({"version": "v1"}))
    for k in fields:
        if k in FLOAT:
            a = rng.normal(size=(t, n))
            a[::3, ::5] = np.nan
            a[::7, 2::17] = np.inf
        elif k in ("is_listed", "is_st"):
            a = rng.random((t, n)) > 0.3
            a[::13] = False
            if k == "is_listed" and name == "unlisted":
                a.fill(False)
        else:
            a = rng.integers(0, 19, size=(t, n), dtype=np.int16)
        np.save(panel / f"{k}.npy", a)
        del a


def measure(name, root):
    real = name == "market"
    if not real:
        build(root, name)
    version, folder = DataStatus(root)._current("panel")
    meta = json.loads((folder / "metadata.json").read_text())
    names = [k for k in meta["fields"] if (folder / f"{k}.npy").exists()]
    shape = np.load(folder / f"{names[0]}.npy", mmap_mode="r").shape
    assert shape[0] == len(meta["dates"]) and len(names) > 0
    wall, cpu, hashes = [], [], set()

    def check(result):
        key, value = result
        assert key == version and value is not None
        assert len(value["fields"]) == len(names)
        hashes.add(
            hashlib.sha256(json.dumps(value, ensure_ascii=False).encode()).hexdigest()
        )

    for _ in range(1 if real else 5):
        status = DataStatus(root)
        gc.collect()
        c, t = time.process_time_ns(), time.perf_counter_ns()
        result = status.stats(wait=True)
        wall.append((time.perf_counter_ns() - t) / 1e6)
        cpu.append((time.process_time_ns() - c) / 1e6)
        check(result)
        assert status.stats()[1] is result[1]
        del result, status
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    extra = {}
    if not real:
        gc.collect()
        tracemalloc.start()
        try:
            result = DataStatus(root).stats(wait=True)
            extra["peak_bytes"] = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        check(result)
    assert len(hashes) == 1 and DataStatus(root).panel_version() == version
    return dict(
        name=name,
        shape=shape,
        fields=len(names),
        ms=statistics.median(wall),
        cpu_ms=statistics.median(cpu),
        rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
        sha256=hashes.pop(),
        **extra,
    )


if __name__ == "__main__":
    if len(sys.argv) == 1:
        output = [
            json.loads(subprocess.check_output([sys.executable, "-P", __file__, name]))
            for name in CASES
        ]
    elif sys.argv[1] == "--root":
        output = [measure("market", Path(sys.argv[2]))]
    else:
        with tempfile.TemporaryDirectory() as tmp:
            output = measure(sys.argv[1], Path(tmp))
    print(json.dumps(output))
