"""合成面板选列，分别测量公开入口的耗时、进程峰值和 Python 分配峰值。"""

import datetime as dt
import gc
import hashlib
import json
import os
import resource
import subprocess
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path

import numpy as np

from ashare.data.fund_reader import FundData
from ashare.data.overseas_reader import OverseasData
from ashare.data.reader import Data

CASES = {
    "stock": ("cn", 2048, 2048, False),
    "stock_sorted": ("cn", 2048, 1024, True),
    "overseas": ("hk", 2048, 2048, False),
    "fund": ("fund", 2048, 2048, False),
    "threshold": ("cn", 1024, 512, True),
    "narrow": ("cn", 2048, 4, False),
    "fund_narrow": ("fund", 2048, 4, False),
    "fund_mapped": ("fund", 2048, None, False),
}


def setup(root):
    shape = (2048, 4096)
    symbols = [f"{i:06}" for i in range(shape[1])]
    dates = [
        (dt.date(2000, 1, 1) + dt.timedelta(days=i)).strftime("%Y%m%d")
        for i in range(shape[0])
    ]
    meta = dict(
        version="v1", shape=shape, symbols=symbols, dates=dates, fields={"close": {}}
    )
    raw = np.random.default_rng(126).integers(2**64, size=shape, dtype="u8")
    np.save(root / "input.npy", raw.view("f8"))
    for folder in ("cn/panel", "hk/panel_all", "cn/fund_panel/fund"):
        path = root / folder / "v1"
        path.mkdir(parents=True)
        os.link(root / "input.npy", path / "close.npy")
        (path / "metadata.json").write_text(json.dumps(meta))
        (path.parent / "current.json").write_text(json.dumps(dict(version="v1")))
    return meta


def fingerprint(panel):
    digest = hashlib.sha256(panel.version.encode())
    for arr in (panel.symbols, panel.dates, panel["close"]):
        spec = (
            type(arr).__name__,
            arr.shape,
            arr.dtype.str,
            arr.strides,
            arr.flags.owndata,
        )
        assert not arr.flags.writeable and arr.flags.c_contiguous
        digest.update(repr(spec).encode())
        digest.update(memoryview(arr).cast("B"))
    if panel._temporary is not None:
        with Path(panel["close"].filename).open("rb") as stream:
            digest.update(hashlib.file_digest(stream, "sha256").digest())
    return digest.hexdigest()


def measure(root, name):
    market, n, width, ordered = CASES[name]
    if market == "cn":
        read = Data(root).panel
    elif market == "hk":
        read = OverseasData(root).panel
    else:
        funds = FundData(root / "cn")

        def read(*args, **kwargs):
            return funds.panel("fund", *args, **kwargs)

    meta = json.loads((root / "cn/panel/v1/metadata.json").read_text())
    selected = None
    if width is not None:
        idx = np.random.default_rng(126).choice(
            len(meta["symbols"]), width, replace=False
        )
        if ordered:
            idx.sort()
        selected = [meta["symbols"][i] for i in idx]
    end = meta["dates"][n - 1]
    gc.collect()
    cpu, start = time.process_time_ns(), time.perf_counter_ns()
    panel = read("close", end=end, symbols=selected)
    elapsed = (time.perf_counter_ns() - start) / 1e6
    cpu_ms = (time.process_time_ns() - cpu) / 1e6
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    digest = fingerprint(panel)
    assert panel.shape == (n, width or len(meta["symbols"]))
    del panel
    gc.collect()
    tracemalloc.start()
    try:
        traced = read("close", end=end, symbols=selected)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert fingerprint(traced) == digest
    return dict(
        name=name,
        rows=n,
        columns=width,
        ms=elapsed,
        cpu_ms=cpu_ms,
        peak_bytes=peak,
        rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
        sha256=digest,
    )


if __name__ == "__main__":
    if len(sys.argv) == 3:
        print(json.dumps(measure(Path(sys.argv[1]), sys.argv[2])))
    else:
        Path("tmp").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir="tmp") as folder:
            root = Path(folder).resolve()
            setup(root)
            env = {**os.environ, "TMPDIR": str(root)}
            print(
                json.dumps(
                    [
                        json.loads(
                            subprocess.check_output(
                                [sys.executable, "-P", __file__, str(root), name],
                                env=env,
                            )
                        )
                        for name in CASES
                    ]
                )
            )
