"""真实线程/进程计算，接收端只记弱引用和字节指纹，不缓存输出。"""

import argparse
import gc
import hashlib
import json
import os
import subprocess
import weakref
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from ashare.platform import runner
from ashare.platform.config import expand_settings
from bench.platform.synthetic import panel, write_panel

root = Path.cwd() / "tmp"
refs = []
timings = []
digests = {}
cache = []


def alive():
    gc.collect()
    return [
        sum(ref() is not None for ref, _ in refs),
        sum(n for ref, n in refs if ref() is not None),
    ]


def diag():
    seen = set()

    def size(o):
        if id(o) in seen:
            return 0
        seen.add(id(o))
        if isinstance(o, np.ndarray):
            return o.nbytes
        if isinstance(o, dict):
            return sum(size(v) for v in o.values())
        if isinstance(o, (list, tuple)):
            return sum(size(v) for v in o)
        return 0

    return size(cache[0]().diagnostics)


class Out:
    def put(self, m):
        job, kind, data = m
        if kind == "complete":
            timings.append((data["elapsed"], data["rss"]))
        if kind == "failed":
            raise RuntimeError(data["message"])
        if kind != "result":
            return
        h = hashlib.sha256()
        for key, arr in sorted(data["arrays"].items()):
            if isinstance(arr, np.ndarray):
                h.update(str((key, arr.shape, arr.dtype)).encode())
                h.update(arr.tobytes())
                refs.append((weakref.ref(arr), arr.nbytes))
        digests[data["run"]] = h.hexdigest()


class In:
    def __init__(self, mode):
        self.mode = mode
        self.count = 0

    def get(self):
        self.count += 1
        if self.count == 1:
            settings = expand_settings(
                dict(
                    universe=["ALL", "TOP1800"],
                    trade_at=["open", "close"],
                    n_groups=[5, 10],
                )
            )
            runs = [
                dict(id=str(i), source="rank(close)", settings=cfg)
                for i, cfg in enumerate(settings)
            ]
            return ("synthetic", runs, 2 if self.mode == "processes" else 0, 2)
        self.stats = dict(
            elapsed=timings[-1][0],
            peak_rss=timings[-1][1],
            mode=self.mode,
            runs=len(digests),
            array_count=len(refs),
            logical_size=sum(n for _, n in refs),
            idle_live=alive(),
            diagnostic_bytes=diag(),
            idle_rss_kib=int(
                subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())])
            ),
            outputs=hashlib.sha256(
                json.dumps(digests, sort_keys=True).encode()
            ).hexdigest(),
        )
        return None


def measure(mode, d):
    refs.clear()
    cache.clear()
    digests.clear()
    incoming = In(mode)
    original = runner.PanelCache

    def observe(*a):
        c = original(*a)
        cache.append(weakref.ref(c))
        return c

    with (
        patch.object(runner.os, "setsid", lambda: None),
        patch.object(runner, "configure_logging", lambda _: None),
        patch.object(runner, "PanelCache", observe),
    ):
        runner.worker_main(incoming, Out(), d / "synthetic", d / "results", 2, mode)
    print(json.dumps(incoming.stats | dict(after_exit=alive())), flush=True)
    assert len(digests) == 8


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--columns", type=int, default=240)
    args = parser.parse_args()
    root.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=root) as folder:
        d = Path(folder)
        src = write_panel(d / "synthetic", panel(n=args.columns))
        print(json.dumps(dict(shape=src["close"].shape)), flush=True)
        for mode in ("threads", "processes"):
            measure(mode, d)
