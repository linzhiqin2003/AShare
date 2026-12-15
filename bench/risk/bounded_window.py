"""按实际天数保存残差时，比较首次计算、命中、续算和长序列控制组。"""

import gc
import hashlib
import json
import resource
import shutil
import subprocess
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path

from ashare.risk.cache import ModelCache
from ashare.risk.series import model_series
from test.risk.test_risk_review import config
from test.risk.test_series import source

# 证券数、历史窗口、输出首日、结束日（不含）、已有缓存天数。
CASES = {
    "short": (5500, 1008, 15, 16, 0),
    "hit": (5500, 1008, 15, 16, 16),
    "append": (5500, 1008, 16, 20, 16),
    "sliding": (2048, 20, 24, 27, 24),
    "ring": (256, 20, 0, 64, 0),
}


def compute(panel, history, start, end, cache=None):
    return list(
        model_series(
            panel,
            config=config(history=history),
            cache=cache,
            start=start,
            end=end,
            batch_size=8,
            threads=1,
        )
    )


def fingerprint(models, folder):
    h = hashlib.sha256()
    for model in models:
        h.update(
            json.dumps(
                [model.date, model.symbols, model.factors, model.metadata],
                sort_keys=True,
            ).encode()
        )
        for value in (model.B, model.F, model.D):
            h.update(repr((value.dtype.str, value.shape, value.strides)).encode())
            h.update(value.tobytes())
    if folder.exists():
        for path in sorted(folder.iterdir()):
            h.update(path.name.encode())
            with path.open("rb") as stream:
                h.update(hashlib.file_digest(stream, "sha256").digest())
    return h.hexdigest()


def seed(root):
    for name in ("append", "sliding"):
        n, history, _, end, stop = CASES[name]
        with ModelCache(root / f"seed-{stop}") as cache:
            compute(source(end, n), history, stop - 1, stop, cache)


def measure(root, name):
    n, history, start, end, stop = CASES[name]
    panel = source(max(end, 20), n)
    digests = []
    for mode in ("timed", "traced"):
        folder = root / name / mode
        cache = None
        if stop:
            shutil.copytree(root / f"seed-{stop}", folder)
            cache = ModelCache(folder)
        gc.collect()
        try:
            if mode == "timed":
                c, t = time.process_time_ns(), time.perf_counter_ns()
                models = compute(panel, history, start, end, cache)
                ms = (time.perf_counter_ns() - t) / 1e6
                cpu_ms = (time.process_time_ns() - c) / 1e6
                rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            else:
                tracemalloc.start()
                try:
                    models = compute(panel, history, start, end, cache)
                    peak = tracemalloc.get_traced_memory()[1]
                finally:
                    tracemalloc.stop()
        finally:
            if cache is not None:
                cache.close()
        assert len(models) == end - start
        digests.append(fingerprint(models, folder))
        del models, cache
    assert digests[0] == digests[1]
    return dict(
        name=name,
        symbols=n,
        history=history,
        start=start,
        end=end,
        cached=stop,
        ms=ms,
        cpu_ms=cpu_ms,
        peak_bytes=peak,
        rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
        sha256=digests[0],
    )


if __name__ == "__main__":
    if len(sys.argv) == 3:
        root = Path(sys.argv[1])
        if sys.argv[2] == "seed":
            seed(root)
        else:
            print(json.dumps(measure(root, sys.argv[2])))
    else:
        Path("tmp").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir="tmp") as folder:
            command = [sys.executable, "-P", __file__, folder]
            subprocess.run([*command, "seed"], check=True)
            print(
                json.dumps(
                    [
                        json.loads(subprocess.check_output([*command, name]))
                        for name in CASES
                    ]
                )
            )
