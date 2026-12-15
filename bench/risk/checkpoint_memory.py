"""合成风险缓存的冷建、增量续算及最新模型读取，含检查点发布。"""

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

CASES = ("cold", "append", "latest", "small")


def build(panel, cache, start, end):
    return list(
        model_series(
            panel,
            cache=cache,
            config=config(),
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
        for a in (model.B, model.F, model.D):
            h.update(
                repr((a.dtype.str, a.shape, a.strides, a.flags.writeable)).encode()
            )
            h.update(a.tobytes())
    for path in sorted(folder.iterdir()):
        h.update(path.name.encode())
        with path.open("rb") as stream:
            h.update(hashlib.file_digest(stream, "sha256").digest())
    return h.hexdigest()


def measure(root, name):
    n = 96 if name == "small" else 5500
    panel = source(16, n)

    def run(cache):
        if name == "latest":
            model, _ = cache.load(cache.entries[11], day=11)
            return [model]
        return build(panel, cache, 12 if name == "append" else 0, 16)

    digests = []
    for mode in ("timed", "traced"):
        path = root / name / mode
        if name in ("latest", "append"):
            shutil.copytree(root / "seed", path)
        with ModelCache(path) as cache:
            gc.collect()
            if mode == "timed":
                c, t = time.process_time_ns(), time.perf_counter_ns()
                models = run(cache)
                ms = (time.perf_counter_ns() - t) / 1e6
                cpu_ms = (time.process_time_ns() - c) / 1e6
                rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            else:
                tracemalloc.start()
                try:
                    models = run(cache)
                    peak = tracemalloc.get_traced_memory()[1]
                finally:
                    tracemalloc.stop()
        digests.append(fingerprint(models, path))
        del models, cache
    assert digests[0] == digests[1]
    return dict(
        name=name,
        symbols=n,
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
            with ModelCache(root / "seed") as cache:
                build(source(16, 5500), cache, 0, 12)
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
