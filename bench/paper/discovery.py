"""独立进程中测量内置与合成发行包的插件发现。不会安装任何包。"""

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

from ashare.broker import discover, list_plugins

CASES = {
    "installed": (0, 0, 7),
    "other": (1024, 0, 7),
    "hooks": (128, 64, 7),
    "other_16k": (16384, 0, 3),
    "dense": (0, 512, 3),
}


def fixture(directory, others, hooks):
    if others + hooks:
        info = directory / "fake_paper_registry-1.0.dist-info"
        info.mkdir()
        (info / "METADATA").write_text(
            "Metadata-Version: 2.1\nName: fake-paper-registry\nVersion: 1.0\n"
        )
        ep = ["[unrelated]"]
        ep.extend(f"not_loaded_{i} = unused:factory" for i in range(others))
        ep.append("[ashare.hooks]")
        ep.extend(f"extra_{i} = ashare.broker:BaseHook" for i in range(hooks))
        (info / "entry_points.txt").write_text("\n".join(ep) + "\n")


def digest():
    body = json.dumps(list_plugins(), ensure_ascii=False, indent=2)
    return hashlib.sha256(body.encode()).hexdigest()


def measure(name):
    others, hooks, repeats = CASES[name]
    with tempfile.TemporaryDirectory() as temp:
        fixture(Path(temp), others, hooks)
        sys.path.insert(0, temp)
        try:
            first = discover(refresh=True)
            assert all(f"extra_{i}" in first.hooks for i in range(hooks))
            expected = digest()
            del first
            cpu, wall = [], []
            for _ in range(repeats):
                gc.collect()
                c, t = time.process_time_ns(), time.perf_counter_ns()
                discover(refresh=True)
                wall.append((time.perf_counter_ns() - t) / 1e6)
                cpu.append((time.process_time_ns() - c) / 1e6)
                assert digest() == expected
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            gc.collect()
            tracemalloc.start()
            try:
                discover(refresh=True)
                peak = tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()
            assert digest() == expected
        finally:
            sys.path.pop(0)
    return dict(
        name=name,
        ms=statistics.median(wall),
        cpu_ms=statistics.median(cpu),
        rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
        peak_bytes=peak,
        sha256=expected,
    )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        print(json.dumps(measure(sys.argv[1])))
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
