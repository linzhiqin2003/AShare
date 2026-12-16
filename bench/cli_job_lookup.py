"""单条任务详情和取消请求的成本，使用独立临时库。"""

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
from types import SimpleNamespace
from unittest.mock import patch

from ashare.cli import jobs
from ashare.cli.core import CLIError

CASES = {
    "one": (1, 31),
    "short": (128, 21),
    "medium": (5000, 9),
    "cancel": (5000, 9),
    "missing": (5000, 9),
    "ties": (100005, 3),
}


def build(count):
    with jobs.connect(True) as db:
        db.executemany(
            "INSERT INTO cli_jobs (id,command,status,created,updated,pid,result) "
            "VALUES (?, 'alpha run', 'complete', ?, ?, 7, ?)",
            (
                (f"{i:032x}", i // 7, i, '{"values":[1.125,-0.0,null],"tag":"示例"}')
                for i in range(count)
            ),
        )
        db.execute(
            "UPDATE cli_jobs SET status='queued', result=NULL WHERE id=?",
            (f"{count - 1:032x}",),
        )


def measure(name):
    count, reps = CASES[name]
    build(count)
    args = SimpleNamespace(job=f"{count - 1:032x}")
    if name == "missing":
        args.job = "absent"
    elif name == "ties":
        args.job = f"{1:032x}"
    elif count > 1 and name != "cancel":
        args.job = f"{count // 3:032x}"

    def run():
        if name == "cancel":
            return jobs.cancel(args)
        try:
            return jobs.show(args)
        except CLIError as error:
            assert name == "missing"
            return [type(error).__name__, str(error), error.category]

    expected = run()
    if name == "cancel":
        assert expected["cancel_requested"]
    elif name != "missing":
        assert expected["id"] == args.job
    gc.collect()
    wall, cpu = [], []
    for _ in range(reps):
        c, t = time.process_time_ns(), time.perf_counter_ns()
        value = run()
        wall.append((time.perf_counter_ns() - t) / 1e6)
        cpu.append((time.process_time_ns() - c) / 1e6)
        assert value == expected
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    gc.collect()
    tracemalloc.start()
    try:
        value = run()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert value == expected
    return dict(
        name=name,
        count=count,
        reps=reps,
        sha256=hashlib.sha256(
            json.dumps(expected, ensure_ascii=False, allow_nan=False).encode()
        ).hexdigest(),
        ms=statistics.median(wall),
        cpu_ms=statistics.median(cpu),
        peak_bytes=peak,
        rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
    )


if __name__ == "__main__":
    if len(sys.argv) == 2:
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(jobs, "result_root", lambda: Path(folder)),
        ):
            result = measure(sys.argv[1])
    else:
        result = [
            json.loads(subprocess.check_output([sys.executable, "-P", __file__, key]))
            for key in CASES
        ]
    print(json.dumps(result))
