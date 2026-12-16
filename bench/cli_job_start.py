"""CLI 入队后通知或心跳启动失败，检查原异常、队首清理与正常任务开销。"""

import gc
import hashlib
import io
import json
import resource
import statistics
import sys
import tempfile
import threading
import time
import tracemalloc
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ashare.cli import jobs


def options():
    return SimpleNamespace(
        command="sample",
        json=True,
        progress_stream=io.StringIO(),
        foreground=True,
    )


def handle(args):
    return dict(value=[-0.0, 1.25], data="结果")


def attempt(phase, errors):
    args = options()
    stop = threading.Event()
    started = []
    exc = {
        "progress": BrokenPipeError("disconnected"),
        "construct": RuntimeError("construction failed"),
        "start": RuntimeError("start failed"),
        "interrupt": KeyboardInterrupt(),
    }[phase]

    def deny(*a, **kw):
        raise exc

    class Thread(threading.Thread):
        def start(self):
            if phase == "interrupt":
                super().start()
                started.append(self)
            deny()

    if phase == "progress":
        args.progress_stream.write = deny
    impl = SimpleNamespace(
        Thread=deny if phase == "construct" else Thread, Event=lambda: stop
    )
    try:
        with patch.object(jobs, "threading", impl):
            try:
                jobs.execute(args, handle)
            except BaseException as error:
                assert error is exc
                errors.append(type(error).__name__)
        return sum(t.is_alive() for t in started)
    finally:
        stop.set()
        for t in started:
            t.join(5)
            assert not t.is_alive()


def failures():
    errors, live = [], 0
    for _ in range(8):
        for phase in ("progress", "construct", "start", "interrupt"):
            live += attempt(phase, errors)
    assert len(errors) == 32
    with jobs.connect(True) as db:
        jobs._reap(db)
        rows = db.execute(
            "SELECT status,count(*) FROM cli_jobs WHERE status!='complete' GROUP BY status"
        )
        counts = {k: n for k, n in rows}
        first = db.execute(
            "SELECT id FROM cli_jobs WHERE status='queued' ORDER BY created,id LIMIT 1"
        ).fetchone()
    return dict(errors=errors, states=counts, blocked=first is not None, live=live)


def measure():
    seq = iter(range(100))
    uuid = SimpleNamespace(uuid4=lambda: SimpleNamespace(hex=f"{next(seq):032x}"))
    clock = SimpleNamespace(time=lambda: 1000.25, sleep=time.sleep)
    samples = []

    def run(timed):
        args = options()
        c, t = time.process_time_ns(), time.perf_counter_ns()
        out = jobs.execute(args, handle)
        wall = (time.perf_counter_ns() - t) / 1e6
        cpu = (time.process_time_ns() - c) / 1e6
        assert out == handle(args)
        if timed:
            samples.append([args.progress_stream.getvalue(), out])
        return wall, cpu

    with patch.object(jobs, "uuid", uuid), patch.object(jobs, "time", clock):
        run(False)
        gc.collect()
        ms, cpu = zip(*(run(True) for _ in range(21)), strict=True)
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        gc.collect()
        tracemalloc.start()
        try:
            run(False)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        with jobs.connect() as db:
            samples.extend(
                list(row)
                for row in db.execute(
                    "SELECT id,command,status,created,updated,cancel_requested,result,error FROM cli_jobs ORDER BY id"
                )
            )
        digest = hashlib.sha256(
            json.dumps(samples, ensure_ascii=False).encode()
        ).hexdigest()
        details = failures()
    return dict(
        name="cli",
        sha256=digest,
        ms=statistics.median(ms),
        cpu_ms=statistics.median(cpu),
        rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
        peak_bytes=peak,
        **details,
    )


if __name__ == "__main__":
    with (
        tempfile.TemporaryDirectory() as folder,
        patch.object(jobs, "result_root", lambda: Path(folder)),
    ):
        print(json.dumps([measure()]))
