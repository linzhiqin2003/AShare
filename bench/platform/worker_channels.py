"""真实 spawn 队列的正常往返和取消回收。每个场景在独立父进程内执行。"""

import gc
import hashlib
import json
import multiprocessing as mp
import os
import resource
import signal
import subprocess
import sys
import threading
import time
import tracemalloc
from pathlib import Path

from ashare.platform.workers import start_worker

CASES = {
    "short": (1, 512, 256),
    "large": (1, 32, 524288),
    "cancel": (8, 0, 4 << 20),
    "cancel-warm": (8, -1, 4 << 20),
}


def _worker(incoming, outgoing, count):
    if count < 0:
        assert incoming.get(timeout=20) == "warm"
    outgoing.put("ready")
    if count <= 0:
        threading.Event().wait(60)
        return
    while (message := incoming.get()) is not None:
        outgoing.put(message)


def _run(ctx, count, body, digest):
    process, incoming, outgoing = start_worker(ctx, _worker, count)
    try:
        if count < 0:
            incoming.put("warm")
        assert outgoing.get(timeout=20) == "ready"
        if count > 0:
            for i in range(count):
                incoming.put((i, body))
                seq, data = outgoing.get(timeout=20)
                assert (seq, data) == (i, body)
                digest.update(seq.to_bytes(4, "little"))
                digest.update(data)
            incoming.put(None)
        else:
            # 工作进程不读取请求，模拟发出大任务后立刻取消。
            incoming.put(body)
            process.terminate()
        process.join(10)
        assert process.exitcode == (0 if count > 0 else -signal.SIGTERM)
        digest.update(
            b"done" if count > 0 else b"cancelled" if count == 0 else b"warm-cancelled"
        )
    finally:
        if process.is_alive():
            process.kill()
            process.join(10)
        for q in (incoming, outgoing):
            q.cancel_join_thread()
            q.close()
        process.close()


def _feeders():
    return [t for t in threading.enumerate() if t.name == "QueueFeederThread"]


def _settle():
    end = time.monotonic() + 0.5
    for thread in _feeders():
        thread.join(timeout=max(0, end - time.monotonic()))
    gc.collect()


def _measure(name, trace):
    ctx = mp.get_context("spawn")
    rounds, count, size = CASES[name]
    body = b"m" * size
    _run(ctx, 1, b"warm", hashlib.sha256())
    _settle()
    assert not _feeders()
    fds = len(os.listdir("/dev/fd"))
    digest = hashlib.sha256()
    if trace:
        tracemalloc.start()
    cpu, wall = time.process_time_ns(), time.perf_counter_ns()
    for _ in range(rounds):
        _run(ctx, count, body, digest)
    ms = (time.perf_counter_ns() - wall) / 1e6
    used = (time.process_time_ns() - cpu) / 1e6
    _settle()
    if trace:
        retained, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        return {"retained": retained, "peak_bytes": peak, "sha256": digest.hexdigest()}
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(
        name=name,
        ms=ms,
        cpu_ms=used,
        senders=len(_feeders()),
        descriptors=len(os.listdir("/dev/fd")) - fds,
        rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
        sha256=digest.hexdigest(),
    )


def _case(name):
    cmd = [sys.executable, "-P", str(Path(__file__)), name]
    result = json.loads(subprocess.check_output(cmd))
    memory = json.loads(subprocess.check_output([*cmd, "trace"]))
    assert result["sha256"] == memory["sha256"]
    return result | memory


if __name__ == "__main__":
    if len(sys.argv) > 1:
        print(json.dumps(_measure(sys.argv[1], len(sys.argv) > 2)))
    else:
        print(json.dumps([_case(name) for name in CASES]))
