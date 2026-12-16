"""研究平台正常生命周期和故障后的残留监控线程，使用临时空库。"""

import asyncio
import gc
import hashlib
import json
import os
import resource
import statistics
import sys
import tempfile
import threading
import time
import tracemalloc
import weakref
from pathlib import Path
from unittest.mock import patch

from ashare.platform import app
from ashare.platform.backtest import api


async def serve(service, *, fail=False):
    async with service.router.lifespan_context(service):
        if fail:
            raise RuntimeError("interrupted")
        state = service.state
        with state.store.connect() as db:
            tables = db.execute(
                "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
            )
            return [state.manager.running, [r[0] for r in tables]]


def active():
    return {
        t
        for t in threading.enumerate()
        if t.name in ("platform-results", "platform-backtests")
    }


def attempt(root, phase):
    if phase == "config":
        with patch.dict(os.environ, {"ASHARE_PLATFORM_BACKTEST_MAX_BYTES": "invalid"}):
            app.create_app(root)
    elif phase == "lifespan":
        asyncio.run(serve(app.create_app(root), fail=True))
    else:
        target, attr = {
            "router": (api, "APIRouter"),
            "fastapi": (app, "FastAPI"),
            "late": (app.datastatus, "routes"),
        }[phase]
        with patch.object(target, attr, side_effect=RuntimeError("interrupted")):
            app.create_app(root)


def failures(root):
    managers = weakref.WeakSet()

    def observe(cls):
        init = cls.__init__

        def track(self, *args, **kwargs):
            init(self, *args, **kwargs)
            managers.add(self)

        return patch.object(cls, "__init__", track)

    before = active()
    rejected = 0
    try:
        with observe(app.Manager), observe(api.Backtests):
            gc.collect()
            tracemalloc.start()
            try:
                for _ in range(4):
                    for phase in ("config", "router", "fastapi", "late", "lifespan"):
                        try:
                            attempt(root, phase)
                        except (ValueError, RuntimeError) as exc:
                            assert (
                                "invalid" in str(exc)
                                if phase == "config"
                                else str(exc) == "interrupted"
                            )
                            rejected += 1
                gc.collect()
                retained = tracemalloc.get_traced_memory()[0]
            finally:
                tracemalloc.stop()
            assert rejected == 20
            return dict(
                errors=rejected,
                monitors=len(active() - before),
                retained_bytes=retained,
            )
    finally:
        for manager in list(managers):
            manager.close()
        assert active() == before


def measure(root):
    before = active()

    def run():
        values = asyncio.run(serve(app.create_app(root)))
        assert active() == before
        return values

    expected = run()
    wall, cpu = [], []
    for _ in range(7):
        gc.collect()
        c, t = time.process_time_ns(), time.perf_counter_ns()
        out = run()
        wall.append((time.perf_counter_ns() - t) / 1e6)
        cpu.append((time.process_time_ns() - c) / 1e6)
        assert out == expected
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    gc.collect()
    tracemalloc.start()
    try:
        result = run()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert result == expected
    details = failures(root)
    assert run() == expected
    return dict(
        name="platform",
        ms=statistics.median(wall),
        cpu_ms=statistics.median(cpu),
        peak_bytes=peak,
        rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
        sha256=hashlib.sha256(json.dumps(expected).encode()).hexdigest(),
        **details,
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as root:
        print(json.dumps([measure(Path(root))]))
