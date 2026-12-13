"""调度器使用真 SQLite，替换进程边界以精确控制写失败次数。"""

import queue
import sqlite3
import time

import pytest

from ashare.platform.backtest.jobs import Backtests
from ashare.platform.runner import Manager
from ashare.platform.storage import Store


class _Queue(queue.Queue):
    def close(self):
        self.closed = True

    def cancel_join_thread(self):
        pass


class _Context:
    def __init__(self, fail_start=False):
        self.fail_start = fail_start
        self.queues = []

    def Queue(self):
        q = _Queue()
        self.queues.append(q)
        return q

    def Process(self, **kwargs):
        return self

    def start(self):
        if self.fail_start:
            self.fail_start = False
            raise OSError("injected spawn failure")

    def is_alive(self):
        return True


def _wait(condition):
    deadline = time.monotonic() + 10
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.01)


def _stop(state):
    state.update(process=None, input=None, output=None, slots=0)


def _fail_twice(method):
    remaining = 2

    def attempt(*a, **kw):
        nonlocal remaining
        if remaining:
            remaining -= 1
            raise sqlite3.OperationalError("injected disk error")
        return method(*a, **kw)

    return attempt


@pytest.mark.parametrize("startup", [False, True])
def test_research_survives_double_failure(tmp_path, monkeypatch, startup):
    store = Store(tmp_path)
    m = Manager(store, limit=1, concurrency=1)
    m.context = _Context(startup)
    monkeypatch.setattr(m, "_stop_process", _stop)
    try:
        a, b = m.create_tab(), m.create_tab()
        first = m.submit(a, "rank(close)", {}, "a")
        second = m.submit(b, "rank(close)", {}, "b")
        if startup:
            assert all(q.closed for q in m.context.queues[:2])
        else:
            monkeypatch.setattr(store, "event", _fail_twice(store.event))
            m.tabs[a]["output"].put((first, "complete", {}))
        _wait(lambda: m.tabs[b]["output"] is not None)
        m.tabs[b]["output"].put((second, "complete", {}))
        _wait(lambda: not m.running and not m.unfinished.items)
        assert m.monitor.is_alive()
        assert store.job(first)["status"] == "failed"
        assert store.job(second)["status"] == "complete"
        store.finish(first, "failed")
        assert sum(e["kind"] == "failed" for e in store.events(first, 0)) == 1
    finally:
        m.close()
        store.close()


@pytest.mark.parametrize("startup", [False, True])
def test_backtest_survives_double_failure(tmp_path, monkeypatch, startup):
    m = Backtests(tmp_path)
    m.context = _Context(startup)

    def stop():
        m.process = m.input = m.output = None

    monkeypatch.setattr(m, "_stop_process", stop)
    try:
        for key in ("first", "second"):
            m.submit(key, key, "rank(close)", {}, None, "v", "{}")
        if startup:
            assert all(q.closed for q in m.context.queues[:2])
        else:
            monkeypatch.setattr(m, "connect", _fail_twice(m.connect))
            m.output.put(("first", "complete", {"version": "v", "elapsed": 1}))
        _wait(lambda: m.current == "second" and m.output is not None)
        m.output.put(("second", "complete", {"version": "v", "elapsed": 1}))
        _wait(lambda: m.current is None and not m.unfinished.items)
        assert m.monitor.is_alive()
        assert [m.row(k)["status"] for k in ("first", "second")] == [
            "failed",
            "complete",
        ]
    finally:
        m.close()


@pytest.mark.parametrize("budget", [1, 2, 4])
@pytest.mark.parametrize("mode", ["threads", "processes"])
def test_global_budget_and_reuse_after_cancel(tmp_path, monkeypatch, budget, mode):
    store = Store(tmp_path)
    m = Manager(store, limit=4, concurrency=budget, mode=mode)
    m.context = _Context()
    monkeypatch.setattr(m, "_stop_process", _stop)
    try:
        tabs = [m.create_tab() for _ in range(4)]
        jobs = []
        with m.lock:
            for tab in tabs:
                jobs.append(
                    m.submit(tab, "rank(close)", {"rebalance": [1, 2, 3, 4]}, tab)
                )
                assert sum(s["parallel"] for s in m.tabs.values()) <= budget
                assert sum(s["slots"] for s in m.tabs.values()) <= m.limit
                assert (
                    sum(bool(s["pending"] and s["process"]) for s in m.tabs.values())
                    <= 1
                )
            for job in jobs:
                m._schedule()
                active = [s for s in m.tabs.values() if s["parallel"]]
                assert active
                assert sum(s["parallel"] for s in active) <= budget
                assert sum(s["slots"] for s in m.tabs.values()) <= m.limit
                state = next(s for s in active if s["job"] == job)
                _, _, children, parallel = state["input"].get_nowait()
                assert parallel == state["parallel"]
                assert children == 0 or children == parallel
                assert m.cancel(job)
            assert not m.running
            assert all(s["slots"] == s["parallel"] == 0 for s in m.tabs.values())
    finally:
        m.close()
        store.close()


def test_finished_futures_release_output_arrays(monkeypatch):
    import gc
    import weakref
    from concurrent.futures import Future

    import numpy as np

    from ashare.platform import runner

    refs = []

    class Executor:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def submit(self, *args):
            future = Future()
            arr = np.ones(8192)
            refs.append(weakref.ref(arr))
            future.set_result(arr)
            return future

    class Sink:
        def put(self, item):
            pass

    monkeypatch.setattr(runner, "ProcessPoolExecutor", Executor)
    panel = type("Panel", (), {"arrays": {}})()
    runner._run_children(range(8), "job", 2, panel, None, Sink())
    gc.collect()
    assert len(refs) == 8 and all(r() is None for r in refs)


def test_first_job_finishes_between_submissions(tmp_path, monkeypatch):
    # Linux 全量测试中曾出现先完成首项、再提交其余两项，确实只剩一个等待者。
    store = Store(tmp_path)
    m = Manager(store, limit=1, concurrency=1)
    m.context = _Context()
    monkeypatch.setattr(m, "_stop_process", _stop)
    try:
        a, b, c = [m.create_tab() for _ in range(3)]
        first = m.submit(a, "rank(close)", {}, "a")
        m.tabs[a]["output"].put((first, "complete", {}))
        _wait(lambda: m.running == 0)
        assert store.job(first)["status"] == "complete"
        with m.lock:
            second = m.submit(b, "rank(close)", {}, "b")
            third = m.submit(c, "rank(close)", {}, "c")
            assert sum(s["slots"] for s in m.tabs.values()) == 1
            assert m.tabs[b]["job"] == second and m.tabs[b]["pending"] is None
            assert m.tabs[c]["job"] == third and m.tabs[c]["pending"]
            assert m.tabs[c]["process"] is None
            m.tabs[b]["output"].put((second, "complete", {}))
        _wait(lambda: m.tabs[c]["output"] is not None)
        with m.lock:
            assert m.tabs[c]["input"].get_nowait()[0] == third
            assert sum(s["slots"] for s in m.tabs.values()) == 1
            m.tabs[c]["output"].put((third, "complete", {}))
        _wait(lambda: m.running == 0)
        assert all(store.job(job)["status"] == "complete" for job in (second, third))
    finally:
        m.close()
        store.close()
