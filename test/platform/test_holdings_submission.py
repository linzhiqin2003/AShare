"""线程池启动失败的持仓档案不能写盘、计入待写预算或保留持仓。"""

import gc
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from ashare.platform import storage


def test_rejected_holdings_release_payload_and_do_not_publish(tmp_path, monkeypatch):
    store = storage.Store(tmp_path)
    start = threading.Thread.start

    def fail_worker(thread):
        if thread.name.startswith("holdings"):
            raise RuntimeError("cannot start holdings writer")
        return start(thread)

    def reject():
        values = np.arange(8192.0)
        ref = weakref.ref(values)
        with monkeypatch.context() as fault:
            fault.setattr(threading.Thread, "start", fail_worker)
            with pytest.raises(RuntimeError, match="cannot start holdings writer"):
                store._write_holdings_later("rejected", {"data": values})
        return ref

    try:
        ref = reject()
        gc.collect()
        retained = ref() is not None
        assert store.wait_holdings(timeout=0)
        assert store._pending_bytes == 0
        # 恢复线程创建。已有的未确认任务会排在这个空任务前面。
        store._writer.submit(lambda: None).result(timeout=10)
        values = np.array([1.0, -0.0, np.nan])
        store._write_holdings_later("ok", {"data": values})
        assert store.wait_holdings("ok", timeout=10)
    finally:
        store.close()

    folder = tmp_path / "holdings"
    with np.load(folder / "ok.npz", allow_pickle=False) as archive:
        assert archive["data"].tobytes() == values.tobytes()
    assert not (folder / "rejected.npz").exists()
    assert not (folder / "rejected.tmp").exists()
    assert not retained
    assert store._pending_bytes == 0
    assert not store._pending


def test_unconfirmed_job_cannot_publish_before_a_retry(tmp_path, monkeypatch):
    store = storage.Store(tmp_path)
    writer = store._writer
    started = threading.Event()
    tasks = []
    writes = []

    def publish(path, arrays):
        writes.append(path.name)
        path.write_bytes(b"test")

    def reject(fn):
        def work():
            started.set()
            return fn()

        tasks.append(workers.submit(work))
        assert started.wait(10)
        raise RuntimeError("no receipt")

    monkeypatch.setattr(storage, "write_archive", publish)
    try:
        with ThreadPoolExecutor(1) as workers:
            with monkeypatch.context() as fault:
                fault.setattr(writer, "submit", reject)
                with pytest.raises(RuntimeError, match="no receipt"):
                    store._write_holdings_later("retry", {"key": np.ones(3)})
            tasks[0].result(timeout=10)
        assert not writes
        assert not store._pending_bytes
        store._write_holdings_later("retry", {"key": np.ones(2)})
        assert store.wait_holdings("retry", timeout=10)
    finally:
        store.close()
    assert writes == ["retry.tmp"]
    assert store._pending_bytes == 0


def test_failed_second_start_leaves_active_writer_budget_intact(tmp_path, monkeypatch):
    store = storage.Store(tmp_path)
    entered = threading.Event()
    release = threading.Event()
    writes = []
    original = storage.write_archive
    start = threading.Thread.start

    def hold_first(path, arrays):
        writes.append(path.name)
        if path.stem == "running":
            entered.set()
            assert release.wait(10)
        original(path, arrays)

    def fail_worker(thread):
        if thread.name.startswith("holdings"):
            raise RuntimeError("second writer rejected")
        return start(thread)

    monkeypatch.setattr(storage, "write_archive", hold_first)
    try:
        data = np.arange(81.0)
        store._write_holdings_later("running", {"data": data})
        assert entered.wait(10)
        with monkeypatch.context() as fault:
            fault.setattr(threading.Thread, "start", fail_worker)
            with pytest.raises(RuntimeError, match="second writer rejected"):
                store._write_holdings_later("denied", {"data": np.ones(15)})
        assert not store.wait_holdings("running", timeout=0)
        assert store.wait_holdings("denied", timeout=0)
        assert store._pending_bytes == data.nbytes
    finally:
        release.set()
        store.close()
    assert writes == ["running.tmp"]
    assert not store._pending_bytes
    assert not store._pending
