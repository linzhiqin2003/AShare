"""数据页线程启动失败后，同一面板版本仍然可以重新求值。"""

import json
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from ashare.platform import datastatus


@pytest.fixture
def panel(tmp_path):
    path = tmp_path / "cn" / "panel" / "one"
    path.mkdir(parents=True)
    (path.parent / "current.json").write_text(json.dumps({"version": "one"}))
    meta = {"fields": {"close": {}}, "dates": ["20261214", "20261215"]}
    (path / "metadata.json").write_text(json.dumps(meta))
    np.save(path / "close.npy", np.array([[1.0, 2.0], [3.0, np.nan]]))
    return tmp_path


@pytest.mark.parametrize("phase", ["construct", "start"])
def test_stats_retries_same_version_after_launch_failure(panel, monkeypatch, phase):
    expected = datastatus.DataStatus(panel).stats(wait=True)
    assert expected[1]["fields"][0]["latest_count"] == 1
    service = datastatus.DataStatus(panel)

    def reject():
        raise RuntimeError("launch failure")

    def thread(**options):
        assert options["name"] == "datastatus"
        if phase == "construct":
            reject()
        return SimpleNamespace(start=reject, ident=None)

    with monkeypatch.context() as fault:
        fault.setattr(datastatus, "threading", SimpleNamespace(Thread=thread))
        with pytest.raises(RuntimeError, match="launch failure"):
            service.stats(wait=True)

    assert service.stats(wait=True) == expected
    assert not service._computing
    assert service.stats() == expected


def test_concurrent_queries_share_the_active_statistics_worker(panel, monkeypatch):
    service = datastatus.DataStatus(panel)
    entered = threading.Event()
    finish = threading.Event()
    workers = []
    compute = service._compute

    def delayed(version, path):
        workers.append(threading.current_thread())
        entered.set()
        assert finish.wait(10)
        compute(version, path)

    monkeypatch.setattr(service, "_compute", delayed)
    try:
        assert service.stats() == ("one", None)
        assert entered.wait(10)
        for _ in range(12):
            assert service.stats() == ("one", None)
    finally:
        finish.set()
        for worker in workers:
            worker.join(timeout=10)
            assert not worker.is_alive()
    assert len(workers) == 1
    assert not service._computing
    assert service.stats()[1]["fields"][0]["latest_count"] == 1


def test_stats_does_not_start_work_without_recording_the_version(panel, monkeypatch):
    service = datastatus.DataStatus(panel)
    started = []

    class Full(set):
        def add(self, key):
            raise MemoryError("cannot register")

    monkeypatch.setattr(service, "_computing", Full())
    monkeypatch.setattr(
        datastatus,
        "threading",
        SimpleNamespace(
            Thread=lambda **kw: SimpleNamespace(
                start=lambda: started.append(kw["name"])
            )
        ),
    )
    with pytest.raises(MemoryError, match="cannot register"):
        service.stats()
    assert not started


def test_interrupt_after_launch_keeps_worker_registered(panel, monkeypatch):
    service = datastatus.DataStatus(panel)
    compute = service._compute
    finish = threading.Event()
    workers = []

    def delayed(*args):
        assert finish.wait(10)
        compute(*args)

    class Interrupted(threading.Thread):
        def start(self):
            super().start()
            workers.append(self)
            raise KeyboardInterrupt

    monkeypatch.setattr(service, "_compute", delayed)
    try:
        with monkeypatch.context() as fault:
            fault.setattr(datastatus, "threading", SimpleNamespace(Thread=Interrupted))
            with pytest.raises(KeyboardInterrupt):
                service.stats()
        assert service._computing == {"one"}
        assert service.stats() == ("one", None)
    finally:
        finish.set()
        for worker in workers:
            worker.join(timeout=10)
            assert not worker.is_alive()
    assert not service._computing
    assert service.stats()[1]["version"] == "one"
