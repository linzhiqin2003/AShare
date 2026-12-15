"""队首通知或心跳启动失败时也要收尾，不能阻塞同进程的下一项任务。"""

import io
import json
import threading
from types import SimpleNamespace

import pytest

from ashare.cli import jobs


def options():
    return SimpleNamespace(
        command="test", json=True, foreground=True, progress_stream=io.StringIO()
    )


@pytest.mark.parametrize(
    "phase", ["progress", "event", "construct", "start", "interrupt"]
)
def test_failed_start_releases_queue(tmp_path, monkeypatch, phase):
    monkeypatch.setattr(jobs, "result_root", lambda: tmp_path)
    args = options()
    launched = []
    invoked = []
    error = {
        "progress": BrokenPipeError("closed"),
        "construct": RuntimeError("constructor failed"),
        "event": RuntimeError("stop event failed"),
        "start": RuntimeError("cannot launch"),
        "interrupt": KeyboardInterrupt(),
    }[phase]

    def reject(*args, **kwargs):
        raise error

    class FaultThread(threading.Thread):
        def start(self):
            if phase == "interrupt":
                super().start()
                launched.append(self)
            reject()

    stop = threading.Event()
    try:
        with monkeypatch.context() as fault:
            if phase == "progress":
                fault.setattr(args.progress_stream, "write", reject)
            factory = reject if phase == "construct" else FaultThread
            event = reject if phase == "event" else lambda: stop
            fault.setattr(
                jobs, "threading", SimpleNamespace(Thread=factory, Event=event)
            )
            with pytest.raises(type(error)) as exc:
                jobs.execute(args, invoked.append)
        assert exc.value is error
        assert not invoked
        assert all(not worker.is_alive() for worker in launched)
    finally:
        stop.set()
        for worker in launched:
            worker.join(timeout=5)
            assert not worker.is_alive()
    job = jobs.show(SimpleNamespace(job=args.job_id))
    interrupted = phase == "interrupt"
    assert job["status"] == ("cancelled" if interrupted else "failed")
    assert job["error"] == ("refused" if interrupted else "calculation")
    with jobs.connect(True) as db:
        jobs._reap(db)
        assert (
            db.execute("SELECT id FROM cli_jobs WHERE status='queued'").fetchone()
            is None
        )
    next_args = options()
    assert jobs.execute(next_args, lambda a: {"ok": a.job_id}) == {
        "ok": next_args.job_id
    }
    assert jobs.show(SimpleNamespace(job=next_args.job_id))["status"] == "complete"
    assert json.loads(next_args.progress_stream.getvalue())["status"] == "queued"
