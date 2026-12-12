"""任务事件流的终态竞争、游标和分页回归。"""

import json
from contextlib import contextmanager

import pytest
from fastapi.testclient import TestClient

from ashare.platform.app import create_app


@pytest.fixture
def opened(tmp_path):
    app = create_app(tmp_path / "runs", data_root=tmp_path / "synthetic")
    with TestClient(app, base_url="http://127.0.0.1") as client:
        store = app.state.store
        job, _ = store.begin("tab", "fixture", [], {})
        yield client, store, job


def records(response):
    assert response.status_code == 200
    return [
        json.loads(line[6:])
        for line in response.text.splitlines()
        if line.startswith("data: ")
    ]


@pytest.mark.parametrize("terminal", ["complete", "failed", "interrupted", "cancelled"])
def test_finish_between_empty_read_and_status_cannot_drop_the_last_event(
    opened, monkeypatch, terminal
):
    client, store, job = opened
    last = store.events(job, 0)[-1]["id"]
    original = store.connect
    finished = False

    @contextmanager
    def finish_after_poll():
        nonlocal finished
        queries = []
        with original() as db:
            db.set_trace_callback(queries.append)
            yield db
        # 在空批返回后、发给浏览器之前提交终态，确定性地重现旧版丢事件的间隙。
        if not finished and any("events" in q.lower() for q in queries):
            finished = True
            store.finish(job, terminal, 1.25)

    monkeypatch.setattr(store, "connect", finish_after_poll)
    url = f"/api/jobs/{job}/events"
    events = records(client.get(url, headers={"Last-Event-ID": str(last)}))
    assert finished
    assert events == [{"id": last + 1, "kind": terminal, "elapsed": 1.25}]
    assert records(client.get(url, params={"after": last + 1})) == []


def test_reconnect_reads_only_ordered_event_pages(opened, monkeypatch):
    client, store, job = opened
    other, _ = store.begin("other", "fixture", [], {})
    with store.connect() as db:
        for i in range(276):
            store._event(db, job, {"kind": "progress", "i": i})
            store._event(db, other, {"kind": "progress", "i": i})
    store.finish(job, "complete", 2)
    calls = []
    original = store.connect

    @contextmanager
    def track():
        with original() as db:
            db.set_trace_callback(calls.append)
            yield db

    monkeypatch.setattr(store, "connect", track)
    url = f"/api/jobs/{job}/events"
    events = records(
        client.get(url, params={"after": 7}, headers={"Last-Event-ID": "19"})
    )
    assert [e["id"] for e in events] == [*range(21, 555, 2), 555]
    assert [e["i"] for e in events[:-1]] == list(range(9, 276))
    assert events[-1]["kind"] == "complete"
    assert not any("from runs" in q.lower() for q in calls)
    assert len([q for q in calls if "events" in q.lower()]) == 3


def test_invalid_cursor_and_unknown_job(opened):
    client, store, job = opened
    store.finish(job, "failed")
    headers = {"Last-Event-ID": "bad"}
    assert client.get("/api/jobs/absent/events", headers=headers).status_code == 404
    url = f"/api/jobs/{job}/events"
    assert client.get(url, headers=headers).status_code == 422
    assert client.get(url, params={"after": -1}).status_code == 422
    assert client.get(url, headers={"Last-Event-ID": str(1 << 70)}).status_code == 422
    assert client.get(url, params={"after": 1 << 70}).status_code == 422
