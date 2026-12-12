"""用临时任务比较事件流空轮询、增量读取和断线续传，核对完整返回字节。"""

import gc
import hashlib
import json
import tempfile
import time
import tracemalloc
from pathlib import Path
from statistics import median

from fastapi.testclient import TestClient

from ashare.platform.app import create_app
from ashare.platform.config import DEFAULTS
from ashare.platform.language import parse
from ashare.platform.storage import dumps


def measure(name, run, repeats=9):
    samples = []
    expected = hashlib.sha256(run()).hexdigest()
    for i in range(repeats + 1):
        if i == repeats:
            gc.collect()
            tracemalloc.start()
        start = time.perf_counter_ns()
        output = run()
        ms = (time.perf_counter_ns() - start) / 1e6
        if i == repeats:
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
        else:
            samples.append(ms)
        assert hashlib.sha256(output).hexdigest() == expected
        del output
    return dict(name=name, ms=median(samples), peak_bytes=peak, sha256=expected)


def run(root):
    app = create_app(root / "results", data_root=root / "synthetic")
    with TestClient(
        app, base_url="http://127.0.0.1", headers={"Accept-Encoding": "identity"}
    ) as client:
        store = app.state.store
        expr = parse("rank(close)", factors={})[0]
        summary = dumps(
            {
                "correlations": [
                    {"name": f"factor{i}", "value": i / 19} for i in range(20)
                ],
                "checks": [{"name": f"check{i}", "status": "pass"} for i in range(10)],
            }
        )
        for count in (1, 64):
            variants = [(expr, DEFAULTS | {"decay": i}) for i in range(count)]
            job, _ = store.begin("tab", "synthetic", variants, {})
            cursor = store.events(job, 0)[0]["id"]
            with store.connect() as db:
                db.execute("UPDATE runs SET summary=? WHERE job=?", (summary, job))

            def poll(job=job, cursor=cursor):
                if hasattr(store, "poll_events"):
                    state, batch = store.poll_events(job, cursor)
                else:
                    batch = store.events(job, cursor)
                    state = store.job(job)["status"]
                return dumps([state, batch]).encode()

            yield measure(f"idle_{count}", poll)
            store.event(job, {"kind": "progress", "done": 1})
            yield measure(f"one_{count}", poll)
            if count > 1:
                with store.connect() as db:
                    for i in range(2, 301):
                        store._event(db, job, {"kind": "progress", "done": i})
            store.finish(job, "cancelled", 1.5)

            def reconnect(job=job, cursor=cursor, count=count):
                response = client.get(
                    f"/api/jobs/{job}/events", headers={"Last-Event-ID": str(cursor)}
                )
                response.raise_for_status()
                assert response.content.count(b"data: ") == (301 if count > 1 else 2)
                return response.content

            yield measure(f"resume_{count}", reconnect, repeats=15 if count == 1 else 3)


if __name__ == "__main__":
    Path("tmp").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir="tmp") as tmp:
        print(json.dumps(list(run(Path(tmp)))))
