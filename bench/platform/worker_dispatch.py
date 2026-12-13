"""真实调度器两次复用同一工作进程，校验合成研究的全部序列、持仓和统计。"""

import hashlib
import json
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from zipfile import ZipFile

from ashare.platform.runner import Manager
from ashare.platform.storage import Store
from bench.platform.synthetic import write_panel


def _checksum(store, jobs):
    h = hashlib.sha256()
    members = 0
    for job in jobs:
        detail = store.job(job)
        assert detail["status"] == "complete"
        assert len(detail["runs"]) == 2
        for run in detail["runs"]:
            assert run["status"] == "complete"
            h.update(
                json.dumps(
                    {k: v for k, v in run.items() if k not in ("elapsed", "id")},
                    sort_keys=True,
                ).encode()
            )
            for folder in ("series", "holdings"):
                with ZipFile(store.root / folder / (run["id"] + ".npz")) as z:
                    for name in sorted(z.namelist()):
                        h.update(name.encode())
                        h.update(z.read(name))
                        members += 1
    return h.hexdigest(), members


def _children_ms():
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return (usage.ru_utime + usage.ru_stime) * 1000


def _measure(root, mode):
    data = root / "fixture"
    write_panel(data)
    store = Store(root / "results")
    jobs = []
    process = None
    manager = Manager(
        store, data_root=str(data), limit=3, concurrency=2, mode=mode, idle_seconds=120
    )
    tab = manager.create_tab()
    child, cpu, wall = _children_ms(), time.process_time_ns(), time.perf_counter_ns()
    try:
        for i in range(2):
            with manager.lock:
                jobs.append(
                    manager.submit(
                        tab,
                        "rank(close)",
                        {"rebalance": [1, 2], "sub_universes": False},
                        "synthetic",
                    )
                )
                state = manager.tabs[tab]
                assert state["slots"] == (3 if mode == "processes" else 1)
                if i:
                    assert process is state["process"]
                process = state["process"]
            end = time.monotonic() + 60
            while manager.running:
                assert time.monotonic() < end
                time.sleep(0.002)
        assert store.wait_holdings()
    finally:
        manager.close()
        store.close()
    ms = (time.perf_counter_ns() - wall) / 1e6
    parent = (time.process_time_ns() - cpu) / 1e6
    workers = _children_ms() - child
    unit = 1 if sys.platform == "darwin" else 1024
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit
    worker_rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * unit
    digest, members = _checksum(store, jobs)
    return dict(
        name=mode,
        ms=ms,
        cpu_ms=parent + workers,
        parent_ms=parent,
        workers_ms=workers,
        rss_bytes=rss,
        worker_rss=worker_rss,
        members=members,
        sha256=digest,
    )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        Path("tmp").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir="tmp") as root:
            print(json.dumps(_measure(Path(root).resolve(), sys.argv[1])))
    else:
        print(
            json.dumps(
                [
                    json.loads(
                        subprocess.check_output([sys.executable, "-P", __file__, mode])
                    )
                    for mode in ("threads", "processes")
                ]
            )
        )
