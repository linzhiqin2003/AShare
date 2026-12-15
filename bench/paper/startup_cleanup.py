"""临时账户启动失败时保留异常，核对句柄、写锁和重放结果。"""

import gc
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from paperbroker import Broker, journal

CASES = ("sync", "profile", "interrupt", "read_only")


def fail_sync(fd):
    raise OSError("sync failed")


def fail_profile(broker, symbols):
    raise ValueError("invalid profile")


def interrupt(broker):
    raise KeyboardInterrupt("interrupted")


def inject(path, name, errors):
    if name == "sync":
        target, method, fault, reason = journal, "sync_file", fail_sync, OSError
    elif name == "profile":
        target, method, fault, reason = (
            Broker,
            "append_symbols",
            fail_profile,
            ValueError,
        )
    else:
        target, method, fault, reason = (
            Broker,
            "_sync_symbols",
            interrupt,
            KeyboardInterrupt,
        )
    with patch.object(target, method, fault):
        try:
            Broker(["A", "B"], journal=path, read_only=name == "read_only")
        except reason as error:
            assert type(error) is reason
            errors.append(error)
        else:
            raise AssertionError("未触发故障")


def fd_count():
    return len(os.listdir("/dev/fd" if sys.platform == "darwin" else "/proc/self/fd"))


def measure(root, name, count=32):
    paths = [root / name / str(i) for i in range(count)]
    for path in paths:
        with Broker(["A"], journal=path):
            pass
    digest = hashlib.sha256()
    errors = []
    gc.collect()
    before = fd_count()
    for path in paths:
        inject(path, name, errors)
    assert len(errors) == count
    # 日志系统可以长期持有异常。主动回收后仍留下的才计入。
    gc.collect()
    extra = fd_count() - before
    locked = 0
    for path in paths:
        try:
            with Broker(["A"], journal=path):
                pass
        except BlockingIOError:
            locked += 1
    for error in errors:
        digest.update(journal.canonical([type(error).__name__, str(error)]))
    del error
    errors.clear()
    gc.collect()
    for path in paths:
        log = path / "events.jsonl"
        written = log.read_bytes()
        with Broker(["A"], journal=path) as retry:
            persisted = name == "sync"
            assert retry.symbols == (["A", "B"] if persisted else ["A"])
            assert retry.journal.sequence == retry.request_id == int(persisted)
            assert log.read_bytes() == written
            digest.update(retry.dump())
            digest.update(written)
            digest.update((path / "manifest.json").read_bytes())
    assert fd_count() == before
    return dict(
        name=name,
        accounts=count,
        open_fds=extra,
        locked=locked,
        sha256=digest.hexdigest(),
    )


if __name__ == "__main__":
    Path("tmp").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir="tmp") as temp:
        print(json.dumps([measure(Path(temp), name) for name in CASES]))
