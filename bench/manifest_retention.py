"""用合成清单测量短命读者对 SQLite WAL 回写和文件描述符的影响。"""

import argparse
import gc
import json
import os
import sqlite3
import tempfile
import time
import warnings
from pathlib import Path

from ashare.data.store import Store


def counts():
    folder = "/proc/self/fd" if Path("/proc/self/fd").exists() else "/dev/fd"
    files = sum(n.isdecimal() for n in os.listdir(folder))
    return files, sum(isinstance(o, sqlite3.Connection) for o in gc.get_objects())


def measure(root, version):
    writer = Store(root)
    writer.mark("daily/a", {"idx": 0})
    gc.collect()
    assert gc.isenabled()
    with warnings.catch_warnings(record=True) as reported:
        warnings.simplefilter("always", ResourceWarning)
        files, connections = counts()
        before = time.perf_counter()
        for i in range(96):
            reader = Store.open_reader(root, "cn")
            assert reader.get("daily/a")["idx"] == i
            writer.mark("daily/a", {"idx": i + 1})
            assert reader.get("daily/a")["idx"] == i
            del reader
        elapsed = 1000 * (time.perf_counter() - before)
        after_files, after_connections = counts()
        db = writer._manifest.db
        _, pages, done = db.execute("PRAGMA wal_checkpoint(PASSIVE)").fetchone()
        gc.collect()
        db.close()
        return dict(
            version=version,
            ms=elapsed,
            readers=after_connections - connections,
            files=after_files - files,
            uncheckpointed=pages - done,
            warnings=len(reported),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("version", choices=["A", "B"])
    args = parser.parse_args()
    Path("tmp").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir="tmp") as folder:
        print(json.dumps(measure(Path(folder).resolve(), args.version)))
