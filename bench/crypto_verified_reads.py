"""校验与解码的配对基准。父进程只写入临时合成文件，子进程测实际读取。"""

import argparse
import gc
import hashlib
import importlib
import json
import resource
import subprocess
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path
from statistics import median
from types import ModuleType, SimpleNamespace

import numpy as np
import polars as pl

from ashare.data.crypto import dataset, metrics, minute, signals
from ashare.data.crypto.storage import digest, encoded
from ashare.data.crypto.timeutil import DAY, HOUR

CURRENT = SimpleNamespace(
    dataset=dataset, metrics=metrics, minute=minute, signals=signals
)
CASES = ("single", "monthly", "wide", "signals", "signals_small", "minute", "metrics")
SYMBOL = "BTCUSDT"


def put(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return digest(payload)


def raw(root, rng, key, n):
    payload = rng.bytes(n)
    sha = digest(payload)
    put(root / "objects" / sha, payload)
    return dict(
        sha256=sha, bytes=n, checksum=sha, checksum_text=f"{sha} *{key.split('/')[-1]}"
    )


def prepare(root, kind):
    rng = np.random.default_rng(312)
    if kind in ("single", "monthly", "wide"):
        width = dict(single=1, monthly=16, wide=320)[kind]
        names = [f"spot:{i:04d}" for i in range(width)]
        hours = dict(single=24, monthly=8760, wide=744)[kind]
        n = hours * width
        folder = root / "panels" / ("a" * 64)
        folder.mkdir(parents=True)
        chunks = {}
        frame = pl.DataFrame(
            dict(
                time=np.repeat(np.arange(hours) * HOUR, width),
                instrument=names * hours,
                **{f"v{i}": rng.random(n) for i in range(12)},
            )
        )
        for i, chunk in enumerate(
            frame.iter_slices(730 * width if kind == "monthly" else n)
        ):
            path = folder / f"1970-{i + 1:02d}.parquet"
            chunk.write_parquet(path)
            chunks[path.name] = digest(path.read_bytes())
        put(folder / "meta.json", encoded(dict(instruments=names, chunks=chunks)))
        return
    if kind in ("signals", "signals_small"):
        n = 8760
        count, length = (4, 4 * 1024 * 1024) if kind == "signals" else (24, 24 * 1024)
        refs = {
            str(i): raw(root / "signals/raw", rng, f"{i}.zip", length)
            for i in range(count)
        }
        frame = pl.DataFrame(
            dict(
                time=np.arange(n) * HOUR,
                symbol=[SYMBOL] * n,
                close=rng.random(n),
                quality=np.zeros(n, dtype=np.int64),
            )
        )
        path = root / "hours.parquet"
        frame.write_parquet(path)
        meta = dict(
            metadata=[],
            definition="test",
            start=0,
            end=n * HOUR,
            frame_sha256=digest(path.read_bytes()),
        )
        inputs = encoded(dict(**meta, references=refs))
        folder = root / "signals/versions" / digest(inputs)
        put(folder / "inputs.json", inputs)
        put(folder / "meta.json", encoded(meta))
        path.replace(folder / path.name)
        put(root / "signals/latest.json", encoded(dict(version=folder.name)))
        return

    if kind == "minute":
        definition = minute.DEFINITION
        key = minute.archive_key("spot", "klines", SYMBOL, "1970-01")
        refs = {key: raw(root, rng, key, 4 * 1024 * 1024)}
        attrs = dict(
            symbol=SYMBOL, market="spot", kind="klines", month="1970-01", archives=refs
        )
        name = f"spot/{SYMBOL}/klines/1970-01"
        folder = "bars"
        schema = minute.SCHEMA
        step = minute.MINUTE
    else:
        definition = metrics.DEFINITION
        refs = {}
        for day in range(31):
            key = metrics.archive_key(SYMBOL, day * DAY)
            refs[key] = raw(root, rng, key, 24 * 1024)
        attrs = {}
        name = f"{SYMBOL}/1970-01"
        folder = "metrics"
        schema = metrics.SCHEMA
        step = metrics.STEP
    n = 31 * DAY // step
    values = {
        key: rng.random(n) if dtype == pl.Float64 else np.zeros(n, dtype=np.int64)
        for key, dtype in schema.items()
    }
    values["open_time" if kind == "minute" else "time"] = np.arange(n) * step
    path = root / "partition.parquet"
    pl.DataFrame(values, schema=schema).write_parquet(path)
    blob = path.read_bytes()
    sha = digest(blob)
    file = f"{folder}/{name}/{sha}.parquet"
    put(root / file, blob)
    part = dict(**attrs, file=file, sha256=sha, bytes=len(blob))
    body = dict(definition=definition, partitions={name: part})
    if kind == "metrics":
        body["archives"] = refs
    version = digest(encoded(body))
    put(root / "versions" / f"{version}.json", encoded(dict(**body, version=version)))
    put(root / "latest.json", encoded(dict(version=version)))


def reader(root, kind, source):
    if kind == "minute":

        def read():
            return source.minute.bars(SYMBOL, "spot", "klines", 0, 31 * DAY, root=root)
    elif kind == "metrics":

        def read():
            return source.metrics.read(SYMBOL, 0, 31 * DAY, root=root)
    elif kind in ("signals", "signals_small"):
        read = source.signals.SignalDataset(root).read
    else:
        read = source.dataset.CryptoDataset(root, "a" * 64).read
    return read


def measure(root, kind):
    read = reader(root, kind, CURRENT)
    wall, cpu = [], []
    for i in range(7):
        gc.collect()
        if i == 6:
            tracemalloc.start()
        start = time.perf_counter_ns()
        before = time.process_time_ns()
        frame = read()
        used = (time.process_time_ns() - before) / 1e6
        elapsed = (time.perf_counter_ns() - start) / 1e6
        if i == 6:
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
        else:
            if i:
                wall.append(elapsed)
                cpu.append(used)
            del frame
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(
        name=kind,
        shape=frame.shape,
        ms=median(wall),
        cpu_ms=median(cpu),
        peak_bytes=peak,
        rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
        sha256=fingerprint(frame),
    )


def fingerprint(frame):
    h = hashlib.sha256(repr((frame.shape, frame.schema)).encode())
    for column in frame:
        if column.dtype == pl.String:
            h.update(encoded(column.to_list()))
        else:
            h.update(column.to_numpy())
    return h.hexdigest()


def compare(reference):
    """同一进程、同一临时目录，每个场景交替对照 25 对。"""
    old = ModuleType("ashare.data._prior_crypto")
    old.__path__ = [str(reference.resolve())]
    sys.modules[old.__name__] = old
    for module in ("dataset", "minute", "metrics", "signals"):
        importlib.import_module(f"{old.__name__}.{module}")

    records = {v: [[] for _ in range(25)] for v in "AB"}
    for kind in CASES:
        with tempfile.TemporaryDirectory(dir="tmp") as temp:
            root = Path(temp).resolve()
            prepare(root, kind)
            reads = dict(A=reader(root, kind, old), B=reader(root, kind, CURRENT))
            expected = fingerprint(reads["A"]())
            assert fingerprint(reads["B"]()) == expected
            for i in range(25):
                gc.collect()
                for version in "AB" if i % 2 == 0 else "BA":
                    read = reads[version]
                    wall, cpu = [], []
                    for j in range(5):
                        start = time.perf_counter_ns()
                        before = time.process_time_ns()
                        frame = read()
                        cpu.append((time.process_time_ns() - before) / 1e6)
                        wall.append((time.perf_counter_ns() - start) / 1e6)
                        if j == 4:
                            assert fingerprint(frame) == expected
                        del frame
                    records[version][i].append(
                        dict(
                            name=kind,
                            ms=median(wall),
                            cpu_ms=median(cpu),
                            sha256=expected,
                        )
                    )
    for i in range(25):
        for version in "AB" if i % 2 == 0 else "BA":
            print(
                json.dumps(
                    dict(pair=i + 1, version=version, results=records[version][i]),
                    separators=(",", ":"),
                )
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--root", type=Path)
    parser.add_argument(
        "--reference",
        type=Path,
        help="旧版 src/ashare/data/crypto 目录，用于同进程计时",
    )
    args = parser.parse_args()
    if args.reference:
        Path("tmp").mkdir(exist_ok=True)
        compare(args.reference)
    elif args.case:
        if not args.root:
            parser.error("--case 需要合成文件所在的 --root")
        print(json.dumps(measure(args.root, args.case)))
    else:
        results = []
        Path("tmp").mkdir(exist_ok=True)
        for kind in CASES:
            with tempfile.TemporaryDirectory(dir="tmp") as temp:
                root = Path(temp).resolve()
                prepare(root, kind)
                cmd = [
                    sys.executable,
                    "-P",
                    str(Path(__file__).resolve()),
                    "--case",
                    kind,
                    "--root",
                    str(root),
                ]
                results.append(json.loads(subprocess.check_output(cmd)))
        print(json.dumps(results))
