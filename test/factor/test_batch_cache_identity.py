"""核对批量缓存身份的逐字节兼容、计算次数与已交付映射的生命周期。"""

import gc
import hashlib
import json
import weakref

import numpy as np
import panelops
import pytest

import ashare.factor as af
from ashare.factor import engine


class Source:
    def __init__(self):
        self.dates = list(range(21))
        self.symbols = ["甲", "乙", "丙", "丁"]
        self.version = "数据 v1"
        self.x = np.arange(84, dtype=float).reshape(21, 4)

    def __getitem__(self, field):
        assert field == "x"
        return self.x


def _legacy_path(root, expr, source, mask, universe, implementation):
    axes = json.dumps(
        [list(map(str, source.dates)), list(map(str, source.symbols))],
        ensure_ascii=False,
    ).encode()
    key = [
        expr.digest,
        source.version,
        universe,
        panelops.build_id,
        implementation,
        hashlib.sha256(axes).hexdigest(),
        None if mask is None else hashlib.sha256(mask.tobytes()).hexdigest(),
    ]
    return root / (
        hashlib.sha256(json.dumps(key, separators=(",", ":")).encode()).hexdigest()
        + ".npy"
    )


@pytest.mark.parametrize("masked", [False, True])
def test_one_identity_per_call_and_unchanged_names(tmp_path, monkeypatch, masked):
    source = Source()
    exprs = [af.field("x") + i for i in range(9)]
    mask = source.x > 12 if masked else None
    calls = []

    def version():
        calls.append(1)
        return "版本 v3"

    monkeypatch.setattr(engine, "_implementation_id", version)
    ev = af.Evaluator(tmp_path)
    assert list(ev.evaluate_many([], source, mask=mask)) == []
    list(af.Evaluator().evaluate_many(exprs, source, mask=mask))
    assert calls == []
    for step in range(3):
        expected = [
            _legacy_path(tmp_path, expr, source, mask, "大盘", "版本 v3")
            for expr in exprs
        ]
        before = len(calls)
        results = list(ev.evaluate_many(exprs, source, mask=mask, universe_id="大盘"))
        assert len(calls) == before + 1
        assert len(results) == len(expected) and all(p.is_file() for p in expected)
        assert ev.cache_hit == (step == 1)
        if step == 1:
            if mask is not None:
                mask[0, 0] = True
            else:
                source.symbols[1] = "另一只"
        if step == 2:
            for (idx, result), expr in zip(results, exprs, strict=True):
                single = ev.evaluate(expr, source, mask=mask, universe_id="大盘")
                assert ev.cache_hit and result.tobytes() == single.tobytes()
                assert expected[idx] == ev._cache_path(expr, source, mask, "大盘")


def test_no_full_mask_copy_on_key_build(tmp_path, monkeypatch):
    source = Source()
    mask = source.x > 12
    mask.flags.writeable = False
    sha = hashlib.sha256
    seen = []

    def observe(data=b""):
        if memoryview(data).nbytes == mask.nbytes:
            seen.append(np.shares_memory(np.frombuffer(data, np.uint8), mask))
        return sha(data)

    monkeypatch.setattr(engine.hashlib, "sha256", observe)
    ev = af.Evaluator(tmp_path)
    expressions = [af.field("x") + i for i in range(6)]
    ev.evaluate_many(expressions, source, mask=mask)
    assert seen == [True]


@pytest.mark.parametrize("mixed", [False, True])
def test_yielded_cache_hits_are_not_kept_by_the_iterator(tmp_path, mixed):
    source = Source()
    ev = af.Evaluator(tmp_path)
    exprs = [af.field("x") + i for i in range(8)]
    warm = exprs[1:] if mixed else exprs
    list(ev.evaluate_many(warm, source))
    results = ev.evaluate_many(exprs, source)
    for i in range(8):
        name, array = next(results)
        assert name == i
        if not mixed or i:
            assert isinstance(array, np.memmap)
            ref = weakref.ref(array)
            del array
            gc.collect()
            assert ref() is None
    assert list(results) == []
    assert ev.cache_hit == (not mixed)


def test_mask_subclass_serialization_and_readonly_mmap(tmp_path):
    source = Source()
    raw = source.x > 12
    path = tmp_path / "mask.npy"
    np.save(path, raw)
    wrapped = np.ma.masked_array(raw, mask=source.x < 3, fill_value=True)
    assert wrapped.tobytes() != raw.tobytes()
    ev = af.Evaluator(tmp_path)
    expr = af.field("x")
    for mask in (wrapped, np.load(path, mmap_mode="r"), np.asfortranarray(raw)):
        expected = _legacy_path(
            tmp_path, expr, source, mask, "all", engine._implementation_id()
        )
        assert ev._cache_path(expr, source, mask, "all") == expected


def test_single_chunk_does_not_create_or_wait_for_a_worker(tmp_path, monkeypatch):
    path = tmp_path / "cache.bin"
    monkeypatch.setattr(engine, "_CHUNK", 64)

    def unexpected():
        raise AssertionError("没有可并行的分块时不需要线程池")

    monkeypatch.setattr(engine, "_hash_pool", unexpected)
    for size in (0, 1, 64):
        data = bytes(range(size))
        path.write_bytes(data)
        digest = hashlib.sha256(
            f"ashare-factor-cache:{engine.CACHE_FORMAT}:{size}:".encode()
        )
        if size:
            digest.update(hashlib.sha256(data).digest())
        assert engine._checksum(path) == digest.hexdigest()


def test_partial_submit_keeps_reader_fd_alive(tmp_path, monkeypatch):
    # 第二次提交失败时，第一个任务已在执行。等待读者后才能关闭文件。
    from concurrent.futures import Future

    path = tmp_path / "cache.bin"
    path.write_bytes(bytes(range(128)))
    monkeypatch.setattr(engine, "_CHUNK", 64)
    submitted = []
    wait = engine.wait
    seen = []

    class Partial:
        def submit(self, fn, *args):
            if submitted:
                raise RuntimeError("submit denied")
            future = Future()
            assert future.set_running_or_notify_cancel()
            submitted.append((future, fn, args))
            return future

    def drain(futures):
        for future, fn, args in submitted:
            if future in futures:
                seen.append(fn(*args))
                future.set_result(seen[-1])
        return wait(futures)

    monkeypatch.setattr(engine, "_hash_pool", Partial)
    monkeypatch.setattr(engine, "wait", drain)
    with pytest.raises(RuntimeError, match="submit denied"):
        engine._checksum(path)
    assert seen == [hashlib.sha256(bytes(range(64))).digest()]


def test_one_probe_per_hit_and_wrong_container_is_a_miss(tmp_path, monkeypatch):
    from pathlib import Path

    source = Source()
    expr = af.field("x")
    ev = af.Evaluator(tmp_path)
    first = ev.evaluate(expr, source).copy()
    path = next(tmp_path.glob("*.npy"))
    stat = Path.stat
    calls = []

    def count(self, *args, **kwargs):
        if self == path:
            calls.append(1)
        return stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", count)
    assert ev.evaluate(expr, source).tobytes() == first.tobytes() and ev.cache_hit
    probes = len(calls)

    # 格式和键看似正常、摘要也与文件一致，但文件容器错了。仍应拒绝并重建。
    with path.open("wb") as f:
        np.savez(f, column=first)
    meta_path = path.with_suffix(".json")
    meta = json.loads(meta_path.read_text())
    meta.update(bytes=path.stat().st_size, tree_sha256=engine._checksum(path))
    meta_path.write_text(json.dumps(meta))
    assert ev.evaluate(expr, source).tobytes() == first.tobytes()
    assert not ev.cache_hit
    assert np.load(path, allow_pickle=False).tobytes() == first.tobytes()
    assert probes == 1
