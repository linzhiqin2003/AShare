"""线程池已接收工作、调用方尚未拿到 Future 时的描述符寿命。"""

import hashlib
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from ashare.factor import engine


def test_hash_worker_rejected_after_enqueue_cannot_read_closed_file(
    tmp_path, monkeypatch
):
    path = tmp_path / "panel.bin"
    data = bytes(range(255))
    path.write_bytes(data)
    monkeypatch.setattr(engine, "_CHUNK", 64)
    reads = []
    start = threading.Thread.start
    digest = engine._chunk_digest
    retry = False

    def fail_worker(thread):
        if thread.name.startswith("hash-reject"):
            raise RuntimeError("cannot start hash worker")
        return start(thread)

    def record(fd, offset, length):
        reads.append(offset)
        return digest(fd, offset, length) if retry else bytes(32)

    with ThreadPoolExecutor(1, thread_name_prefix="hash-reject") as pool:
        monkeypatch.setattr(engine, "_hash_pool", lambda: pool)
        monkeypatch.setattr(engine, "_chunk_digest", record)
        with monkeypatch.context() as fault:
            fault.setattr(threading.Thread, "start", fail_worker)
            with pytest.raises(RuntimeError, match="cannot start hash worker"):
                engine._checksum(path)
        # 第一个线程启动失败，下一次提交才会处理队列里的旧任务。
        pool.submit(lambda: None).result(timeout=10)
        assert reads == []
        retry = True
        actual = engine._checksum(path)
        assert reads == [0, 64, 128, 192]
    expected = hashlib.sha256(
        f"ashare-factor-cache:{engine.CACHE_FORMAT}:{len(data)}:".encode()
    )
    for i in range(0, len(data), 64):
        expected.update(hashlib.sha256(data[i : i + 64]).digest())
    assert actual == expected.hexdigest()


def test_unconfirmed_reader_already_dequeued_does_not_run(tmp_path, monkeypatch):
    path = tmp_path / "panel.bin"
    path.write_bytes(bytes(192))
    monkeypatch.setattr(engine, "_CHUNK", 64)
    started = threading.Event()
    reads = []
    tasks = []

    def record(fd, offset, length):
        reads.append(offset)
        return bytes(32)

    class RejectAfterDispatch:
        def submit(self, fn, *args):
            def work():
                started.set()
                return fn(*args)

            tasks.append(workers.submit(work))
            assert started.wait(10)
            raise RuntimeError("no receipt")

    monkeypatch.setattr(engine, "_chunk_digest", record)
    monkeypatch.setattr(engine, "_hash_pool", RejectAfterDispatch)
    with ThreadPoolExecutor(1) as workers:
        with pytest.raises(RuntimeError, match="no receipt"):
            engine._checksum(path)
        tasks[0].result(timeout=10)
    assert reads == []
