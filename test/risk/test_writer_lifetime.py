"""写入失败、关闭后复用和垃圾回收时的缓存资源生命周期。"""

import gc
import threading
import weakref
from types import SimpleNamespace

import numpy as np
import pytest

from ashare.risk import cache as cache_module
from ashare.risk.cache import ModelCache


def write(cache, value):
    rows = np.full((4, 32), value, dtype=np.uint8)
    cache.save_index(rows, rows + 1)


def assert_written(cache, value):
    rows, prefixes = cache.load_index()
    np.testing.assert_array_equal(rows, np.full((4, 32), value, dtype=np.uint8))
    np.testing.assert_array_equal(prefixes, rows + 1)


def test_close_releases_prior_writers_on_long_lived_cache(tmp_path):
    cache = ModelCache(tmp_path)
    writers = []
    for i in range(12):
        with cache:
            write(cache, i)
            writers.append(weakref.ref(cache._writer))
        cache.close()
        assert_written(cache, i)
    gc.collect()
    assert all(ref() is None for ref in writers)
    assert cache._writer is None


def test_unclosed_cache_still_joins_pending_writer(tmp_path):
    cache = ModelCache(tmp_path)
    for i in range(8):
        write(cache, i)
    threads = list(cache._writer.threads)
    owner = weakref.ref(cache)
    del cache
    gc.collect()
    assert owner() is None
    assert all(not t.is_alive() for t in threads)
    assert_written(ModelCache(tmp_path), 7)


@pytest.mark.parametrize("failed_at", [1, 2, 3, 4])
@pytest.mark.parametrize("exception", [RuntimeError, KeyboardInterrupt])
def test_worker_start_interruption(tmp_path, monkeypatch, failed_at, exception):
    cache = ModelCache(tmp_path)
    start = threading.Thread.start
    started, attempted = [], []
    failure = exception("中断启动")

    class TrackedWriter(cache_module._Writer):
        def __init__(self):
            attempted.append(self)
            super().__init__()

    def interrupt(thread):
        if thread.name == "risk-cache-writer":
            if len(started) + 1 == failed_at:
                raise failure
            started.append(thread)
        return start(thread)

    with monkeypatch.context() as m:
        m.setattr(cache_module, "_Writer", TrackedWriter)
        m.setattr(threading.Thread, "start", interrupt)
        with pytest.raises(exception, match="中断启动") as caught:
            write(cache, 0)
    try:
        assert caught.value is failure
        assert cache._writer is None
        assert all(not t.is_alive() for t in started)
        assert not (tmp_path / ".prefix-index").exists()
    finally:
        # 被测实现回归时也不在其他用例中留下写线程。
        for _ in started:
            attempted[0].jobs.put(None)
        for thread in started:
            thread.join(10)
    with cache:
        write(cache, 1)
    assert_written(cache, 1)


@pytest.mark.parametrize("stage", ["live", "finalize"])
def test_registration_failure_can_retry(tmp_path, monkeypatch, stage):
    cache = ModelCache(tmp_path)
    attempted = []

    class TrackedWriter(cache_module._Writer):
        def __init__(self):
            super().__init__()
            attempted.append((self, list(self.threads)))

    def fail(*args):
        raise RuntimeError("登记失败")

    try:
        with monkeypatch.context() as m:
            m.setattr(cache_module, "_Writer", TrackedWriter)
            if stage == "live":
                m.setattr(cache_module, "_LIVE", SimpleNamespace(add=fail))
            else:
                m.setattr(cache_module, "weakref", SimpleNamespace(finalize=fail))
            with pytest.raises(RuntimeError, match="登记失败"):
                write(cache, 0)
        assert len(attempted) == 1
        assert all(not t.is_alive() for t in attempted[0][1])
        assert cache._writer is None
        assert not (tmp_path / ".prefix-index").exists()
    finally:
        for writer, _ in attempted:
            writer.close()
        cache.close()
    with cache:
        write(cache, 2)
    assert_written(cache, 2)
