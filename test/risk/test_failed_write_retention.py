"""缓存保留首次失败，不应一起保留已结束的写入任务里的数组。"""

import gc
import traceback
import weakref

import numpy as np
import pytest

from ashare.risk import cache as cache_module
from ashare.risk.cache import ModelCache
from ashare.risk.series import model_series
from test.risk.test_risk_review import config
from test.risk.test_series import source


def _prior_failure():
    note = "保留原异常的已有回溯"
    try:
        raise OSError(28, note)
    except OSError as error:
        error.add_note(note)
        return error


def _check_failure(cache, failure, references, origin):
    for action in (cache.close, cache.flush, cache.close):
        with pytest.raises(RuntimeError, match="风险模型缓存写入失败") as caught:
            action()
        assert caught.value.__cause__ is failure
        assert failure.errno == 28
        assert failure.__notes__ == ["保留原异常的已有回溯"]
        assert origin.tb_frame.f_locals["note"] == failure.__notes__[0]
        frames = traceback.extract_tb(failure.__traceback__)
        assert [frame.name for frame in frames][-2:] == ["fail", "_prior_failure"]
    assert cache._writer is None
    gc.collect()
    assert references
    assert all(ref() is None for ref in references)


@pytest.mark.parametrize("stage", ["open", "write", "publish"])
def test_failed_index_releases_inputs(tmp_path, monkeypatch, stage):
    cache = ModelCache(tmp_path)
    failure = _prior_failure()
    origin = failure.__traceback__

    def fail(*args, **kwargs):
        raise failure

    if stage == "open":
        monkeypatch.setattr(cache_module, "_write_atomic", fail)
    elif stage == "write":
        monkeypatch.setattr(cache_module.np, "savez", fail)
    else:
        monkeypatch.setattr(cache_module.os, "replace", fail)
    rows, prefixes = (np.full((256, 32), n, np.uint8) for n in (1, 2))
    references = [weakref.ref(rows), weakref.ref(prefixes)]
    cache.save_index(rows, prefixes)
    del rows, prefixes
    _check_failure(cache, failure, references, origin)
    assert not list(tmp_path.glob("*.tmp"))
    assert not (tmp_path / ".prefix-index").exists()


@pytest.mark.parametrize("checkpoint", [False, True])
def test_failed_snapshot_releases_owned_copies(tmp_path, monkeypatch, checkpoint):
    model = next(model_series(source(4, 8), config=config()))
    cache = ModelCache(tmp_path)
    cache.prepare("g", model.symbols)
    failure = _prior_failure()
    origin = failure.__traceback__
    references = []
    original = cache_module._savez

    def fail(stream, arrays):
        if ("B" in arrays) == checkpoint:
            references.extend(weakref.ref(a) for a in arrays.values())
            raise failure
        original(stream, arrays)

    monkeypatch.setattr(cache_module, "_savez", fail)
    cache.save(
        "a" * 64,
        model,
        {"f": np.zeros(128)},
        day=1,
        latest=checkpoint,
        checkpoint={"market": np.ones(256)},
    )
    _check_failure(cache, failure, references, origin)
    assert not list(tmp_path.glob("*.tmp"))
    assert not (tmp_path / ".checkpoint.cache").exists()


def test_failed_member_releases_array_inside_compression(tmp_path, monkeypatch):
    model = next(model_series(source(4, 8), config=config()))
    cache = ModelCache(tmp_path)
    cache.prepare("g", model.symbols)
    failure = _prior_failure()
    origin = failure.__traceback__
    references = []
    original = np.lib.format.write_array

    def fail(stream, array, *args, **kwargs):
        if array.shape == (129,):
            references.append(weakref.ref(array))
            raise failure
        return original(stream, array, *args, **kwargs)

    monkeypatch.setattr(np.lib.format, "write_array", fail)
    cache.save("a" * 64, model, {"f": np.arange(129)}, day=1, latest=False)
    _check_failure(cache, failure, references, origin)
    assert not list(tmp_path.glob("*.tmp"))
    assert not list(tmp_path.glob("*.npz"))


@pytest.mark.parametrize("denied", [PermissionError, SystemExit])
def test_restricted_frame_access_preserves_the_write_error(
    tmp_path, monkeypatch, denied
):
    cache = ModelCache(tmp_path)
    failure = OSError(28, "disk full")
    attempted = []
    writers = []

    def fail(*args, **kwargs):
        writers.append(cache._writer)
        raise failure

    def deny():
        attempted.append(writers[0].error is failure)
        raise denied("禁止检查帧")

    monkeypatch.setattr(cache_module.np, "savez", fail)
    monkeypatch.setattr(cache_module, "_release_write_frames", deny)
    rows = np.zeros((2, 32), dtype=np.uint8)
    cache.save_index(rows, rows)
    with pytest.raises(RuntimeError, match="风险模型缓存写入失败") as caught:
        cache.close()
    assert caught.value.__cause__ is failure
    assert attempted == [True]
    assert cache._writer is None


def test_index_write_and_cleanup_failures_release_nested_inputs(tmp_path, monkeypatch):
    cache = ModelCache(tmp_path)
    member_error, write_error, cleanup_error = (_prior_failure() for _ in range(3))
    origins = [err.__traceback__ for err in (member_error, write_error, cleanup_error)]
    unlink = type(tmp_path).unlink

    def member(array):
        raise member_error

    def write(stream, **arrays):
        try:
            member(arrays["rows"])
        finally:
            raise write_error

    def fail(path, *, missing_ok=False):
        unlink(path, missing_ok=missing_ok)
        if path.parent == tmp_path and path.suffix == ".tmp":
            raise cleanup_error

    monkeypatch.setattr(cache_module.np, "savez", write)
    monkeypatch.setattr(type(tmp_path), "unlink", fail)
    rows, prefixes = (np.full((256, 32), n, np.uint8) for n in (1, 2))
    references = [weakref.ref(rows), weakref.ref(prefixes)]
    cache.save_index(rows, prefixes)
    del rows, prefixes
    _check_failure(cache, cleanup_error, references, origins[-1])
    assert cleanup_error.__context__ is write_error
    assert write_error.__context__ is member_error
    assert all(tb.tb_frame.f_locals["note"] == "保留原异常的已有回溯" for tb in origins)
    assert not list(tmp_path.iterdir())
