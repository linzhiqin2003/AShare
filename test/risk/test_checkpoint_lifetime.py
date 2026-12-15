"""风险模型检查点的读写边界、释放时机和完整性。"""

import gc
import threading
import weakref
from contextlib import closing

import numpy as np
import pytest

from ashare.risk import cache as cache_module
from ashare.risk.cache import ModelCache
from ashare.risk.rolling import RollingDescriptors
from ashare.risk.series import model_series
from test.risk.test_risk_review import config
from test.risk.test_series import source


def build(cache, panel, end=8):
    return list(model_series(panel, config=config(), cache=cache, end=end, threads=1))[
        -1
    ]


def test_restored_arrays_released_before_yield(tmp_path):
    originals = []

    class WatchCache(ModelCache):
        def checkpoint(self, key):
            values = super().checkpoint(key)
            originals.extend(weakref.ref(a) for a in values.values())
            return values

    panel = source(12, 96)
    with WatchCache(tmp_path) as cache:
        build(cache, panel)
        with closing(
            model_series(panel, config=config(), cache=cache, start=8, threads=1)
        ) as models:
            assert next(models).date == str(panel.dates[8])
            gc.collect()
            assert originals
            assert all(ref() is None for ref in originals)


@pytest.mark.parametrize("read_model", [True, False])
def test_unused_arrays_not_retained_during_decode(tmp_path, monkeypatch, read_model):
    cache = ModelCache(tmp_path)
    with cache:
        model = build(cache, source(8, 96))
    key = cache.entries[7]
    refs = []
    observed = []
    load = np.lib.npyio.NpzFile.__getitem__
    first, second = (
        ("rolling_cmra_prefix", "rolling_cmra_valid_prefix")
        if read_model
        else ("B", "rolling_beta_sum")
    )

    def watch(file, name):
        if name == second and refs:
            gc.collect()
            observed.append(refs[-1]() is None)
        array = load(file, name)
        if name == first:
            refs.append(weakref.ref(array))
        return array

    with monkeypatch.context() as m:
        m.setattr(np.lib.npyio.NpzFile, "__getitem__", watch)
        if read_model:
            restored, _ = cache.load(key, day=7)
            assert restored.B.tobytes() == model.B.tobytes()
        else:
            assert int(cache.checkpoint(key)["day"]) == 7
    assert observed == [True]
    assert cache._latest(key)["B"].tobytes() == model.B.tobytes()


@pytest.mark.parametrize("bad_name", ["rolling_cmra_prefix", "B"])
def test_corrupt_unrequested_member_invalidates_archive(
    tmp_path, monkeypatch, bad_name
):
    with ModelCache(tmp_path) as cache:
        model = build(cache, source(8, 96))
    key = cache.entries[7]
    load = np.lib.npyio.NpzFile.__getitem__

    def load_broken(file, name):
        if name == bad_name:
            raise ValueError("档案成员损坏")
        return load(file, name)

    monkeypatch.setattr(np.lib.npyio.NpzFile, "__getitem__", load_broken)
    if bad_name == "B":
        assert cache.checkpoint(key) is None
    else:
        fallback = np.full_like(model.B, 17.0)
        recovered, _ = cache.load(key, day=7, exposure_loader=lambda: fallback)
        assert recovered.B.tobytes() == fallback.tobytes()
    assert not (tmp_path / ".checkpoint.cache").exists()


def test_public_checkpoint_and_custom_cache_do_not_alias(tmp_path, monkeypatch):
    panel = source(8, 96)
    captured = {}
    init = RollingDescriptors.__init__

    def remember(self, *args, **kwargs):
        init(self, *args, **kwargs)
        captured["rolling"] = self

    class CustomCache(ModelCache):
        def save(self, *args, **kwargs):
            if kwargs["checkpoint"] is not None:
                captured["state"] = kwargs["checkpoint"]
            return super().save(*args, **kwargs)

    monkeypatch.setattr(RollingDescriptors, "__init__", remember)
    with CustomCache(tmp_path) as cache:
        build(cache, panel)
    rolling = captured["rolling"]
    checkpoint = rolling.checkpoint()
    for name, value in captured["state"].items():
        assert value.tobytes() == checkpoint[name].tobytes()
        if name != "day":
            assert not np.shares_memory(value, getattr(rolling, name))
            assert not np.shares_memory(checkpoint[name], getattr(rolling, name))


def test_background_save_freezes_arrays_before_queueing(tmp_path, monkeypatch):
    started, release = threading.Event(), threading.Event()
    expected = {}
    save = cache_module._savez

    def pause(stream, arrays, *args, **kwargs):
        if "rolling_cmra_prefix" in arrays:
            started.set()
            assert release.wait(20)
        return save(stream, arrays, *args, **kwargs)

    monkeypatch.setattr(cache_module, "_savez", pause)
    panel = source(8, 96)
    init = RollingDescriptors.__init__

    def track(self, *args, **kwargs):
        init(self, *args, **kwargs)
        expected["rolling"] = self

    monkeypatch.setattr(RollingDescriptors, "__init__", track)
    with ModelCache(tmp_path) as cache:
        with closing(
            model_series(panel, config=config(), cache=cache, start=7, threads=1)
        ) as models:
            try:
                next(models)
                assert started.wait(20)
                rolling = expected["rolling"]
                expected_state = rolling.checkpoint()
                rolling.cmra_prefix.fill(31.0)
                rolling.market.fill(28.0)
            finally:
                release.set()
        stored = cache.checkpoint(cache.entries[7])
        for name, value in expected_state.items():
            assert stored[name].tobytes() == value.tobytes()
