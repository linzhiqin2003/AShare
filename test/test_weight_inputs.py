"""Weight inputs are protected for the entire native borrow, including errors."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event

import numpy as np
import panelbt
import pytest
from panelbt import _core
from panelbt._readonly import readonly

from ashare.factor import groupbt
from bench.groupbt.common import compare, snapshot, synthetic


def test_shared_array_stays_readonly_until_last_thread_exits():
    a = np.ones((2, 3))
    entered, release = Event(), Event()

    def second():
        with readonly([a, a]):
            entered.set()
            assert release.wait(10)
            assert not a.flags.writeable

    with ThreadPoolExecutor(1) as pool:
        with readonly([a]):
            task = pool.submit(second)
            try:
                assert entered.wait(10)
            except BaseException:
                release.set()
                raise
        try:
            assert not a.flags.writeable
            with pytest.raises(ValueError, match="read-only"):
                a[0, 0] = 2
        finally:
            release.set()
        task.result(timeout=10)
    assert a.flags.writeable


def test_readonly_owner_and_view_restore_in_dependency_order():
    owner = np.ones(4)
    view = owner[1:]
    with readonly([owner]):
        with readonly([view]):
            assert not view.flags.writeable
        assert not view.flags.writeable
    assert owner.flags.writeable and view.flags.writeable
    with readonly([view, owner]):
        assert not owner.flags.writeable and not view.flags.writeable
    assert owner.flags.writeable and view.flags.writeable


def test_writable_view_of_readonly_owner_keeps_original_flags():
    owner = np.ones((3, 4))
    view = owner[1:]
    owner.flags.writeable = False
    panelbt.run_weights(view, np.zeros_like(view))
    assert not owner.flags.writeable
    assert view.flags.writeable


@pytest.mark.parametrize("fail", [False, True])
def test_weight_batch_protects_all_inputs_and_restores_flags(monkeypatch, fail):
    ret = np.zeros((2, 3))
    dense = np.ones_like(ret)
    labels = np.zeros(ret.shape, dtype=np.int64)
    buy = np.ones(ret.shape, bool)
    sell = buy.copy()
    sell.flags.writeable = False
    real = _core.run_weights_batch

    def native(r, b, s, plans):
        for a in [r, b, s, *(a for p in plans for a in p[:2])]:
            assert not a.flags.writeable
        if fail:
            raise RuntimeError("native failure")
        return real(r, b, s, plans)

    monkeypatch.setattr(_core, "run_weights_batch", native)
    args = (ret, [dense, panelbt.GroupWeightTargets(labels, 0)], buy, sell)
    if fail:
        with pytest.raises(RuntimeError, match="native failure"):
            panelbt.run_weights_batch(*args)
    else:
        panelbt.run_weights_batch(*args)
    assert all(a.flags.writeable for a in [ret, dense, labels, buy])
    assert not sell.flags.writeable


@pytest.mark.parametrize("fail", [False, True])
def test_groupbt_copies_factor_window_and_protects_native_views(monkeypatch, fail):
    panel, factor = synthetic()
    vector = np.random.default_rng(31).normal(size=factor.shape)
    panel.arrays["close"].flags.writeable = False
    options = dict(universe="ALL", group_neutralize="industry", vector_neut=vector)
    expected = snapshot(groupbt.run(factor, panel, **options))
    real = _core.run_group_weights
    borrowed, original_flags = [], []

    def native(*args):
        assert args[0].shape[0] == 25
        assert not np.shares_memory(args[0], factor)
        arrays = [*args[:3], *args[3], *args[4], *args[5:10]]
        borrowed.extend(arrays)
        assert all(not a.flags.writeable for a in arrays)
        for a in arrays:
            if a.size:
                with pytest.raises(ValueError, match="read-only"):
                    a.flat[0] = 0
        # A writer acting after the borrow starts cannot change the copied factor.
        with ThreadPoolExecutor(1) as pool:
            pool.submit(factor.fill, 0.0).result(timeout=10)
        if fail:
            raise RuntimeError("native failure")
        return real(*args)

    # Capture flags before the package makes its native arguments read-only.
    from panelbt import group_weights

    real_guard = group_weights.readonly

    def guard(arrays):
        original_flags.extend(a.flags.writeable for a in arrays)
        return real_guard(arrays)

    monkeypatch.setattr(group_weights, "readonly", guard)
    monkeypatch.setattr(_core, "run_group_weights", native)
    if fail:
        with pytest.raises(RuntimeError, match="native failure"):
            groupbt.run(factor, panel, **options)
    else:
        compare(expected, snapshot(groupbt.run(factor, panel, **options)))
    assert [a.flags.writeable for a in borrowed] == original_flags
    assert factor.flags.writeable and vector.flags.writeable
    assert not panel["close"].flags.writeable


@pytest.mark.parametrize("kind", ["dlpack", "stride", "readonly_owner", "buffer"])
@pytest.mark.parametrize("fail", [False, True])
def test_external_weight_buffers_survive_borrows(monkeypatch, kind, fail):
    from panelbt import _readonly

    owner = np.random.default_rng(170).normal(size=(7, 31))
    dense = np.ones_like(owner) / owner.shape[1]
    ref = panelbt.run_weights(dense, owner)
    if kind == "dlpack":
        ret = np.from_dlpack(owner)
    elif kind == "stride":
        ret = np.lib.stride_tricks.as_strided(owner)
    elif kind == "readonly_owner":
        ret = owner.view()
        owner.flags.writeable = False
    else:
        ret = np.frombuffer(bytearray(owner.tobytes()), dtype=float).reshape(
            owner.shape
        )
    before = ret.flags.writeable
    native = _core.run_weights_batch

    def checked(r, *args):
        assert not r.flags.writeable
        assert np.shares_memory(r, ret)
        assert not dense.flags.writeable
        if kind == "buffer":
            assert not ret.flags.writeable
        if fail:
            raise RuntimeError("weight failure")
        return native(r, *args)

    with monkeypatch.context() as patch:
        patch.setattr(_core, "run_weights_batch", checked)
        if fail:
            with pytest.raises(RuntimeError, match="weight failure"):
                panelbt.run_weights(dense, ret)
        else:
            out = panelbt.run_weights(dense, ret)
            for field in ("pnl", "turnover", "weights"):
                assert getattr(out, field).tobytes() == getattr(ref, field).tobytes()
    assert ret.flags.writeable == before
    assert owner.flags.writeable == (kind != "readonly_owner")
    assert dense.flags.writeable
    assert not _readonly._borrowed
    assert panelbt.run_weights(dense, owner).pnl.tobytes() == ref.pnl.tobytes()


def test_failed_restore_releases_unrelated_arrays():
    from panelbt import _readonly

    owner = np.ones((2, 3))
    view, other = owner[1:], np.zeros((1, 3))
    with pytest.raises(ValueError, match="WRITEABLE"):
        with readonly([view, other]):
            owner.flags.writeable = False
    assert other.flags.writeable
    assert not owner.flags.writeable
    assert not _readonly._borrowed
    panelbt.run_weights(other, other)
    assert other.flags.writeable


def test_writable_unaligned_view_of_readonly_owner_still_gets_aligned():
    owner = np.ndarray((9, 17), float, buffer=bytearray(9 * 17 * 8 + 1), offset=1)
    owner.fill(0.01)
    target = np.ones_like(owner) / 17
    ret = owner.view()
    owner.flags.writeable = False
    assert not ret.flags.aligned and ret.flags.writeable
    expected = panelbt.run_weights(target, ret.copy())
    result = panelbt.run_weights(target, ret)
    assert result.pnl.tobytes() == expected.pnl.tobytes()
    assert ret.flags.writeable and not owner.flags.writeable


def test_partial_acquisition_is_rolled_back_without_unlocking_outer_borrow():
    from panelbt import _readonly

    shared, first = np.ones(3), np.zeros(3)
    with readonly([shared]):
        with pytest.raises(AttributeError, match="flags"):
            with readonly([first, first, shared, object()]):
                pytest.fail("invalid input reached the body")
        assert first.flags.writeable
        assert not shared.flags.writeable
    assert shared.flags.writeable
    assert not _readonly._borrowed
