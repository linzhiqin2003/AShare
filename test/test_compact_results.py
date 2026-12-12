"""P-053: preserve the physical and numerical properties of packed daily zeros."""

import json
from dataclasses import replace
from io import BytesIO

import numpy as np
import panelbt as bt
import pytest
from panelbt.models import CRYPTO_METRICS, METRICS

from .test_crypto import scenario
from .test_panelbt_memory_opt import _empty, _mixed_holdings
from .test_perf_round2_regressions import _assert_result_bitwise


def archive(result, **kwargs):
    stream = BytesIO()
    result.to_npz(stream, **kwargs)
    stream.seek(0)
    return stream


def batch(positions=False, trades=False):
    market, plan, costs, cfg = _mixed_holdings()
    cfg = replace(cfg, record_trades=trades, record_positions=positions)
    return bt.run_batch(market, [plan, _empty(), plan], costs, cfg, threads=1)


@pytest.mark.parametrize("positions", [False, True, "sparse"])
@pytest.mark.parametrize("trades", [False, True])
def test_compact_batch_roundtrip(positions, trades):
    original = batch(positions, trades)
    with np.load(archive(original)) as old:
        assert old["format_version"] == (3 if positions == "sparse" else 2)
        assert "funding" not in old and "margin_call" in old
    compact = archive(original, compact=True)
    with np.load(compact) as saved:
        assert saved["format_version"] == 4
        omitted = json.loads(saved["metadata"].item())["zero_daily"]
        assert omitted and not set(omitted).intersection(saved.files)
        assert "margin_call" in omitted and "funding" not in omitted
    compact.seek(0)
    loaded = bt.Result.from_npz(compact)
    for key in METRICS:
        a, b = getattr(original, key), getattr(loaded, key)
        assert a.dtype == b.dtype and a.shape == b.shape
        assert a.tobytes() == b.tobytes()
        if key in omitted:
            assert b.strides == (0, 0) and b.base.nbytes == b.itemsize
            with pytest.raises(ValueError):
                b.setflags(write=True)
    assert loaded.funding is None
    for i in range(len(original.nav)):
        a, b = original[i], loaded[i]
        if positions == "sparse":
            for key in ("indptr", "cols", "shares"):
                assert (
                    getattr(a.positions, key).tobytes()
                    == getattr(b.positions, key).tobytes()
                )
            a, b = (replace(x, positions=x.positions.todense()) for x in (a, b))
        _assert_result_bitwise(a, b)
    with np.load(archive(loaded, compact=True)) as again:
        assert json.loads(again["metadata"].item())["zero_daily"] == omitted


def test_compact_preserves_user_planes_and_single_strategy_format():
    original = batch()
    negative = np.broadcast_to(np.array(-0.0), original.nav.shape)
    original = replace(
        original, financing_interest=negative, tax=np.zeros_like(original.nav)
    )
    loaded = bt.Result.from_npz(archive(original, compact=True))
    assert np.signbit(loaded.financing_interest).all()
    assert loaded.tax.flags.writeable and not loaded.tax.any()
    with np.load(archive(original[0], compact=True)) as single:
        assert single["format_version"] == 2


def test_optional_crypto_zeros_stay_enabled():
    market, plan, costs, cfg = scenario([[100], [100]], [[1], [0]], funding=[[1], [2]])
    result = bt.run_batch(market, [plan, _empty()], costs, cfg, threads=1)
    restored = bt.Result.from_npz(archive(result, compact=True))
    assert restored.funding.any()
    for field in CRYPTO_METRICS:
        assert getattr(restored, field).tobytes() == getattr(result, field).tobytes()
    assert restored.bankruptcy_deficit.strides == (0, 0)


@pytest.mark.parametrize(
    "invalid", [[], ["nav"], ["cash"], ["bogus"], ["tax", "tax"], [None], "tax"]
)
def test_invalid_zero_metadata_rejected(invalid):
    with np.load(archive(batch(), compact=True)) as saved:
        arrays = dict(saved)
    meta = json.loads(arrays["metadata"].item())
    meta["zero_daily"] = invalid
    stream = BytesIO()
    arrays["metadata"] = np.array(json.dumps(meta))
    np.savez(stream, **arrays)
    stream.seek(0)
    with pytest.raises(ValueError, match="zero_daily"):
        bt.Result.from_npz(stream)


def test_empty_sparse_batch_has_no_broadcast_payload():
    market, _, costs, cfg = _mixed_holdings()
    cfg = replace(cfg, record_positions="sparse", record_trades=True)
    original = bt.run_batch(market, [], costs, cfg)
    stream = archive(original, compact=True)
    with np.load(stream) as saved:
        assert saved["format_version"] == 3
    stream.seek(0)
    loaded = bt.Result.from_npz(stream)
    assert loaded.positions == loaded.trades == []
    for key in METRICS:
        assert getattr(loaded, key).shape == original.nav.shape


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("failure", ["write", "replace"])
def test_atomic_result_publication(tmp_path, monkeypatch, compact, failure):
    import os
    import zipfile

    result = batch("sparse", True)
    target = tmp_path / "result.npz"
    result.to_npz(tmp_path / "result", compact=compact)
    previous = target.read_bytes()
    assert previous == archive(result, compact=compact).read()
    original = zipfile.ZipFile.open
    interrupted = []

    def write(z, name, mode="r", *args, **kwargs):
        if mode == "w" and z.namelist():
            interrupted.append(z)
            raise OSError("injected failure")
        return original(z, name, mode, *args, **kwargs)

    def publish(*args):
        raise OSError("injected failure")

    with monkeypatch.context() as m:
        if failure == "write":
            m.setattr(zipfile.ZipFile, "open", write)
        else:
            m.setattr(os, "replace", publish)
        with pytest.raises(OSError, match="injected"):
            result.to_npz(str(target), compact=compact)
    if failure == "write":
        # NumPy 2.1 may otherwise leave ZipFile.__del__ seeking a closed stream.
        assert len(interrupted) == 1 and interrupted[0].fp is None
    assert list(tmp_path.iterdir()) == [target]
    assert target.read_bytes() == previous
    assert bt.Result.from_npz(target).nav.tobytes() == result.nav.tobytes()
    result.to_npz(target, compact=not compact)
    assert target.read_bytes() == archive(result, compact=not compact).read()
