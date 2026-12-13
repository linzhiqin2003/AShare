"""大特征库的索引、缓冲区和失败恢复回归。"""

import hashlib
import io
import tracemalloc

import numpy as np
import pytest

from ashare.factor import field
from ashare.ml import store
from test.ml.synthetic import SynthPanel


@pytest.mark.parametrize(
    "shape",
    [(0, 3), (3, 0), (33, 7), (7, 121), (100, 1), (314, 201), (4, 3000), (2304, 5)],
)
def test_positions_order_and_dtype(shape):
    mask = np.random.default_rng(87).random(shape) > 0.5
    for selected in (mask, mask[::-1, ::-1], np.asfortranarray(mask), ~mask):
        ptr, rows, cols = store._positions(selected)
        i, j = np.nonzero(selected)
        assert rows.dtype == cols.dtype == np.int32 and ptr.dtype == np.int64
        np.testing.assert_array_equal(ptr, np.r_[0, selected.sum(axis=1).cumsum()])
        assert rows.tobytes() == i.astype(np.int32).tobytes()
        assert cols.tobytes() == j.astype(np.int32).tobytes()


def test_dense_positions_do_not_keep_two_intp_copies():
    mask = np.ones((1024, 1024), bool)
    mask[::7, ::3] = False
    tracemalloc.start()
    try:
        arrays = store._positions(mask)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < sum(a.nbytes for a in arrays) + 2 * mask.size


def test_array_identity_uses_existing_contiguous_bytes():
    x = np.arange(1024 * 512, dtype=float).reshape(1024, 512)
    x[1, :4] = [np.nan, -0.0, np.inf, -np.inf]
    for a in (x, x[:, ::-3], x.T, x.astype(np.float32), x[:0]):
        expected = np.ascontiguousarray(a, dtype=np.float64)
        digest = hashlib.sha256(expected.tobytes()).hexdigest()
        assert store.feature_digest(a) == "array:" + store._sha(expected.shape, digest)
    tracemalloc.start()
    try:
        store.feature_digest(x)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < x.nbytes // 4


def test_failed_publication_keeps_prior_bytes_and_removes_temporary(
    tmp_path, monkeypatch
):
    path = tmp_path / "column.f32"
    path.write_bytes(b"original")

    def fail(*args):
        raise OSError("cannot sync")

    monkeypatch.setattr(store.os, "fsync", fail)
    with pytest.raises(OSError, match="cannot sync"):
        store._write_atomic(path, b"new")
    assert path.read_bytes() == b"original"
    assert list(tmp_path.iterdir()) == [path]


def test_empty_prefix_can_grow_and_matches_original_archive(tmp_path):
    values = np.random.default_rng(19).normal(size=(90, 10))
    mask = values > -1.5
    mask[:35] = False
    features = {"value": field("x")}
    options = dict(root=tmp_path, incremental=True, universe_id="test")

    def source(t):
        return SynthPanel({"x": values[:t]}, range(t), range(10), version=f"v{t}")

    previous = store.build(features, source(35), mask[:35], **options)
    assert previous.n_samples == 0
    result = store.build(features, source(90), mask, **options)
    full = store.build(features, source(90), mask, memory=True)
    assert result.column("value").tobytes() == full.column("value").tobytes()
    archive = io.BytesIO()
    np.savez(archive, day_ptr=full.day_ptr, rows=full.rows, cols=full.cols)
    assert (result.path / "index.npz").read_bytes() == archive.getvalue()
    assert (
        next(result.path.glob("*.f32")).read_bytes() == full.column("value").tobytes()
    )


def test_index_write_failure_never_exposes_partial_archive(tmp_path, monkeypatch):
    shape = (29, 32)
    panel = SynthPanel({"x": np.ones(shape)}, range(29), range(32))

    def stop(handle, **fields):
        handle.write(b"partial")
        raise OSError("archive interrupted")

    monkeypatch.setattr(store.np, "savez", stop)
    with pytest.raises(OSError, match="archive interrupted"):
        store.build({"value": field("x")}, panel, np.ones(shape, bool), root=tmp_path)
    assert {p.name for p in tmp_path.rglob("*") if p.is_file()} == {"lock"}


@pytest.mark.parametrize("readonly", [False, True])
def test_passthrough_preprocessor_does_not_modify_array_features(readonly):
    # 原先无去极值、无标准化、保留缺失时遮罩直接写入调用者的数组。
    x = np.array([[1.0, -0.0, np.nan], [2.0, np.inf, 3.0]])
    mask = np.array([[True, True, False], [False, True, True]])
    x.setflags(write=not readonly)
    before = x.tobytes()
    opts = store.Preprocess(winsor=None, standardize=None, fill="none")
    result = opts.apply(x, mask)
    assert result.tobytes() == np.where(mask, x, np.nan).tobytes()
    assert x.tobytes() == before
    assert not np.shares_memory(result, x)


def test_finite_probe_checks_selected_cells_until_first_hit():
    mask = np.zeros((555, 2000), dtype=bool)
    values = np.full(mask.shape, np.inf)
    mask[0, -1] = True
    mask[-1] = True
    values[200] = 3
    with pytest.raises(ValueError, match="全部缺失"):
        store._require_values("x", values, mask)
    values[0, -1] = 0
    store._require_values("x", values, mask)
    mask[:] = True
    values[-1, 0] = 0
    tracemalloc.start()
    try:
        store._require_values("x", values, mask)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 256 * 1024


@pytest.mark.parametrize("winsor", [None, "quantile", "mad"])
@pytest.mark.parametrize("standardize", [None, "zscore", "rank"])
@pytest.mark.parametrize("neutralize", [(), ("industry", "size")])
@pytest.mark.parametrize("fill", ["none", "zero"])
def test_preprocessing_preserves_every_output_bit(
    winsor, standardize, neutralize, fill
):
    import panelops

    rng = np.random.default_rng(303)
    x = rng.standard_normal((15, 128))
    x[1] = np.nan
    x[2, ::13] = np.inf
    x[3, ::17] = -0.0
    x[4, ::3] = -np.nan
    mask = rng.random(x.shape) > 0.4
    mask[5] = False
    groups = rng.integers(0, 7, x.shape)
    size = rng.normal(size=x.shape)
    options = store.Preprocess(
        winsor=winsor, standardize=standardize, neutralize=neutralize, fill=fill
    )
    expected = x.copy()
    if winsor == "quantile":
        expected = panelops.cs_winsor_quantile(
            expected, lower=options.lower, upper=options.upper, mask=mask
        )
    elif winsor == "mad":
        expected = panelops.cs_winsor_mad(expected, scale=options.mad_scale, mask=mask)
    if neutralize:
        expected = panelops.cs_neutralize(
            expected, exposures=[size], groups=groups, mask=mask
        )
    if standardize == "zscore":
        expected = panelops.cs_zscore(expected, mask=mask)
    elif standardize == "rank":
        expected = panelops.cs_rank(expected, normalize=True, mask=mask) - 0.5
    if fill == "zero":
        expected = np.where(mask & ~np.isfinite(expected), 0.0, expected)
    expected[~mask] = np.nan
    x.setflags(write=False)
    actual = options.apply(x, mask, dict(groups=groups, size=size))
    assert actual.dtype == expected.dtype and actual.tobytes() == expected.tobytes()
