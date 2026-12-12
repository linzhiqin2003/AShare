"""用合成 mmap 面板对照原转接、收益公式和逐日缓存。"""

import tracemalloc

import numpy as np
import portopt
import pytest

import ashare.risk.series as series
from ashare.risk import ModelCache, from_panel, model_series, risk_inputs
from ashare.risk.data import adjusted_returns
from ashare.risk.panel import industry_codes
from test.risk.test_from_panel import SMALL, FakeData, old_adapter, panel


def mmap_panel(tmp_path, t=137, n=48):
    p = panel(t, n)
    p._arrays["industry"] = p["industry"].astype(np.uint32)
    p["is_suspended"][40:42] = True
    p["is_listed"][63:65] = False
    for name, value in p._arrays.items():
        path = tmp_path / f"{name}.npy"
        np.save(path, value)
        p._arrays[name] = np.load(path, mmap_mode="r")
    return p


def test_mmap_fields_and_slice_allocations(tmp_path):
    p = mmap_panel(tmp_path, t=512, n=256)
    source, _ = from_panel(FakeData(p))
    for name, raw in (
        ("close", "close"),
        ("adj_factor", "adj_factor"),
        ("total_mv", "total_market_cap"),
        ("circ_mv", "float_market_cap"),
        ("is_suspended", "is_suspended"),
        ("is_listed", "is_listed"),
    ):
        a = source[name]
        assert np.shares_memory(a, p[raw]) and not a.flags.writeable

    for name, raw in (
        ("turnover_rate", "turnover"),
        ("pb", "pb"),
        ("pe_ttm", "pe_ttm"),
    ):
        a = source.fields[name]
        assert a.dtype == np.float64 and a.shape == p[raw].shape and len(a) == 512
        assert np.shares_memory(a._raw, p[raw]) and a._raw.dtype == np.float32
        tracemalloc.start()
        try:
            block = a[20:84]
            assert tracemalloc.get_traced_memory()[1] < block.nbytes * 2
        finally:
            tracemalloc.stop()
        for actual, expected in ((block, p[raw][20:84]), (a[20], p[raw][20])):
            assert actual.dtype == np.float64 and not actual.flags.writeable
            assert np.array_equal(actual, expected, equal_nan=True)
        assert np.array_equal(np.asarray(a), p[raw], equal_nan=True)

    assert source["industry"]._raw.dtype == np.int8
    assert source["industry"][0].dtype == np.int64
    assert not source["industry"][0].flags.writeable


def test_mutable_inputs_and_readonly_aliases_are_isolated():
    p = panel()
    owners = {name: p[name] for name in ("close", "pb", "industry", "is_listed")}
    # 只读 memoryview 的调用方仍持有可写数组。
    p._arrays["pb"] = np.asarray(memoryview(owners["pb"]).toreadonly())
    source, _ = risk_inputs(p)
    before = {name: source[name][2].copy() for name in owners}
    for name, owner in owners.items():
        owner[2] = 0
        assert np.array_equal(source[name][2], before[name], equal_nan=True)
        assert not source[name][2].flags.writeable


@pytest.mark.parametrize("kind", ["fundamental", "statistical"])
def test_models_prefixes_and_cache_snapshots_match_eager_adapter(tmp_path, kind):
    p = mmap_panel(tmp_path)
    eager, _ = old_adapter(p)
    source, config = from_panel(FakeData(p), **SMALL)
    with ModelCache(tmp_path / "old") as old, ModelCache(tmp_path / "new") as new:
        options = {"kind": kind, "config": config}
        if kind == "statistical":
            options["statistical_options"] = {"components": None}
        one = model_series(eager, cache=old, batch_size=1, threads=1, **options)
        many = model_series(source, cache=new, batch_size=64, threads=2, **options)
        for a, b in zip(one, many, strict=True):
            assert a.metadata["prefix_hash"] == b.metadata["prefix_hash"]
            assert (a.date, a.factors, a.metadata) == (b.date, b.factors, b.metadata)
            for field in ("B", "F", "D"):
                assert np.array_equal(
                    getattr(a, field), getattr(b, field), equal_nan=True
                )
        assert len(old.entries) == len(p.dates)
        assert old.entries == new.entries
    # 包含每个 .npz、最新 B、递推检查点和前缀索引。
    files = {f.name for f in old.directory.iterdir()}
    assert files == {f.name for f in new.directory.iterdir()}
    for name in files:
        assert (old.directory / name).read_bytes() == (
            new.directory / name
        ).read_bytes()


def reference_returns(source, end):
    price = np.asarray(source["close"][: end + 1], dtype=float) * np.asarray(
        source["adj_factor"][: end + 1], dtype=float
    )
    r = np.full_like(price, np.nan)
    good = (
        (price[:-1] > 0)
        & (price[1:] > 0)
        & np.isfinite(price[:-1])
        & np.isfinite(price[1:])
    )
    r[1:] = (
        np.divide(
            price[1:], price[:-1], out=np.full_like(price[1:], np.nan), where=good
        )
        - 1
    )
    listed = np.asarray(source["is_listed"][: end + 1], bool)
    r[~listed] = np.nan
    r[1:][~listed[:-1]] = np.nan
    return r


@pytest.mark.parametrize("t", [1, 2, 500])
def test_adjusted_returns_bitwise(t):
    rng = np.random.default_rng(54)
    close = rng.normal(12, 3, (t, 31)).astype(np.float32)
    close[::3, :4] = (np.nan, 0, -1, np.inf)
    adj = rng.uniform(0.5, 2.5, close.shape)
    adj[::7, 4:6] = (0, -1)
    listed = rng.random(close.shape) > 0.1
    listed[255:257, 6:9] = False
    source = {"close": close, "adj_factor": adj, "is_listed": listed}
    for end in {0, t // 2, t - 1}:
        assert np.array_equal(
            adjusted_returns(source, end),
            reference_returns(source, end),
            equal_nan=True,
        )


def test_adjusted_returns_temporary_memory():
    close = np.ones((2048, 128))
    source = {"close": close, "adj_factor": close, "is_listed": close.astype(bool)}
    tracemalloc.start()
    try:
        r = adjusted_returns(source, len(close) - 1)
        # 输出之外给 256 行价格、布尔掩码及 ufunc 留足空间。
        assert tracemalloc.get_traced_memory()[1] < r.nbytes * 1.5
    finally:
        tracemalloc.stop()


@pytest.mark.parametrize(
    "raw",
    [
        np.array([[0, 801999, 801010, 801999]], np.uint32),
        np.array([2_000_001, 0, 801010], np.uint64),
        np.array(801010, dtype=np.uint32),
        np.array([1, -8, 801010, 1], np.int32),
        np.array([0, np.inf, 0.25, 2.9, np.nan, -1.0]),
        np.zeros((2, 5), np.uint32),
        np.empty((0, 3), np.int32),
        np.array([2**53, 2**53 + 1, 2**53 + 3, 2**63 - 1, 2**64 - 1], dtype=np.uint64),
    ],
)
def test_industry_remap_matches_reference(raw):
    legacy = raw.astype(float)
    present = np.isfinite(legacy) & (legacy > 0)
    with np.errstate(invalid="ignore"):
        values = legacy[present].astype(np.int64)
    codes = np.unique(values)
    expected = np.full(raw.shape, -1, dtype=np.int64)
    expected[present] = np.searchsorted(codes, values)
    actual, labels = industry_codes(raw)
    assert isinstance(actual, np.ndarray) and actual.shape == raw.shape
    assert labels.dtype == actual.dtype == np.int64
    assert np.array_equal(actual, expected)
    assert np.array_equal(labels, codes)


@pytest.mark.parametrize(
    ("count", "dtype"),
    [(127, np.int8), (128, np.int16), (32767, np.int16), (32768, np.int32)],
)
def test_compact_industry_width(count, dtype):
    p = panel(t=1, n=count)
    p._arrays["industry"] = np.arange(1, count + 1, dtype=np.uint32)[None]
    source, _ = risk_inputs(p)
    assert source["industry"]._raw.dtype == dtype
    assert np.array_equal(source["industry"][0], np.arange(count))


def test_regression_uses_native_batch_views(monkeypatch):
    source, config = risk_inputs(panel(t=137), **SMALL)
    original_exposures = portopt.exposures_batch
    original_regress = series.cross_section_batch
    designs = None
    shared_days = []

    def expose(*args, **kwargs):
        nonlocal designs
        designs, est, cap = original_exposures(*args, **kwargs)
        return designs, est, cap

    def regress(r, b, *args):
        if len(r) > 1:
            assert b.flags.c_contiguous and np.shares_memory(b, designs)
            shared_days.append(len(r))
        return original_regress(r, b, *args)

    monkeypatch.setattr(portopt, "exposures_batch", expose)
    monkeypatch.setattr(series, "cross_section_batch", regress)
    list(model_series(source, config=config))
    assert max(shared_days) == 63


def test_compact_integer_lookup_peak(tmp_path):
    p = mmap_panel(tmp_path, t=512, n=1024)
    tracemalloc.start()
    try:
        source, _ = risk_inputs(p)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    # 两个查找表、紧凑结果及轴标签；单份全尺寸 float64 已经超过此预算。
    assert peak < 2 * 801_781 + source["industry"]._raw.nbytes + 512 * 1024


def test_bool_view_uses_logical_values_for_array_protocol():
    p = panel()
    flags = np.frombuffer(bytes([0, 2, 255]) * (p["pb"].size // 3), dtype=np.uint8)
    p._arrays["is_listed"] = flags.reshape(p["pb"].shape)
    source, _ = risk_inputs(p)
    a = source["is_listed"]
    assert np.shares_memory(a._raw, flags)
    assert a[0].dtype == bool and not a[0].flags.writeable
    expected = p["is_listed"].astype(bool)
    assert np.array_equal(np.asarray(a, dtype=np.int64), expected)
    assert np.array_equal(np.array(a, copy=True), expected)
    with pytest.raises(ValueError):
        np.asarray(a, copy=False)


def test_fortran_returns_preserve_reduction_order():
    rng = np.random.default_rng(539)
    close = np.asfortranarray(rng.uniform(1.0, 20.0, (550, 23)))
    source = {"close": close, "adj_factor": np.ones_like(close), "is_listed": close > 0}
    old = reference_returns(source, 549)
    new = adjusted_returns(source, 549)
    assert new.flags.f_contiguous == old.flags.f_contiguous
    assert np.array_equal(new, old, equal_nan=True)
    assert np.array_equal(np.nansum(new, axis=0), np.nansum(old, axis=0))
