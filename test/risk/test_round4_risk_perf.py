"""Differential and scheduling regressions for the Round 4 risk kernels."""

import hashlib
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import portopt
import pytest

from ashare.risk import cache as cache_module
from ashare.risk import kernels
from ashare.risk.cache import ModelCache
from ashare.risk.data import FIELDS, adjusted_returns
from ashare.risk.fundamental import (
    _exposures_reference,
    exposures_at,
    specific_variance,
)
from ashare.risk.rolling import RollingDescriptors
from ashare.risk.series import _prefix_chain, model_series
from ashare.risk.specific import SpecificMoments, direct_variances
from ashare.risk.window import WindowVariances
from test.risk.test_risk_review import config
from test.risk.test_series import source
from test.risk.test_specific_incremental import adversarial_panel


@pytest.mark.parametrize("n,t", [(131, 291), (8208, 6)])
def test_rolling_batch_checkpoint_bits(n, t):
    # A contiguous NumPy reduction over 8208 stocks does not break at 8192.
    # The smaller case crosses every expiration and wraps the CMRA prefix ring.
    p = source(t, n)
    rng = np.random.default_rng(4032)
    r = rng.normal(0, 0.021, (t, n))
    r[:2, 0] = np.nan
    r[10:20, 1] = np.inf
    p.fields["risk_free"] = rng.normal(0.0002, 0.00001, (t, n))[:, ::-1]
    p.fields["turnover_rate"] = p["turnover_rate"][:, ::-1]
    c = config(min_listing_days=1, beta_window=15, momentum_window=17, momentum_skip=4)
    ages = p["is_listed"].cumsum(0, dtype=np.int32)
    old, new, restored = (RollingDescriptors(p, r, c, ages) for _ in range(3))
    for days in (range(t // 2), range(t // 2, t)):
        new = restored if days.start else new
        batch = new.batch(days, threads=4)
        for i, day in enumerate(days):
            for name, expected in old._at_reference(day).items():
                np.testing.assert_array_equal(
                    batch[name][i].view(np.int64), expected.view(np.int64)
                )
        checkpoint = new.checkpoint()
        for name, expected in old.checkpoint().items():
            assert checkpoint[name].tobytes() == expected.tobytes(), name
        restored.restore(old.checkpoint())


@pytest.mark.parametrize("degenerate", [False, True])
def test_exposure_fits_and_single_day_replay(degenerate):
    p = source(39, 130)
    c = config(min_listing_days=4)
    r = adjusted_returns(p, 38)
    p.fields["industry"] = np.broadcast_to(np.arange(130) % 3 - 1, r.shape)
    p.fields["pb"] = np.where(p["industry"] == -1, np.nan, p["pb"])
    p.fields["pe_ttm"] = np.where(p["industry"] == 0, 0.0, -p["pe_ttm"])
    if degenerate:
        # Constant size in each industry. Even when just one group is observed,
        # the SVD must recover its fitted values and the global minimum-norm fit.
        p.fields["total_mv"] = np.where(p["industry"] == -1, 10.0, 1.0)
    else:
        p.fields["total_mv"] = np.where(np.arange(130) % 41 == 0, np.nan, p["total_mv"])
    listed = p["is_listed"].copy()
    listed[0] = False
    p.fields["is_listed"] = listed
    r = adjusted_returns(p, 38)
    ages = listed.cumsum(0, dtype=np.int32)
    ex = np.random.default_rng(4).normal(size=(39, 130, 3))[:, :, ::-1]
    ex[5:, ::4, 1] = np.nan
    ex[:, :, 2] = np.where(p["industry"] == 1, ex[:, :, 2], np.nan)
    names = ("a", "b", "c")
    models = list(
        model_series(p, config=c, threads=4, external=ex, external_names=names)
    )
    single = list(
        model_series(p, config=c, threads=1, external=ex, external_names=names)
    )
    for day in (0, 2, 20, 38):
        expected = _exposures_reference(
            p,
            day,
            c,
            ex,
            names,
            ages,
            RollingDescriptors(p, r, c, ages)._at_reference(day),
        )
        actual = exposures_at(p, r, day, c, ex, names)
        assert actual[1] == expected[1]
        np.testing.assert_allclose(actual[0], expected[0], atol=1e-12, rtol=1e-12)
        for a, b in zip(actual[2:], expected[2:], strict=True):
            np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(
            actual[0], exposures_at(p, r, day, c, ex, names, listing_ages=ages)[0]
        )
        np.testing.assert_array_equal(actual[0], models[day].B)
        for field in ("B", "F", "D"):
            np.testing.assert_array_equal(
                getattr(single[day], field), getattr(models[day], field)
            )


@pytest.mark.parametrize("half", [9.0, 50.0])
def test_moment_blocks_tail_guard_and_replay(half):
    c = config(
        history=99,
        specific_reanchor_days=67,
        specific_half_life=half,
        specific_corr_half_life=50.0,
    )
    x = adversarial_panel(240, 133, 681)
    daily = SpecificMoments(x.shape[1], c)
    for day, row in enumerate(x):
        daily.push(day, row)
        got = daily.variances(day)
        if day in (31, 32, 65, 66, 67, 98, 99, 129, 133, 134, 235):
            start = max(0, day - c.history + 1)
            direct = direct_variances(x[start : day + 1], c)
            for actual, expected in zip(got[:3], direct, strict=True):
                np.testing.assert_allclose(actual, expected, atol=0, rtol=1e-12)
                np.testing.assert_array_equal(actual[[2, 4]], expected[[2, 4]])
            replay = SpecificMoments(x.shape[1], c)
            for old in range(start, day + 1):
                replay.push(old, x[old])
            for actual, recovered in zip(got, replay.variances(day), strict=True):
                np.testing.assert_array_equal(actual, recovered)
    assert daily.fallback_columns > 0


def _specific_reference(v, b, cap, est, c):
    base, corr0, corrnw, count = v
    ratio = np.divide(
        corrnw, corr0, out=np.ones_like(base), where=corr0 > c.variance_floor
    )
    vol = np.sqrt(np.maximum(base * ratio, c.variance_floor))
    est = est & np.isfinite(cap) & (cap > 0)
    reliable = est & (count >= c.structural_days) & (base > c.variance_floor)
    structural = np.full(len(cap), np.sqrt(c.cold_specific_variance))
    if reliable.sum() >= 2:
        root = np.sqrt(np.sqrt(cap[reliable]) / np.mean(np.sqrt(cap[reliable])))
        coef = np.linalg.lstsq(
            b[reliable] * root[:, None], np.log(vol[reliable]) * root, rcond=1e-12
        )[0]
        fit = b @ coef
        structural = np.exp(np.clip(fit, -20, 5)) * np.mean(
            np.exp(np.log(vol[reliable]) - fit[reliable])
        )
    gamma = np.where(
        base > c.variance_floor, np.minimum(1, count / c.structural_days), 0
    )
    vol = gamma * vol + (1 - gamma) * structural
    ix = np.flatnonzero(est)
    if len(ix):
        for group in np.array_split(
            ix[np.argsort(cap[ix], kind="stable")], min(10, len(ix))
        ):
            avg = np.average(vol[group], weights=cap[group])
            spread = np.sqrt(np.mean((vol[group] - avg) ** 2))
            dist = c.shrinkage * np.abs(vol[group] - avg)
            weight = dist / np.maximum(dist + spread, 1e-30)
            vol[group] = (1 - weight) * vol[group] + weight * avg
    return np.maximum(c.variance_floor, vol**2)


@pytest.mark.parametrize(
    "design", ["regular", "duplicate", "industry", "near", "empty", "singleton"]
)
def test_specific_variance_structural_and_stable_deciles(design):
    rng = np.random.default_rng(391)
    n = 87
    c = config(structural_days=16, shrinkage=0.8)
    b = rng.normal(size=(n, 5))
    if design == "duplicate":
        b[:, 2] = b[:, 1]
    if design == "near":
        b[:, 2] = b[:, 1] + 1e-13 * b[:, 2]
    if design == "industry":
        b = np.column_stack((np.ones(n), np.eye(7)[np.arange(n) % 7], b))
    cap = rng.integers(1, 5, n).astype(float)
    cap[2] = np.nan
    est = np.ones(n, bool)
    x = rng.normal(0, 0.02, (23, n))
    x[:-4, ::3] = np.nan
    if design in ("empty", "singleton"):
        est[:] = False
        est[1] = design == "singleton"
    if design == "industry":
        est[np.arange(n) % 7 == 4] = False
    v = WindowVariances(*direct_variances(x, c), np.isfinite(x).sum(0))
    expected = _specific_reference(v, b, cap, est, c)
    for arg in (v, x):
        actual, base = specific_variance(arg, b, cap, c, est)
        np.testing.assert_array_equal(base, v.base)
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0)


def test_specific_final_d_incremental_mode_and_append(tmp_path):
    p = source(155, 97)
    c = config(history=79, specific_reanchor_days=41)
    baseline = list(model_series(p, config=replace(c, specific_incremental=False)))
    actual = list(model_series(p, config=c))
    for left, right in zip(actual, baseline, strict=True):
        np.testing.assert_allclose(left.D, right.D, rtol=1e-12, atol=0)
    list(model_series(p, end=137, cache=tmp_path, config=c))
    for left, right in zip(
        model_series(p, start=137, cache=tmp_path, config=c), actual[137:], strict=True
    ):
        for field in ("B", "F", "D"):
            np.testing.assert_array_equal(getattr(left, field), getattr(right, field))


@pytest.mark.parametrize("k", [1, 42, 67])
def test_factor_covariance_psd_and_lag_orientation(k):
    rng = np.random.default_rng(17)
    x = rng.normal(size=(110, k))[:, ::-1]
    x[12::13, ::2] = np.nan
    if k > 1:
        x[:, 0] = np.nan
        x[:, 2] = x[:, 1]
    f = portopt.factor_covariance(x, 13.0, 81.0, 5, 2)
    np.testing.assert_allclose(
        f, kernels.factor_covariance(x, 13.0, 81.0, 5, 2), atol=1e-13, rtol=0
    )
    np.testing.assert_array_equal(f, f.T)
    assert np.linalg.eigvalsh(f).min() >= -1e-13


def test_prefix_old_format_bytes_for_strided_and_missing_fields():
    p = source(12, 35)
    ex = np.zeros((12, 35, 4))[:, :, ::2]
    p.fields["pb"] = p["pb"][:, ::-1]
    expected = []
    prefix = b""
    for day in range(12):
        h = hashlib.sha256(prefix)
        h.update(str(p.dates[day]).encode())
        for key in FIELDS:
            if key in p.fields:
                v = np.ascontiguousarray(p[key][day])
                h.update(key.encode() + v.dtype.str.encode() + v.tobytes())
        h.update(ex[day].tobytes())
        prefix = h.digest()
        expected.append(prefix)
    assert _prefix_chain(p, ex, 12, None, 4) == expected


def test_cache_parallel_compression_and_ordered_publication(tmp_path, monkeypatch):
    model = next(model_series(source(4, 8), config=config()))
    state = {k: np.array([1.0]) for k in cache_module.STATE_FIELDS}
    original = cache_module._savez
    started, allow = threading.Barrier(3), threading.Event()

    def gate(stream, arrays, *args):
        if "D" in arrays:
            started.wait(10)
            allow.wait(10)
        original(stream, arrays, *args)

    monkeypatch.setattr(cache_module, "_savez", gate)
    with ModelCache(tmp_path) as cache, ThreadPoolExecutor(1) as reader:
        for day in range(2):
            cache.save(f"{day:064x}", model, state, day=day, latest=True)
        started.wait(10)
        waiting = reader.submit(cache.load, f"{1:064x}", day=1)
        try:
            assert not list(tmp_path.glob("*.npz"))
            assert not waiting.done()
        finally:
            allow.set()
        got, _ = waiting.result(10)
        np.testing.assert_array_equal(got.B, model.B)
        assert cache._latest(f"{1:064x}") is not None
        assert cache._latest(f"{0:064x}") is None


def test_cache_parallel_failures_wake_path_waiters(tmp_path, monkeypatch):
    model = next(model_series(source(4, 8), config=config()))
    cache = ModelCache(tmp_path)
    barrier = threading.Barrier(3)
    release = threading.Event()
    failure = OSError("test write error")

    def fail(stream, arrays):
        barrier.wait(10)
        release.wait(10)
        raise failure

    monkeypatch.setattr(cache_module, "_savez", fail)
    state = {k: np.array([1.0]) for k in cache_module.STATE_FIELDS}
    for day in range(2):
        cache.save(f"{day:064x}", model, state, day=day, latest=False)
    barrier.wait(10)
    with ThreadPoolExecutor(1) as reader:
        result = reader.submit(cache.load, f"{1:064x}", day=1, with_model=False)
        release.set()
        for finish in (result.result, cache.flush, cache.close):
            with pytest.raises(RuntimeError, match="风险模型缓存写入失败") as caught:
                finish()
            assert caught.value.__cause__ is failure
    assert not list(tmp_path.glob("*.npz"))


def test_cache_fork_while_registration_lock_is_held(tmp_path):
    from test.risk.test_review_fixes import _PREAMBLE, _run

    result = _run(
        _PREAMBLE
        + f"""
cache = ModelCache({str(tmp_path)!r})
cache.save("a"*64, model(0), STATE, day=0, latest=False)
cache.flush()
held, release = threading.Event(), threading.Event()
def hold():
    with cache._lock:
        held.set()
        release.wait(25)
worker = threading.Thread(target=hold)
worker.start()
assert held.wait(5)
pid = os.fork()
if pid == 0:
    cache.save("b"*64, model(1), STATE, day=1, latest=False)
    cache.close()
    os._exit(0)
try:
    assert wait_child(pid) == 0
finally:
    release.set()
    worker.join()
cache.close()
"""
    )
    assert result.returncode == 0, result.stderr


def test_reused_moment_engine_changes_dimensions_and_parameters():
    rng = np.random.default_rng(394)
    engine = portopt.SpecificMomentsEngine()
    for n, h, lags in [(8, 20.0, 1), (64, 9.0, 3), (64, 9.0, 0)]:
        x = rng.normal(size=(75, n))
        shift = x.mean(0)
        for t in (74, 75):
            actual, _ = engine.variances(x[:t], t - 1, shift, h, 40.0, lags, 1e-10)
            fresh, _ = portopt.SpecificMomentsEngine().variances(
                x[:t], t - 1, shift, h, 40.0, lags, 1e-10
            )
            np.testing.assert_array_equal(actual, fresh)


def test_constant_large_descriptor_and_custom_industry_labels():
    p = source(7, 135)
    c = config()
    r = adjusted_returns(p, 6)
    ages = p["is_listed"].cumsum(0)
    ex = np.full((*r.shape, 1), 1e15)
    actual = exposures_at(p, r, 6, c, ex, ("constant",))
    np.testing.assert_array_equal(actual[0][:, -1], np.zeros(135))
    p.fields["industry"] = p["industry"].astype(str)
    labels = tuple(str(v) for v in c.industry_codes)
    custom = replace(c, industry_codes=labels)
    fallback = exposures_at(p, r, 6, custom, ex, ("constant",), listing_ages=ages)
    np.testing.assert_allclose(fallback[0], actual[0], atol=1e-12, rtol=1e-12)
    np.testing.assert_array_equal(
        list(model_series(p, config=custom, external=ex, external_names=("constant",)))[
            -1
        ].B,
        fallback[0],
    )


@pytest.mark.parametrize(
    "returns32,cap32", [(True, True), (True, False), (False, True)]
)
def test_mixed_precision_inputs_and_trimmed_market_buffers(returns32, cap32):
    p = source(267, 67)
    p.fields["total_mv"] = p["total_mv"].astype(np.float32 if cap32 else np.float64)
    p.fields["turnover_rate"] = p["turnover_rate"].astype(np.float32)
    p.fields["risk_free"] = np.full((267, 67), 0.00012, np.float32)
    r = adjusted_returns(p, 266).astype(np.float32 if returns32 else np.float64)
    c = config()
    ages = p["is_listed"].cumsum(0, dtype=np.int32)
    reference = RollingDescriptors(p, r, c, ages)
    reference._at_reference(40)
    checkpoint = reference.checkpoint()
    raw = portopt.rolling_descriptors_batch(
        checkpoint,
        r,
        p["total_mv"],
        p["is_listed"],
        p["is_suspended"],
        p["turnover_rate"],
        ages,
        266,
        risk_free=p["risk_free"],
        min_listing_days=c.min_listing_days,
        min_descriptor_days=c.min_descriptor_days,
    )
    for i, t in enumerate(range(41, 267)):
        expected = reference._at_reference(t)
        for name in expected:
            np.testing.assert_array_equal(
                raw[name][i], expected[name], err_msg=f"{t} {name}"
            )
    for key, value in reference.checkpoint().items():
        np.testing.assert_array_equal(checkpoint[key], value, err_msg=key)


@pytest.mark.parametrize("n", [1, 13])
def test_short_panel_guard_uses_original_numpy_reduction(n):
    c = config(history=71, specific_half_life=11.0, specific_corr_half_life=20.0)
    x = 5.0 + np.random.default_rng(42).normal(0, 1e-5, (71, n))
    x[::7] = np.nan
    moments = SpecificMoments(n, c)
    for day, row in enumerate(x):
        moments.push(day, row)
    result = moments.variances(70)
    assert moments.fallback_columns == n
    for value, h, lags in zip(
        result[:3], (11.0, 20.0, 20.0), (0, 0, c.specific_lags), strict=True
    ):
        np.testing.assert_array_equal(value, kernels.ew_variance(x, h, lags))


def test_signed_zero_market_reduction():
    p = source(5, 7)
    c = config(min_listing_days=1)
    r = np.full((5, 7), -0.0)
    ages = np.ones(r.shape, dtype=np.int32)
    native, ref = (RollingDescriptors(p, r, c, ages) for _ in range(2))
    native.at(4)
    ref._at_reference(4)
    np.testing.assert_array_equal(
        native.market.view(np.int64), ref.market.view(np.int64)
    )


def test_append_rebuilds_missing_exposure_without_rewinding_checkpoint(tmp_path):
    p, c = source(45, 70), config()
    full = list(model_series(p, config=c))
    with ModelCache(tmp_path) as cache:
        list(model_series(p, config=c, end=41, cache=cache))
        (tmp_path / ".checkpoint.cache").unlink()
        tail = list(model_series(p, config=c, start=41, cache=cache))
        assert int(cache.checkpoint(cache.entries[44])["day"]) == 44
        for left, right in zip(full[41:], tail, strict=True):
            for field in ("B", "F", "D"):
                np.testing.assert_array_equal(
                    getattr(left, field), getattr(right, field)
                )


def test_portopt_single_day_and_batch_entry_points():
    p, c = source(65, 70), config()
    r = adjusted_returns(p, 64)
    r[p["is_suspended"]] = np.nan
    ages = p["is_listed"].cumsum(0, dtype=np.int32)
    raw = RollingDescriptors(p, r, c, ages).at(64)
    actual = portopt.exposures_at(
        p["total_mv"][-1],
        p["is_listed"][-1],
        p["is_suspended"][-1],
        ages[-1],
        p["industry"][-1],
        c.industry_codes,
        p["pb"][-1],
        p["pe_ttm"][-1],
        raw,
        min_listing_days=c.min_listing_days,
        min_descriptor_days=c.min_descriptor_days,
    )
    expected = exposures_at(p, r, 64, c)
    for a, b in zip(actual, (expected[0], *expected[2:]), strict=True):
        np.testing.assert_array_equal(a, b)


def test_rolling_log1p_contiguous_dispatch_across_strided_and_1d_rf(monkeypatch):
    """回归：GitHub x86 AVX-512 上 NumPy DOUBLE_log1p_X86_V4 对负步长回退标量 libm，
    导致 1D 参考路径与 2D 缓冲批处理在 cmra_prefix 上出现 1 ULP 偏差。
    所有 log1p 调用（含 1D/2D 逆序 risk_free 与 Fortran 序 returns）必须走同一步长分支。"""
    real_log1p = np.log1p

    def avx512_dispatch_sim(x, *args, **kwargs):
        out = real_log1p(x, *args, **kwargs)
        if np.ndim(x) > 0:
            arr = np.asarray(x)
            # 模拟 DOUBLE_log1p_X86_V4：负步长 1D/单行 2D 回退标量 libm（与 SVML 差 1 ULP）。
            is_negative_inner = any(s < 0 for s in arr.strides)
            single_inner = arr.ndim == 1 or (arr.ndim == 2 and arr.shape[0] == 1)
            if is_negative_inner and single_inner:
                return np.nextafter(out, np.inf)
        elif isinstance(x, np.floating):
            # 0D NumPy 标量若不经连续数组包装，也可能与数组向量路径存在 1 ULP 偏差。
            return np.nextafter(out, np.inf)
        return out

    monkeypatch.setattr(np, "log1p", avx512_dispatch_sim)

    t, n = 40, 31
    rng = np.random.default_rng(4032)
    c = config(min_listing_days=1, beta_window=15, momentum_window=17, momentum_skip=4)

    # 1. 2D 负步长 risk_free + Fortran 序 returns：参考、逐日 at、批量 batch 逐位一致
    p = source(t, n)
    r = np.asfortranarray(rng.normal(0, 0.021, (t, n)))
    p.fields["risk_free"] = rng.normal(0.0002, 0.00001, (t, n))[:, ::-1]
    ages = p["is_listed"].cumsum(0, dtype=np.int32)
    ref, daily, batched = (RollingDescriptors(p, r, c, ages) for _ in range(3))
    out_batch = batched.batch(range(t), threads=2)
    for day in range(t):
        exp = ref._at_reference(day)
        got_day = daily.at(day)
        for name, expected in exp.items():
            np.testing.assert_array_equal(
                out_batch[name][day].view(np.int64), expected.view(np.int64)
            )
            np.testing.assert_array_equal(
                got_day[name].view(np.int64), expected.view(np.int64)
            )
    for name, expected in ref.checkpoint().items():
        assert batched.checkpoint()[name].tobytes() == expected.tobytes(), name
        assert daily.checkpoint()[name].tobytes() == expected.tobytes(), name

    # 2. 1D 逆序 risk_free（时间序列）：参考、逐日 at、批量 batch 逐位一致
    p1 = source(t, n)
    r1 = rng.normal(0, 0.021, (t, n))
    p1.fields["risk_free"] = rng.normal(0.0002, 0.00001, (t,))[::-1]
    ages1 = p1["is_listed"].cumsum(0, dtype=np.int32)
    ref1, daily1, batched1 = (RollingDescriptors(p1, r1, c, ages1) for _ in range(3))
    out_batch1 = batched1.batch(range(t), threads=2)
    for day in range(t):
        exp = ref1._at_reference(day)
        got_day = daily1.at(day)
        for name, expected in exp.items():
            np.testing.assert_array_equal(
                out_batch1[name][day].view(np.int64), expected.view(np.int64)
            )
            np.testing.assert_array_equal(
                got_day[name].view(np.int64), expected.view(np.int64)
            )
    for name, expected in ref1.checkpoint().items():
        assert batched1.checkpoint()[name].tobytes() == expected.tobytes(), name
        assert daily1.checkpoint()[name].tobytes() == expected.tobytes(), name
