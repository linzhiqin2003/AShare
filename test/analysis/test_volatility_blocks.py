"""容量分析按列工作，窗口仍从全历史前缀相减，缺失回填仍看完整截面。"""

import warnings

import numpy as np
import pytest

from ashare.analysis import impact_coefficients, volatility


def _full(r, window):
    valid = np.isfinite(r)
    x = np.where(valid, r, 0.0)

    def sums(values):
        c = np.vstack([np.zeros((1, r.shape[1])), np.cumsum(values, axis=0)])
        return c[window:-1] - c[: -window - 1]

    s1, s2, count = sums(x), sums(x * x), sums(valid.astype(float))
    with np.errstate(all="ignore"):
        var = (s2 - s1 * s1 / count) / (count - 1)
    var[count < max(5, window // 2)] = np.nan
    out = np.full(r.shape, np.nan)
    out[window:] = np.sqrt(np.maximum(var, 0))
    return out


@pytest.mark.parametrize("window", [1, 9, 20, 137, 256])
@pytest.mark.parametrize("layout", ["rows", "columns", "reversed"])
def test_volatility_and_cross_section_bits(window, layout):
    r = np.random.default_rng(140).normal(0.001, 0.025, (257, 1031))
    r[::4, ::5] = np.inf
    r[:150, 511:691] = np.nan
    r[:, :30] = -0.0
    r[128:, -1] = 1.0e8
    if layout == "columns":
        r = np.asfortranarray(r)
    elif layout == "reversed":
        r = r[:, ::-1]
    r.flags.writeable = False
    expected = _full(r, window)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(expected, axis=1)
    med = np.where(np.isfinite(med), med, 0.02)
    filled = 0.75 * np.where(np.isfinite(expected), expected, med[:, None])
    vol = volatility(None, window, r)
    impact = impact_coefficients(None, 0.75, window, r)
    for got, want in ((vol, expected), (impact, filled)):
        assert got.dtype == want.dtype and got.strides == want.strides
        assert got.tobytes() == want.tobytes()
        assert got.flags.owndata and got.flags.writeable


def test_large_history_does_not_accumulate_whole_panels(monkeypatch):
    r = np.ones((513, 1031))
    cumsum = np.cumsum
    calls = []

    def check(values, *args, **kwargs):
        calls.append(values.size)
        return cumsum(values, *args, **kwargs)

    monkeypatch.setattr(np, "cumsum", check)
    vol = volatility(None, 20, r)
    assert np.isnan(vol[:20]).all() and (vol[20:] == 0).all()
    assert calls and max(calls) <= 131_072


@pytest.mark.parametrize("policy", ["raise", "warn", "ignore"])
@pytest.mark.parametrize(
    ("left", "right"),
    [(1e190, 1e308), (1e190, 1e190), (1e-180, 1e-180), (1e154, 1e154)],
)
def test_extremes_preserve_warning_counts_and_first_exception(policy, left, right):
    wide = np.ones((270, 1091))
    wide[:, :2] = left
    wide[:, -1] = right

    def observe(r):
        with warnings.catch_warnings(record=True) as notes, np.errstate(all=policy):
            warnings.simplefilter("always")
            try:
                v = volatility(None, 20, r)
                result = v[:, [0, -1]].tobytes()
            except FloatingPointError as exc:
                result = (type(exc), str(exc))
        return result, [(w.category, str(w.message)) for w in notes]

    # 同一对极端列在窄面板中按原来的整表顺序计算。
    assert observe(wide) == observe(wide[:, [0, -1]].copy())
