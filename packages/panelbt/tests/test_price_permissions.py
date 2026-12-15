"""Directional masks for wide, narrow, mixed-layout and read-only market data."""

import numpy as np
import pytest
from panelbt.markets.ashare import PRICE_TOL, price_permissions, tradability


def reference(p, h, lo, up, down, stop):
    valid = np.isfinite(p) & (p > 0) & ~stop
    buy = valid & ~(np.isfinite(up) & (p >= up - PRICE_TOL))
    sell = valid & ~(np.isfinite(down) & (p <= down + PRICE_TOL))
    one = np.isfinite(h) & np.isfinite(lo) & (np.abs(h - lo) <= PRICE_TOL)
    locked_up = one & np.isfinite(up) & (h >= up - PRICE_TOL)
    locked_down = one & np.isfinite(down) & (lo <= down + PRICE_TOL)
    return (buy, sell), (buy & ~locked_up, sell & ~locked_down)


@pytest.mark.parametrize("order", ["C", "F", "mixed"])
@pytest.mark.parametrize(
    "shape", [(32, 8), (32, 4096), (257, 521), (5, 17, 3527), (133, 4097)]
)
def test_price_permissions_match_unblocked_formulas(shape, order):
    rng = np.random.default_rng(138)
    data = [
        rng.choice([np.nan, -0.0, 0.0, 9.0, 10.0, 10.005, 11.0, 12.0], size=shape)
        for _ in range(5)
    ]
    data.append(rng.random(size=shape) < 0.15)
    if order == "F":
        data = [a.copy(order="F") for a in data]
    elif order == "mixed":
        data[1] = data[1].copy(order="F")
        data[2] = data[2][::-1]
    for a in data:
        a.flags.writeable = False
    expected = reference(*data)
    actual = (price_permissions(data[0], *data[3:]), tradability(*data))
    for pair, target in zip(actual, expected, strict=True):
        assert not np.shares_memory(*pair)
        for a, b in zip(pair, target, strict=True):
            assert a.shape == b.shape and a.dtype == np.bool_
            assert a.strides == b.strides and a.flags.writeable
            assert a.tobytes() == b.tobytes()


@pytest.mark.parametrize("block", [65536, 262144])
def test_half_cent_boundaries_and_unavailable_sides(block):
    n = 2 * block + 7
    p = np.full(n, 10.0)
    up, down = np.full(n, 11.0), np.full(n, 9.0)
    h, lo = np.full(n, 10.5), np.full(n, 9.5)
    stop = np.zeros(n, bool)
    p[block - 2] = np.nextafter(11.0 - PRICE_TOL, 0)
    p[block - 1] = 11.0 - PRICE_TOL
    p[block] = 9.0 + PRICE_TOL
    p[block + 1] = np.nextafter(9.0 + PRICE_TOL, 10)
    h[-7] = lo[-7] = 11
    h[-6] = lo[-6] = 9
    h[-5] = lo[-5] = 11
    up[-5] = np.inf
    h[-4] = lo[-4] = 9
    down[-4] = np.nan
    stop[-3] = True
    p[-2:] = [np.nan, -np.inf]
    buy, sell = tradability(p, h, lo, up, down, stop)
    assert buy[block - 2 : block + 2].tolist() == [True, False, True, True]
    assert sell[block - 2 : block + 2].tolist() == [True, True, False, True]
    assert buy[-7:].tolist() == [False, True, True, True, False, False, False]
    assert sell[-7:].tolist() == [True, False, True, True, False, False, False]


def test_same_size_different_shape_still_raises():
    a = np.ones((257, 521))
    with pytest.raises(ValueError, match="tradability: all inputs"):
        tradability(a, a, a.T, a, a, a)
    with pytest.raises(ValueError, match="price_permissions: all inputs"):
        price_permissions(a, a, a.T, a)


def test_permission_floating_point_exceptions_are_preserved():
    p = np.full(140_000, 10.0)
    lo, hi = p.copy(), p.copy()
    stop = np.zeros(len(p), dtype=bool)
    hi[-1], lo[-1] = np.finfo(float).max, -np.finfo(float).max
    with np.errstate(over="raise"), pytest.raises(FloatingPointError):
        tradability(p, hi, lo, p, p, stop)
    hi[-1] = lo[-1] = np.inf
    with np.errstate(invalid="raise"), pytest.raises(FloatingPointError):
        tradability(p, hi, lo, p, p, stop)
    upper = p.copy()
    upper.view(np.uint64)[-1] = 0x7FF0000000000001
    with np.errstate(invalid="raise"), pytest.raises(FloatingPointError):
        price_permissions(p, upper, p, stop)


@pytest.mark.parametrize("aligned", [True, False])
def test_noncanonical_stop_bytes_and_unaligned_inputs(aligned):
    n = 140_000
    raw = np.arange(n, dtype=np.uint8)
    stop = raw.view(np.bool_)
    buf = np.zeros(8 * n + 1, np.uint8)
    p = np.ndarray((n,), dtype=float, buffer=buf, offset=0 if aligned else 1)
    p.fill(10.0)
    p.flags.writeable = raw.flags.writeable = False
    stop.flags.writeable = False
    for buy, sell in (
        price_permissions(p, p + 1, p - 1, stop),
        tradability(p, p, p, p + 1, p - 1, stop),
    ):
        assert buy.tobytes() == (raw == 0).tobytes()
        assert sell.tobytes() == (raw == 0).tobytes()


def test_permission_writer_rejects_wrong_lengths_before_writing():
    from panelbt import _core

    p = np.full(23, 10.0)
    stop = np.zeros(23, dtype=np.uint8)
    for length in (22, 24):
        for field in range(8):
            args = [p, p, p, stop, stop.copy(), stop.copy(), p, p]
            args[field] = np.zeros(length, args[field].dtype)
            args[4].fill(7)
            args[5].fill(7)
            with pytest.raises(ValueError, match="permission length mismatch"):
                _core.fill_permissions(
                    *args[:4], tuple(args[4:6]), PRICE_TOL, tuple(args[6:])
                )
            assert np.all(args[4] == 7) and np.all(args[5] == 7)


def test_native_permissions_distinguish_quiet_nan_and_exceptional_prices():
    from panelbt import _core

    n = 3 * 16384 + 1
    p = np.full(n, 10.0)
    up, down = p + 1, p - 1
    up[162] = down[172] = np.nan
    up[42] = p[42] + PRICE_TOL
    down[43] = p[43] - PRICE_TOL
    low = p - 0.1
    high = p + 0.1
    high[16384] = low[16384] = 11.0
    p[16386] = np.nan
    stop = np.zeros(n, np.uint8)
    stop[42:47:2] = [2, 128, 255]
    masks = np.zeros(n, np.uint8), np.zeros(n, np.uint8)
    expected = reference(p, high, low, up, down, stop.view(np.bool_))
    for k, span in enumerate((None, (high, low))):
        assert _core.fill_permissions(p, up, down, stop, masks, PRICE_TOL, span)
        for actual, value in zip(masks, expected[k], strict=True):
            assert actual.tobytes() == value.tobytes()
    high[-1] = low[-1] = np.inf
    assert not _core.fill_permissions(p, up, down, stop, masks, PRICE_TOL, (high, low))
    down.view(np.uint64)[16384] = 0x7FF0000000000001
    assert not _core.fill_permissions(p, up, down, stop, masks, PRICE_TOL, None)
