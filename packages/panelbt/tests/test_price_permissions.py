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
