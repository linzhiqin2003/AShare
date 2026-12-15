"""估值、事件收益和前日市值各自沿用有效观测，不能混用准入条件。"""

import numpy as np
import pytest

from ashare.analysis.inputs import carry_forward, total_returns
from ashare.events.study import daily_returns, size_industry_groups


def _fill(values, valid):
    last = np.full(values.shape[1], np.nan)
    out = np.empty_like(values, dtype=np.float64)
    for i, row in enumerate(values):
        last[valid[i]] = row[valid[i]]
        out[i] = last
    return out


def _same(actual, expected):
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert actual.strides == expected.strides
    assert actual.flags.writeable and actual.flags.owndata
    assert actual.tobytes() == expected.tobytes()


@pytest.mark.parametrize(
    "shape", [(0, 270), (10, 0), (1, 512), (29, 7), (37, 256), (257, 549)]
)
@pytest.mark.parametrize("order", ["C", "F"])
def test_return_masks_and_bytes(shape, order):
    rng = np.random.default_rng(131)
    t, n = shape
    raw = rng.uniform(-1, 17, size=shape)
    raw[rng.random(shape) < 0.33] = np.nan
    raw[:2, ::3] = np.inf
    raw[:, 1:2] = -np.inf
    raw[4:7, ::4] = -0.0
    raw[7:9, ::4] = np.nan
    raw[9:11, ::4] = 0.0
    raw[11:19, ::4] = np.nan
    raw.view("u8")[:, 2:3] = 0xFFF8000000012345
    close = raw.copy(order=order)
    close.flags.writeable = False
    factor = np.ones(shape, order=order)
    factor[4:] = 1.25
    factor[16:] = 3.0
    quoted = rng.random(shape) > 0.1
    listed = rng.random(shape) > 0.02
    _same(carry_forward(close), _fill(close, np.isfinite(close)))

    adj = close * factor
    price = _fill(adj, np.isfinite(adj))
    expected = np.full_like(price, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        expected[1:] = price[1:] / price[:-1] - 1.0
    expected[1:][~(price[:-1] > 0)] = np.nan
    _same(total_returns({"close": close, "adj_factor": factor}), expected)

    event = _fill(adj, quoted & np.isfinite(adj) & (adj > 0))
    expected = np.full((t, n), np.nan)
    expected[1:] = event[1:] / event[:-1] - 1.0
    _same(daily_returns(close, factor, quoted), expected)
    expected[~listed] = np.nan
    _same(daily_returns(close, factor, quoted, listed), expected)
    assert close.tobytes() == raw.tobytes()


@pytest.mark.parametrize("order", ["C", "F"])
def test_lagged_cap_before_listing_gate(order):
    t, n = 49, 288
    cap = np.tile(np.arange(n, dtype=float) + 1, (t, 1)).copy(order=order)
    listed = np.ones_like(cap, dtype=bool)
    listed[4:14, 0] = False
    cap[4, 0] = n * 4.0
    cap[5:16, 0] = np.nan
    cap[11:, 1:4] = -1.0
    cap[22:, 1:4] = np.inf
    cap[:, 4:5] = 0
    cap[26:, 6:24] *= 5.0
    cap.flags.writeable = False
    industry = np.ones((t, n), dtype=int)
    actual = size_industry_groups(industry, cap, buckets=2, listed=listed)
    price = _fill(cap, np.isfinite(cap) & (cap > 0))
    expected = np.full((t, n), -1, dtype=np.int64)
    for i in range(1, t):
        valid = listed[i] & np.isfinite(price[i - 1])
        previous = price[i - 1, valid]
        expected[i, valid] = previous > np.median(previous)
    _same(actual, expected)
