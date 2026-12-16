"""注意相同时间轴有两个标签，因子落日线左端，目标只移回可交易时刻一次。"""

from datetime import UTC, datetime

import numpy as np
import pytest

from ashare.backtest.crypto_schedule import daily_targets
from ashare.data.crypto import timeutil
from ashare.data.crypto.timeutil import DAY, HOUR, millis
from ashare.factor.crypto import daily_factor


@pytest.mark.parametrize(
    "dtype", ["i4", "i8", ">i8", "datetime64[ms]", "datetime64[ns]"]
)
@pytest.mark.parametrize("trade_hour", [0, 13, 23])
def test_millisecond_axis_matches_scalar_and_is_independent(dtype, trade_hour):
    ticks = np.arange(-432, 433, dtype=np.int64) * HOUR
    if dtype.startswith("datetime"):
        axis = ticks.astype("datetime64[ms]").astype(dtype)
    else:
        axis = ticks.astype(dtype)
    axis.flags.writeable = False
    values = np.arange(2 * len(axis), dtype=float).reshape(-1, 2)
    values[::3, 0] = -0.0
    values[::11, 1] = np.nan
    selected = ticks % DAY == trade_hour * HOUR
    days, factors = daily_factor((axis, values), trade_hour)
    schedule = daily_targets((days, factors), trade_hour)
    assert days.tobytes() == (ticks[selected] - DAY).tobytes()
    assert factors.tobytes() == values[selected].tobytes()
    assert schedule.times.tobytes() == ticks[selected].tobytes()
    assert schedule.weights.tobytes() == factors.tobytes()
    for data in (axis, axis[::-2], axis[:0]):
        got = timeutil.millis_array(data)
        assert not np.shares_memory(data, got) and got.flags.writeable
        assert got.dtype == np.int64
        assert got.tolist() == [millis(t) for t in data]


def test_daily_conversion_does_not_box_integer_axes(monkeypatch):
    at = np.arange(24 * 30, dtype=np.int64) * HOUR
    x = np.arange(len(at), dtype=float)[:, None]
    calls = []
    original = np.asarray

    def track(a, *args, **kwargs):
        if isinstance(a, list):
            calls.append(len(a))
        return original(a, *args, **kwargs)

    monkeypatch.setattr(np, "asarray", track)
    days, values = daily_factor((at, x))
    result = daily_targets((days, values))
    assert result.times.tolist() == at[::24].tolist()
    assert len(at) not in calls


def test_mixed_dates_invalid_entries_and_unsigned_overflow():
    mixed = (
        datetime(2025, 1, 1, tzinfo=UTC),
        "2025-01-02",
        np.datetime64("2025-01-03"),
    )
    assert timeutil.millis_array(iter(mixed)).tolist() == [millis(d) for d in mixed]
    for times, exc in (
        (np.array(["2020", "NaT"], dtype="datetime64[D]"), ValueError),
        (np.array([0, 2**63], dtype=np.uint64), OverflowError),
        (np.array([1.25, np.nan]), ValueError),
    ):
        with pytest.raises(exc) as expected:
            np.asarray([millis(t) for t in times], dtype=np.int64)
        for convert in (daily_factor, daily_targets):
            with pytest.raises(exc) as actual:
                convert((times, np.ones((len(times), 1))))
            assert str(actual.value) == str(expected.value)


def test_numpy_dates_keep_the_scalar_conversion_path(monkeypatch):
    axis = np.arange("2023-01-01", "2023-01-04", dtype="datetime64[D]")
    calls = []

    def record(t):
        calls.append(t)
        return millis(t)

    monkeypatch.setattr(timeutil, "millis", record)
    got = timeutil.millis_array(axis)
    assert got.tolist() == [millis(t) for t in axis]
    assert calls == list(axis)
