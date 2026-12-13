"""持仓快照顺序统计的边界、内存和逐位回归。"""

import subprocess
import sys
import tracemalloc

import numpy as np
import pytest
from panelbt import _core

from ashare.platform.holdings import mean_days
from test.platform.test_holdings import _mean_days_reference


def snapshot(seed, widths):
    rng = np.random.default_rng(seed)
    days = rng.integers(1, 6, len(widths)).cumsum(dtype=np.uintp)
    offsets = np.r_[0, np.cumsum(widths)].astype(np.uintp)
    size = int(offsets[-1])
    columns = rng.integers(0, 23, size, dtype=np.uint32)
    weights = rng.choice([1.0, -1.0, 0.0, -0.0, np.inf, np.nan], size=size)
    return dict(days=days, offsets=offsets, columns=columns, weights=weights)


@pytest.mark.parametrize("seed", range(40))
def test_intervals_both_sides_duplicates_gaps_and_large_ids(seed):
    data = snapshot(seed, [11, 9, 0, 0, 1, 35, 7, 16, 17, 0, 23])
    data["columns"][::7] = np.iinfo(np.uint32).max
    last = int(data["days"][-1]) + seed % 4
    expected = _mean_days_reference(data, last)
    assert mean_days(data, last) == expected
    totals = _core.holding_intervals(**data, stop=last)
    assert tuple(t / c if c else None for t, c in totals) == expected


def test_no_full_expansion_of_row_keys():
    data = snapshot(0, [320] * 1024)
    stop = int(data["days"][-1]) + 1
    expected = _mean_days_reference(data, stop)
    tracemalloc.start()
    try:
        actual = mean_days(data, stop)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert actual == expected
    assert peak < 512 * 1024


def test_empty_and_legacy_layout(monkeypatch):
    assert mean_days({"days": []}, 0) == (None, None)
    data = snapshot(3, [0, 15, 0, 17, 0, 1])
    for name in ("weights", "columns"):
        data[name] = data[name][::-1]
    assert mean_days(data, 60) == _mean_days_reference(data, 60)
    for name, values in data.items():
        data[name] = values.copy()
    monkeypatch.delattr(_core, "holding_intervals")
    assert mean_days(data, 60) == _mean_days_reference(data, 60)


def test_offsets_checked_before_native_indexing():
    data = snapshot(6, [3, 2, 6])
    for offsets in (
        [1, 3, 5, 11],
        [0, 5, 3, 11],
        [0, 3, 15, 11],
        [0, 5, 11],
        [0, 3, 5, 9],
    ):
        invalid = dict(data, offsets=np.array(offsets, dtype=np.uintp))
        with pytest.raises(ValueError):
            _core.holding_intervals(**invalid, stop=50)
    for key in ("weights", "columns"):
        with pytest.raises(ValueError):
            _core.holding_intervals(**(data | {key: data[key][:-1]}), stop=50)
    with pytest.raises(ValueError):
        _core.holding_intervals(**data, stop=0)
    data["days"] = np.array([3, 1, 8], dtype=np.uintp)
    with pytest.raises(ValueError):
        _core.holding_intervals(**data, stop=12)


def test_standalone_reader_keeps_backtest_unloaded():
    # 早期版本导入持仓读取器后连带加载了整个 panelbt。
    code = """
import sys
import numpy as np
from ashare.platform.holdings import mean_days
snapshot = dict(days=np.array([1], dtype=np.uintp),
                offsets=np.array([0, 1], dtype=np.uintp),
                columns=np.array([2], dtype=np.uint32),
                weights=np.array([1.]))
assert mean_days(snapshot, 4) == (3., None)
assert "panelbt" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code], check=True)
