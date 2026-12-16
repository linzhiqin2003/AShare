"""时点成分的覆盖口径、布局、写隔离与整表分配上限。"""

import tracemalloc

import numpy as np
import pytest

from ashare.factor.groupbt import api
from ashare.platform.backtest import engine


class Panel(dict):
    pass


def _panel(t, n):
    data = Panel()
    data.dates = np.char.replace(
        np.busday_offset("2014-12-30", np.arange(t)).astype(str), "-", ""
    )
    data["is_listed"] = np.ones((t, n), bool)
    for i, column in enumerate(api.UNIVERSES["TOP1800"]):
        data[column] = np.zeros((t, n), bool)
        data[column][:, i::5] = True
    return data


def _expected(data, pool):
    listed = data["is_listed"]
    if pool in engine.INDEX_POOLS:
        part = data[engine.INDEX_POOLS[pool]]
        return part & listed & part.any(axis=1)[:, None]
    parts = [data[key] for key in api.UNIVERSES[pool]]
    present = np.logical_and.reduce([part.any(axis=1) for part in parts])
    out = np.logical_or.reduce(parts) & listed & present[:, None]
    if pool == "TOP1800":
        out[data.dates < api.TOP1800_START] = False
    return out


@pytest.mark.parametrize("pool", ["csi300", "csi500", "csi1000", "TOP800", "TOP1800"])
@pytest.mark.parametrize("layout", ["plain", "reversed", "fortran"])
def test_member_coverage_before_listing_filter(pool, layout):
    data = _panel(128, 523)
    data["member_csi500"][4] = False
    data["member_csi1000"][5] = False
    data["is_listed"][6, 0::5] = False
    for k, a in data.items():
        if layout == "reversed":
            data[k] = a[:, ::-1]
        if layout == "fortran":
            data[k] = np.asfortranarray(a)
        data[k].flags.writeable = False
    expected = _expected(data, pool)
    mask = engine.universe_mask(data, pool)
    np.testing.assert_array_equal(mask, expected, strict=True)
    assert mask.strides == expected.strides
    assert mask.flags.writeable and mask.flags.owndata
    assert not any(np.shares_memory(mask, a) for a in data.values())
    if pool in ("TOP800", "TOP1800"):
        assert not mask[4].any()
        assert mask[5].any() == (pool == "TOP800")
        assert mask[6].any()
        late = api.universe_mask(data, pool, start=data.dates[7])
        assert not late[:7].any()
        np.testing.assert_array_equal(late[7:], expected[7:], strict=True)


@pytest.mark.parametrize("pool", ["csi300", "TOP800", "TOP1800"])
def test_contiguous_members_only_need_one_full_result(pool):
    data = _panel(512, 4096)
    data["member_csi300"][::4] = False
    expected = _expected(data, pool)
    tracemalloc.start()
    try:
        actual = engine.universe_mask(data, pool)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    np.testing.assert_array_equal(actual, expected, strict=True)
    # 容纳按日的覆盖向量和 ufunc 工作区，不能再分配第二张同形面板。
    assert peak < actual.nbytes + actual.nbytes // 2
