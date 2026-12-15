"""公式因子与模拟盘共享的行业编码，含无符号上界与特殊布局。"""

from types import SimpleNamespace

import numpy as np
import pytest

from ashare.factor.formula.inputs import PublicSource
from ashare.paper.ops.strategy import LivePanel


def mapped(raw, live):
    if live:
        panel = LivePanel.__new__(LivePanel)
        panel.data = SimpleNamespace(panel=lambda fields: {"industry": raw})
        panel.arrays = {}
        panel.ensure({"industry_l1"})
        first = panel["industry_l1"]
        panel.ensure({"industry_l1"})
        assert panel["industry_l1"] is first
        return first
    panel = PublicSource(
        np.arange(len(raw)), np.arange(raw.shape[1]), {"industry": raw}, "test"
    )
    first = panel["industry_l1"]
    assert not np.shares_memory(first, panel["industry_l1"])
    return first


@pytest.mark.parametrize("live", [False, True])
@pytest.mark.parametrize(
    "raw",
    [
        np.array([[0, 1, 2**31, 2**32 - 1]], dtype=np.uint32),
        np.arange(24, dtype=np.uint32).reshape(6, 4).T,
        np.broadcast_to(np.arange(3, dtype=np.uint32), (64, 3)),
        np.arange(24, dtype=np.uint32).reshape(6, 4)[::-1, ::-2],
        np.empty((0, 3), dtype=np.uint32),
        np.empty((4, 0), dtype=np.uint32),
        np.array([[0, -1, 5, -8]], dtype=np.int64),
        np.array([[0, 2**63, 2**64 - 1]], dtype=np.uint64),
        np.array([[0, -0.2, 0.5, 1.8]]),
    ],
)
def test_industry_values_and_ownership(raw, live):
    raw.flags.writeable = False
    before = raw.tobytes()
    codes = raw.astype(np.int64)
    expected = np.where(codes > 0, codes, -1)
    actual = mapped(raw, live)
    assert actual.dtype == np.int64
    assert actual.shape == expected.shape
    assert actual.strides == expected.strides
    assert actual.tobytes() == expected.tobytes()
    assert actual.flags.writeable == (not live)
    assert not np.shares_memory(actual, raw)
    assert raw.tobytes() == before


@pytest.mark.parametrize("live", [False, True])
def test_selects_directly_from_unsigned_panel(monkeypatch, live):
    raw = np.arange(64 * 256, dtype=np.uint32).reshape(64, 256)
    original = np.where
    subtract = np.subtract
    seen = []

    def capture(condition, source, missing):
        seen.append(np.shares_memory(source, raw))
        return original(condition, source, missing)

    def capture_subtract(source, mask, **kwargs):
        seen.append(np.shares_memory(source, raw))
        assert mask.dtype == np.bool_
        assert np.array_equal(mask, raw == 0)
        assert kwargs["dtype"] == np.int64
        return subtract(source, mask, **kwargs)

    monkeypatch.setattr(np, "where", capture)
    monkeypatch.setattr(np, "subtract", capture_subtract)
    out = mapped(raw, live)
    assert out[0, 0] == -1
    assert out[0, 1] == 1
    assert seen and all(seen)


@pytest.mark.parametrize("live", [False, True])
def test_readonly_mapped_codes(tmp_path, live):
    path = tmp_path / "codes.npy"
    np.save(path, np.array([[0, 2**32 - 1, 1], [0, 0, 9]], dtype=np.uint32))
    raw = np.load(path, mmap_mode="r")
    actual = mapped(raw, live)
    assert type(actual) is np.ndarray
    assert actual.dtype == np.int64 and actual.flags.c_contiguous
    assert actual.flags.writeable == (not live)
    assert not np.shares_memory(raw, actual)
    assert actual.tolist() == [[-1, 2**32 - 1, 1], [-1, -1, 9]]
    assert raw[0, 0] == 0 and not raw.flags.writeable
