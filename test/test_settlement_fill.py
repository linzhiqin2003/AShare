"""Forward fill preserves every leading bit and never consults future rows."""

import numpy as np
import pytest
from panelbt import futures_book as m


def reference(a):
    out = a.copy()
    for col in range(a.shape[1]):
        last = None
        for row, x in enumerate(a[:, col]):
            if np.isfinite(x):
                last = x
            elif last is not None:
                out[row, col] = last
    return out


@pytest.mark.parametrize("repeats", [1, 9, 15, 129])
def test_fill_respects_row_boundaries_and_payloads(repeats):
    payload = np.array([0xFFF80000000000AB], dtype=np.uint64).view(np.float64)[0]
    a = np.array(
        [
            [payload, -0.0, np.inf, np.nan],
            [-np.inf, np.nan, np.inf, payload],
            [np.nan, 0.0, np.inf, np.nan],
            [2.5, np.inf, np.inf, payload],
            [np.nan, np.nan, np.inf, 5.0],
            [np.nan, np.nan, np.inf, np.nan],
            [-np.inf, 6.0, np.inf, np.nan],
        ]
    )
    a = np.tile(a, (repeats, 1))
    for x in (a, a[::-1], a[:, ::-1], np.asfortranarray(a), a[:0], a[:, :0]):
        before = x.tobytes()
        x.flags.writeable = False
        result = m._ffill(x)
        assert result.shape == x.shape and result.flags.c_contiguous
        assert result.flags.writeable and not np.shares_memory(x, result)
        assert x.tobytes() == before
        assert result.tobytes() == reference(x).tobytes()


def test_no_coordinate_arrays_for_unchanged_quotes(monkeypatch):
    original = np.nonzero
    sizes = []

    def nonzero(a):
        result = original(a)
        sizes.append(len(result[0]))
        return result

    monkeypatch.setattr(np, "nonzero", nonzero)
    a = np.arange(35 * 32, dtype=float).reshape(35, 32)
    assert m._ffill(a).tobytes() == a.tobytes()
    assert sum(sizes) == 0


def test_native_fill_accepts_readonly_and_strided_sources_without_aliasing():
    a = np.arange(24, dtype=float).reshape(4, 6)
    a[2, :] = np.nan
    for x in (a, a.T, a[:, ::2], a[::-1], a[:1]):
        before = x.tobytes()
        x.flags.writeable = False
        out = m._core._fill_forward(x)
        assert out.tobytes() == reference(x).tobytes()
        assert out.flags.c_contiguous and out.flags.writeable
        assert not np.shares_memory(x, out)
        out.fill(42)
        assert x.tobytes() == before and not x.flags.writeable


def test_ndarray_subclass_cannot_capture_output_before_native_fill():
    published = []

    class CapturingArray(np.ndarray):
        def __array_finalize__(self, source):
            published.append(self)

    a = np.array([[1.0], [np.nan], [3.0]]).view(CapturingArray)
    published.clear()
    result = m._ffill(a)
    assert not published
    assert type(result) is np.ndarray
    np.testing.assert_array_equal(result, [[1.0], [1.0], [3.0]])
    with pytest.raises(ValueError, match="base ndarray"):
        m._core._fill_forward(a)
    assert not published
