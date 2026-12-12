"""对齐窗口的原生边界检查，不允许将错位的形状传给计算线程。"""

import numpy as np
import panelops
import pytest


def test_reject_misaligned_shapes_and_layouts():
    x = np.ones((4, 3))
    y = np.ones((6, 3))
    u = np.ones((8, 3), dtype=np.uint8)
    good = [x, x, y, y, u, u[:6]]
    for idx, replacement in (
        (0, x[:-1]),
        (1, x.T),
        (2, y.T),
        (3, y[1:]),
        (4, u[:5]),
        (4, u[:, :-1]),
        (5, u[:2]),
        (0, x[::-1]),
        (1, x[:, ::-1]),
        (2, y[::-1]),
        (3, np.asfortranarray(y)),
        (4, u[::-1]),
        (5, u[5::-1]),
    ):
        args = good.copy()
        args[idx] = replacement
        with pytest.raises(ValueError):
            panelops.api._core.forward_changes(*args, 2)
    with pytest.raises(ValueError):
        panelops.api._core.forward_changes(y, y, x, x, u, u[:4], 1)


@pytest.mark.parametrize("n", [0, 3])
def test_empty_windows_and_byte_masks(n):
    x = np.ones((4, n))
    mask = np.full(x.shape, 2, dtype=np.uint8)
    change, days = panelops.api._core.forward_changes(x, x, x, x, mask, mask, 1)
    np.testing.assert_array_equal(change, np.zeros_like(x))
    np.testing.assert_array_equal(days, np.broadcast_to(np.arange(4)[:, None], x.shape))
    change, days = panelops.api._core.forward_changes(x[:0], x[:0], x, x, mask, mask, 1)
    assert change.shape == days.shape == x.shape
    assert np.isnan(change).all() and np.all(days == -1)


def test_warning_guard_covers_both_operands_and_extreme_encodings():
    bounded = panelops.api._core.bounded_scales
    normal = np.ones((20, 2))
    for value in (0.0, -0.0, np.nan, np.inf, -np.inf, 2.0**-240, 2.0**240):
        other = normal.copy()
        other[3, 0] = value
        assert bounded(normal, other) and bounded(other, normal)
    for value in (1e-301, -1e303, np.nextafter(0.0, 1.0)):
        other = normal.copy()
        other[3, 0] = value
        assert not bounded(normal, other) and not bounded(other, normal)
    other = normal.copy()
    other.view(np.uint64)[-1, -1] = 0xFFF0000000000001  # 信号 NaN
    assert not bounded(normal, other)
    zeros = normal * 0.0
    inf = np.full_like(normal, np.inf)
    assert not bounded(zeros, inf) and not bounded(inf, zeros)
    for other in (normal.T, normal[:-1], normal[::-1]):
        with pytest.raises(ValueError):
            bounded(normal, other)
