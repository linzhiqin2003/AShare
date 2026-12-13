"""组内去均值要保留每组原有的累加次序、浮点位和逐日掩码。"""

import math

import numpy as np
import panelops as po
import pytest


def reference(x, groups, mask, exposures, weights):
    expected = np.full_like(x, np.nan)
    for day in range(x.shape[0]):
        totals = {}
        active = []
        for col in range(x.shape[1]):
            g = int(groups[day, col])
            v = float(x[day, col])
            if g < 0 or not math.isfinite(v) or not mask[day, col]:
                continue
            if any(not np.isfinite(e[day, col]) for e in exposures):
                continue
            if weights is not None and not (
                np.isfinite(weights[day, col]) and weights[day, col] > 0
            ):
                continue
            active.append((col, g, v))
            main, correction, count = totals.get(g, (0.0, 0.0, 0))
            value = main + v
            if abs(main) >= abs(v):
                correction += (main - value) + v
            else:
                correction += (v - value) + main
            totals[g] = value, correction, count + 1
        for col, g, v in active:
            main, correction, count = totals[g]
            expected[day, col] = v - (main + correction) / count
    return expected


@pytest.mark.parametrize("cols", [0, 1, 3, 113, 5321])
@pytest.mark.parametrize("auxiliary", [False, True])
def test_group_means_keep_exact_bits(cols, auxiliary):
    rng = np.random.default_rng(218 + cols)
    shape = (11, cols)
    x = rng.normal(size=shape)
    x[2, ::7] = np.nan
    x[3, ::3] = np.inf
    x[4, ::3] = -0.0
    g = rng.integers(0, 7, shape, dtype=np.int64)
    g[1] += np.iinfo(np.int64).max - 6
    g[2] *= 1000003
    g[3] = np.arange(cols)
    g[4] = np.iinfo(np.int64).max
    g[5] = np.iinfo(np.int64).min
    g[6, ::2] = np.iinfo(np.int64).max
    g[7] = rng.integers(801010, 801981, cols)
    g[8, ::11] = -1
    g[9] = 0
    mask = rng.random(shape) > 0.15
    mask[10] = False
    if cols >= 3:
        x[9, :3] = [1e20, 1, -1e20]
        mask[9, :3] = True
    exposures = [rng.normal(size=shape)] if auxiliary else []
    weights = rng.random(shape) if auxiliary else None
    if auxiliary:
        exposures[0][::2, ::5] = np.nan
        weights[:, ::8] = 0.0
        weights[:, 1::11] = np.inf
    expected = reference(x, g, mask, exposures, weights)
    old = po.get_num_threads()
    try:
        for count in (1, 4):
            po.set_num_threads(count)
            result = po.cs_group_demean(
                x,
                groups=g,
                mask=mask,
                weights=weights,
                exposures=exposures,
                backend="rust",
            )
            assert result.shape == x.shape
            assert result.tobytes() == expected.tobytes()
    finally:
        po.set_num_threads(old)
