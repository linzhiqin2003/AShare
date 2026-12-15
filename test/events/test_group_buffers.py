"""事件基准的行业编号、逐日留一和跨块边界。"""

import numpy as np
import pytest

from ashare.events.study import group_benchmark, size_industry_groups


def _reference(returns, groups, minimum, member):
    out = np.full_like(returns, np.nan)
    for i, (r, g) in enumerate(zip(returns, groups, strict=True)):
        _, dense = np.unique(g, return_inverse=True)
        good = (g >= 0) & np.isfinite(r)
        if member is not None:
            good &= member[i]
        sums = np.zeros(len(r))
        counts = np.zeros(len(r))
        np.add.at(sums, dense[good], r[good])
        np.add.at(counts, dense[good], 1)
        other = counts[dense] - good
        keep = (g >= 0) & (other >= max(minimum - 1, 1))
        out[i, keep] = (sums[dense[keep]] - np.where(good[keep], r[keep], 0.0)) / other[
            keep
        ]
    return out


@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("use_members", [False, True])
def test_group_benchmark_across_blocks(order, use_members):
    rng = np.random.default_rng(132)
    shape = 513, 1031
    r = rng.normal(size=shape).copy(order=order)
    r[:, :4] = [1e20, 0.03, -1e20, 0.01]
    r[::11, 4:9] = -0.0
    r[::3, 9:12] = np.nan
    r[::7, 12] = np.inf
    g = rng.integers(-2, 35, size=shape).copy(order=order)
    g[:, :4] = 4
    g[127:132] = -1
    g[256:258, 13:16] = 71
    member = (rng.random(shape) > 0.1) if use_members else None
    if member is not None:
        member[253:256] = False
        member[:, 1::4] = False
        member.flags.writeable = False
    r.flags.writeable = g.flags.writeable = False
    actual = group_benchmark(r, g, 4, member)
    expected = _reference(r, g, 4, member)
    assert actual.strides == expected.strides
    assert actual.tobytes() == expected.tobytes()


def test_sparse_group_ids_keep_missing_receivers():
    g = np.tile([-1, 310001, 310001, 310001, 0, 0, 0], (4, 1))
    r = np.tile([0.1, 0.04, np.nan, 0.06, 0.01, 0.09, 0.12], (4, 1))
    r[1] *= 3
    member = np.ones_like(r, dtype=bool)
    member[2, 5] = False
    member[3] = False
    expected = _reference(r, g, 2, member)
    actual = group_benchmark(r, g, 2, member)
    assert actual.tobytes() == expected.tobytes()
    assert actual[0, 2] == 0.05 and actual[2, 5] == 0.065
    assert np.isnan(actual[3]).all()


@pytest.mark.parametrize("kind", ["u4", "i8", "f8"])
def test_industry_codes_are_global_and_keep_missing_in_order(kind):
    t, n = 513, 517
    rng = np.random.default_rng(132)
    industry = rng.choice(np.array([0, 21, 71, 131000], dtype=kind), size=(t, n))
    industry[:34] = 71
    industry[-2:, ::3] = 3
    cap = rng.uniform(1, 100, (t, n))
    cap[2::11, ::7] = np.nan
    listed = rng.random((t, n)) > 0.09
    industry.flags.writeable = False
    actual = size_industry_groups(industry, cap, 4, listed)
    # 先只算市值分组，用另一条路径按全局升序给行业编号。
    bucket = size_industry_groups(np.ones((t, n)), cap, 4, listed)
    expected = np.searchsorted([0, 3, 21, 71, 131000], industry) * 4 + bucket
    expected[(bucket < 0) | (industry == 0)] = -1
    assert actual.dtype == np.int64
    assert actual.tobytes() == expected.tobytes()


def test_unsigned_bucket_count_preserves_numpy_promotion():
    shape = 513, 515
    cap = np.ones(shape)
    industry = np.ones(shape, dtype=np.uint32)
    count = np.uint64(3)
    actual = size_industry_groups(industry, cap, count)
    ref = size_industry_groups(industry.astype(float), cap, count)
    assert actual.dtype == ref.dtype and actual.tobytes() == ref.tobytes()
