"""Test the overlap and the two independent group universes separately."""

import numpy as np
import panelops as po
import pytest
from panelops import reference


@pytest.mark.parametrize("periods", [0, 1, 5, 31, 32, 33, 136, 137, 150])
@pytest.mark.parametrize("threads", [1, 4])
def test_lagged_statistics_preserve_column_order_and_ties(periods, threads):
    rng = np.random.default_rng(169)
    scores = rng.integers(-3, 4, (137, 46)).astype(float)
    scores[::5, ::3] = -0.0
    scores[::6, ::5] = np.nan
    scores[1::3, ::4] = np.inf
    scores[::13, 2] = -np.inf
    scores[2, :] = 4
    mask = rng.random(scores.shape) > 0.35
    mask[4::13] = False
    mask[6::13, 1:] = False
    scores.flags.writeable = mask.flags.writeable = False
    old = po.get_num_threads()
    try:
        po.set_num_threads(threads)
        for rank in (False, True):
            expected = np.full(len(scores), np.nan)
            n = len(scores) - periods
            if n > 0:
                expected[periods:] = po.ic(
                    scores[periods:],
                    scores[:n],
                    rank=rank,
                    mask=mask[periods:] & mask[:n],
                    backend="rust",
                )
            actual = po.factor_autocorr(
                scores, periods, rank=rank, mask=mask, backend="rust"
            )
            np.testing.assert_array_equal(actual.view("u8"), expected.view("u8"))
        for q in (1, 7, 51):
            expected = reference.group_turnover(scores, q, periods, mask=mask)
            actual = po.group_turnover(scores, q, periods, mask=mask, backend="rust")
            np.testing.assert_array_equal(actual.view("u8"), expected.view("u8"))
    finally:
        po.set_num_threads(old)


@pytest.mark.parametrize("periods", [1, 2, 33])
def test_missing_member_does_not_reuse_an_earlier_group(periods):
    scores = np.zeros((4 * periods + 1, 3))
    scores[periods :: 2 * periods, 0] = np.nan
    # The first column in the first group skips each intermediate observation.
    got = po.group_turnover(scores, q=1, periods=periods, backend="rust")
    assert got[2 * periods, 0] == got[4 * periods, 0] == 1.0 - 2.0 / 3.0


def test_group_boundaries_for_all_valid_counts():
    rng = np.random.default_rng(57)
    scores = rng.integers(-4, 5, size=(131, 130)).astype(float)
    mask = np.arange(130) < np.arange(131)[:, None]
    for q in (1, 2, 3, 5, 8, 11, 64, 70, 132):
        expected = reference.group_turnover(scores, q, 1, mask=mask)
        actual = po.group_turnover(scores, q, 1, mask=mask, backend="rust")
        np.testing.assert_array_equal(actual.view("u8"), expected.view("u8"))
