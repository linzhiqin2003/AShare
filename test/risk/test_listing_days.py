"""上市日包括当日，间断上市不重置计数，不读取 end 以后的数据。"""

import numpy as np
import pytest

from ashare.risk.data import _CastView, _listing_ages


@pytest.mark.parametrize(
    ("t", "n"),
    [(0, 2048), (2, 0), (32, 41), (513, 2047), (511, 2048), (512, 2048), (769, 2103)],
)
def test_listing_days_match_integer_prefix(t, n):
    mask = np.random.default_rng(130).integers(0, 4, size=(t + 3, n), dtype="u1")
    mask[:, :1] = 1
    mask[1::5, 1:2] = 0
    mask[::2, 2:3] = 255
    before = mask.tobytes()
    for listed in (
        mask,
        mask.view("?"),
        mask[:, ::-1],
        np.asfortranarray(mask),
        np.broadcast_to(mask[:1], mask.shape),
        _CastView(mask, bool),
    ):
        actual = _listing_ages({"is_listed": listed}, t)
        expected = np.cumsum(np.asarray(listed[:t], bool), axis=0, dtype=np.int32)
        assert actual.shape == (t, n)
        assert actual.dtype == np.int32 and actual.flags.c_contiguous
        assert actual.tobytes() == expected.tobytes()
    assert mask.tobytes() == before


def test_listing_days_reads_bounded_prefix():
    class Listed:
        shape = (800, 2157)

        def __init__(self):
            self.start = 0

        def __getitem__(self, rows):
            assert rows.start == self.start and rows.stop <= 519
            assert 0 < rows.stop - rows.start <= 256
            self.start = rows.stop
            return np.ones((rows.stop - rows.start, self.shape[1]), dtype=bool)

    field = Listed()
    actual = _listing_ages({"is_listed": field}, 519)
    assert field.start == 519
    assert np.all(actual == np.arange(1, 520)[:, None])
