"""短区间、追加及全部命中时，按访问范围保存残差窗口。"""

from dataclasses import replace

import numpy as np
import pytest

from ashare.risk import series
from ashare.risk.cache import ModelCache
from ashare.risk.window import ResidualWindow
from test.risk.test_risk_review import config
from test.risk.test_series import source


@pytest.mark.parametrize("capacity", [1, 7, 16])
@pytest.mark.parametrize("offset", [0, 9, 499])
def test_short_and_wrapping_window_match_original(capacity, offset):
    rng = np.random.default_rng(129)
    for count in {1, capacity, 2 * capacity - 1, 2 * capacity, 2 * capacity + 3}:
        ring = ResidualWindow(17, capacity)
        short = ResidualWindow(17, capacity, max_rows=count)
        assert short.capacity == capacity
        assert short.rows.shape == (min(count, 2 * capacity), 17)
        for day in range(offset, offset + count):
            row = rng.integers(0, 2**64, size=17, dtype="u8").view("f8")
            leaving = ring.leaving(day)
            if leaving is None:
                assert short.leaving(day) is None
            else:
                assert short.leaving(day).tobytes() == leaving.tobytes()
            ring.push(day, row)
            short.push(day, row)
            for first in range(max(offset, day - capacity + 1), day + 1):
                for last in {first, day}:
                    a, b = ring.window(first, last), short.window(first, last)
                    assert a.tobytes() == b.tobytes()
                    assert a.strides == b.strides
                    assert b.flags.c_contiguous and np.shares_memory(b, short.rows)
        if count > capacity:
            with pytest.raises(ValueError, match="覆盖"):
                short.window(offset, offset)
        with pytest.raises(ValueError, match="逐日连续"):
            short.push(offset + count + 1, row)


def same(left, right):
    for a, b in zip(left, right, strict=True):
        assert (a.symbols, a.date, a.factors, a.metadata) == (
            b.symbols,
            b.date,
            b.factors,
            b.metadata,
        )
        for name in ("B", "F", "D"):
            assert getattr(a, name).tobytes() == getattr(b, name).tobytes()


@pytest.mark.parametrize("incremental", [True, False])
@pytest.mark.parametrize("history", [32, 50, 1008])
def test_short_series_matches_full_ring(monkeypatch, incremental, history):
    panel = source(57, 77)
    c = replace(config(history=history), specific_incremental=incremental)

    def full(n, capacity, **kwargs):
        return ResidualWindow(n, capacity)

    with monkeypatch.context() as m:
        m.setattr(series, "ResidualWindow", full)
        expected = list(series.model_series(panel, config=c, batch_size=9, threads=1))
    actual = list(series.model_series(panel, config=c, batch_size=9, threads=1))
    same(expected, actual)


def test_cache_hit_truncation_and_append_replan(tmp_path, monkeypatch):
    panel = source(44, 67)
    c = config(history=17)
    sizes = []

    def record(*args, **kw):
        ring = ResidualWindow(*args, **kw)
        sizes.append(ring.rows.shape[0])
        return ring

    def read(cache, start, end):
        return list(
            series.model_series(
                panel, config=c, cache=cache, start=start, end=end, threads=1
            )
        )

    expected = read(None, 0, 44)
    with ModelCache(tmp_path) as cache:
        same(expected[:40], read(cache, 0, 40))
        monkeypatch.setattr(series, "ResidualWindow", record)
        same(expected[35:40], read(cache, 35, 40))
        assert sizes == [2]
        sizes.clear()
        (tmp_path / f"000037-{cache.entries[37]}.npz").write_bytes(b"truncated")
        same(expected[35:40], read(cache, 35, 40))
        assert sizes == [2, 20]
        sizes.clear()
        same(expected[40:], read(cache, 40, 44))
        assert sizes == [21]


def test_bad_cached_residual_still_rejected(tmp_path):
    class BadResidual(ModelCache):
        def load(self, *args, **kwargs):
            result = super().load(*args, **kwargs)
            if result is not None:
                result[1]["residual"] = np.zeros(2)
            return result

    panel = source(8, 67)
    c = config(history=17)
    with BadResidual(tmp_path) as cache:
        list(series.model_series(panel, config=c, cache=cache, threads=1))
        with pytest.raises(ValueError, match="broadcast"):
            list(series.model_series(panel, config=c, cache=cache, start=7, threads=1))


def test_exhausted_linear_buffer_keeps_prior_values():
    window = ResidualWindow(2, 4, max_rows=1)
    window.push(19, [1.0, -0.0])
    with pytest.raises(ValueError, match="残差总行数"):
        window.push(20, [3.0, 4.0])
    assert window.latest == 19
    assert window.window(19, 19).tobytes() == np.array([[1.0, -0.0]]).tobytes()
