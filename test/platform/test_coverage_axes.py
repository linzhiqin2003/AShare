"""同版的字段复用上市计数，逐项对照独立字段结果。"""

import json
from pathlib import Path

import numpy as np
import pytest

from ashare.platform import datastatus


def build(root, listed):
    version = "test-coverage"
    folder = root / "cn" / "panel" / version
    folder.mkdir(parents=True)
    (folder.parent / "current.json").write_text(json.dumps({"version": version}))
    rng = np.random.default_rng(148)
    t, n = listed.shape
    dates = np.arange(t) + np.datetime64("2019-01-01")
    dates = np.array([str(d).replace("-", "") for d in dates])
    prices = rng.normal(size=listed.shape)
    prices[::4, ::3] = np.nan
    prices[1::7, 2::5] = np.inf
    prices[-1, 0] = -0.0
    data = {
        "open": prices,
        "close": np.asfortranarray(prices[::-1]),
        "is_listed": listed,
        "is_st": rng.random(listed.shape) < 0.07,
        "industry": rng.integers(0, 10, size=(t, n), dtype=np.int16),
        "listing_age": rng.integers(0, 3000, size=(t, n), dtype=np.uint16),
    }
    meta = {"dates": dates.tolist(), "fields": {k: {"unit": "test"} for k in data}}
    (folder / "metadata.json").write_text(json.dumps(meta))
    for name, values in data.items():
        np.save(folder / f"{name}.npy", values)
    return dates, data


@pytest.mark.parametrize("rows", [1, 255, 256, 257, 521])
def test_statistics_share_axes_only_within_one_version(tmp_path, rows):
    listed = np.random.default_rng(18).random((rows, 39)) > 0.33
    listed[::51] = False
    dates, data = build(tmp_path, listed)
    cache = tmp_path / "cached"
    version, results = datastatus.DataStatus(tmp_path, cache).stats(wait=True)
    assert version == "test-coverage"
    assert len(results["fields"]) == len(data)
    for item in results["fields"]:
        name = item["name"]
        expected = datastatus.field_stats(data[name], name, dates, listed)
        expected.update(unit="test", category=datastatus.category(name))
        assert json.dumps(item, allow_nan=False) == json.dumps(
            expected, allow_nan=False
        )
    assert datastatus.DataStatus(tmp_path, cache).stats() == (version, results)
    np.testing.assert_array_equal(
        listed, np.load(tmp_path / "cn" / "panel" / version / "is_listed.npy")
    )


def test_one_count_of_entire_listing_mask(tmp_path, monkeypatch):
    listed = np.ones((521, 257), dtype=bool)
    listed[::7, 2::3] = False
    build(tmp_path, listed)
    counts = []
    load = np.load

    class Counted(np.ndarray):
        def sum(self, *args, **kwargs):
            if self.shape == listed.shape:
                counts.append(self.shape)
            return super().sum(*args, **kwargs)

    def observed(path, *args, **kwargs):
        data = load(path, *args, **kwargs)
        if Path(path).name == "is_listed.npy" and "mmap_mode" not in kwargs:
            return data.view(Counted)
        return data

    monkeypatch.setattr(datastatus.np, "load", observed)
    _, value = datastatus.DataStatus(tmp_path).stats(wait=True)
    assert len(value["fields"]) == 6
    assert counts == [listed.shape]
