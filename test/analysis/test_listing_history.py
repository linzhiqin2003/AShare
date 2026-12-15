"""非首日起算时，估计池必须包含模型起点前的上市历史。"""

import numpy as np
import pytest

from ashare.analysis import FactorHistory
from ashare.risk import engine
from ashare.risk.data import MemoryPanel
from ashare.risk.fundamental import FundamentalConfig
from ashare.risk.model import RiskModel


@pytest.mark.parametrize("order", ["C", "F", "mutable"])
def test_collect_counts_listing_before_first_model(monkeypatch, order):
    t, n = 516, 2048
    random = np.random.default_rng(130)
    listed = (random.random((t, n)) > 0.08).copy(order="F" if order == "F" else "C")
    listed[:, :4] = True
    listed[:40, 4:12] = False
    listed[200:240, 12:24] = False
    listed[300:344, 24:38] = False
    suspended = random.random((t, n)) < 0.02
    panel = MemoryPanel(
        np.arange(1000, 1000 + t),
        tuple(map(str, range(n))),
        "synthetic",
        {
            "close": random.uniform(1, 20, (t, n)),
            "adj_factor": np.ones_like(listed),
            "is_listed": listed,
            "is_suspended": suspended,
            "total_mv": np.ones_like(listed),
        },
    )
    if order == "mutable":
        panel.fields["is_listed"] = listed
    counts = np.cumsum(listed, axis=0, dtype=np.int32)
    days = range(t - 7, t)
    models = [
        RiskModel(
            panel.symbols,
            np.ones((n, 1)),
            ("market",),
            np.eye(1),
            np.ones(n),
            date=panel.dates[i],
        )
        for i in days
    ]
    actual = []
    cross_section = engine.cross_section

    def capture(r, b, cap, eligible, industry):
        actual.append(eligible.copy())
        return cross_section(r, b, cap, eligible, industry)

    monkeypatch.setattr(engine, "cross_section", capture)
    config = FundamentalConfig(min_listing_days=470)
    hist = FactorHistory.collect(
        models, panel, columns=panel.symbols[:3], config=config
    )
    assert hist.exposures.shape == (7, 3, 1)
    assert len(actual) == 6
    assert np.isnan(hist.factor_returns[0]).all()
    for p, mask in zip(days[:-1], actual, strict=True):
        expected = listed[p] & listed[p + 1] & ~suspended[p] & ~suspended[p + 1]
        expected &= counts[p] >= config.min_listing_days
        assert mask.tobytes() == expected.tobytes()
        assert 0 < mask.sum() < n
    assert np.isfinite(hist.factor_returns[1:]).all()
