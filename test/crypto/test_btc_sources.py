"""BTC 的跨市场时点、可见性、输入质量与数据修订。仅用合成样本。"""

import numpy as np
import polars as pl
import pytest

from ashare.data.crypto import metrics
from ashare.data.crypto.timeutil import DAY, HOUR
from ashare.factor.btc import Features, Observations, evaluate, expand, market_state
from ashare.factor.timing import Study, lookahead_check
from test.crypto.test_timing_c8 import Synthetic, T, settings


def test_asof_age_exact_and_missing_overrides():
    data = pl.DataFrame(
        {
            "available_at": [T + 1, T + 3 * HOUR, T + 4 * HOUR],
            "open_interest": [10.0, 12.0, None],
        }
    )
    obs = Observations(data, max_age_ms=HOUR)
    idx = np.array([T, T + 1, T + HOUR + 1, T + HOUR + 2, T + 3 * HOUR, T + 4 * HOUR])
    data[0, "open_interest"] = 999.0
    np.testing.assert_equal(
        obs.align(idx)[0].to_numpy(), [np.nan, 10, 10, np.nan, 12, np.nan]
    )
    with pytest.raises(ValueError, match="重复"):
        Features([obs, obs])
    with pytest.raises(ValueError, match="重复"):
        Features([obs], use_metrics=True)


@pytest.mark.parametrize("times", [[1, 1], [2, 1], [1, None], [1.0, 2.0], [-1, 2]])
def test_reject_undefined_clock(times):
    with pytest.raises(ValueError):
        Observations(pl.DataFrame({"available_at": times, "basis_q": [1, 2]}))


@pytest.mark.parametrize(
    "key,values",
    [("close", [1.0, 2.0]), ("basis_q", [0.0, np.inf]), ("basis_q", ["1", "2"])],
)
def test_reject_price_overrides_and_bad_types(key, values):
    with pytest.raises(ValueError):
        Observations(pl.DataFrame({"available_at": [1, 2], key: values}))


def test_market_state_uses_observed_members_only():
    df = pl.DataFrame(
        {
            "available_at": [T, T, T, T + DAY, T + DAY],
            "symbol": ["A", "B", "C", "A", "D"],
            "return_1d": [0.0, 1.0, np.nan, -1.0, -2.0],
            "funding_1d": [1.0, None, 3.0, None, 1.0],
        }
    )
    state = market_state(df)
    np.testing.assert_equal(state["breadth"].to_numpy(), [0.5, 0.0])
    np.testing.assert_equal(state["market_return"].to_numpy(), [0.5, -1.5])
    np.testing.assert_equal(state["market_funding"].to_numpy(), [2, np.nan])
    np.testing.assert_equal(state["funding_breadth"].to_numpy(), [1, np.nan])
    np.testing.assert_allclose(
        state["funding_dispersion"].to_numpy(), [np.sqrt(2), np.nan]
    )
    with pytest.raises(ValueError, match="唯一"):
        market_state(pl.concat([df, df.head(1)]))


def test_source_version_recompute_and_sealed_boundary(tmp_path):
    cfg = settings(ledger=str(tmp_path / "ledger"))
    ds = Synthetic()
    at = np.arange(T, T + 61 * DAY, DAY)
    base = pl.DataFrame(
        {
            "available_at": at,
            "bn_funding_1d": np.sin(np.arange(len(at))),
            "hl_funding_1d": 0.01,
        }
    )

    def study(df, age=DAY):
        return Study(cfg, ds, features=Features([Observations(df, max_age_ms=age)]))

    first = study(base)
    assert first.data_version == study(base.select(reversed(base.columns))).data_version
    assert first.data_version != study(base, 0).data_version
    assert first.data_version != Study(cfg, ds).data_version
    c = expand("funding_spread")[0]
    (times, values), _ = lookahead_check(c.factor, first.view())
    assert times.max() < cfg.bounds("mining")[1]
    np.testing.assert_allclose(
        values[times >= T], np.repeat(np.sin(np.arange(40)) - 0.01, 24)
    )
    result = evaluate(first, [c])
    assert result["attempts"] == 1
    calls = len(first.ledger.records())
    evaluate(first, [c])
    assert len(first.ledger.records()) == calls
    changed = study(base.with_columns(pl.col("hl_funding_1d") * 2))
    assert changed.evaluate(c.factor)["recomputation"]
    assert changed.summary()["attempts"] == 1
    assert changed.ledger.records()[-1]["data_version"] != first.data_version


def test_native_spot_and_metrics_exact_hour_mask_bad_taker(monkeypatch, tmp_path):
    cfg = settings(ledger=str(tmp_path / "ledger"))
    ds = Synthetic()
    ds.frame = ds.frame.with_columns(
        quote_volume=pl.lit(100.0), taker_buy_quote_volume=pl.lit(40.0)
    )
    ds.frame[0, "quality"] = 1
    a = int(ds.frame["time"][0]) + HOUR

    def read(symbol, start, end, **kw):
        assert (
            start == a - HOUR
            and end == cfg.bounds("mining")[1]
            and kw["version"] == "metrics-test"
        )
        return pl.DataFrame(
            {
                "available_at": [a, a + HOUR - 1, a + 2 * HOUR],
                "quality": [0, 0, metrics.TAKER_MISMATCH],
                **{k: [2.0, 3.0, 4.0] for k in metrics.FIELDS.values()},
            }
        )

    monkeypatch.setattr(metrics, "read", read)
    monkeypatch.setattr(metrics, "metadata", lambda **kw: {"version": "metrics-test"})
    s = Study(
        cfg, ds, metrics_root=tmp_path, features=Features(spot=True, use_metrics=True)
    )
    frame = s.view().hourly()
    assert np.isnan(frame["spot_close"][0])
    assert frame["spot_close"][1] == ds.frame["close"][1]
    assert frame["open_interest"][:3].to_list() == [2.0, None, 4.0]
    assert frame["taker_buy_sell_ratio"][:3].to_list() == [2.0, None, None]
    with pytest.raises(ValueError, match="metrics_root"):
        Study(cfg, ds, features=Features(use_metrics=True))
