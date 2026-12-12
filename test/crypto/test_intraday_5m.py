"""BTC 5 分钟（及多周期分钟级）行情聚合与回测市场回归测试。"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from ashare.backtest.crypto import crypto_minute_market
from ashare.data.crypto import minute
from ashare.data.crypto.timeutil import DAY, HOUR, millis

MINUTE = 60_000
FIVE_MIN = 5 * MINUTE
START = millis("2025-03-01T00:00:00")


def _synthetic_1m_frame(
    start_ms: int,
    n_minutes: int,
    *,
    base_price: float = 80_000.0,
    drift: float = 0.0,
    vol_per_min: float = 10.0,
    drop_indices: set[int] | None = None,
) -> pl.DataFrame:
    drop = drop_indices or set()
    rows = []
    p = base_price
    for i in range(n_minutes):
        if i in drop:
            continue
        t = start_ms + i * MINUTE
        o = p
        c = p * (1.0 + drift + 0.0001 * np.sin(i / 7.0))
        h = max(o, c) * 1.0005
        lo = min(o, c) * 0.9995
        p = c
        rows.append(
            dict(
                open_time=t,
                open=o,
                high=h,
                low=lo,
                close=c,
                volume=vol_per_min,
                close_time=t + MINUTE - 1,
                quote_volume=vol_per_min * c,
                count=25,
                taker_buy_volume=vol_per_min * 0.55,
                taker_buy_quote_volume=vol_per_min * 0.55 * c,
            )
        )
    return pl.DataFrame(rows)


def test_parse_interval_and_aggregate_5m_15m_1h() -> None:
    assert minute.parse_interval("1m") == MINUTE
    assert minute.parse_interval("5m") == FIVE_MIN
    assert minute.parse_interval("15m") == 15 * MINUTE
    assert minute.parse_interval("1h") == HOUR
    assert minute.parse_interval(FIVE_MIN) == FIVE_MIN
    with pytest.raises(ValueError):
        minute.parse_interval("7m")

    df1m = _synthetic_1m_frame(START, 120)
    df5m = minute.aggregate(df1m, interval="5m")
    assert df5m.height == 24
    assert df5m["complete"].all()
    assert df5m["minutes"].to_list() == [5] * 24
    # First 5m bar open == 0th minute open; close == 4th minute close; volume == sum(0..4)
    assert df5m["open"][0] == pytest.approx(df1m["open"][0])
    assert df5m["close"][0] == pytest.approx(df1m["close"][4])
    assert df5m["high"][0] == pytest.approx(df1m["high"][:5].max())
    assert df5m["low"][0] == pytest.approx(df1m["low"][:5].min())
    assert df5m["volume"][0] == pytest.approx(df1m["volume"][:5].sum())

    # aggregate_hourly matches aggregate(..., "1h") identically.
    h1 = minute.aggregate_hourly(df1m)
    h2 = minute.aggregate(df1m, interval="1h")
    assert h1.equals(h2)


def test_aggregate_5m_flags_incomplete_bar() -> None:
    df1m = _synthetic_1m_frame(START, 15, drop_indices={7})
    df5m = minute.aggregate(df1m, interval="5m")
    assert df5m.height == 3
    assert df5m["complete"].to_list() == [True, False, True]
    assert df5m["minutes"].to_list() == [5, 4, 5]


def test_crypto_minute_market_spot_and_usdm_zero_lookahead_and_funding() -> None:
    # 24 hours of 1m bars -> 288 five-minute bars covering 08:00, 16:00, 24:00 UTC funding!
    end_ms = START + DAY
    df1m = _synthetic_1m_frame(START, 24 * 60, base_price=80_000.0)
    frames = {"BTCUSDT": {"klines": df1m, "mark": df1m}}

    m_usdm = crypto_minute_market(
        ["BTCUSDT"],
        START,
        end_ms,
        kind="usdm",
        interval="5m",
        frames=frames,
        funding_rates=0.0001,
        leverage=2.0,
    )
    assert m_usdm.bar_ms == FIVE_MIN
    assert m_usdm.periods_per_year == 365 * 288
    assert m_usdm.market.shape == (288, 1)

    # Zero-lookahead signal_prices: bar 0 is NaN, bar t == close[t-1].
    assert np.isnan(m_usdm.signal_prices[0, 0])
    np.testing.assert_array_equal(
        m_usdm.signal_prices[1:, 0], m_usdm.arrays["close"][:-1, 0]
    )

    # Exact 8h UTC right-boundary funding: ONLY bars ending at 08:00, 16:00, 24:00 UTC!
    # Those are bars starting at 07:55 (idx 95), 15:55 (idx 191), 23:55 (idx 287).
    nonzero = np.flatnonzero(m_usdm.arrays["funding"][:, 0] != 0.0)
    assert nonzero.tolist() == [95, 191, 287]
    for idx in nonzero:
        expected = 0.0001 * m_usdm.arrays["mark_close"][idx, 0] * 0.001
        assert m_usdm.arrays["funding"][idx, 0] == pytest.approx(expected, rel=1e-14)

    # Fee provenance must stay compact (hourly grid, NOT 288 segments).
    assert len(m_usdm.diagnostics["fee_provenance"]) == 1

    # Run a simple buy-and-hold from bar 1 and verify funding cashflow hits exact 3 bars.
    w = np.full((288, 1), np.nan)
    w[1, 0] = 1.0
    res = m_usdm.run(w)
    assert res.diagnostics["crypto"]["bar_ms"] == FIVE_MIN
    assert res.diagnostics["crypto"]["periods_per_year"] == 365 * 288
    assert float(np.sum(res.funding)) > 0.0
    assert np.flatnonzero(res.funding != 0.0).tolist() == [95, 191, 287]

    # Daily rollup preserves UTC day aggregation with "bars" column.
    daily = m_usdm.daily_result(res)
    assert daily.height == 1
    assert "bars" in daily.columns
    assert int(daily["bars"][0]) == 288

    # Maker fee override works cleanly on both USDM and spot.
    m_maker = crypto_minute_market(
        ["BTCUSDT"],
        START,
        end_ms,
        kind="usdm",
        interval="5m",
        frames=frames,
        funding_rates=0.0,
        fee_rate=0.0002,
    )
    res_taker = m_usdm.run(w)
    res_maker = m_maker.run(w)
    assert float(res_maker.other_fee.sum()) == pytest.approx(
        float(res_taker.other_fee.sum()) * (0.0002 / 0.0005), rel=1e-6
    )

    m_spot = crypto_minute_market(
        ["BTCUSDT"],
        START,
        end_ms,
        kind="spot",
        interval="5m",
        frames=frames,
        fee_rate=0.0004,
    )
    res_spot = m_spot.run(w)
    assert np.isfinite(res_spot.nav[-1])
    assert float(res_spot.other_fee.sum()) > 0.0


def test_crypto_minute_market_incomplete_bar_and_5m_liquidation() -> None:
    # 1) Incomplete 5m bar rejected unless allow_incomplete=True & allow_missing=True.
    end_ms = START + 2 * HOUR
    df_gap = _synthetic_1m_frame(START, 120, drop_indices={17})
    with pytest.raises(ValueError, match="缺数据或不完整"):
        crypto_minute_market(
            ["BTCUSDT"],
            START,
            end_ms,
            kind="spot",
            interval="5m",
            frames={"BTCUSDT": df_gap},
        )
    m_ok = crypto_minute_market(
        ["BTCUSDT"],
        START,
        end_ms,
        kind="spot",
        interval="5m",
        frames={"BTCUSDT": df_gap},
        allow_missing=True,
    )
    assert not bool(m_ok.arrays["tradable"][3, 0])

    # 2) Sharp 5m mark-price crash triggers liquidation on leveraged USDM.
    df1m = _synthetic_1m_frame(START, 120, base_price=80_000.0)
    # Crash mark price by 12.3% at minute 50 (bar 10): breaches maintenance on 8x long with positive equity.
    mark_rows = df1m.to_dicts()
    for r in mark_rows[50:]:
        for f in ("open", "high", "low", "close"):
            r[f] *= 0.877
    df_mark = pl.DataFrame(mark_rows)
    m_liq = crypto_minute_market(
        ["BTCUSDT"],
        START,
        end_ms,
        kind="usdm",
        interval="5m",
        frames={"BTCUSDT": {"klines": df1m, "mark": df_mark}},
        initial_cash=3_000.0,
        leverage=10.0,
    )
    w = np.full((24, 1), np.nan)
    w[1, 0] = 8.0
    res = m_liq.run(w)
    assert sum(res.diagnostics["crypto"]["liquidation_counts"].values()) >= 1
    assert (
        res.diagnostics["crypto"]["clearance_fee"]
        + res.diagnostics["crypto"]["bankruptcy_deficit"]
        > 0.0
    )


def test_resampled_bars_reads_built_minute_archive(tmp_path) -> None:
    """Verify minute.resampled_bars + crypto_minute_market(minute_root=...) end-to-end."""
    # Reuse synthetic archive builder from test_minute.
    from test.crypto.test_minute import built

    times = [START + i * MINUTE for i in range(60)]
    built(tmp_path, times)
    bars = minute.resampled_bars(
        "BTCUSDT", "spot", "klines", START, START + HOUR, interval="5m", root=tmp_path
    )
    assert bars.height == 12
    assert bars["complete"].all()

    mkt = crypto_minute_market(
        ["BTCUSDT"],
        START,
        START + HOUR,
        kind="spot",
        interval="5m",
        minute_root=tmp_path,
    )
    assert mkt.market.shape == (12, 1)
    assert mkt.arrays["tradable"].all()
