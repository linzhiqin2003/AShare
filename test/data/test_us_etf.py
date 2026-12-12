"""离线单元测试：`ashare.data.us_etf` 解析、未复权还原、缓存与 `build_us_market`。"""

from __future__ import annotations

import datetime as dt
import math

import numpy as np
import panelbt as bt
import pytest

from ashare.data.us_etf import USEtfStore, build_us_market, parse_yahoo_chart


def _epoch(date_str: str) -> int:
    return int(dt.datetime.fromisoformat(date_str).replace(tzinfo=dt.UTC).timestamp())


def _mock_yahoo_payload(
    symbol: str,
    rows: list[tuple[str, float, float, float, float, float, float]],
    *,
    splits: dict[str, tuple[float, float]] | None = None,
    divs: dict[str, float] | None = None,
) -> dict:
    ts = [_epoch(r[0]) for r in rows]
    ev_splits = {
        str(_epoch(d)): {"numerator": num, "denominator": den}
        for d, (num, den) in (splits or {}).items()
    }
    ev_divs = {str(_epoch(d)): {"amount": amt} for d, amt in (divs or {}).items()}
    return {
        "meta": {"symbol": symbol, "currency": "USD", "exchangeName": "NMS"},
        "timestamp": ts,
        "indicators": {
            "quote": [
                {
                    "open": [r[1] for r in rows],
                    "high": [r[2] for r in rows],
                    "low": [r[3] for r in rows],
                    "close": [r[4] for r in rows],
                    "volume": [r[5] for r in rows],
                }
            ],
            "adjclose": [{"adjclose": [r[6] for r in rows]}],
        },
        "events": {"splits": ev_splits, "dividends": ev_divs},
    }


def test_parse_yahoo_reconstructs_unadjusted_prices_splits_and_presplit_dividends():
    # Split-adjusted series: 2:1 split on 2024-01-03 and $0.50 split-adjusted div on 2024-01-04
    # Before split (2024-01-02): raw price must be 2x split-adjusted ($100 vs $50)!
    # On 2024-01-03 (ex-split 2:1): split=2.0, raw close=$55 (already post-split).
    # On 2024-01-04 (ex-div): split=1.0, cash_div=$0.50, adjclose accounts for div cleanly.
    rows = [
        ("2024-01-02", 50.0, 52.0, 49.0, 50.0, 2000.0, 49.55),
        ("2024-01-03", 52.0, 56.0, 51.0, 55.0, 1500.0, 54.505),
        ("2024-01-04", 54.5, 56.0, 54.0, 55.5, 1600.0, 55.5),
    ]
    raw = _mock_yahoo_payload(
        "TQQQ",
        rows,
        splits={"2024-01-03": (2.0, 1.0)},
        divs={"2024-01-04": 0.50},
    )
    df, meta = parse_yahoo_chart(raw)
    assert meta["n_splits"] == 1
    assert meta["n_dividends"] == 1
    assert df["open"].to_list() == pytest.approx([100.0, 52.0, 54.5])
    assert df["close"].to_list() == pytest.approx([100.0, 55.0, 55.5])
    assert df["volume"].to_list() == pytest.approx([1000.0, 1500.0, 1600.0])
    assert df["split"].to_list() == pytest.approx([1.0, 2.0, 1.0])
    assert df["cash_div"].to_list() == pytest.approx([0.0, 0.0, 0.50])

    # Verify panelbt holding 1 share from 2024-01-02 gets exact total value:
    # Buy 1 share at $100 -> 2:1 split -> 2 shares -> $0.50/sh div = $1.00 cash + 2*$55.5 = $112.00!
    m = bt.Market(
        exec_price=df["open"].to_numpy()[:, None],
        close=df["close"].to_numpy()[:, None],
        can_buy=np.ones((3, 1), bool),
        can_sell=np.ones((3, 1), bool),
        split=df["split"].to_numpy()[:, None],
        cash_div=df["cash_div"].to_numpy()[:, None],
    )
    costs = bt.Costs(
        commission_rate=0.0,
        commission_min=0.0,
        fee_rate_buy=0.0,
        fee_rate_sell=0.0,
        slippage=0.0,
    )
    cfg = bt.Config(initial_cash=100.0, min_qty=1.0, qty_step=1.0, record_trades=True)
    res = bt.run(
        m,
        bt.Targets.from_dense(np.array([[1.0], [np.nan], [np.nan]]), kind="shares"),
        costs,
        cfg,
    )
    assert math.isclose(res.positions[-1, 0], 2.0)
    assert math.isclose(res.cash[-1], 1.0)
    assert math.isclose(res.equity[-1], 112.0)


def test_store_caching_and_build_us_market_fx_forward_fill(tmp_path):
    calls: list[str] = []
    payloads = {
        "TQQQ": _mock_yahoo_payload(
            "TQQQ",
            [
                ("2024-01-02", 40.0, 41.0, 39.0, 40.5, 1000.0, 40.5),
                ("2024-01-03", 40.5, 42.0, 40.0, 41.0, 1200.0, 41.0),
                ("2024-01-04", 41.0, 43.0, 40.5, 42.0, 1300.0, 42.0),
            ],
        ),
        "^NDX": _mock_yahoo_payload(
            "^NDX",
            [
                ("2024-01-02", 16500.0, 16600.0, 16400.0, 16500.0, 0.0, 16500.0),
                ("2024-01-03", 16500.0, 16500.0, 16200.0, 16300.0, 0.0, 16300.0),
                ("2024-01-04", 16300.0, 16400.0, 16100.0, 16200.0, 0.0, 16200.0),
            ],
        ),
        # FX intentionally skips 2024-01-03 to test causal forward-fill!
        "CNY=X": _mock_yahoo_payload(
            "CNY=X",
            [
                ("2024-01-02", 7.10, 7.11, 7.09, 7.10, 0.0, 7.10),
                ("2024-01-04", 7.20, 7.21, 7.19, 7.20, 0.0, 7.20),
            ],
        ),
    }

    def fake_fetch(sym: str, start: str = "2010-01-01", end: str | None = None):
        calls.append(sym)
        return payloads[sym]

    store = USEtfStore(path=tmp_path / "us_etf", fetcher=fake_fetch)
    bundle = build_us_market(
        store,
        ["TQQQ"],
        start="2024-01-02",
        end="2024-01-04",
        ref_symbol="^NDX",
        fx_symbol="CNY=X",
    )
    assert len(calls) == 3
    assert list(bundle.dates) == ["2024-01-02", "2024-01-03", "2024-01-04"]
    np.testing.assert_allclose(bundle.fx, [7.10, 7.10, 7.20])
    np.testing.assert_allclose(bundle.ref_close, [16500.0, 16300.0, 16200.0])

    # Second load hits local cache (0 extra fetcher calls!)
    bundle2 = build_us_market(
        store,
        ["TQQQ"],
        start="2024-01-02",
        end="2024-01-04",
        ref_symbol="^NDX",
        fx_symbol="CNY=X",
    )
    assert len(calls) == 3
    np.testing.assert_allclose(bundle2.market.close, bundle.market.close)
