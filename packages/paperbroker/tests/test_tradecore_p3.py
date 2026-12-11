"""Version-3 migration boundaries and exact directional costs."""

import json

import numpy as np
import pytest
from paperbroker import Broker, Costs, MarketConfig, money


def test_legacy_manifest_and_snapshot_reopen_at_defaults(tmp_path):
    with Broker(["A"], journal=tmp_path) as broker:
        broker.session(0, 1, "continuous")
        broker.checkpoint()
        expected = broker.dump()
    manifest = json.loads((tmp_path / "manifest.json").read_bytes())
    assert manifest["version"] == 3
    config = manifest["config"]
    assert "dividend_tax_ppm" not in config
    assert (
        config["instruments"][0]["costs"]
        == config["costs"]
        == {
            "commission_ppm": 250,
            "sell_tax_ppm": 500,
            "minimum": 50_000,
        }
    )
    with Broker(["A"], journal=tmp_path) as restored:
        assert restored.dump() == expected
    with pytest.raises(ValueError, match="configuration mismatch"):
        Broker(
            ["A"],
            config=MarketConfig(costs=Costs(fee_rate_buy_ppm=10)),
            journal=tmp_path,
        )


def test_fee_cap_transfer_rates_and_dividend_accounting():
    config = MarketConfig(
        participation_ppm=1_000_000,
        dividend_tax_ppm=200_000,
        t_plus_one=False,
        costs=Costs(
            buy_tax_ppm=100,
            fee_rate_buy_ppm=10,
            fee_rate_sell_ppm=10,
            commission_max_ppm=50,
        ),
    )
    broker = Broker(["A"], config=config)
    broker.session(0, 1, "continuous")

    def feed(t, volume):
        row = [
            0,
            t,
            *([money(10)] * 5),
            volume,
            0,
            money(10),
            1000,
            money(10),
            1000,
            0,
            0,
            0,
            0,
            0,
        ]
        broker.feed(np.array([row], dtype=np.int64), received_at=t)

    feed(1, 0)
    assert broker.order(2, "A", "buy", 200, 10)["accepted"]
    feed(3, 0)
    feed(4, 200)
    assert broker.order(5, "A", "sell", 100, 10)["accepted"]
    feed(6, 200)
    feed(7, 300)
    assert broker.account()["fees"] == dict(commission=1500, tax=7000, other=300)
    broker.session(8, 1, "closed")
    action = dict(
        symbol=0, cash_per_share=123, split_num=2, split_den=1, reference_price=None
    )
    result = broker.settle(9, 1, [action])
    event = next(e for e in result["events"] if e["type"] == "corporate")
    assert (event["dividend"], event["dividend_tax"]) == (9840, 2460)
    assert broker.account()["dividend_tax"] == 2460
    assert broker.account()["cash"] == money(1_000_000 - 1000) - 8800 + 9840
    assert broker.account()["positions"][0]["total"] == 200
