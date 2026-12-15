"""A valid account valuation can exceed the integer range of a JSON value."""

import json

import numpy as np
import pytest
from paperbroker import Broker, Costs, Lots, MarketConfig
from paperbroker.journal import canonical


def row(t, volume, price):
    return np.array(
        [
            [
                0,
                t,
                price,
                price,
                price,
                price,
                price,
                volume,
                0,
                price,
                10**12,
                price,
                10**12,
                0,
                0,
                0,
                0,
                0,
            ]
        ],
        np.int64,
    )


@pytest.mark.parametrize("orders", [17, 18, 19])
def test_wide_account_settlement_and_read_only_replay(tmp_path, orders):
    config = MarketConfig(
        tick=1,
        participation_ppm=1_000_000,
        costs=Costs(0, 0, 0),
        lots=Lots(1, 0),
        enforce_bands=False,
    )
    quantity = orders * 10**9
    value = quantity * 10**9
    equity = 10**18 - quantity + value
    with Broker(["A"], 10**14, config, journal=tmp_path) as b:
        b.session(0, 1, "continuous")
        b.feed(row(1, 0, 1), received_at=1)
        for _ in range(orders):
            assert b.order(2, "A", "buy", 10**9, 0.0001)["accepted"]
        b.feed(row(3, 0, 1), received_at=3)
        b.feed(row(4, quantity, 1), received_at=4)
        b.feed(row(5, quantity, 10**9), received_at=5)
        before = b.dump()
        account = b.account()
        assert type(account["market_value"]) is type(account["equity"]) is int
        assert b._core.account() == json.dumps(
            account, separators=(",", ":"), sort_keys=True
        )
        assert account["market_value"] == value
        assert account["equity"] == equity
        assert type(b.summary()["account"]["equity"]) is int
        assert b.summary()["account"]["equity"] == equity
        assert b.report_inputs()[0] == account
        assert b.summary()["account"]["positions"][0]["market_value"] == value
        assert before == b.dump()
        b.session(6, 1, "closed")
        final = b.settle(7, 1)
        assert final["accepted"]
        (settled,) = (e for e in final["events"] if e["type"] == "settled")
        assert settled["account"] == b.account()
        assert type(settled["account"]["equity"]) is int
        assert settled["account"]["equity"] == equity
        summary = b.summary()
        assert (tmp_path / "days" / "1.json").read_bytes() == canonical(summary)
        state = b.dump()
    with Broker(["A"], 10**14, config, journal=tmp_path, read_only=True) as restored:
        assert restored.dump() == state
        assert restored.account() == settled["account"]
        assert canonical(restored.summary()) == canonical(summary)
        assert json.loads(restored._core.account()) == restored.account()
