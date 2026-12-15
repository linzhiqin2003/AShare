"""An accounting trap must undo the command, including already enqueued events."""

import json

import numpy as np
import pytest
from paperbroker import Broker, MarketConfig, money
from paperbroker._core import BrokerCore
from test_engine import quote

LAST = 2**64 - 1


def ledger():
    b = Broker(["A", "B"], config=MarketConfig(t_plus_one=False))
    b.session(0, 1, "continuous")
    b.feed(np.array([quote(1)], dtype=np.int64), received_at=1)
    assert b.order(2, 1, "buy", 200, 11)["accepted"]
    b.feed(np.array([quote(1, 3)], dtype=np.int64), received_at=3)
    b.feed(np.array([quote(1, 4, volume=2000)], dtype=np.int64), received_at=4)
    for side in ("buy", "sell", "buy"):
        assert b.order(5, 1, side, 100, 10)["accepted"]
    return json.loads(b.dump())


def order(side):
    return dict(
        type="order",
        time=8,
        symbol=1,
        side=side,
        kind="limit",
        qty=100,
        price=money(10),
    )


@pytest.mark.parametrize(
    "command",
    [
        order("buy"),
        order("sell"),
        dict(type="cancel", time=8, id=2),
        dict(type="cancel", time=8, id=3),
    ],
)
@pytest.mark.parametrize("remaining_events", [0, 1])
def test_first_or_second_emission_rolls_back_every_change(command, remaining_events):
    state = ledger()
    assert state["positions"][1]["sellable"] == 100
    # One pending event must survive. A failure during the second emit happens
    # after the active order, reserves and one pending event have all changed.
    state["event_sequence"] = LAST - remaining_events - 1
    core = BrokerCore.restore(json.dumps(state))
    core.apply(json.dumps(dict(type="cancel", time=6, id=0)))
    before = core.dump()
    with pytest.raises(OverflowError, match="accounting overflow"):
        core.apply(json.dumps(command))
    assert core.dump() == before
    pending = json.loads(core.events())
    assert len(pending) == 1
    assert pending[0]["type"] == "rejected" and pending[0]["id"] == 0
    assert pending[0]["seq"] == LAST - remaining_events


@pytest.mark.parametrize(
    "patch, command",
    [
        ({"flows": 2**63 - 1}, dict(type="transfer", time=8, amount=1)),
        ({"event_sequence": LAST}, dict(type="transfer", time=8, amount=1)),
        ({"event_sequence": LAST}, dict(type="cancel", time=8, id=0)),
        ({"event_sequence": LAST}, dict(type="cancel", time=8, id=LAST)),
        ({"event_sequence": LAST}, order("buy") | {"symbol": 2**32 - 1}),
        ({"event_sequence": LAST}, dict(type="session", time=8, day=1, phase="closed")),
    ],
)
def test_rejection_transfer_and_global_rollback(patch, command):
    core = BrokerCore.restore(json.dumps(ledger() | patch))
    before = core.dump()
    with pytest.raises(OverflowError, match="accounting overflow"):
        core.apply(json.dumps(command))
    assert core.dump() == before
    assert json.loads(core.events()) == []
