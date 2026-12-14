"""A failing match must undo every prior row without losing outstanding output."""

import json

import numpy as np
import pytest
from paperbroker import Broker, money
from paperbroker._core import BrokerCore
from test_engine import quote


def book():
    b = Broker(["A", "B", "C", "D"])
    b.session(0, 20261111, "continuous")
    b.feed(np.array([quote(i) for i in range(4)], np.int64), received_at=1)
    for i in (0, 1, 2, 0, 0, 1, 2):
        assert b.order(2, i, "buy", 100, 11)["accepted"]
    b.feed(np.array([quote(i, time=2) for i in range(4)], np.int64), received_at=2)
    return json.loads(b.dump())


def batch():
    return np.array(
        [
            quote(3, time=3, price=9),
            quote(0, time=3, volume=1250),
            quote(0, time=4, volume=2000),
            quote(1, time=4, volume=1000),
            quote(0, time=5, volume=3000),
            quote(3, time=6, price=11),
        ],
        np.int64,
    )


def raw(state):
    core = BrokerCore.restore(json.dumps(state))
    core.apply(json.dumps(dict(type="transfer", time=2, amount=money(1))))
    return core


@pytest.mark.parametrize("where", ["cost", "sequence", "fees"])
def test_rollback_after_partial_fill_and_repeated_symbols(where):
    state = book()
    if where == "cost":
        state["positions"][1]["cost"] = 2**63 - 1
    elif where == "fees":
        state["day_fees"]["commission"] = 2**63 - 1 - money(10)
    else:
        state["event_sequence"] = 2**64 - 10
    actual, control = raw(state), raw(state)
    before = actual.dump()
    assert before == control.dump()
    with pytest.raises(OverflowError, match="^accounting overflow; input not applied$"):
        actual.feed(batch(), 6)
    assert actual.dump() == before
    pending = actual.events()
    assert pending == control.events()
    assert json.loads(pending)
    # A successful retry must see the original FIFO queue, marks and volume.
    for engine in (actual, control):
        engine.feed(batch()[:2], 6)
    assert actual.dump() == control.dump()
    output = actual.events()
    assert output == control.events()
    assert [e["id"] for e in json.loads(output) if e["type"] == "fill"] == [1, 4]


def test_invalid_final_row_and_backwards_receipt_change_nothing():
    core, control = raw(book()), raw(book())
    invalid = batch()
    invalid[-1, 0] = -1
    for rows, received in [(invalid, 6), (batch(), 1)]:
        with pytest.raises(ValueError):
            core.feed(rows, received)
        assert core.dump() == control.dump()
    assert core.events() == control.events()


def test_suspended_auction_and_unrelated_updates_do_not_consume_orders():
    core = raw(book())
    expected = json.loads(core.dump())
    rows = np.array(
        [
            quote(3, time=3),
            quote(0, time=3, halted=1),
            quote(1, time=4, auction_kind=1),
        ],
        np.int64,
    )
    core.feed(rows, 5)
    updated = json.loads(core.dump())
    assert updated["orders"] == expected["orders"]
    assert updated["positions"] == expected["positions"]
    assert updated["quote_received"] == [5, 5, 2, 5]
    assert updated["time"] == 5


@pytest.mark.parametrize("open_order", [False, True])
@pytest.mark.parametrize("kind", ["unrelated", "halted", "auction"])
def test_corrupt_volume_rolls_back_even_without_matching(open_order, kind):
    b = Broker(["A", "B", "C"])
    b.session(0, 20261111, "continuous")
    b.feed(np.array([quote(i) for i in range(3)], np.int64), received_at=1)
    if open_order:
        assert b.order(2, 0, "buy", 100, 11)["accepted"]
    state = json.loads(b.dump())
    symbol = 1 if kind == "unrelated" else 0
    state["quotes"][symbol][7] = -(2**63)
    actual, control = raw(state), raw(state)
    rows = np.array(
        [
            quote(2, time=3, price=9),
            quote(
                symbol,
                time=3,
                halted=int(kind == "halted"),
                auction_kind=int(kind == "auction"),
            ),
        ],
        np.int64,
    )
    trial, _, _ = actual._trial()
    for engine in (trial, actual):
        with pytest.raises(
            OverflowError, match="^accounting overflow; input not applied$"
        ):
            engine.feed(rows, 4)
        assert engine.dump() == control.dump()
    assert json.loads(trial.events()) == []
    assert actual.events() == control.events()
    # The first row must still be usable, including its original receipt time.
    for engine in (actual, control):
        engine.feed(rows[:1], 3)
    assert actual.dump() == control.dump()
    assert actual.events() == control.events()
