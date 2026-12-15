"""Exercise FIFO order across matching, cancellation, expiry and replay."""

import json

import numpy as np
import pytest
from paperbroker import MarketConfig, money
from paperbroker._core import BrokerCore
from test_engine import feed, quote, start


@pytest.mark.parametrize(
    "phase,kind,end",
    [("open_auction", 1, "continuous"), ("close_auction", 2, "closed")],
)
def test_auction_fifo_and_expiry_order_across_symbols(phase, kind, end):
    b = start(MarketConfig(participation_ppm=1_000_000))
    b.session(2, 20261111, phase)
    # Unmarketable orders must stay ahead of partially filled ones after compaction.
    for s, limit in [(1, 9), (0, 9), (0, 11), (2, 9), (0, 11), (0, 11), (1, 9)]:
        assert b.order(3, s, "buy", 100, limit)["accepted"]
    assert b.cancel(3, 7)["accepted"]
    feed(b, quote(time=4, auction_kind=kind, auction_volume=150))
    b.events()
    b.session(5, 20261111, end)
    events = b.events()
    assert [(e["type"], e["id"]) for e in events if "id" in e] == [
        ("fill", 3),
        ("ended", 3),
        ("fill", 5),
    ]
    assert [e["qty"] for e in events if e["type"] == "fill"] == [100, 50]
    if end != "closed":
        b.session(6, 20261111, "closed")
    b.settle(7, 20261111)
    ended = [e for e in b.events() if e["type"] == "ended"]
    assert [(e["id"], e["remaining"]) for e in ended] == [
        (1, 100),
        (2, 100),
        (4, 100),
        (5, 50),
        (6, 100),
    ]
    assert all(e["status"] == "expired" for e in ended)
    assert b.account()["frozen"] == 0


def test_restored_and_live_queues_agree_after_holes_and_partial_fills():
    b = start(MarketConfig(participation_ppm=1_000_000))
    for i in range(96):
        assert b.order(2, 0, "buy", 100, 9 if i % 5 == 0 else 10)["accepted"]
    for order_id in range(4, 97, 9):
        assert b.cancel(2, order_id)["accepted"]
    feed(b, quote(time=3), quote(time=4, volume=1831, ask_size=5000))
    restored = BrokerCore.restore(b.dump().decode())
    b.events()
    updates = np.array(
        [
            quote(time=5, volume=1831, ask=9),
            quote(time=6, volume=1843, ask=9),
            quote(time=7, volume=5000, ask=10, ask_size=89),
            quote(time=8, volume=15000, ask=9, ask_size=20000),
        ],
        dtype=np.int64,
    )
    b.feed(updates)
    restored.feed(updates)
    events = b.events()
    assert json.loads(restored.events()) == events
    assert restored.dump().encode() == b.dump()
    assert all(
        o["status"] in ("filled", "cancelled") for o in json.loads(b.dump())["orders"]
    )
    assert b.account()["frozen"] == 0
    assert b.account()["positions"][0]["total"] == (96 - len(range(4, 97, 9))) * 100


def test_each_side_reprices_once_per_new_quote_and_respects_its_own_depth():
    b = start(
        MarketConfig(
            participation_ppm=1_000_000,
            t_plus_one=False,
            slippage_ticks=1,
            slippage_ppm=100,
        )
    )
    assert b.order(2, 0, "buy", 500, 11)["accepted"]
    feed(b, quote(time=3), quote(time=4, volume=500))
    for side in ["buy", "sell", "buy", "sell"]:
        assert b.order(5, 0, side, 100, 11 if side == "buy" else 9)["accepted"]
    b.events()
    feed(
        b,
        quote(time=6, volume=500),
        quote(time=7, volume=1000, ask=10.10, bid=9.90, ask_size=150, bid_size=110),
        quote(time=8, volume=1500, ask=10.20, bid=9.80),
    )
    fills = [e for e in b.events() if e["type"] == "fill"]
    assert [(e["id"], e["qty"], e["price"]) for e in fills] == [
        (2, 100, money(10.12)),
        (3, 100, money(9.88)),
        (4, 50, money(10.12)),
        (5, 10, money(9.88)),
        (4, 50, money(10.22)),
        (5, 90, money(9.78)),
    ]
    assert b.account()["positions"][0]["total"] == 500
    assert b.account()["positions"][0]["frozen"] == b.account()["frozen"] == 0
