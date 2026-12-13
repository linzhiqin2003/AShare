"""Reconciliation must see current reserves without repeatedly exporting all positions."""

import json
from decimal import Decimal

import numpy as np
import pytest
from paperbroker import Broker, Costs, Instrument, Lots, MarketConfig, money
from test_engine import quote


def test_target_reconciliation_does_not_export_whole_account(monkeypatch):
    b = Broker(["A", "B", "C", "D"])
    b.session(0, 1, "continuous")
    b.feed(np.array([quote(2), quote(0), quote(1, halted=1)], np.int64), received_at=1)

    def unexpected():
        pytest.fail("whole account exported by target_weights")

    with monkeypatch.context() as patch:
        patch.setattr(b, "dump", unexpected)
        patch.setattr(b, "account", unexpected)
        results = b.target_weights(2, dict.fromkeys(b.symbols, 0.25))
    assert list(b.last_target_shares) == ["A", "B", "C"]
    assert list(b.last_target_shares.values()) == [Decimal("25000")] * 3
    assert [r["order_id"] for r in results] == [1, 2]
    assert [o["symbol"] for o in json.loads(b.dump())["orders"]] == [0, 2]


def test_cancelled_sell_restores_sellable_before_planning():
    cfg = MarketConfig(t_plus_one=False, participation_ppm=1_000_000)
    b = Broker(["A"], config=cfg)
    b.session(0, 1, "continuous")
    b.feed(np.array([quote(time=1)], np.int64), received_at=1)
    assert b.order(2, 0, "buy", 500, 11)["accepted"]
    b.feed(np.array([quote(time=3)], np.int64), received_at=3)
    b.feed(np.array([quote(time=4, volume=500)], np.int64), received_at=4)
    assert b.order(5, 0, "sell", 500, 9)["accepted"]
    assert b.account()["positions"][0]["sellable"] == 0
    # A resting sale of 500 overshoots the new desired sale of 200 by more than a lot.
    target = 301 * money(10) / b.account()["equity"]
    results = b.target_weights(6, {"A": target})
    assert len(results) == 2 and all(r["accepted"] for r in results)
    assert json.loads(b.dump())["orders"][-1]["qty"] == 200
    assert b.account()["positions"][0]["sellable"] == 300


def test_target_cancellation_preserves_symbol_then_order_sequence():
    b = Broker(["A", "B"])
    b.session(0, 1, "continuous")
    b.feed(np.array([quote(0), quote(1)], np.int64), received_at=1)
    for i in (1, 0, 1, 0, 0):
        assert b.order(2, i, "buy", 100, 10)["accepted"]
    assert b.cancel(3, 4)["accepted"]
    results = b.target_weights(4, {})
    ids = [e["id"] for r in results for e in r["events"] if e["type"] == "ended"]
    assert ids == [2, 5, 1, 3]
    assert b.account()["frozen"] == 0


@pytest.mark.parametrize("step", [1, 7, 100])
@pytest.mark.parametrize("cap", [None, 150_000])
def test_affordable_lot_matches_descending_search_with_minimum_and_cap(step, cap):
    fees = Costs(
        250, money(100), 0, buy_tax_ppm=103, fee_rate_buy_ppm=91, commission_max_ppm=cap
    )
    profile = Instrument(tick=1, costs=fees, lots=Lots(step, 0))
    b = Broker(
        ["A"], initial_cash=1000, config=MarketConfig(instruments={"A": profile})
    )
    b.session(0, 1, "continuous")
    q = quote(price=0.01, ask=0.01, bid=0.01, upper=0.02, lower=0.01)
    b.feed(np.array([q], dtype=np.int64), received_at=1)
    cash, price = b.account()["cash"], money(0.01)

    def need(qty):
        return price * qty + b._core.buy_fees(0, price * qty)

    qty = cash // price // step * step
    qty = qty * cash // need(qty) // step * step
    while qty and need(qty) > cash:
        qty -= step
    result = b.target_weights(2, {"A": 1.0}, protection_ticks=0)
    assert len(result) == 1 and result[0]["accepted"]
    assert json.loads(b.dump())["orders"][-1]["qty"] == qty
    assert b.account()["cash"] == cash - need(qty)


def test_affordability_check_does_not_walk_thousands_of_lots():
    cfg = MarketConfig(costs=Costs(0, money(500), 0), lots=Lots(1, 0), tick=1)
    b = Broker(["A"], initial_cash=1000, config=cfg)
    b.session(0, 1, "continuous")
    q = quote(price=0.01, ask=0.01, bid=0.01, upper=0.02, lower=0.01)
    b.feed(np.array([q], dtype=np.int64), received_at=1)
    core = b._core
    calls = 0

    class CountingCore:
        def __getattr__(self, name):
            return getattr(core, name)

        def buy_fees(self, *args):
            nonlocal calls
            calls += 1
            return core.buy_fees(*args)

    b._core = CountingCore()
    assert b.target_weights(2, {"A": 1.0}, protection_ticks=0)[0]["accepted"]
    assert json.loads(b.dump())["orders"][-1]["qty"] == 50_000
    assert calls <= 20
