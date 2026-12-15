"""Live reports read a coherent detached ledger without serializing replay state."""

import json
from dataclasses import replace

from paperbroker import Broker, MarketConfig
from paperbroker.journal import canonical
from test_engine import feed, observe_at_order, quote


def check_snapshot(b):
    dump = b.dump()
    state = json.loads(dump)
    expected = (
        b.account(),
        [p["name"] for p in state["config"]["instruments"]],
        state["marks"],
        state["orders"],
    )
    data = b.report_inputs()
    assert isinstance(data, tuple)
    assert json.dumps(data) == json.dumps(expected)
    account, names, marks, orders = data
    account["positions"][0]["cost"] = -1
    names.reverse()
    marks[0] = -1
    if orders:
        orders[0]["status"] = "changed"
    assert b.dump() == dump
    assert b.report_inputs() == expected


def test_report_query_through_partial_fill_and_rollover():
    b = Broker(["甲", "B"], config=replace(MarketConfig(), dividend_tax_ppm=100_000))
    check_snapshot(b)
    b.session(0, 20261111, "continuous")
    b.append_symbols(["C"])
    feed(b, quote(1))
    oid = b.order(2, 1, "buy", 200, 11)["order_id"]
    observe_at_order(b, 2, 1)
    feed(b, quote(1, time=3, volume=1000))
    assert b.account()["positions"][1]["total"] == 100
    check_snapshot(b)
    b.cancel(4, oid)
    b.session(5, 20261111, "closed")
    b.settle(6, 20261111)
    check_snapshot(b)
    assert b.events() == b.history
    b.session(7, 20261112, "continuous")
    check_snapshot(b)
    assert b.report_inputs()[3] == []


def test_summary_does_not_dump_or_consume_pending_events(monkeypatch):
    b = Broker(["A", "B"])
    b.session(0, 20261111, "continuous")
    feed(b, quote())
    assert b.order(2, "A", "buy", 100, 11)["accepted"]
    before = b.dump()
    pending = list(b.history)
    expected = b.summary()

    def unexpected_dump():
        raise AssertionError("a summary does not need a restart image")

    with monkeypatch.context() as patch:
        patch.setattr(b, "dump", unexpected_dump)
        summary = b.summary()
    assert b.dump() == before
    assert b.events() == pending
    assert json.dumps(summary) == json.dumps(expected)
    assert summary["account"]["positions"] == []
    assert len(summary["orders"]) == 1


def test_native_pending_events_are_untouched():
    b = Broker(["A"])
    b._core.apply(
        json.dumps(dict(type="session", time=0, day=20261111, phase="continuous"))
    )
    check_snapshot(b)
    pending = json.loads(b._core.events())
    assert pending and pending[0]["type"] == "session"
    assert json.loads(b._core.events()) == []


def test_summary_archive_keeps_symbol_ids_and_order_after_restart(tmp_path):
    symbols = ["甲", "乙", "丙"]
    with Broker(symbols, journal=tmp_path) as b:
        b.session(0, 20261111, "continuous")
        feed(b, quote(2))
        b.order(2, 2, "buy", 200, 11)
        observe_at_order(b, 2, 2)
        feed(b, quote(2, time=3, volume=1000))
        b.session(4, 20261111, "closed")
        assert b.settle(5, 20261111)["accepted"]
        summary = b.summary()
        assert summary["version"] == 3 and summary["day"] == 20261111
        (p,) = summary["account"]["positions"]
        assert (p["symbol_id"], p["symbol"], p["total"]) == (2, "丙", 100)
        assert p["market_value"] == p["total"] * p["mark"]
        assert p["cost_price"] == p["cost"] / p["total"]
        assert summary["orders"] == json.loads(b.dump())["orders"]
        assert summary["events"] == b.history
        assert summary["fills"] == [e for e in b.history if e["type"] == "fill"]
        archive = tmp_path / "days" / "20261111.json"
        assert archive.read_bytes() == canonical(summary)
    with Broker(symbols, journal=tmp_path, read_only=True) as restored:
        assert canonical(restored.summary()) == canonical(summary)
        check_snapshot(restored)
        assert archive.read_bytes() == canonical(summary)
