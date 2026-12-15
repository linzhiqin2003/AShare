"""P-084 报告不再反复序列化实时账本，显式传入的快照仍须独立校验。"""

import json

import pytest
from paperbroker import Broker
from paperbroker.journal import canonical

from ashare.paper.runner import report
from bench.paper.benchmark import quotes


def test_current_report_is_byte_identical_to_snapshot_without_dump(monkeypatch):
    b = Broker(["甲", "B"])
    b.session(0, 20261111, "continuous")
    rows = quotes(2)
    b.feed(rows)
    first = b.order(2, 0, "buy", 200, 11)["order_id"]
    second = b.order(2, 1, "buy", 100, 10)["order_id"]
    rows[:, 1] = 2
    b.feed(rows)
    rows[:, 1] = 3
    rows[:, 7] = 1000
    b.feed(rows)
    b.cancel(4, first)
    events = [e for e in b.history if e.get("id") != second]
    events.append(dict(type="accepted", id=second, day=20261110))
    dump = b.dump()
    state = json.loads(dump)
    expected = report(b, events, state)
    assert expected["fills"] and expected["version"] == 2
    assert [o["id"] for o in expected["orders"]] == [first]
    assert len(expected["account"]["positions"]) == 2

    def unexpected_dump():
        raise AssertionError("实时报告不需要恢复用的完整状态")

    with monkeypatch.context() as patch:
        patch.setattr(b, "dump", unexpected_dump)
        for explicit in (None, {}):
            result = report(b, events, explicit)
            assert json.dumps(result) == json.dumps(expected)
            assert canonical(result) == canonical(expected)
            result["orders"][0]["status"] = "changed"
            result["account"]["positions"].clear()
    assert b.dump() == dump
    assert b.events() == b.history


def test_historical_report_never_substitutes_live_state(monkeypatch):
    b = Broker(["A"])
    b.session(0, 20261111, "continuous")
    saved = json.loads(b.dump())
    old = report(b, b.history, saved)
    b.append_symbols(["B"])
    assert len(report(b, b.history)["account"]["positions"]) == 2

    def unexpected_live_read():
        raise AssertionError("历史快照不能读当前状态")

    monkeypatch.setattr(b, "report_inputs", unexpected_live_read)
    assert report(b, old["events"], saved) == old
    with pytest.raises(ValueError, match="invalid state layout"):
        report(b, [], saved | {"quotes": []})
    archived = {"account": {}, "version": 3}
    assert report(b, [], archived) is archived
