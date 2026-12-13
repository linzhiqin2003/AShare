"""Live WAL checks for snapshot isolation, state equivalence and failure boundaries."""

import hashlib
import json

import numpy as np
import pytest
from paperbroker import Broker
from paperbroker._core import BrokerCore
from paperbroker.journal import canonical
from test_engine import quote


def test_live_clock_does_not_serialize_the_account(tmp_path, monkeypatch):
    # A timestamped quote used to dump and parse all symbols twice for two scalars.
    with Broker(["A", "B"], journal=tmp_path) as b:
        b.session(1, 123, "continuous")

        def unexpected():
            pytest.fail("full account read during preflight")

        with monkeypatch.context() as patch:
            patch.setattr(b, "account", unexpected)
            patch.setattr(b, "dump", unexpected)
            b.feed(np.array([quote(time=2)], dtype=np.int64), received_at=2)
            b.feed(np.array([quote(time=3)], dtype=np.int64))
            b.transfer(4, 5)
        expected = b.dump()
        events = b.events()
    with Broker(["A", "B"], journal=tmp_path) as b:
        assert b.dump() == expected
        assert b.events() == events


def test_trial_isolated_with_pending_events_and_active_orders():
    b = Broker(["A", "B"])
    b.session(1, 20260108, "continuous")
    b.feed(np.array([quote(time=2)], dtype=np.int64), received_at=2)
    assert b.order(3, "A", "buy", 100, 10)["accepted"]
    core = b._core
    core.apply(json.dumps({"type": "transfer", "time": 4, "amount": 1000}))
    original = core.dump()
    trial, day, time = core._trial()
    assert (day, time) == (20260108, 4)
    assert trial.dump() == original
    assert json.loads(trial.events()) == []
    restored = BrokerCore.restore(original)
    for t, volume in ((5, 0), (6, 100000)):
        q = np.array([quote(time=t, volume=volume)], dtype=np.int64)
        trial.feed(q, t)
        restored.feed(q, t)
    assert trial.dump() == restored.dump() != original
    events = trial.events()
    assert events == restored.events()
    assert any(e["type"] == "fill" for e in json.loads(events))
    assert core.dump() == original
    assert json.loads(core.events())


def test_failed_preflight_has_no_durable_effect(tmp_path, monkeypatch):
    with Broker(["A"], journal=tmp_path) as b:
        b.session(5, 123, "continuous")
        before = b.dump()
        pending = list(b.history)
        wal = (tmp_path / "events.jsonl").read_bytes()

        def fail():
            raise MemoryError("staging")

        class Fault:
            _trial = staticmethod(fail)

        with monkeypatch.context() as patch:
            patch.setattr(b, "_core", Fault())
            with pytest.raises(MemoryError, match="staging"):
                b.transfer(6, 1)
            with pytest.raises(MemoryError, match="staging"):
                b.feed(np.array([quote(time=6)], dtype=np.int64), received_at=6)
        assert not b.journal.broken
        assert b.dump() == before
        assert b.events() == pending
        assert (tmp_path / "events.jsonl").read_bytes() == wal
        assert not list((tmp_path / "quotes").glob("*.npz"))
        b.transfer(6, 1)
        assert b.journal.sequence == 2


def test_timestamp_rejection_precedes_quote_store(tmp_path):
    with Broker(["A"], journal=tmp_path) as b:
        b.session(4, 123, "continuous")
        before = b.dump()
        wal = (tmp_path / "events.jsonl").read_bytes()
        with pytest.raises(ValueError, match="receipt time precedes engine time"):
            b.feed(np.array([quote(time=8)], dtype=np.int64), received_at=3)
        assert b.dump() == before
        assert (tmp_path / "events.jsonl").read_bytes() == wal
        assert not list((tmp_path / "quotes").glob("*.npz"))


@pytest.mark.parametrize("count", [1, 2, 8])
def test_overflowing_order_layout_falls_back_to_older_snapshot(tmp_path, count):
    """An invalid order ID must not interrupt recovery of a complete WAL."""
    with Broker(["A"], journal=tmp_path) as b:
        b.session(1, 20260108, "continuous")
        b.checkpoint()
        b.feed(np.array([quote(time=2)], dtype=np.int64), received_at=2)
        for i in range(count):
            assert b.order(3 + i, "A", "buy", 100, 10)["accepted"]
        b.checkpoint()
        expected = (b.dump(), b.history, b.request_id, b.journal.digest)

    older, latest = sorted(tmp_path.glob("state-*.json"))
    assert older.is_file()
    payload = json.loads(latest.read_bytes())["payload"]
    state = json.loads(payload["state"])
    # Every ID except the last is in range. An unchecked sum would wrap to zero.
    state["order_offset"] = 2**64 - count
    for i, order in enumerate(state["orders"], start=1):
        order["id"] = (state["order_offset"] + i) % 2**64
    payload["state"] = json.dumps(state)
    digest = hashlib.sha256(canonical(payload)).hexdigest()
    latest.write_bytes(canonical(dict(payload=payload, sha256=digest)))
    with Broker(["A"], journal=tmp_path, read_only=True) as recovered:
        assert (
            recovered.dump(),
            recovered.history,
            recovered.request_id,
            recovered.journal.digest,
        ) == expected
    with pytest.raises(ValueError, match="invalid state layout"):
        BrokerCore.restore(payload["state"])


def test_last_order_id_can_still_be_restored_and_cancelled():
    b = Broker(["A"])
    b.session(1, 20260108, "continuous")
    b.feed(np.array([quote(time=2)], dtype=np.int64), received_at=2)
    assert b.order(3, "A", "buy", 100, 10)["accepted"]
    state = json.loads(b.dump())
    state["order_offset"] = 2**64 - 2
    state["orders"][0]["id"] = 2**64 - 1
    b._core = BrokerCore.restore(json.dumps(state))
    assert json.loads(b._core._trial()[0].dump()) == state
    assert b.cancel(4, 2**64 - 1)["accepted"]
