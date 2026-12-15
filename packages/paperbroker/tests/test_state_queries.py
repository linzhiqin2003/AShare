"""Narrow reads are detached snapshots of the same published ledger."""

import json

import numpy as np
from paperbroker import Broker
from test_engine import quote


def check(b):
    before = b.dump()
    state = json.loads(before)
    session = b.session_state()
    rows = b.quote_snapshot()
    assert session == {k: state[k] for k in ("day", "time", "phase", "settled_day")}
    assert rows == state["quotes"]
    assert isinstance(rows, list)
    for row in rows:
        if row is not None:
            assert isinstance(row, list) and len(row) == 18
            assert all(type(field) is int for field in row)
            row[2] = -1
    rows.clear()
    session.clear()
    assert b.dump() == before
    assert b.quote_snapshot() == state["quotes"]
    assert b.session_state()["phase"] == state["phase"]


def test_read_state_across_transitions_and_recovery(tmp_path):
    with Broker(["A", "B"], journal=tmp_path) as b:
        check(b)
        for i, phase in enumerate(
            (
                "preopen",
                "open_auction",
                "continuous",
                "break",
                "close_auction",
                "closed",
            )
        ):
            t = 2 * i + 1
            assert b.session(t, 1, phase)["accepted"]
            if phase == "continuous":
                b.feed(
                    np.array([quote(1, time=t, ask=None)], dtype=np.int64),
                    received_at=t + 1,
                )
            check(b)
        assert b.settle(15, 1)["accepted"]
        check(b)
        assert b.session(16, 2, "preopen")["accepted"]
        assert b.append_symbols(["C"])["accepted"]
        check(b)
        assert len(b.quote_snapshot()) == 3
        assert b.events() == b.history
        b.checkpoint()
        state = b.dump()
    with Broker(["A", "B", "C"], journal=tmp_path, read_only=True) as restored:
        assert restored.dump() == state
        check(restored)
