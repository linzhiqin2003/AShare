"""Snapshot publication, canonical version-3 bytes and retention boundaries."""

import hashlib
import json

import pytest
from paperbroker import Broker
from paperbroker import journal as j


def _canonical(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


@pytest.mark.parametrize("operation", ["checkpoint", "gc"])
def test_readback_requires_the_requested_snapshot(tmp_path, monkeypatch, operation):
    with Broker(["A"], journal=tmp_path, snapshot_retention=1) as b:
        b.session(1, 1, "continuous")
        b.checkpoint()
        original = next(tmp_path.glob("state-*.json"))
        previous = original.read_bytes()
        b.transfer(2, 123)
        expected = b.dump(), b.events()
        write = j.durable_write

        # Simulate a stale, internally consistent file at the new destination.
        def stale(path, data):
            assert path != original and data != previous
            write(path, previous)

        with monkeypatch.context() as patch:
            patch.setattr(j, "durable_write", stale)
            with pytest.raises(ValueError, match="published snapshot"):
                getattr(b.journal, operation)()
        assert original.read_bytes() == previous
        assert not (tmp_path / "gc.json").exists()
    with Broker(["A"], journal=tmp_path, read_only=True) as b:
        assert (b.dump(), b.events()) == expected


def test_canonical_snapshot_round_trip_is_still_required(tmp_path):
    with Broker(["A"], journal=tmp_path, snapshot_retention=1) as b:
        b.session(1, 1, "continuous")
        b.checkpoint()
        original = next(tmp_path.glob("state-*.json"))
        previous = original.read_bytes()
        b.transfer(2, 123)
        # Integer keys sort differently after a JSON round trip. A pure byte
        # comparison with the outgoing buffer would miss this invalid snapshot.
        b.history[-1]["extra"] = {9: 1, 10: 2}
        with pytest.raises(ValueError, match="published snapshot"):
            b.checkpoint()
        assert original.read_bytes() == previous


def test_snapshot_equals_independent_v3_encoding(tmp_path, monkeypatch):
    calls = []
    wire = j.canonical

    def track(value):
        if isinstance(value, dict) and "sha256" in value:
            calls.append(sorted(value))
        return wire(value)

    with Broker(["A"], journal=tmp_path) as b:
        b.session(1, 20261213, "continuous")
        b.transfer(2, 123.4567)
        with monkeypatch.context() as patch:
            patch.setattr(j, "canonical", track)
            b.history[-1]["test"] = {"string": 'α☃"%\n\\', "other": [True, None, -0.0]}
            b.checkpoint()
        head = ""
        for line in (tmp_path / "events.jsonl").read_bytes().splitlines(keepends=True):
            body = json.loads(line)["body"]
            head = hashlib.sha256(head.encode() + _canonical(body)).hexdigest()
            assert line == _canonical({"body": body, "sha256": head}) + b"\n"
        payload = dict(
            version=3,
            outputs=b.history,
            daily_states=b.daily_states,
            request_id=b.request_id,
            seq=b.journal.sequence,
            head=head,
            state=b.dump().decode(),
        )
        snapshot = next(tmp_path.glob("state-*.json"))
        assert snapshot.read_bytes() == _canonical(
            {
                "payload": payload,
                "sha256": hashlib.sha256(_canonical(payload)).hexdigest(),
            }
        )
        assert calls == []
