"""Recovery must verify the complete WAL and replay only its validated suffix."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest
from paperbroker import Broker
from paperbroker.journal import canonical


def _write(directory, checkpoints=(2, 5, 8)):
    with Broker(["A"], journal=directory) as broker:
        broker.session(0, 1, "continuous")
        for i in range(1, 11):
            broker.transfer(i, i)
            if i in checkpoints:
                broker.checkpoint()
        return _result(broker)


def _result(broker):
    return (
        broker.dump(),
        broker.events(),
        broker.history,
        broker.daily_states,
        broker.request_id,
        broker.journal.sequence,
        broker.journal.digest,
    )


def _rewrite(path, change):
    payload = json.loads(path.read_bytes())["payload"]
    change(payload)
    checksum = hashlib.sha256(canonical(payload)).hexdigest()
    path.write_bytes(canonical(dict(payload=payload, sha256=checksum)))


@pytest.mark.parametrize("latest", [8, 10])
@pytest.mark.parametrize("read_only", [True, False])
def test_validated_prefix_decoded_once_and_older_snapshots_unread(
    tmp_path, monkeypatch, latest, read_only
):
    expected = _write(tmp_path, (2, 5, latest))
    paths = sorted(tmp_path.glob("state-*.json"))
    seen, opened = Counter(), []
    read, loads = Path.read_bytes, json.loads

    def record_paths(path):
        if path in paths:
            opened.append(path)
        return read(path)

    def record_lines(*args, **kwargs):
        obj = loads(*args, **kwargs)
        if isinstance(obj, dict) and "body" in obj:
            seen[obj["body"]["seq"]] += 1
        return obj

    monkeypatch.setattr(Path, "read_bytes", record_paths)
    monkeypatch.setattr(json, "loads", record_lines)
    with Broker(["A"], journal=tmp_path, read_only=read_only) as broker:
        assert _result(broker) == expected
    assert seen == Counter(range(1, 12)) + Counter(range(latest + 2, 12))
    assert opened == [paths[-1]]


def test_incomplete_checked_snapshot_cannot_partially_restore(tmp_path):
    expected = _write(tmp_path, (8,))
    _rewrite(next(tmp_path.glob("state-*.json")), lambda p: p.pop("request_id"))
    with Broker(["A"], journal=tmp_path) as broker:
        assert _result(broker) == expected


def test_fallback_uses_verified_head_even_for_renamed_snapshot(tmp_path):
    expected = _write(tmp_path)
    oldest, middle, latest = sorted(tmp_path.glob("state-*.json"))
    oldest.unlink()
    middle.rename(tmp_path / "state-backup.json")
    _rewrite(latest, lambda p: p.update(head="bad"))
    floor = tmp_path / "gc.json"
    floor.write_bytes(canonical({"version": 3, "recovery_floor": 6}))
    with Broker(["A"], journal=tmp_path) as broker:
        assert _result(broker) == expected
    floor.write_bytes(canonical({"version": 3, "recovery_floor": 7}))
    with pytest.raises(ValueError, match="post-GC"):
        Broker(["A"], journal=tmp_path)


def test_snapshot_does_not_hide_invalid_prefix_or_repair_readonly_tail(tmp_path):
    expected = _write(tmp_path)
    path = tmp_path / "events.jsonl"
    lines = path.read_bytes().splitlines(keepends=True)
    raw = b"".join(lines) + b'{"body":'
    path.write_bytes(raw)
    with Broker(["A"], journal=tmp_path, read_only=True) as broker:
        assert _result(broker) == expected
    assert path.read_bytes() == raw
    path.write_bytes(b"".join(lines[1:]))
    with pytest.raises(ValueError, match="checksum/sequence"):
        Broker(["A"], journal=tmp_path)


def test_read_only_replays_only_validated_records(tmp_path, monkeypatch):
    expected = _write(tmp_path)
    floor = tmp_path / "gc.json"
    floor.write_bytes(canonical({"version": 3, "recovery_floor": 0}))
    with Broker(["A"], journal=tmp_path) as writer:
        read = Path.read_bytes
        appended = False

        def append_after_validation(path):
            nonlocal appended
            if path == floor and not appended:
                appended = True
                writer.transfer(12, 2)
            return read(path)

        monkeypatch.setattr(Path, "read_bytes", append_after_validation)
        with Broker(["A"], journal=tmp_path, read_only=True) as reader:
            assert appended
            assert _result(reader) == expected
        with Broker(["A"], journal=tmp_path, read_only=True) as reader:
            assert _result(reader) == _result(writer)


def test_recovery_can_append_from_the_exact_verified_anchor(tmp_path):
    _write(tmp_path, (10,))
    with Broker(["A"], journal=tmp_path) as broker:
        broker.transfer(12, 5)
        expected = _result(broker)
    for path in tmp_path.glob("state-*.json"):
        path.unlink()
    with Broker(["A"], journal=tmp_path, read_only=True) as reader:
        assert _result(reader) == expected


@pytest.mark.parametrize("checkpoint", [False, True])
def test_replay_builds_one_pending_queue_after_rollover(
    tmp_path, monkeypatch, checkpoint
):
    with Broker(["A"], journal=tmp_path) as writer:
        writer.session(0, 1, "continuous")
        writer.transfer(1, 25)
        if checkpoint:
            writer.checkpoint()
        writer.session(2, 1, "closed")
        writer.settle(3, 1)
        writer.session(4, 2, "continuous")
        for i in range(5, 40):
            writer.transfer(i, 1)
        all_days = writer.events(after=0)
        expected = _result(writer)
    archive = tmp_path / "days" / "1.json"
    archive.unlink()
    capture = Broker._capture
    queues = []

    def observe(broker, *args, **kwargs):
        events = capture(broker, *args, **kwargs)
        queues.append(len(broker._pending))
        return events

    monkeypatch.setattr(Broker, "_capture", observe)
    with Broker(["A"], journal=tmp_path) as recovered:
        assert _result(recovered) == expected
        assert recovered.events() == []
        assert recovered.events(after=0) == all_days
        assert all(e["day"] == 2 for e in recovered.history)
        assert archive.exists()
        assert queues and max(queues) == 0
