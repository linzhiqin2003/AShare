"""Crash-safe WAL. Quote blobs are durable before their references enter the log."""

from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import weakref
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

from ._core import BrokerCore

if TYPE_CHECKING:
    from .api import Broker, QuoteArray


def canonical(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def _snapshot_record(payload: dict[str, Any]) -> tuple[bytes, str]:
    """Use the exact v3 payload bytes for both the checksum and the file."""
    raw = canonical(payload)
    expected = hashlib.sha256(raw).hexdigest()
    return b'{"payload":%s,"sha256":"%s"}' % (raw, expected.encode()), expected


def sync_file(fd: int) -> None:
    """Flush through the device cache on macOS; propagate unsupported-drive errors."""
    os.fsync(fd)
    if sys.platform == "darwin":
        import fcntl

        fcntl.fcntl(fd, getattr(fcntl, "F_FULLFSYNC", 51))


def durable_write(path: Path, data: bytes) -> None:
    """Atomically replace a file and fsync both the file and its directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("wb") as handle:
        handle.write(data)
        handle.flush()
        sync_file(handle.fileno())
    os.replace(temp, path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class QuoteStore(Protocol):
    directory: Path

    def put(self, sequence: int, quotes: QuoteArray) -> dict[str, Any]: ...
    def get(self, reference: dict[str, Any]) -> QuoteArray: ...


class NumpyQuoteStore:
    """Dependency-free immutable recordings for the standalone package."""

    def __init__(self, directory: Path):
        self.directory = directory

    def put(self, sequence: int, quotes: QuoteArray) -> dict[str, Any]:
        stream = io.BytesIO()
        np.savez_compressed(stream, quotes=quotes)
        data = stream.getvalue()
        digest = hashlib.sha256(data).hexdigest()
        name = f"{sequence:012d}-{digest}.npz"
        durable_write(self.directory / name, data)
        return {"file": name, "sha256": digest}

    def get(self, reference: dict[str, Any]) -> QuoteArray:
        name = reference["file"]
        if Path(name).name != name:
            raise ValueError("unsafe quote reference")
        data = (self.directory / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != reference["sha256"]:
            raise ValueError("quote checksum mismatch")
        with np.load(io.BytesIO(data), allow_pickle=False) as archive:
            return archive["quotes"]


class Journal:
    """Single-writer journal; incomplete tails are truncated, corruption fails closed."""

    def __init__(
        self,
        directory: Path,
        broker: Broker,
        store: QuoteStore | None = None,
        *,
        read_only: bool = False,
    ):
        import fcntl

        self.directory = directory
        # An open journal can be the last live reference to its account.
        self._owner: Broker | None = broker
        self.read_only = read_only
        if not read_only:
            directory.mkdir(parents=True, exist_ok=True)
        self.store = store or NumpyQuoteStore(directory / "quotes")
        self.handle = (directory / "events.jsonl").open("rb" if read_only else "a+b")
        self.sequence, self.digest, self.broken = 0, "", False
        try:
            if not read_only:
                fcntl.flock(self.handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            broker.journal = self
            self._recover()
        except BaseException:
            self.close()
            raise

    @property
    def broker(self) -> Broker:
        if self._owner is not None:
            return self._owner
        broker = self._broker_ref()
        if broker is None:
            raise RuntimeError("closed journal no longer has an account")
        return broker

    def _entries(self, offset: int = 0):
        self.handle.seek(offset)
        for line in self.handle:
            if not line.endswith(b"\n"):
                break
            yield json.loads(line)

    def _repair_tail(self) -> None:
        size = self.handle.seek(0, os.SEEK_END)
        if not size:
            return
        self.handle.seek(-1, os.SEEK_END)
        if self.handle.read(1) == b"\n":
            return
        self.handle.seek(0)
        end = 0
        for line in self.handle:
            if not line.endswith(b"\n"):
                break
            end += len(line)
        self.handle.truncate(end)
        self.handle.flush()
        sync_file(self.handle.fileno())

    def _validate_chain(
        self, wanted: set[int]
    ) -> tuple[int, str, dict[int, tuple[str, int]]]:
        # Retain only the requested anchors, never an index of the entire WAL.
        heads = {0: ("", 0)}
        digest, count = "", 0
        for index, entry in enumerate(self._entries(), 1):
            body = entry["body"]
            actual = hashlib.sha256(digest.encode() + canonical(body)).hexdigest()
            if (
                body.get("version") != 3
                or body["seq"] != index
                or entry["sha256"] != actual
            ):
                raise ValueError("journal checksum/sequence mismatch")
            digest, count = actual, index
            if index in wanted:
                heads[index] = actual, self.handle.tell()
        return count, digest, heads

    def _restore_snapshot(
        self, path: Path, floor: int, count: int, heads: dict[int, tuple[str, int]]
    ) -> tuple[int, int] | None:
        snap = json.loads(path.read_bytes())
        payload = snap["payload"]
        if (
            not isinstance(payload, dict)
            or payload.get("version") != 3
            or hashlib.sha256(canonical(payload)).hexdigest() != snap["sha256"]
        ):
            return None
        seq = payload["seq"]
        if type(seq) is not int or not floor <= seq <= count:
            return None
        if seq not in heads:
            # Renamed backups can still be valid. Never trust a filename as proof
            # of the sequence or allow it to establish the replay offset.
            _, _, heads = self._validate_chain({seq})
        head, offset = heads[seq]
        if payload["head"] != head:
            return None
        engine = BrokerCore.restore(payload["state"])
        daily = payload["daily_states"]
        outputs = payload["outputs"]
        request_id = payload["request_id"]
        if (
            not isinstance(daily, dict)
            or not isinstance(outputs, list)
            or type(request_id) is not int
            or request_id < 0
        ):
            return None
        # Nothing from a rejected snapshot may survive into fallback replay.
        self.broker._core = engine
        self.broker.daily_states = daily
        self.broker.history = outputs
        self.broker.request_id = request_id
        return seq, offset

    def _check_manifest(self, count: int) -> None:
        manifest = self.directory / "manifest.json"
        identity = {
            "version": 3,
            "symbols": self.broker.symbols,
            "config": json.loads(self.broker._core._config_json()),
        }
        if manifest.exists():
            if json.loads(manifest.read_bytes()) != identity:
                raise ValueError("journal symbols/configuration mismatch")
        else:
            if count or self.read_only:
                raise ValueError("missing journal manifest")
            durable_write(manifest, canonical(identity))

    def _recover(self) -> None:
        if not self.read_only:
            self._repair_tail()
        paths = sorted(self.directory.glob("state-*.json"), reverse=True)
        wanted = {
            int(suffix)
            for path in paths
            if (suffix := path.stem.removeprefix("state-")).isdecimal()
        }
        count, digest, heads = self._validate_chain(wanted)
        self._check_manifest(count)
        floor_path = self.directory / "gc.json"
        floor = (
            json.loads(floor_path.read_bytes())["recovery_floor"]
            if floor_path.exists()
            else 0
        )
        skip, offset = 0, 0
        for path in paths:
            try:
                anchor = self._restore_snapshot(path, floor, count, heads)
            except (ValueError, KeyError, TypeError, FileNotFoundError):
                continue
            if anchor is not None:
                skip, offset = anchor
                break
        if skip < floor:
            raise ValueError(
                "retained quotes require a valid post-GC snapshot; restore an archive"
            )
        # In read-only mode a writer may already have appended more records.
        # Replay exactly the suffix of the chain we verified.
        broker = self.broker
        for entry in islice(self._entries(offset), count - skip):
            body = entry["body"]
            if body["kind"] == "quote":
                broker._core.feed(
                    self.store.get(body["reference"]), body["received_at"]
                )
            else:
                broker._core.apply(body["event"])
                broker.request_id += 1
            broker._capture(replaying=True)
        # At-least-once delivery includes all of today's outputs, even when the
        # last snapshot is exactly at the head and there is nothing to replay.
        broker._pending = list(broker.history)
        # A crash may have occurred after snapshot publication but before archive publication.
        if not self.read_only:
            for summary in broker.daily_states.values():
                self.archive(summary)
        self.sequence, self.digest = count, digest
        self.handle.seek(0, os.SEEK_END)

    def archive(self, summary: dict) -> None:
        self._require_writer()
        path = self.directory / "days" / f"{summary['day']}.json"
        if not path.exists():
            durable_write(path, canonical(summary))

    def _require_writer(self) -> None:
        if self.read_only:
            raise RuntimeError("read-only journal")
        if self.broken or self.handle.closed:
            raise RuntimeError("journal failed; close and recover before continuing")

    def _append(self, body: dict[str, Any]) -> None:
        self._require_writer()
        body = body | {"version": 3, "seq": self.sequence + 1}
        digest = hashlib.sha256(self.digest.encode() + canonical(body)).hexdigest()
        self.handle.seek(0, os.SEEK_END)
        size = self.handle.tell()
        if size:
            self.handle.seek(-1, os.SEEK_END)
            if self.handle.read(1) != b"\n":
                self.broken = True
                raise ValueError("journal does not end with newline; recover first")
        try:
            self.handle.write(canonical({"body": body, "sha256": digest}) + b"\n")
            self.handle.flush()
            sync_file(self.handle.fileno())
        except BaseException:
            self.broken = True
            raise
        self.sequence += 1
        self.digest = digest

    def _trial(self) -> tuple[BrokerCore, int, int]:
        """Stage inputs on a checked copy without serializing the live account."""
        core = self.broker._core
        fork = getattr(core, "_trial", None)
        if fork is not None:
            return fork()
        # Older extensions and core adapters expose only the snapshot interface.
        encoded = core.dump()
        state = json.loads(encoded)
        return BrokerCore.restore(encoded), state["day"], state["time"]

    def apply(self, encoded: str) -> None:
        self._require_writer()
        # Validate on a disposable engine before committing malformed input.
        trial, _, _ = self._trial()
        trial.apply(encoded)
        del trial
        self._append({"kind": "event", "event": encoded})
        try:
            self.broker._core.apply(encoded)
        except BaseException:
            self.broken = True
            raise

    def feed(self, quotes: QuoteArray, received_at: int | None = None) -> None:
        self._require_writer()
        BrokerCore.validate_quotes(quotes, len(self.broker.symbols))
        # Execute on a disposable engine before either quotes or WAL are written.
        trial, day, time = self._trial()
        if received_at is not None and received_at < time:
            raise ValueError("receipt time precedes engine time")
        trial.feed(quotes, received_at)
        del trial
        reference = self.store.put(self.sequence + 1, quotes)
        self._append(
            {
                "kind": "quote",
                "reference": reference,
                "received_at": received_at,
                "day": day,
            }
        )
        try:
            self.broker._core.feed(quotes, received_at)
        except BaseException:
            self.broken = True
            raise

    def checkpoint(self) -> None:
        # A committed WAL head can be ahead of the engine or its outputs.
        # A snapshot at that head would cause recovery to skip the missing input.
        self._require_writer()
        payload = {
            "version": 3,
            "outputs": self.broker.history,
            "daily_states": self.broker.daily_states,
            "request_id": self.broker.request_id,
            "seq": self.sequence,
            "head": self.digest,
            "state": self.broker._core.dump(),
        }
        path = self.directory / f"state-{self.sequence:012d}.json"
        data, expected = _snapshot_record(payload)
        del payload
        durable_write(path, data)
        del data
        # A stale checkpoint can be internally consistent. Check the requested
        # digest as well as the round trip before retiring any recovery point.
        loaded = json.loads(path.read_bytes())
        if (
            loaded["sha256"] != expected
            or hashlib.sha256(canonical(loaded["payload"])).hexdigest() != expected
        ):
            raise ValueError("published snapshot checksum mismatch")
        state = loaded["payload"]["state"]
        del loaded
        BrokerCore.restore(state)
        paths = sorted(self.directory.glob("state-*.json"), reverse=True)
        for old in paths[self.broker.snapshot_retention :]:
            old.unlink()

    def gc(self) -> dict[str, int]:
        """Retire old recordings only behind all retained, validated snapshots.

        The WAL is never deleted. After quote GC, replay requires a retained
        snapshot; full historical replay needs a separately retained recording.
        """
        self.checkpoint()
        keep = self.broker.quote_retention_days
        if not keep:
            return {"quotes_deleted": 0, "bytes_deleted": 0}
        snapshots = []
        for path in self.directory.glob("state-*.json"):
            snap = json.loads(path.read_bytes())
            if hashlib.sha256(canonical(snap["payload"])).hexdigest() != snap["sha256"]:
                raise ValueError("invalid snapshot during GC")
            BrokerCore.restore(snap["payload"]["state"])
            snapshots.append(snap["payload"]["seq"])
        safe = min(snapshots)
        days = set()
        for entry in self._entries():
            body = entry["body"]
            if body["kind"] == "quote":
                days.add(body["day"])
                if len(days) > keep:
                    days.remove(min(days))
        # Publish the recovery floor before removing the first dependency.
        previous = self.directory / "gc.json"
        old_floor = (
            json.loads(previous.read_bytes())["recovery_floor"]
            if previous.exists()
            else 0
        )
        deleted, size = 0, 0
        for entry in self._entries():
            body = entry["body"]
            if body["kind"] != "quote" or body["day"] in days or body["seq"] > safe:
                continue
            name = body["reference"]["file"]
            if Path(name).name != name:
                raise ValueError("unsafe quote reference")
            path = self.store.directory / name
            if not path.exists():
                continue
            if deleted == 0:
                durable_write(
                    previous,
                    canonical({"version": 3, "recovery_floor": max(old_floor, safe)}),
                )
            size += path.stat().st_size
            path.unlink()
            deleted += 1
        self.handle.seek(0, os.SEEK_END)
        return {"quotes_deleted": deleted, "bytes_deleted": size}

    def close(self) -> None:
        try:
            self.handle.close()
        finally:
            # Break the cycle without detaching the closed log from the broker.
            # It still guards writes and locates archived events.
            if self.handle.closed and self._owner is not None:
                self._broker_ref = weakref.ref(self._owner)
                self._owner = None
