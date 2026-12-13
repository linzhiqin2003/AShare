"""独立清单与内容寻址原始库；旧版本从不覆盖。"""

import hashlib
import json
import uuid

from ashare.paths import dataset_dir

from ..manifest import Manifest
from ..store import atomic_json


def encoded(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode()


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


class RawStore:
    def __init__(self, root=None):
        self.root = dataset_dir("crypto", root)
        self.manifest = Manifest(self.root)

    def close(self):
        self.manifest.db.close()

    def put(self, key, payload, **meta):
        sha = digest(payload)
        path = self.root / "objects" / sha
        if not path.exists() or digest(path.read_bytes()) != sha:
            tmp = path.with_suffix(f".{uuid.uuid4().hex}.part")
            try:
                try:
                    tmp.write_bytes(payload)
                except FileNotFoundError:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    tmp.write_bytes(payload)
                tmp.replace(path)
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise
        entry = dict(sha256=sha, bytes=len(payload), **meta)

        def append_revision(previous):
            revisions = previous.get("revisions", [])
            if entry not in revisions:
                revisions = [*revisions, entry]
            return dict(**entry, status="complete", revisions=revisions)

        return self.manifest.put(key, append_revision)

    def get(self, key, *, sha=None):
        entry = self.manifest.read()[key]
        sha = sha or entry["sha256"]
        payload = (self.root / "objects" / sha).read_bytes()
        if digest(payload) != sha:
            raise ValueError(f"本地原始数据损坏: {key}")
        return payload

    def complete(self, key):
        entry = self.manifest.read().get(key, {})
        if entry.get("status") != "complete":
            return False
        try:
            self.get(key)
            return True
        except (OSError, ValueError):
            return False

    def freeze(self):
        entries = self.manifest.completed_snapshot(omit=("revisions",))
        version = digest(encoded(entries))
        atomic_json(self.root / "raw_versions" / f"{version}.json", entries)
        return version
