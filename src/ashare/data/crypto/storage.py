"""独立清单与内容寻址原始库；旧版本从不覆盖。"""

import hashlib
import json
import os
import uuid

import polars as pl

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


_UNSPECIFIED_SIZE = object()
_BLOCK_SIZE = 256 * 1024


def read_verified_parquet(path, sha, error, *, size=_UNSPECIFIED_SIZE):
    """校验、解码同一份不可变字节。下一块读取前即可释放这一块。"""
    payload = path.read_bytes()
    if digest(payload) != sha or (
        size is not _UNSPECIFIED_SIZE and len(payload) != size
    ):
        raise ValueError(error)
    return pl.read_parquet(payload)


def file_digest_size(path):
    """只需要核验引用时分段读文件，长度取实际读到的字节数。"""
    h = hashlib.sha256()
    size = 0
    with path.open("rb", buffering=0) as stream:
        hint = os.fstat(stream.fileno()).st_size
        block = memoryview(bytearray(min(_BLOCK_SIZE, max(4096, hint))))
        while n := stream.readinto(block):
            h.update(block[:n])
            size += n
    return h.hexdigest(), size


def check_archive(root, key, ref, error, *, verify_only):
    sha = ref["sha256"]
    path = root / "objects" / sha
    expected = ref["bytes"]
    if not verify_only:
        payload = path.read_bytes()
        actual, size = digest(payload), len(payload)
    elif isinstance(expected, int) and 0 <= expected < _BLOCK_SIZE:
        # 小日档多读一个字节，以发现长度超标，损坏的大文件也只读一块。
        with path.open("rb", buffering=0) as stream:
            data = stream.read(expected)
            if stream.read(1):
                raise ValueError(error)
        actual, size = digest(data), len(data)
        payload = None
    else:
        actual, size = file_digest_size(path)
        payload = None
    parts = ref["checksum_text"].split()
    if (
        actual != sha
        or size != expected
        or ref["checksum"] != sha
        or len(parts) != 2
        or parts[0] != sha
        or parts[1].lstrip("*") != key.rsplit("/", 1)[-1]
    ):
        raise ValueError(error)
    return payload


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
