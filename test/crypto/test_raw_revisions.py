"""复现独立写者在同键、同内容与失败标记上的竞争。"""

import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import pytest

from ashare.data.crypto.storage import RawStore, digest

from .test_minute import client_for


def _writers(root, left, right):
    with closing(RawStore(root)) as a, closing(RawStore(root)) as b:
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(a.put, *left), pool.submit(b.put, *right)]
            return [job.result(timeout=20) for job in jobs]


def test_revisions_merge_at_commit_not_at_last_read(tmp_path, monkeypatch):
    with closing(RawStore(tmp_path)) as store:
        store.put("a", b"seed")
        put = type(store.manifest).put
        both = threading.Barrier(2, timeout=10)

        def publish(self, key, changes):
            both.wait()
            return put(self, key, changes)

        monkeypatch.setattr(type(store.manifest), "put", publish)
        entries = _writers(tmp_path, ("a", b"left"), ("a", b"right"))
        revisions = store.manifest.get("a")["revisions"]
        assert sorted(len(e["revisions"]) for e in entries) == [2, 3]
        assert revisions[0]["sha256"] == digest(b"seed")
        assert {store.get("a", sha=r["sha256"]) for r in revisions} == {
            b"seed",
            b"left",
            b"right",
        }
        assert store.get("a") == store.get("a", sha=revisions[-1]["sha256"])


@pytest.mark.parametrize("other", ["a", "b"])
def test_same_payload_uses_independent_staging_files(tmp_path, monkeypatch, other):
    both = threading.Barrier(2, timeout=10)
    rename = Path.replace
    staged = []

    def publish(path, target):
        if path.parent.name == "objects":
            staged.append(path)
            both.wait()
        return rename(path, target)

    monkeypatch.setattr(Path, "replace", publish)
    _writers(tmp_path, ("a", b"same"), (other, b"same"))
    assert len(set(staged)) == 2
    with closing(RawStore(tmp_path)) as store:
        assert list((store.root / "objects").iterdir()) == [
            store.root / "objects" / digest(b"same")
        ]
        for key in ("a", other):
            assert store.get(key) == b"same"
            assert len(store.manifest.get(key)["revisions"]) == 1


def test_failed_download_cannot_demote_concurrent_success(tmp_path, monkeypatch):
    with closing(RawStore(tmp_path)) as first, closing(RawStore(tmp_path)) as second:
        key = "a.zip"
        put = first.manifest.put

        def later(name, changes):
            second.put(name, b"good")
            return put(name, changes)

        monkeypatch.setattr(first.manifest, "put", later)
        client, _, _ = client_for({key: b"wrong"}, bad_checksum=True)
        with client, pytest.raises(ValueError, match="CHECKSUM"):
            client.archive(first, key)
        assert first.complete(key)
        assert first.get(key) == b"good"
        assert first.manifest.get(key)["error"] == "ValueError"


def test_failed_publication_cleans_up_its_file_only(tmp_path, monkeypatch):
    with closing(RawStore(tmp_path)) as store:
        store.put("a", b"good")
        folder = store.root / "objects"
        other = folder / "other.part"
        other.write_bytes(b"active")
        before = set(folder.iterdir())

        def fail(*args):
            raise OSError("disk full")

        monkeypatch.setattr(Path, "replace", fail)
        with pytest.raises(OSError, match="disk full"):
            store.put("a", b"later")
        assert set(folder.iterdir()) == before
        assert other.read_bytes() == b"active"
        assert store.get("a") == b"good"


@pytest.mark.parametrize("warm", [False, True])
def test_replace_keeps_local_order_without_loading_unrelated_bodies(tmp_path, warm):
    with closing(RawStore(tmp_path)) as store:
        store.put("a", b"a")
        store.put("b", b"b")
    with closing(RawStore(tmp_path)) as store:
        if warm:
            assert list(store.manifest.read()) == ["a", "b"]
        store.put("a", b"new")
        store.put("a", b"new")
        if not warm:
            assert store.manifest.cache is None
        assert list(store.manifest.read()) == ["a", "b"]
        assert len(store.manifest.get("a")["revisions"]) == 2
    with closing(RawStore(tmp_path)) as store:
        assert list(store.manifest.read()) == ["b", "a"]


def test_aborted_revision_does_not_touch_cache_or_block_next_writer(tmp_path):
    with closing(RawStore(tmp_path)) as first, closing(RawStore(tmp_path)) as second:
        first.put("a", b"saved")
        cached = first.manifest.read()
        before = first.freeze()

        def abort(previous):
            previous["revisions"].clear()
            raise ValueError("broken metadata")

        with pytest.raises(ValueError, match="broken metadata"):
            first.manifest.put("a", abort)
        assert not first.manifest.db.in_transaction
        assert first.manifest.read() is cached
        assert first.freeze() == before
        assert len(cached["a"]["revisions"]) == 1
        second.put("a", b"recovered")
        assert first.get("a") == b"recovered"
        assert len(first.manifest.get("a")["revisions"]) == 2


@pytest.mark.parametrize("warm", [False, True])
def test_freeze_preserves_version_bytes_and_cache_state(tmp_path, warm):
    import json

    from ashare.data.crypto.storage import encoded

    with closing(RawStore(tmp_path)) as store:
        store.put("乙", b"old")
        first = store.put("a", b"first")
        store.manifest.put("failed", {"status": "failed"})
    with closing(RawStore(tmp_path)) as store:
        if warm:
            store.manifest.read()
        latest = store.put("乙", b"latest", source="修订")
        expected = {
            k: {n: v for n, v in body.items() if n != "revisions"}
            for k, body in (("乙", latest), ("a", first))
        }
        version = store.freeze()
        assert version == digest(encoded(expected))
        path = store.root / "raw_versions" / f"{version}.json"
        assert (
            path.read_bytes()
            == json.dumps(
                expected, ensure_ascii=False, indent=2, sort_keys=True
            ).encode()
        )
        assert (store.manifest.cache is not None) == warm
        assert list(store.manifest.read()) == ["乙", "a", "failed"]
        assert store.freeze() == version
        assert len(store.manifest.get("乙")["revisions"]) == 2
