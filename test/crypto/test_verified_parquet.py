"""回归：文件在校验和解码之间被原子替换，读取结果必须属于通过校验的版本。"""

import io
import json
from pathlib import Path

import polars as pl
import pytest

from ashare.data.crypto import metrics, minute
from ashare.data.crypto.dataset import CryptoDataset
from ashare.data.crypto.signals import SignalDataset
from ashare.data.crypto.storage import digest, encoded


def parquet(frame):
    buf = io.BytesIO()
    frame.write_parquet(buf)
    return buf.getvalue()


def source(root, kind):
    frame = pl.DataFrame(dict(time=[0], instrument=["spot:A"], close=[1.0]))
    if kind == "minute":
        frame = pl.DataFrame(
            [[0, 1.0, 1.0, 1.0, 1.0]], schema=minute._schema("mark"), orient="row"
        )
    payload = parquet(frame)
    sha = digest(payload)
    if kind == "panel":
        folder = root / "panels" / ("d" * 64)
        path = folder / "1970-01.parquet"
        meta = dict(chunks={path.name: sha}, instruments=["spot:A"])
    elif kind == "signals":
        meta = dict(
            metadata=[], definition="test", start=0, end=3600000, frame_sha256=sha
        )
        inputs = encoded(dict(**meta, references={}))
        folder = root / "signals" / "versions" / digest(inputs)
        path = folder / "hours.parquet"
    else:
        name = "usdm/BTCUSDT/mark/1970-01"
        file = f"bars/{name}/{sha}.parquet"
        part = dict(
            market="usdm",
            symbol="BTCUSDT",
            kind="mark",
            month="1970-01",
            file=file,
            sha256=sha,
            bytes=len(payload),
            archives={},
        )
        path = root / file
    path.parent.mkdir(parents=True)
    path.write_bytes(payload)
    if kind == "minute":
        return path, frame, lambda: minute._read_partition(root, name, part)
    (folder / "meta.json").write_text(json.dumps(meta))
    if kind == "signals":
        (folder / "inputs.json").write_bytes(inputs)
        return path, frame, SignalDataset(root, folder.name).read
    return path, frame, CryptoDataset(root, folder.name).read


@pytest.mark.parametrize("kind", ["panel", "signals", "minute"])
def test_decode_the_verified_snapshot(tmp_path, monkeypatch, kind):
    path, frame, read = source(tmp_path, kind)
    changed = frame.with_columns(close=pl.lit(2.0))
    candidate = path.with_suffix(".new")
    candidate.write_bytes(parquet(changed))
    original = pl.read_parquet

    def replace_before_decode(data, *args, **kwargs):
        candidate.replace(path)
        return original(data, *args, **kwargs)

    monkeypatch.setattr(pl, "read_parquet", replace_before_decode)
    assert read().equals(frame)
    assert original(path).equals(changed)
    with pytest.raises(ValueError, match="损坏"):
        read()


@pytest.mark.parametrize("module", [minute, metrics])
def test_archive_integrity_without_reading_whole_archive(tmp_path, module, monkeypatch):
    payload = (b"chunk" * 400000) + b"end"
    key = "daily/SYN.zip"
    sha = digest(payload)
    ref = dict(
        sha256=sha, checksum=sha, checksum_text=f"{sha} *SYN.zip", bytes=len(payload)
    )
    path = tmp_path / "objects" / sha
    path.parent.mkdir()
    path.write_bytes(payload)
    assert module._raw(tmp_path, key, ref) == payload

    def unexpected(*args, **kwargs):
        pytest.fail("纯校验不应将整个原始归档载入内存")

    monkeypatch.setattr(Path, "read_bytes", unexpected)
    assert module._raw(tmp_path, key, ref, verify_only=True) is None
    for changes in (
        dict(bytes=len(payload) + 1),
        dict(checksum="1" * 64),
        dict(checksum_text=f"{sha} other.zip"),
        dict(checksum_text=f"{'0' * 64} SYN.zip"),
    ):
        with pytest.raises(ValueError, match="损坏"):
            module._raw(tmp_path, key, ref | changes, verify_only=True)
    path.write_bytes(payload[:-1] + b"x")
    with pytest.raises(ValueError, match="损坏"):
        module._raw(tmp_path, key, ref, verify_only=True)


@pytest.mark.parametrize("length", [0, 7, 256 * 1024 - 1, 256 * 1024, 256 * 1024 + 1])
def test_archive_length_is_checked_even_when_prefix_is_valid(tmp_path, length):
    payload = b"A" * length
    sha = digest(payload)
    key = "daily/TINY.zip"
    ref = dict(sha256=sha, checksum=sha, checksum_text=f"{sha} *TINY.zip", bytes=length)
    path = tmp_path / "objects" / sha
    path.parent.mkdir()
    path.write_bytes(payload)
    assert minute._raw(tmp_path, key, ref, verify_only=True) is None
    path.write_bytes(payload + b"trailing")
    with pytest.raises(ValueError, match="损坏"):
        minute._raw(tmp_path, key, ref, verify_only=True)


def test_unselected_panel_chunk_is_still_checked(tmp_path):
    path, frame, read = source(tmp_path, "panel")
    path.write_bytes(b"truncated")
    with pytest.raises(ValueError, match="面板分块损坏"):
        read(start=3600000)
