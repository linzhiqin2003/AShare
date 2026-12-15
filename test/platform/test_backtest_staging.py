"""回测分区写入失败时不留下绕过容量统计的临时文件。"""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ashare.platform.backtest import jobs


def sample():
    return dict(
        document={"title": "示例", "nav": [1.0, 1.125]},
        trades={"price": np.array([-0.0, 1.5, np.nan])},
        dates=["2026-01-05", "2026-01-06"],
        rebalances=[{"weights": [0.25, 0.75]}],
    )


@pytest.mark.parametrize("stage", ["document", "rebalance", "zip", "npz", "json"])
def test_staging_files_removed_on_error(tmp_path, monkeypatch, stage):
    key = "sample"
    before = sample()
    jobs.write_part(tmp_path, key, "is", before)
    paths = {p: p.read_bytes() for p in tmp_path.iterdir()}
    assert len(paths) == 2
    other = tmp_path / ".sample.is.99999999.tmp.npz"
    other.write_bytes(b"other process")
    output = sample()
    output["trades"]["price"][1] = 42
    error = KeyboardInterrupt("interrupted")

    def fail(path, *args, **kwargs):
        Path(path).write_bytes(b"incomplete")
        raise error

    replace = jobs.os.replace

    def rename(src, dst):
        if dst.suffix == "." + stage:
            raise error
        return replace(src, dst)

    with monkeypatch.context() as patch:
        if stage == "document":
            patch.setattr(Path, "write_text", fail)
        elif stage == "rebalance":
            output["rebalances"] = [np.inf]
        elif stage == "zip":
            patch.setattr(jobs.np, "savez", fail)
        else:
            patch.setattr(jobs.os, "replace", rename)
        if stage == "rebalance":
            with pytest.raises(ValueError, match="JSON"):
                jobs.write_part(tmp_path, key, "is", output)
        else:
            with pytest.raises(KeyboardInterrupt) as exc:
                jobs.write_part(tmp_path, key, "is", output)
            assert exc.value is error
    assert set(tmp_path.iterdir()) == {*paths, other}
    assert other.read_bytes() == b"other process"
    for path, content in paths.items():
        if stage == "json" and path.suffix == ".npz":
            # 第二次改名失败，第一次已发布，不能误删或覆盖。
            with np.load(path, allow_pickle=False) as archive:
                assert archive["trade_price"][1] == 42
        else:
            assert path.read_bytes() == content

    # 修正触发序列化失败的输入，随后重试同一窗口。
    output["rebalances"] = before["rebalances"]
    jobs.write_part(tmp_path, key, "is", output)
    assert set(tmp_path.iterdir()) == {*paths, other}
    assert json.loads((tmp_path / "sample.is.json").read_text()) == output["document"]
    with np.load(tmp_path / "sample.is.npz", allow_pickle=False) as archive:
        assert archive["trade_price"].tobytes() == output["trades"]["price"].tobytes()
        assert archive["dates"].tolist() == output["dates"]
        assert json.loads(archive["rebalances"].tobytes()) == before["rebalances"]


def test_cleanup_error_does_not_stop_other_cleanup(tmp_path, monkeypatch):
    failure = OSError("original write error")
    unlink = Path.unlink

    def reject(path, **kwargs):
        Path(path).write_bytes(b"incomplete")
        raise failure

    def blocked(path, *args, **kwargs):
        if path.suffix == ".npz":
            raise PermissionError("cleanup refused")
        return unlink(path, *args, **kwargs)

    monkeypatch.setattr(jobs.np, "savez", reject)
    monkeypatch.setattr(Path, "unlink", blocked)
    with pytest.raises(OSError) as exc:
        jobs.write_part(tmp_path, "sample", "validation", sample())
    assert exc.value is failure
    assert [p.suffix for p in tmp_path.iterdir()] == [".npz"]


@pytest.mark.parametrize("exitcode", [-15, -9, 1, None])
def test_parent_only_reclaims_confirmed_worker_files(tmp_path, monkeypatch, exitcode):
    pid = 424242
    other = {".a.is.99.tmp.npz", ".b.is.424242.json.tmp", "a.is.json", "a.is.npz"}
    own = {
        f".a.{part}.{pid}.{suffix}"
        for part in jobs.PARTS
        for suffix in ("json.tmp", "tmp.npz")
    }
    for name in other | own:
        (tmp_path / name).write_bytes(b"keep")
    process = SimpleNamespace(
        pid=pid,
        exitcode=exitcode,
        join=lambda timeout: None,
        is_alive=lambda: exitcode is None,
    )
    channel = SimpleNamespace(cancel_join_thread=lambda: None, close=lambda: None)
    manager = SimpleNamespace(
        current="a", process=process, input=channel, output=channel, folder=tmp_path
    )
    monkeypatch.setattr(jobs.os, "killpg", lambda *args: None)
    jobs.Backtests._stop_process(manager)
    expected = other | own if exitcode is None else other
    assert {p.name for p in tmp_path.iterdir()} == expected
    assert manager.process is manager.input is manager.output is None


def test_same_result_has_separate_staging_for_each_writer(tmp_path, monkeypatch):
    primary = sample()
    other = sample()
    other["document"]["title"] = "另一份"
    other["trades"]["price"][1] = 99
    save = jobs.np.savez
    second = False

    def interleave(path, **arrays):
        nonlocal second
        if not second:
            second = True
            with monkeypatch.context() as patch:
                patch.setattr(jobs.os, "getpid", lambda: 902)
                jobs.write_part(tmp_path, "a", "is", other)
            assert json.loads((tmp_path / "a.is.json").read_text()) == other["document"]
        save(path, **arrays)

    monkeypatch.setattr(jobs.os, "getpid", lambda: 901)
    monkeypatch.setattr(jobs.np, "savez", interleave)
    jobs.write_part(tmp_path, "a", "is", primary)
    assert second
    assert {p.name for p in tmp_path.iterdir()} == {"a.is.json", "a.is.npz"}
    assert json.loads((tmp_path / "a.is.json").read_text()) == primary["document"]
    with np.load(tmp_path / "a.is.npz", allow_pickle=False) as archive:
        assert archive["trade_price"][1] == 1.5
