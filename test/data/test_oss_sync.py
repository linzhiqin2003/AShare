"""阿里云 OSS 共享行情同步模块（ashare.data.oss_sync）的离线单元测试。"""

from __future__ import annotations

import json
import sqlite3
import subprocess
from pathlib import Path

import pytest

from ashare.data import oss_sync


class FakeOssRunner(oss_sync.OssRunner):
    """用本地目录模拟 OSS Bucket，记录完整调用顺序而不触发任何网络请求。"""

    def __init__(self, remote_root: Path, **kwargs):
        super().__init__(ossutil="fake-ossutil", **kwargs)
        self.remote_root = remote_root
        self.ops: list[tuple[str, str, str]] = []

    def _resolve_remote(self, uri: str) -> Path:
        assert uri.startswith("oss://test-bucket")
        rel = uri[len("oss://test-bucket") :].lstrip("/")
        return self.remote_root / rel

    def _copy_tree(self, src_dir: Path, dst_dir: Path) -> None:
        dst_dir.mkdir(parents=True, exist_ok=True)
        for path in sorted(src_dir.rglob("*")):
            if not path.is_file():
                continue
            if any(path.match(pat) for pat in oss_sync.EXCLUDES):
                continue
            target = dst_dir / path.relative_to(src_dir)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(path.read_bytes())

    def sync_dir(self, src: str, dst: str) -> None:
        self.ops.append(("sync", src, dst))
        if self.dry_run:
            return
        if src.startswith("oss://"):
            self._copy_tree(self._resolve_remote(src), Path(dst))
        else:
            self._copy_tree(Path(src), self._resolve_remote(dst))

    def copy_file(self, src: str, dst: str) -> None:
        self.ops.append(("cp", src, dst))
        if self.dry_run:
            return
        if src.startswith("oss://"):
            s = self._resolve_remote(src)
            d = Path(dst)
        else:
            s = Path(src)
            d = self._resolve_remote(dst)
        d.parent.mkdir(parents=True, exist_ok=True)
        d.write_bytes(s.read_bytes())

    def cat_optional(self, remote_uri: str) -> str | None:
        self.ops.append(("cat", remote_uri, ""))
        path = self._resolve_remote(remote_uri)
        return path.read_text(encoding="utf-8") if path.is_file() else None


def _build_local_data(root: Path) -> None:
    # 1. 版本化面板：cn/panel, cn/fund_panel/{cb,fund}, cn/futures_panel
    for rel, ver in (
        ("cn/panel", "ver_stock_001"),
        ("cn/fund_panel/cb", "ver_cb_001"),
        ("cn/fund_panel/fund", "ver_fund_001"),
        ("cn/futures_panel", "ver_fut_001"),
    ):
        base = root / rel
        (base / ver).mkdir(parents=True)
        (base / ver / "close.npy").write_bytes(f"data:{ver}".encode())
        (base / ver / ".DS_Store").write_bytes(b"junk")
        (base / "current.json").write_text(
            json.dumps({"version": ver}), encoding="utf-8"
        )
    # 2. 美股 ETF
    us = root / "us_etf"
    us.mkdir(parents=True)
    (us / "QQQ.parquet").write_bytes(b"parquet-qqq")
    # 3. 原始库 + WAL 模式 manifest.sqlite3（故意保留活跃 WAL 未 checkpoint）
    raw = root / "cn" / "raw" / "daily"
    raw.mkdir(parents=True)
    (raw / "20260102.parquet").write_bytes(b"raw-daily")
    (raw / "partial.tmp").write_bytes(b"should-exclude")
    db_path = root / "cn" / "manifest.sqlite3"
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA wal_autocheckpoint=0")
    conn.execute("CREATE TABLE entries (k TEXT PRIMARY KEY, v TEXT)")
    conn.execute("INSERT INTO entries VALUES ('daily/20260102', 'complete')")
    conn.commit()
    # 保持读连接使 WAL 留在 -wal 文件里，验证 backup 能无损抓取未回写页
    reader = sqlite3.connect(db_path)
    reader.execute("BEGIN")
    reader.execute("SELECT COUNT(*) FROM entries").fetchone()
    conn.execute("INSERT INTO entries VALUES ('daily/20260103', 'wal_only')")
    conn.commit()
    conn.close()
    # 4. 私有数据与敏感文件：严禁进入 OSS
    for secret in (
        root / "cn" / "account.json",
        root / "cn" / "account.lock",
        root / "mining" / "alpha_secret.json",
        root / "paper" / "ledger.wal",
        root / "platform" / "runs.sqlite3",
        root / "research" / "notes.md",
        root / "live" / "ticks.bin",
    ):
        secret.parent.mkdir(parents=True, exist_ok=True)
        secret.write_text("PRIVATE", encoding="utf-8")
    # 归还 reader 由调用方清理（避免未关连接警告）
    return reader


def test_normalize_bucket_and_scope_validation(monkeypatch):
    monkeypatch.setenv("ASHARE_OSS_BUCKET", "oss://env-bucket/prefix/")
    assert oss_sync.normalize_bucket(None) == "oss://env-bucket/prefix"
    assert oss_sync.normalize_bucket("oss://my-bucket/") == "oss://my-bucket"
    for bad in ("", "s3://bucket", "oss://", "oss://a/../b", "oss://a b"):
        with pytest.raises(oss_sync.OssSyncError):
            oss_sync.normalize_bucket(bad)
    assert oss_sync.resolve_scope("panels") == (
        "cn-panel",
        "cn-fund",
        "cn-futures",
        "us-etf",
    )
    assert oss_sync.resolve_scope("full") == (
        "cn-panel",
        "cn-fund",
        "cn-futures",
        "us-etf",
        "cn-raw",
    )
    assert oss_sync.resolve_scope("all") == oss_sync.ALL_ITEMS
    assert oss_sync.resolve_scope("us-etf,cn-panel,us-etf") == ("us-etf", "cn-panel")
    with pytest.raises(oss_sync.OssSyncError, match="未知的同步范围"):
        oss_sync.resolve_scope("mining")


def test_push_pull_atomic_order_wal_snapshot_and_private_exclusion(tmp_path):
    src_root = tmp_path / "src_data"
    remote_root = tmp_path / "fake_oss"
    dst_root = tmp_path / "dst_data"

    reader = _build_local_data(src_root)
    try:
        push_runner = FakeOssRunner(remote_root)
        pushed = oss_sync.push(
            "oss://test-bucket", scope="full", root=src_root, runner=push_runner
        )
    finally:
        reader.close()

    assert all(item["status"] == "pushed" for item in pushed)

    # 1. 验证原子顺序：每个版本化面板的 <version>/ 必须早于 current.json 上传
    for rel, ver in (
        ("cn/panel", "ver_stock_001"),
        ("cn/fund_panel/cb", "ver_cb_001"),
        ("cn/fund_panel/fund", "ver_fund_001"),
        ("cn/futures_panel", "ver_fut_001"),
    ):
        sync_idx = next(
            i
            for i, (op, _, dst) in enumerate(push_runner.ops)
            if op == "sync" and dst == f"oss://test-bucket/{rel}/{ver}/"
        )
        ptr_idx = next(
            i
            for i, (op, _, dst) in enumerate(push_runner.ops)
            if op == "cp" and dst == f"oss://test-bucket/{rel}/current.json"
        )
        assert sync_idx < ptr_idx

    # raw/ 必须早于 manifest.sqlite3 上传
    raw_idx = next(
        i
        for i, (op, _, dst) in enumerate(push_runner.ops)
        if op == "sync" and dst == "oss://test-bucket/cn/raw/"
    )
    db_idx = next(
        i
        for i, (op, _, dst) in enumerate(push_runner.ops)
        if op == "cp" and dst == "oss://test-bucket/cn/manifest.sqlite3"
    )
    assert raw_idx < db_idx

    # 2. 验证严禁上传私有目录、account.json、WAL/SHM 与 .DS_Store / *.tmp
    remote_files = {
        p.relative_to(remote_root).as_posix()
        for p in remote_root.rglob("*")
        if p.is_file()
    }
    for forbidden in (
        "cn/account.json",
        "cn/account.lock",
        "cn/manifest.sqlite3-wal",
        "cn/manifest.sqlite3-shm",
        "cn/panel/ver_stock_001/.DS_Store",
        "cn/raw/daily/partial.tmp",
        "mining/alpha_secret.json",
        "paper/ledger.wal",
        "platform/runs.sqlite3",
        "research/notes.md",
        "live/ticks.bin",
    ):
        assert forbidden not in remote_files

    # 3. 验证上传的 manifest.sqlite3 包含原 WAL 中未回写的行（说明 sqlite3.backup 生效）
    remote_db = sqlite3.connect(remote_root / "cn" / "manifest.sqlite3")
    try:
        rows = dict(remote_db.execute("SELECT k, v FROM entries").fetchall())
    finally:
        remote_db.close()
    assert rows == {"daily/20260102": "complete", "daily/20260103": "wal_only"}

    # 4. 在目标端放旧版残留 WAL/SHM，验证 pull 原子更新并清理陈旧 WAL/SHM
    (dst_root / "cn").mkdir(parents=True)
    (dst_root / "cn" / "manifest.sqlite3-wal").write_bytes(b"stale-wal")
    (dst_root / "cn" / "manifest.sqlite3-shm").write_bytes(b"stale-shm")

    pull_runner = FakeOssRunner(remote_root)
    pulled = oss_sync.pull(
        "oss://test-bucket", scope="full", root=dst_root, runner=pull_runner
    )
    assert all(item["status"] == "pulled" for item in pulled)
    assert not (dst_root / "cn" / "manifest.sqlite3-wal").exists()
    assert not (dst_root / "cn" / "manifest.sqlite3-shm").exists()
    assert (dst_root / "us_etf" / "QQQ.parquet").read_bytes() == b"parquet-qqq"
    assert (
        dst_root / "cn" / "panel" / "ver_stock_001" / "close.npy"
    ).read_bytes() == b"data:ver_stock_001"

    # 5. status 核对本地与远端版本一致
    st = oss_sync.status(
        "oss://test-bucket",
        scope="panels",
        root=dst_root,
        runner=FakeOssRunner(remote_root),
    )
    versioned_rows = [r for r in st if r["target"].startswith("cn-")]
    assert len(versioned_rows) == 4
    assert all(r["synced"] == "yes" for r in versioned_rows)


def test_dry_run_and_missing_binary_error(tmp_path, monkeypatch):
    src_root = tmp_path / "src"
    remote_root = tmp_path / "remote"
    reader = _build_local_data(src_root)
    try:
        dry_runner = FakeOssRunner(remote_root, dry_run=True)
        oss_sync.push(
            "oss://test-bucket", scope="panels", root=src_root, runner=dry_runner
        )
    finally:
        reader.close()
    assert not remote_root.exists()
    assert len(dry_runner.ops) == 9  # 4 versioned * (sync + cp) + 1 us_etf sync

    monkeypatch.setattr(oss_sync.shutil, "which", lambda _: None)
    with pytest.raises(oss_sync.OssSyncError, match="未找到"):
        oss_sync.OssRunner(ossutil="missing-ossutil").copy_file("a", "b")


def test_runner_builds_verified_ossutil_v2_flags(tmp_path, monkeypatch):
    captured: list[list[str]] = []

    def fake_run(cmd, **_kwargs):
        captured.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(oss_sync.shutil, "which", lambda _: "/usr/local/bin/ossutil")
    monkeypatch.setattr(oss_sync.subprocess, "run", fake_run)

    runner = oss_sync.OssRunner(
        profile="research", jobs=12, checkpoint_dir=tmp_path / "ckpt"
    )
    runner.sync_dir("/tmp/a", "oss://b/c/")
    cmd = captured[0]
    assert cmd[:4] == ["/usr/local/bin/ossutil", "sync", "/tmp/a", "oss://b/c/"]
    assert "--update" in cmd
    assert "--no-error-report" in cmd
    assert "-j" in cmd and cmd[cmd.index("-j") + 1] == "12"
    assert "--profile" in cmd and cmd[cmd.index("--profile") + 1] == "research"
    assert "--exclude" in cmd and ".DS_Store" in cmd

    # 回归：ossutil v2 cat 默认在 stdout 末尾输出耗时行，必须带 -q 避免污染 JSON 解析。
    runner.cat_optional("oss://b/cn/panel/current.json")
    cat_cmd = captured[1]
    assert cat_cmd[:4] == [
        "/usr/local/bin/ossutil",
        "cat",
        "-q",
        "oss://b/cn/panel/current.json",
    ]
