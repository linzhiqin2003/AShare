"""面向阿里云 OSS 的共享行情数据同步（基于官方 `ossutil` v2）。

只同步显式白名单内的共享市场数据（面板与可选原始表），严禁触碰私有研究产物
（`mining/`、`paper/`、`platform/`、`research/`、`live/`、`account.json`）。

发布顺序保证原子可见性：
- 版本化面板（`cn/panel`、`cn/fund_panel/{cb,fund}`、`cn/futures_panel`）：
  push 时先同步 `<version>/`，最后覆盖 `current.json`；
  pull 时先拉取远端 `current.json`、再同步 `<version>/`，最后本地原子替换 `current.json`。
- 原始库（`cn-raw`）：
  push 时先同步 `cn/raw/`，再通过 `sqlite3.backup()` 生成无 WAL 的一致性 `manifest.sqlite3`
  快照并上传；pull 时先同步 `cn/raw/`，最后原子替换 `manifest.sqlite3` 并清理过期 WAL/SHM。
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from ashare.paths import data_root as resolve_data_root
from ashare.paths import dataset_dir

LOG = logging.getLogger(__name__)

DEFAULT_JOBS = 8
EXCLUDES = (".DS_Store", "*.tmp", "*.lock", "*-wal", "*-shm")

SCOPES: dict[str, tuple[str, ...]] = {
    "panels": ("cn-panel", "cn-fund", "cn-futures", "us-etf"),
    "full": ("cn-panel", "cn-fund", "cn-futures", "us-etf", "cn-raw"),
    "all": (
        "cn-panel",
        "cn-fund",
        "cn-futures",
        "us-etf",
        "cn-raw",
        "live-raw",
        "fixtures",
        "crypto-btc5m",
    ),
}
ALL_ITEMS = (
    "cn-panel",
    "cn-fund",
    "cn-futures",
    "us-etf",
    "cn-raw",
    "live-raw",
    "fixtures",
    "crypto-btc5m",
)


class OssSyncError(RuntimeError):
    """OSS 同步参数、本地文件或外部 ossutil 执行失败。"""


@dataclass(frozen=True)
class SyncTarget:
    name: str
    dataset: str
    rel_subpath: str  # 相对 dataset 目录的子路径（"" 表示目录本身）
    remote_rel: str  # 相对 bucket 根前缀的对象路径
    kind: str  # "versioned" | "dir" | "raw_store"


TARGETS: dict[str, tuple[SyncTarget, ...]] = {
    "cn-panel": (SyncTarget("cn-panel", "cn", "panel", "cn/panel", "versioned"),),
    "cn-fund": (
        SyncTarget(
            "cn-fund-cb", "cn", "fund_panel/cb", "cn/fund_panel/cb", "versioned"
        ),
        SyncTarget(
            "cn-fund-etf", "cn", "fund_panel/fund", "cn/fund_panel/fund", "versioned"
        ),
    ),
    "cn-futures": (
        SyncTarget(
            "cn-futures", "cn", "futures_panel", "cn/futures_panel", "versioned"
        ),
    ),
    "us-etf": (SyncTarget("us-etf", "us_etf", "", "us_etf", "dir"),),
    "cn-raw": (SyncTarget("cn-raw", "cn", "", "cn", "raw_store"),),
    "live-raw": (SyncTarget("live-raw", "live", "raw", "live/raw", "dir"),),
    "fixtures": (SyncTarget("fixtures", "fixtures", "", "fixtures", "dir"),),
    "crypto-btc5m": (
        SyncTarget("crypto-btc5m", "crypto_btc5m", "", "crypto_btc5m", "dir"),
    ),
}


def normalize_bucket(uri: str | None) -> str:
    """校验并规范化 OSS 目标前缀（去掉尾部斜杠）。"""
    raw = (uri if uri is not None else os.environ.get("ASHARE_OSS_BUCKET", "")).strip()
    if not raw:
        raise OssSyncError(
            "缺少 OSS 目标桶：请传 --bucket oss://<桶名> 或设置 ASHARE_OSS_BUCKET"
        )
    if not raw.startswith("oss://") or any(ch.isspace() for ch in raw):
        raise OssSyncError(f"非法的 OSS 地址：{raw!r}（期望 oss://<桶名>[/<前缀>]）")
    cleaned = raw.rstrip("/")
    rest = cleaned[len("oss://") :]
    parts = rest.split("/")
    if not parts[0] or any(p in ("", ".", "..") for p in parts):
        raise OssSyncError(f"非法的 OSS 路径：{raw!r}")
    return cleaned


def resolve_scope(scope: str) -> tuple[str, ...]:
    """解析 scope 预设（panels / full）或逗号分隔的数据项列表。"""
    tokens = [tok.strip() for tok in scope.split(",") if tok.strip()]
    if not tokens:
        raise OssSyncError("scope 不能为空")
    chosen: list[str] = []
    for token in tokens:
        expanded = SCOPES.get(token, (token,))
        for item in expanded:
            if item not in TARGETS:
                allowed = ", ".join((*SCOPES, *ALL_ITEMS))
                raise OssSyncError(f"未知的同步范围 {item!r}；可选：{allowed}")
            if item not in chosen:
                chosen.append(item)
    return tuple(chosen)


def _validate_version(version: object, source: str) -> str:
    if (
        not isinstance(version, str)
        or not version
        or "/" in version
        or "\\" in version
        or version in (".", "..")
    ):
        raise OssSyncError(f"{source} 中的 version 非法：{version!r}")
    return version


def _read_current_version(path: Path) -> str:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise OssSyncError(f"无法读取版本指针 {path}：{exc}") from exc
    if not isinstance(data, dict) or "version" not in data:
        raise OssSyncError(f"版本指针缺少 version 字段：{path}")
    return _validate_version(data["version"], str(path))


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def snapshot_sqlite(src: Path, dst: Path) -> None:
    """用 SQLite 在线备份 API 生成无 WAL 的一致性单文件副本，不修改源库。"""
    if not src.is_file():
        raise OssSyncError(f"找不到清单数据库：{src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    src_conn = sqlite3.connect(f"file:{src}?mode=ro", uri=True, timeout=60)
    try:
        dst_conn = sqlite3.connect(dst)
        try:
            src_conn.backup(dst_conn)
            dst_conn.commit()
        finally:
            dst_conn.close()
    finally:
        src_conn.close()


class OssRunner:
    """对 `ossutil` v2 子进程的薄封装（支持 dry-run 与单元测试注入）。"""

    def __init__(
        self,
        *,
        ossutil: str = "ossutil",
        profile: str | None = None,
        jobs: int = DEFAULT_JOBS,
        dry_run: bool = False,
        checkpoint_dir: Path | None = None,
    ):
        if jobs < 1:
            raise OssSyncError(f"并发数 jobs 必须 >= 1，得到 {jobs}")
        self.ossutil = ossutil
        self.profile = profile
        self.jobs = int(jobs)
        self.dry_run = dry_run
        self.checkpoint_dir = (
            checkpoint_dir
            if checkpoint_dir is not None
            else Path.home() / ".cache" / "ashare-ossutil-checkpoint"
        )
        self.commands: list[list[str]] = []

    def _binary(self) -> str:
        resolved = shutil.which(self.ossutil)
        if not resolved:
            raise OssSyncError(
                f"未找到 {self.ossutil!r}：请先安装阿里云官方 ossutil v2 并加入 PATH（见 docs/OSS_SYNC.md）"
            )
        return resolved

    def _base_flags(self) -> list[str]:
        flags: list[str] = []
        if self.profile:
            flags.extend(["--profile", self.profile])
        return flags

    def _exec(
        self, args: list[str], *, capture: bool = False, allow_fail: bool = False
    ):
        cmd = [self._binary(), *args, *self._base_flags()]
        self.commands.append(cmd)
        LOG.info("ossutil: %s", " ".join(cmd))
        if self.dry_run and not capture:
            print("[dry-run]", " ".join(cmd))
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        result = subprocess.run(
            cmd,
            capture_output=capture,
            text=True,
            check=False,
        )
        if result.returncode != 0 and not allow_fail:
            detail = (result.stderr or result.stdout or "").strip()
            raise OssSyncError(
                f"ossutil 执行失败（exit={result.returncode}）：{' '.join(cmd)}"
                + (f"\n{detail}" if detail else "")
            )
        return result

    def sync_dir(self, src: str, dst: str) -> None:
        if not self.dry_run:
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        args = [
            "sync",
            src,
            dst,
            "--update",
            "-f",
            "-j",
            str(self.jobs),
            "--no-error-report",
            "--checkpoint-dir",
            str(self.checkpoint_dir),
        ]
        for pattern in EXCLUDES:
            args.extend(["--exclude", pattern])
        self._exec(args)

    def copy_file(self, src: str, dst: str) -> None:
        args = ["cp", src, dst, "-f", "--no-error-report"]
        self._exec(args)

    def cat_optional(self, remote_uri: str) -> str | None:
        # ossutil v2 默认会在 stdout 末尾附加 `0.08s elapsed`，必须加 -q 仅输出对象正文。
        result = self._exec(["cat", "-q", remote_uri], capture=True, allow_fail=True)
        if result.returncode != 0:
            return None
        return result.stdout


def _local_path(target: SyncTarget, root: Path | None, *, create: bool = False) -> Path:
    base = dataset_dir(target.dataset, root=root, create=create)
    path = base / target.rel_subpath if target.rel_subpath else base
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def push(
    bucket: str | None = None,
    *,
    scope: str = "panels",
    root: Path | None = None,
    runner: OssRunner | None = None,
) -> list[dict[str, str]]:
    """将本地共享行情数据原子推送到 OSS。"""
    remote_root = normalize_bucket(bucket)
    items = resolve_scope(scope)
    run = runner or OssRunner()
    summary: list[dict[str, str]] = []

    for item in items:
        for target in TARGETS[item]:
            local = _local_path(target, root)
            remote = f"{remote_root}/{target.remote_rel}"
            if target.kind == "versioned":
                pointer = local / "current.json"
                if not pointer.is_file():
                    LOG.warning("跳过 %s：本地不存在 %s", target.name, pointer)
                    summary.append({"target": target.name, "status": "skipped"})
                    continue
                version = _read_current_version(pointer)
                ver_dir = local / version
                if not ver_dir.is_dir():
                    raise OssSyncError(f"{target.name} 版本目录缺失：{ver_dir}")
                # 先同步版本目录，最后覆盖 current.json 保证并发读者只看到完整版本。
                run.sync_dir(str(ver_dir), f"{remote}/{version}/")
                run.copy_file(str(pointer), f"{remote}/current.json")
                summary.append(
                    {"target": target.name, "status": "pushed", "version": version}
                )
            elif target.kind == "dir":
                if not local.is_dir():
                    LOG.warning("跳过 %s：本地不存在 %s", target.name, local)
                    summary.append({"target": target.name, "status": "skipped"})
                    continue
                run.sync_dir(str(local), f"{remote}/")
                summary.append({"target": target.name, "status": "pushed"})
            elif target.kind == "raw_store":
                raw_dir = local / "raw"
                db_path = local / "manifest.sqlite3"
                if not raw_dir.is_dir() or not db_path.is_file():
                    raise OssSyncError(
                        f"本地原始库不完整（需要 {raw_dir} 与 {db_path}）"
                    )
                run.sync_dir(str(raw_dir), f"{remote}/raw/")
                with tempfile.TemporaryDirectory(prefix="ashare-oss-manifest-") as tmp:
                    snap = Path(tmp) / "manifest.sqlite3"
                    if not run.dry_run:
                        snapshot_sqlite(db_path, snap)
                    run.copy_file(str(snap), f"{remote}/manifest.sqlite3")
                summary.append({"target": target.name, "status": "pushed"})
    return summary


def pull(
    bucket: str | None = None,
    *,
    scope: str = "panels",
    root: Path | None = None,
    runner: OssRunner | None = None,
) -> list[dict[str, str]]:
    """从 OSS 原子拉取共享行情数据到本地数据根目录。"""
    remote_root = normalize_bucket(bucket)
    items = resolve_scope(scope)
    run = runner or OssRunner()
    summary: list[dict[str, str]] = []

    for item in items:
        for target in TARGETS[item]:
            local = _local_path(target, root, create=not run.dry_run)
            remote = f"{remote_root}/{target.remote_rel}"
            if target.kind == "versioned":
                raw_json = run.cat_optional(f"{remote}/current.json")
                if raw_json is None:
                    LOG.warning(
                        "跳过 %s：远端不存在 %s/current.json", target.name, remote
                    )
                    summary.append({"target": target.name, "status": "missing_remote"})
                    continue
                try:
                    parsed = json.loads(raw_json)
                except json.JSONDecodeError as exc:
                    raise OssSyncError(
                        f"远端版本指针 JSON 非法：{remote}/current.json"
                    ) from exc
                version = _validate_version(
                    parsed.get("version") if isinstance(parsed, dict) else None,
                    f"{remote}/current.json",
                )
                ver_dir = local / version
                if not run.dry_run:
                    ver_dir.mkdir(parents=True, exist_ok=True)
                run.sync_dir(f"{remote}/{version}/", str(ver_dir))
                if not run.dry_run:
                    _atomic_write_bytes(
                        local / "current.json", raw_json.encode("utf-8")
                    )
                summary.append(
                    {"target": target.name, "status": "pulled", "version": version}
                )
            elif target.kind == "dir":
                run.sync_dir(f"{remote}/", str(local))
                summary.append({"target": target.name, "status": "pulled"})
            elif target.kind == "raw_store":
                raw_dir = local / "raw"
                if not run.dry_run:
                    raw_dir.mkdir(parents=True, exist_ok=True)
                run.sync_dir(f"{remote}/raw/", str(raw_dir))
                if run.dry_run:
                    run.copy_file(
                        f"{remote}/manifest.sqlite3", str(local / "manifest.sqlite3")
                    )
                else:
                    fd, tmp_name = tempfile.mkstemp(
                        prefix=".manifest.sqlite3.", suffix=".tmp", dir=local
                    )
                    os.close(fd)
                    tmp_path = Path(tmp_name)
                    try:
                        run.copy_file(f"{remote}/manifest.sqlite3", str(tmp_path))
                        os.replace(tmp_path, local / "manifest.sqlite3")
                        # 替换主库后清理残留 WAL/SHM，避免 SQLite 重放旧日志页。
                        for suffix in ("-wal", "-shm"):
                            (local / f"manifest.sqlite3{suffix}").unlink(
                                missing_ok=True
                            )
                    finally:
                        tmp_path.unlink(missing_ok=True)
                summary.append({"target": target.name, "status": "pulled"})
    return summary


def status(
    bucket: str | None = None,
    *,
    scope: str = "panels",
    root: Path | None = None,
    runner: OssRunner | None = None,
) -> list[dict[str, str | None]]:
    """对比本地与远端 OSS 的当前发布版本。"""
    remote_root = normalize_bucket(bucket)
    items = resolve_scope(scope)
    run = runner or OssRunner()
    rows: list[dict[str, str | None]] = []

    for item in items:
        for target in TARGETS[item]:
            local = _local_path(target, root)
            remote = f"{remote_root}/{target.remote_rel}"
            if target.kind == "versioned":
                pointer = local / "current.json"
                local_ver = (
                    _read_current_version(pointer) if pointer.is_file() else None
                )
                remote_raw = run.cat_optional(f"{remote}/current.json")
                remote_ver = None
                if remote_raw is not None:
                    parsed = json.loads(remote_raw)
                    remote_ver = _validate_version(
                        parsed.get("version") if isinstance(parsed, dict) else None,
                        f"{remote}/current.json",
                    )
                rows.append(
                    {
                        "target": target.name,
                        "local": local_ver[:12] if local_ver else "-",
                        "remote": remote_ver[:12] if remote_ver else "-",
                        "synced": "yes"
                        if (local_ver and local_ver == remote_ver)
                        else "no",
                    }
                )
            elif target.kind == "dir":
                local_count = (
                    sum(1 for p in local.rglob("*") if p.is_file())
                    if local.is_dir()
                    else 0
                )
                rows.append(
                    {
                        "target": target.name,
                        "local": f"{local_count} files" if local_count else "-",
                        "remote": remote,
                        "synced": "-",
                    }
                )
            elif target.kind == "raw_store":
                has_local = (local / "manifest.sqlite3").is_file()
                rows.append(
                    {
                        "target": target.name,
                        "local": "present" if has_local else "-",
                        "remote": f"{remote}/manifest.sqlite3",
                        "synced": "-",
                    }
                )
    return rows


def add_arguments(
    parser: argparse.ArgumentParser,
    *,
    command_dest: str = "command",
    root_dest: str = "root",
) -> None:
    """向给定 parser 注册 OSS 同步参数，供独立入口与 `ashare.data` 共用。"""
    parser.add_argument(
        command_dest,
        metavar="command",
        choices=("push", "pull", "status"),
        help="推送、拉取或查看版本状态",
    )
    parser.add_argument(
        "--bucket",
        default=None,
        help="OSS 目标地址（如 oss://your-bucket），默认读环境变量 ASHARE_OSS_BUCKET",
    )
    parser.add_argument(
        "--scope",
        default="panels",
        help="同步范围：panels（默认，仅面板+美股ETF）、full（含原始表与清单）或逗号分隔子集",
    )
    parser.add_argument(
        "--root",
        dest=root_dest,
        type=Path,
        default=None,
        help="本地数据根目录（默认按 ASHARE_DATA_DIR 或仓库 data/ 解析）",
    )
    parser.add_argument(
        "--profile", default=None, help="ossutil 配置文件中的 profile 名"
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=DEFAULT_JOBS,
        help=f"ossutil 多文件并发任务数（默认 {DEFAULT_JOBS}）",
    )
    parser.add_argument("--dry-run", action="store_true", help="仅打印计划命令，不传输")
    parser.add_argument(
        "--ossutil", default="ossutil", help="ossutil 可执行文件名或路径"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ashare.data.oss_sync",
        description="基于阿里云 ossutil v2 的共享行情数据原子同步工具",
    )
    add_arguments(parser)
    args = parser.parse_args(argv)

    root = resolve_data_root(args.root) if args.root is not None else None
    runner = OssRunner(
        ossutil=args.ossutil,
        profile=args.profile,
        jobs=args.jobs,
        dry_run=args.dry_run,
    )
    try:
        if args.command == "push":
            result = push(args.bucket, scope=args.scope, root=root, runner=runner)
        elif args.command == "pull":
            result = pull(args.bucket, scope=args.scope, root=root, runner=runner)
        else:
            result = status(args.bucket, scope=args.scope, root=root, runner=runner)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except OssSyncError as exc:
        print(f"OSS 同步失败：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
