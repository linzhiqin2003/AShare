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
        "cn-fields",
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
    "cn-fields",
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
    "cn-fields": (
        SyncTarget("cn-fields", "cn", "stock_fields", "cn/stock_fields", "versioned"),
    ),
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


def _check_remote_panel(run, remote_root, required):
    remote = run.cat_optional(f"{remote_root}/cn/panel/current.json")
    pointer = json.loads(remote) if remote else {}
    if not isinstance(pointer, dict) or pointer.get("version") != required:
        raise OssSyncError("OSS 基础面板缺失或与扩展字段版本不匹配，请先核对 cn-panel")


def _push_fields(run, local, remote, remote_root):
    from .stock_fields import read_pointer, validate_release

    try:
        version = read_pointer(local)
        directory = local / version
        meta = validate_release(directory, version)
        if not run.dry_run:
            _check_remote_panel(run, remote_root, meta["panel_version"])
        run.sync_dir(str(directory), f"{remote}/{version}/")
        if run.dry_run:
            run.copy_file(str(local / "current.json"), f"{remote}/current.json")
            return version
        raw = run.cat_optional(f"{remote}/{version}/manifest.json")
        if (
            raw is None
            or raw.strip()
            != (directory / "manifest.json").read_text(encoding="utf-8").strip()
        ):
            raise OssSyncError("远端扩展清单复核失败，未切换版本")
        _check_remote_panel(run, remote_root, meta["panel_version"])
        # 发布已校验版本的指针副本，避免同步期间另一个导出者更换源指针。
        with tempfile.TemporaryDirectory(dir=local, prefix=".publish-") as tmp:
            pinned = Path(tmp) / "current.json"
            pinned.write_text(json.dumps({"version": version}), encoding="utf-8")
            run.copy_file(str(pinned), f"{remote}/current.json")
        return version
    except (OSError, ValueError, KeyError) as exc:
        raise OssSyncError(f"扩展字段发布校验失败，{exc}") from exc


def _plan_subset_transfers(meta, to_fetch):
    """将整目录命中的子集文件合并为目录级 sync_dir，避免数千次 ossutil 进程启动。"""
    to_fetch_set = set(to_fetch)
    by_dir: dict[str, set[str]] = {}
    for key in meta["files"]:
        if "/" in key:
            prefix = key.rsplit("/", 1)[0]
            by_dir.setdefault(prefix, set()).add(key)
    sync_dirs = []
    covered = set()
    for prefix, keys in sorted(by_dir.items()):
        if len(keys) >= 2 and keys <= to_fetch_set:
            sync_dirs.append(prefix)
            covered.update(keys)
    single_files = sorted(to_fetch_set - covered)
    return sync_dirs, single_files


def _check_local_panel_compat(local, meta, axes):
    """核对本地基础面板：精确版本一致或合法向前演化均放行，缺失元数据或版本不符则拒绝。"""
    from .stock_fields import panel_compatible

    base_pointer = local.parent / "panel/current.json"
    if not base_pointer.exists():
        return {"exact": True, "behind_days": 0}
    base_version = _read_current_version(base_pointer)
    if base_version == meta["panel_version"]:
        return {"exact": True, "behind_days": 0}
    meta_path = local.parent / "panel" / base_version / "metadata.json"
    if not meta_path.is_file():
        raise OssSyncError("本地基础面板版本不匹配，请同步 cn-panel,cn-fields")
    base_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    ok, _reason, compat = panel_compatible(meta, axes, base_meta)
    if not ok:
        raise OssSyncError("本地基础面板版本不匹配，请同步 cn-panel,cn-fields")
    return compat


def _pull_fields(
    run,
    local,
    remote,
    raw,
    *,
    fields_groups=None,
    fields_years=None,
):
    from .stock_fields import (
        SUBSET_FILE,
        _file_info,
        parse_manifest_bytes,
        parse_pointer,
        resolve_subset_keys,
        validate_release,
        validate_subset,
    )

    try:
        if local.is_symlink():
            raise ValueError("扩展字段目录不能是软链接")
        version = parse_pointer(raw)
        directory = local / version
        subset_mode = bool(fields_groups) or bool(fields_years)
        if not subset_mode:
            if run.dry_run:
                run.sync_dir(f"{remote}/{version}/", str(directory))
                return {"version": version, "subset": False}
            with tempfile.TemporaryDirectory(dir=local, prefix=".pull-") as tmp:
                src = directory
                if not directory.exists() or (directory / SUBSET_FILE).exists():
                    src = Path(tmp) / "release"
                    src.mkdir()
                    run.sync_dir(f"{remote}/{version}/", str(src))
                meta = validate_release(src, version)
                axes = json.loads((src / "axes.json").read_bytes())
                compat = _check_local_panel_compat(local, meta, axes)
                if src != directory:
                    if directory.exists():
                        shutil.rmtree(directory)
                    os.rename(src, directory)
                (directory / SUBSET_FILE).unlink(missing_ok=True)
                _atomic_write_bytes(
                    local / "current.json", json.dumps({"version": version}).encode()
                )
            return {
                "version": version,
                "subset": False,
                "exact_panel_match": compat["exact"],
                "behind_days": compat["behind_days"],
            }

        manifest_text = run.cat_optional(f"{remote}/{version}/manifest.json")
        if manifest_text is None:
            raise OssSyncError(
                f"远端缺少扩展字段清单：{remote}/{version}/manifest.json"
            )
        manifest_bytes = manifest_text.encode("utf-8")
        meta = parse_manifest_bytes(manifest_bytes, version)
        wanted_keys, info = resolve_subset_keys(
            meta, groups=fields_groups, years=fields_years
        )
        if run.dry_run:
            sync_dirs, single_files = _plan_subset_transfers(meta, sorted(wanted_keys))
            run.copy_file(
                f"{remote}/{version}/manifest.json", str(directory / "manifest.json")
            )
            for prefix in sync_dirs:
                run.sync_dir(f"{remote}/{version}/{prefix}/", str(directory / prefix))
            for key in single_files:
                run.copy_file(f"{remote}/{version}/{key}", str(directory / key))
            return {
                "version": version,
                "subset": not info["complete"],
                "groups": info["groups"],
                "years": info["years"],
                "files_planned": len(wanted_keys),
                "files_total": info["total_files"],
                "sync_dirs": sync_dirs,
            }

        existing_keys = set()
        existing_groups = []
        existing_years = set()
        if directory.is_dir() and (directory / "manifest.json").is_file():
            prior_sub = directory / SUBSET_FILE
            if prior_sub.is_file():
                prev = json.loads(prior_sub.read_text(encoding="utf-8"))
                existing_groups = list(prev.get("groups", ()))
                existing_years = set(prev.get("years", ()))
                for key in prev.get("files", ()):
                    target_path = directory / key
                    if (
                        key in meta["files"]
                        and target_path.is_file()
                        and not target_path.is_symlink()
                        and _file_info(target_path) == meta["files"][key]
                    ):
                        existing_keys.add(key)
            else:
                # 已安装完整版本，无需退回局部版本。
                validate_release(directory, version)
                existing_keys = set(meta["files"])

        to_fetch = sorted(wanted_keys - existing_keys)
        sync_dirs, single_files = _plan_subset_transfers(meta, to_fetch)
        with tempfile.TemporaryDirectory(dir=local, prefix=".pull-subset-") as tmp:
            stage = Path(tmp) / "stage"
            stage.mkdir()
            (stage / "manifest.json").write_bytes(manifest_bytes)
            for prefix in sync_dirs:
                dst_dir = stage / prefix
                dst_dir.mkdir(parents=True, exist_ok=True)
                run.sync_dir(f"{remote}/{version}/{prefix}/", str(dst_dir))
            for key in single_files:
                dst_file = stage / key
                dst_file.parent.mkdir(parents=True, exist_ok=True)
                run.copy_file(f"{remote}/{version}/{key}", str(dst_file))
            for key in to_fetch:
                dst_file = stage / key
                if _file_info(dst_file) != meta["files"][key]:
                    raise ValueError(f"发布文件校验失败 {key}")
            # 校验底板兼容（优先读刚下载的 axes.json，否则读已有目录的 axes.json）
            axes_path = (
                stage / "axes.json"
                if (stage / "axes.json").is_file()
                else directory / "axes.json"
            )
            axes = json.loads(axes_path.read_bytes())
            compat = _check_local_panel_compat(local, meta, axes)
            directory.mkdir(parents=True, exist_ok=True)
            _atomic_write_bytes(directory / "manifest.json", manifest_bytes)
            for key in to_fetch:
                dst_file = directory / key
                dst_file.parent.mkdir(parents=True, exist_ok=True)
                os.replace(stage / key, dst_file)
            merged_keys = existing_keys | wanted_keys
            merged_groups = list(dict.fromkeys([*existing_groups, *info["groups"]]))
            merged_years = sorted(existing_years | set(info["years"]))
            complete = merged_keys == set(meta["files"])
            if complete:
                (directory / SUBSET_FILE).unlink(missing_ok=True)
                validate_release(directory, version)
            else:
                subset_meta = {
                    "groups": merged_groups,
                    "years": merged_years,
                    "complete": False,
                    "file_count": len(merged_keys),
                    "total_files": len(meta["files"]),
                    "files": sorted(merged_keys),
                }
                _atomic_write_bytes(
                    directory / SUBSET_FILE,
                    (
                        json.dumps(
                            subset_meta, ensure_ascii=False, sort_keys=True, indent=2
                        )
                        + "\n"
                    ).encode("utf-8"),
                )
                validate_subset(directory, version, merged_keys)
            _atomic_write_bytes(
                local / "current.json", json.dumps({"version": version}).encode()
            )
        return {
            "version": version,
            "subset": not complete,
            "groups": merged_groups,
            "years": merged_years,
            "files_pulled": len(to_fetch),
            "files_installed": len(merged_keys),
            "files_total": len(meta["files"]),
            "exact_panel_match": compat["exact"],
            "behind_days": compat["behind_days"],
        }
    except OssSyncError:
        raise
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        raise OssSyncError(f"扩展字段拉取校验失败，{exc}") from exc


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
                if target.name == "cn-fields":
                    version = _push_fields(run, local, remote, remote_root)
                    summary.append(
                        {"target": target.name, "status": "pushed", "version": version}
                    )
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
    fields_groups: str | None = None,
    fields_years: str | None = None,
) -> list[dict[str, object]]:
    """从 OSS 原子拉取共享行情数据到本地数据根目录。"""
    remote_root = normalize_bucket(bucket)
    items = resolve_scope(scope)
    run = runner or OssRunner()
    summary: list[dict[str, object]] = []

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
                if target.name == "cn-fields":
                    pulled_info = _pull_fields(
                        run,
                        local,
                        remote,
                        raw_json,
                        fields_groups=fields_groups,
                        fields_years=fields_years,
                    )
                    summary.append(
                        {"target": target.name, "status": "pulled", **pulled_info}
                    )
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
                row: dict[str, object] = {
                    "target": target.name,
                    "local": local_ver[:12] if local_ver else "-",
                    "remote": remote_ver[:12] if remote_ver else "-",
                    "synced": "yes"
                    if (local_ver and local_ver == remote_ver)
                    else "no",
                }
                if target.name == "cn-fields" and local_ver:
                    from .stock_fields import SUBSET_FILE

                    sub_path = local / local_ver / SUBSET_FILE
                    if sub_path.is_file():
                        sub = json.loads(sub_path.read_text(encoding="utf-8"))
                        row["subset"] = True
                        row["groups"] = sub.get("groups", [])
                        row["files"] = (
                            f"{sub.get('file_count', 0)}/{sub.get('total_files', 0)}"
                        )
                rows.append(row)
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
        help="同步范围为 panels（默认）、full、all、cn-fields（个股研究字段及质量表）或逗号分隔子集",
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
        "--fields-groups",
        default=None,
        help="仅拉取 cn-fields 的指定分组预设（meta、core、non-minute、minute、all）或逗号分隔组名（如 financial,moneyflow,cyq_perf）",
    )
    parser.add_argument(
        "--fields-years",
        default=None,
        help="仅拉取 cn-fields 按年分区的指定年份（如 2020:2026 或 2024,2025）",
    )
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
            result = pull(
                args.bucket,
                scope=args.scope,
                root=root,
                runner=runner,
                fields_groups=args.fields_groups,
                fields_years=args.fields_years,
            )
        else:
            result = status(args.bucket, scope=args.scope, root=root, runner=runner)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except OssSyncError as exc:
        print(f"OSS 同步失败：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
