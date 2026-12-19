"""扩展字段按需只读 mmap 缓存：加速多轮 sweep 复用 Parquet 投影结果。

缓存位置：``<stock_fields_root>/.mmap_cache/<version_key>/<scope>/<field>.npy``。
键包含基础面板版本、扩展发布版本与已下载年份集合，任一变化自动失效；写盘采用同目录临时文件
原子替换；磁盘占用受 ``ASHARE_FIELD_CACHE_MB``（默认 2048 MB，0 关闭）约束并按最近访问淘汰。
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np

CACHE_DIR_NAME = ".mmap_cache"
DEFAULT_BUDGET_MB = 2048
_FIELD_RE = re.compile(r"^[A-Za-z0-9_]+$")
_SCOPE_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def cache_budget_bytes() -> int:
    raw = os.environ.get("ASHARE_FIELD_CACHE_MB", "").strip()
    if not raw:
        return DEFAULT_BUDGET_MB * 1024 * 1024
    try:
        mb = int(raw)
    except ValueError:
        return DEFAULT_BUDGET_MB * 1024 * 1024
    return max(0, mb) * 1024 * 1024


class FieldMmapCache:
    """按版本与窗口隔离的 `.npy` 只读内存映射缓存。"""

    def __init__(
        self,
        stock_fields_root: Path,
        *,
        panel_version: str,
        fields_version: str,
        available_years: frozenset[str],
        base_dates: tuple[str, ...] | list[str],
        base_symbols: tuple[str, ...] | list[str],
    ):
        self.root = Path(stock_fields_root) / CACHE_DIR_NAME
        key_payload = "|".join(
            [
                "v1",
                str(panel_version),
                str(fields_version),
                ",".join(sorted(available_years)),
                str(len(base_dates)),
                str(len(base_symbols)),
            ]
        ).encode("utf-8")
        self.key = hashlib.sha256(key_payload).hexdigest()[:24]
        self.bucket = self.root / self.key
        self._base_dates = np.asarray(base_dates, dtype="U8")
        self._base_symbols = tuple(base_symbols)
        self._base_symbol_arr = np.asarray(base_symbols)
        self.hits = 0
        self.misses = 0

    @property
    def enabled(self) -> bool:
        return cache_budget_bytes() > 0

    def _scope_for(
        self, dates: np.ndarray, symbols: np.ndarray
    ) -> tuple[str | None, slice | None]:
        """判断请求是否与基础全证券表对齐，并返回 (scope, full_slice)。"""
        if len(dates) == 0 or len(symbols) == 0:
            return None, None
        if len(symbols) != len(self._base_symbols):
            return None, None
        if not np.array_equal(symbols, self._base_symbol_arr):
            return None, None
        if len(dates) == len(self._base_dates) and np.array_equal(
            dates, self._base_dates
        ):
            return "full", slice(None)
        first, last = str(dates[0]), str(dates[-1])
        lo = int(self._base_dates.searchsorted(first))
        hi = lo + len(dates)
        if hi <= len(self._base_dates) and np.array_equal(
            self._base_dates[lo:hi], dates
        ):
            return f"{first}_{last}", slice(lo, hi)
        return None, None

    def _path(self, scope: str, name: str) -> Path | None:
        if not _FIELD_RE.fullmatch(name) or not _SCOPE_RE.fullmatch(scope):
            return None
        return self.bucket / scope / f"{name}.npy"

    def _touch(self, path: Path) -> None:
        try:
            now = time.time()
            if now - path.stat().st_mtime > 60.0:
                os.utime(path, (now, now))
        except OSError:
            pass

    def get(
        self, name: str, dates: np.ndarray, symbols: np.ndarray
    ) -> np.ndarray | None:
        if not self.enabled:
            return None
        scope, full_slice = self._scope_for(dates, symbols)
        if scope is None:
            return None

        # 优先复用完整全期缓存（一次全期缓存可切片服务任意子窗口）
        full_path = self._path("full", name)
        if full_path is not None and full_path.is_file() and not full_path.is_symlink():
            arr = self._load_mmap(
                full_path, (len(self._base_dates), len(self._base_symbols))
            )
            if arr is not None:
                self._touch(full_path)
                self.hits += 1
                view = arr[full_slice]
                view.flags.writeable = False
                return view

        if scope != "full":
            scoped = self._path(scope, name)
            if scoped is not None and scoped.is_file() and not scoped.is_symlink():
                arr = self._load_mmap(scoped, (len(dates), len(symbols)))
                if arr is not None:
                    self._touch(scoped)
                    self.hits += 1
                    arr.flags.writeable = False
                    return arr

        self.misses += 1
        return None

    def _load_mmap(
        self, path: Path, expected_shape: tuple[int, int]
    ) -> np.ndarray | None:
        try:
            arr = np.load(path, mmap_mode="r", allow_pickle=False)
            if arr.shape != expected_shape or arr.dtype != np.float64:
                return None
            return arr
        except (OSError, ValueError):
            return None

    def put(
        self, name: str, dates: np.ndarray, symbols: np.ndarray, array: np.ndarray
    ) -> None:
        budget = cache_budget_bytes()
        if budget <= 0 or array.dtype != np.float64:
            return
        scope, _ = self._scope_for(dates, symbols)
        if scope is None:
            return
        if array.nbytes > budget:
            return
        target = self._path(scope, name)
        if target is None:
            return
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(
                dir=target.parent, prefix=f".{name}.", suffix=".tmp.npy"
            )
            os.close(fd)
            tmp_path = Path(tmp)
            try:
                np.save(tmp_path, np.ascontiguousarray(array), allow_pickle=False)
                os.replace(tmp_path, target)
            except BaseException:
                tmp_path.unlink(missing_ok=True)
                raise
            self._enforce_budget(budget, keep=target)
        except OSError:
            return

    def _enforce_budget(self, budget: int, *, keep: Path) -> None:
        if not self.root.is_dir():
            return
        entries: list[tuple[float, int, Path]] = []
        total = 0
        for item in self.root.rglob("*.npy"):
            if item.is_symlink() or not item.is_file():
                continue
            try:
                st = item.stat()
            except OSError:
                continue
            total += st.st_size
            entries.append((st.st_mtime, st.st_size, item))
        if total <= budget:
            return
        target_bytes = int(budget * 0.85)
        entries.sort(key=lambda r: r[0])
        for _, size, path in entries:
            if total <= target_bytes:
                break
            if path == keep:
                continue
            try:
                path.unlink(missing_ok=True)
                total -= size
            except OSError:
                continue

    def stats(self) -> dict[str, int | str]:
        files = 0
        total_bytes = 0
        if self.bucket.is_dir():
            for item in self.bucket.rglob("*.npy"):
                if item.is_file() and not item.is_symlink():
                    try:
                        total_bytes += item.stat().st_size
                        files += 1
                    except OSError:
                        pass
        return {
            "key": self.key,
            "files": files,
            "bytes": total_bytes,
            "budget_bytes": cache_budget_bytes(),
            "hits": self.hits,
            "misses": self.misses,
        }


def clear_field_cache(stock_fields_root: str | Path) -> int:
    """清空本地扩展字段 mmap 缓存目录，返回移除的字节数。"""
    cache_dir = Path(stock_fields_root) / CACHE_DIR_NAME
    if not cache_dir.is_dir():
        return 0
    total = sum(
        p.stat().st_size
        for p in cache_dir.rglob("*.npy")
        if p.is_file() and not p.is_symlink()
    )
    shutil.rmtree(cache_dir, ignore_errors=True)
    return total
