"""SQLite 事务清单；旧 JSON 原样保留，迁移与每次提交均可崩溃恢复。"""

import hashlib
import json
import os
import shutil
import sqlite3
import sys
import tempfile
import threading
import weakref
from contextlib import ExitStack
from pathlib import Path


def _readonly_db(path, *, immutable=False):
    uri = path.as_uri() + ("?mode=ro&immutable=1" if immutable else "?mode=ro")
    return sqlite3.connect(uri, uri=True, check_same_thread=False)


def _has_wal(path):
    try:
        return path.with_suffix(".sqlite3-wal").stat().st_size > 0
    except FileNotFoundError:
        return False


def _copy_database(source, target):
    """优先克隆文件系统的数据块，跨卷或文件系统不支持时按块复制。"""
    if sys.platform == "darwin":
        import ctypes

        clone = ctypes.CDLL(None).clonefile
        clone.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
        if clone(os.fsencode(source), os.fsencode(target), 0) == 0:
            return
    elif sys.platform == "linux":
        import fcntl

        if hasattr(fcntl, "FICLONE"):
            with source.open("rb") as src, target.open("wb") as dst:
                try:
                    fcntl.ioctl(dst, fcntl.FICLONE, src.fileno())
                    return
                except OSError:
                    pass
    shutil.copyfile(source, target)


def _prefix_end(prefix):
    # BINARY 排序下的开区间上界。除去末尾最大码位，再跳过代理码位区间。
    last = prefix.rstrip(chr(0x10FFFF))
    successor = ord(last[-1]) + 1
    return last[:-1] + chr(0xE000 if successor == 0xD800 else successor)


class Manifest:
    def __init__(self, root, *, readonly=False):
        self.path = root / "manifest.sqlite3"
        self.guard = threading.RLock()
        self.readonly = readonly
        self.cache, self.epoch = None, None
        self._replaced_rowids = {}
        if readonly:
            if not self.path.exists():
                legacy = root / "manifest.json"
                self.db = None
                self.cache = json.loads(legacy.read_text()) if legacy.exists() else {}
                return
            # 已关闭的库不创建 WAL/SHM；有活跃 WAL 时使用 SQLite 的只读快照。
            self._own_db(_readonly_db(self.path, immutable=not _has_wal(self.path)))
            return
        root.mkdir(parents=True, exist_ok=True)
        self._own_db(sqlite3.connect(self.path, timeout=60, check_same_thread=False))
        self.db.create_function("local_rowid", 2, self._replaced_rowids.get)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute("PRAGMA fullfsync=ON")
        self.db.execute("PRAGMA checkpoint_fullfsync=ON")
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS partitions (key TEXT PRIMARY KEY, body TEXT NOT NULL)"
        )
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT)"
        )
        with self.db:
            # BEGIN IMMEDIATE 防止两个进程同时导入；完成标志与数据同事务提交。
            self.db.execute("BEGIN IMMEDIATE")
            if not self.db.execute(
                "SELECT 1 FROM metadata WHERE key='imported'"
            ).fetchone():
                legacy = root / "manifest.json"
                if legacy.exists():
                    records = json.loads(legacy.read_text())
                    self.db.executemany(
                        "INSERT OR IGNORE INTO partitions VALUES (?, ?)",
                        (
                            (k, json.dumps(v, ensure_ascii=False))
                            for k, v in records.items()
                        ),
                    )
                self.db.execute("INSERT INTO metadata VALUES ('imported', '1')")

    def _own_db(self, db):
        # 连接本身有循环引用。让最后一个共享清单的句柄释放读事务，
        # 不等下一轮循环回收，否则旧快照会一直阻止 WAL 回写。
        self.db = db
        self._close_db = weakref.finalize(self, db.close)

    def pin_reader(self):
        """为新建的只读句柄固定修订，不解码分区，源目录也不新增 WAL/SHM。"""
        if self.db is None:
            return  # 旧 JSON 已经固定在内存中。
        while not _has_wal(self.path):
            # immutable=1 不持锁；写者随后重开、checkpoint 会改动原文件。
            # 在临时目录克隆已关闭的主库；若复制期间有提交或 checkpoint 则重选快照。
            with ExitStack() as cleanup:
                folder = cleanup.enter_context(
                    tempfile.TemporaryDirectory(prefix="ashare-manifest-")
                )
                target = Path(folder) / self.path.name
                before = self.path.stat()
                _copy_database(self.path, target)
                after = self.path.stat()
                if (
                    before.st_ino == after.st_ino
                    and before.st_ctime_ns == after.st_ctime_ns
                    and not _has_wal(self.path)
                ):
                    self._close_db()
                    self._own_db(_readonly_db(target, immutable=True))
                    if os.name == "nt":
                        # Windows 必须先关闭连接才能删除临时库。
                        cleanup.callback(self._close_db)
                        weakref.finalize(self, cleanup.pop_all().close)
                    return
        # BEGIN 本身不会建立快照，读一次 schema 才能在第一次查分区前固定 WAL。
        self._close_db()
        self._own_db(_readonly_db(self.path))
        self.db.execute("BEGIN")
        self.db.execute("SELECT rootpage FROM sqlite_schema LIMIT 1").fetchone()

    def _current_cache(self):
        if self.db is not None:
            epoch = self.db.execute("PRAGMA data_version").fetchone()[0]
            if epoch != self.epoch:
                self.epoch = epoch
                self.cache = None
                self._replaced_rowids.clear()
        return self.cache

    def _ordered_rows(self, sql, params=()):
        # 本连接的字典替换保留旧位置；新句柄和外部提交后的重读沿用磁盘行序。
        order = "local_rowid(key, rowid)" if self._replaced_rowids else "rowid"
        return self.db.execute(f"{sql} ORDER BY {order}", params)

    def read(self):
        with self.guard:
            if self._current_cache() is None:
                self.cache = {
                    k: json.loads(v)
                    for k, v in self._ordered_rows("SELECT key, body FROM partitions")
                }
                self._replaced_rowids.clear()
            return self.cache

    def completed_snapshot(self, *, omit=()):
        """给按键排序的版本文件用。没有热缓存时逐行投影，不为导出保留历史修订。"""
        with self.guard:
            cache = self._current_cache()
            items = (
                cache.items()
                if cache is not None
                else (
                    (k, json.loads(v))
                    for k, v in self.db.execute("SELECT key, body FROM partitions")
                )
            )
            return {
                key: {k: v for k, v in item.items() if k not in omit}
                for key, item in items
                if item.get("status") == "complete"
            }

    def get(self, key):
        with self.guard:
            cache = self._current_cache()
            if cache is not None:
                return cache.get(key)
            row = self.db.execute(
                "SELECT body FROM partitions WHERE key = ?", (key,)
            ).fetchone()
            return json.loads(row[0]) if row else None

    def entries(self, name, prefix=None):
        """按分区名的字面前缀查询，也接受已含数据集名的完整键前缀。"""
        base = name + "/"
        lower = prefix if prefix and prefix.startswith(base) else base + (prefix or "")
        with self.guard:
            cache = self._current_cache()
            if cache is not None:
                return {
                    k: v
                    for k, v in cache.items()
                    if k.startswith(lower) and v.get("dataset") == name
                }
            return self._select_entries(
                name,
                "SELECT key, body FROM partitions WHERE key >= ? AND key < ?",
                (lower, _prefix_end(lower)),
            )

    def _select_entries(self, name, sql, params):
        return {
            key: entry
            for key, body in self._ordered_rows(sql, params)
            if (entry := json.loads(body)).get("dataset") == name
        }

    def monthly_candidates(self, name, codes):
        """指数月分区的候选集；最终代码、月份和完成状态由 scan 统一过滤。"""
        base = name + "/"
        with self.guard:
            cache = self._current_cache()
            if cache is not None:
                return {k: v for k, v in cache.items() if v.get("dataset") == name}
            # 每个代码走一次主键范围。旧无下划线分区只扫该数据集的覆盖索引找 rowid；
            # 最后按原清单行序取正文，使多代码、混合新旧分区的拼表顺序不变。
            return self._select_entries(
                name,
                """
                SELECT key, body FROM partitions WHERE rowid IN (
                    SELECT p.rowid FROM json_each(?) AS c CROSS JOIN partitions AS p
                    WHERE p.key >= ? || c.value || '_' AND p.key < ? || c.value || '`'
                    UNION ALL
                    SELECT rowid FROM partitions WHERE key >= ? AND key < ?
                    AND instr(substr(key, ?), '_') = 0
                )
                """,
                (
                    json.dumps([code for code in codes if isinstance(code, str)]),
                    base,
                    base,
                    base,
                    name + "0",
                    len(base) + 1,
                ),
            )

    def first_complete(self, name):
        """空窗口借用原清单中首个完成分区的 schema，找到即停止解码。"""
        with self.guard:
            cache = self._current_cache()
            if cache is not None:
                candidates = cache.values()
            else:
                rows = self._ordered_rows(
                    """
                    SELECT body FROM partitions WHERE rowid IN (
                        SELECT rowid FROM partitions WHERE key >= ? AND key < ?
                    )
                    """,
                    (name + "/", name + "0"),
                )
                candidates = (json.loads(body) for (body,) in rows)
            return next(
                (
                    v
                    for v in candidates
                    if v.get("dataset") == name and v["status"] == "complete"
                ),
                None,
            )

    def revision_hash(self, relative):
        """曾被有效清单引用的不可变文件。旧库未记录时交给写者核对原始值。"""
        with self.guard:
            if not self.db.execute(
                "SELECT 1 FROM sqlite_schema WHERE type='table' AND name='revision_hashes'"
            ).fetchone():
                return None
            row = self.db.execute(
                "SELECT digest FROM revision_hashes WHERE path_hash=?",
                (hashlib.sha256(relative.encode()).digest(),),
            ).fetchone()
            return row[0] if row else None

    def put(self, key, changes):
        """changes 为字段映射，或在写事务中根据最新记录计算字段映射的函数。"""
        if self.readonly:
            raise PermissionError("只读数据句柄不能修改清单")
        with self.guard:
            with self.db:
                self.db.execute("BEGIN IMMEDIATE")
                old_epoch = self.epoch
                self._current_cache()
                row = self.db.execute(
                    "SELECT rowid, body FROM partitions WHERE key=?", (key,)
                ).fetchone()
                rowid = row[0] if row else None
                if callable(changes):
                    # 事务中读出当前记录再替换，沿用先读后写的本地键序。
                    old_epoch = self.epoch
                    entry = json.loads(row[1]) if row else {}
                    entry.update(changes(entry))
                else:
                    before = json.loads(row[1]) if row else {}
                    entry = {**before, **changes}
                    if (
                        before.get("file")
                        and before.get("file_hash")
                        and before["file"] != entry.get("file")
                    ):
                        # 仅修订切换时记录，和当前清单在同一事务中提交。
                        self.db.execute(
                            "CREATE TABLE IF NOT EXISTS revision_hashes "
                            "(path_hash BLOB PRIMARY KEY, digest TEXT NOT NULL) WITHOUT ROWID"
                        )
                        self.db.execute(
                            "INSERT INTO revision_hashes VALUES (?, ?) ON CONFLICT(path_hash) "
                            "DO UPDATE SET digest=excluded.digest WHERE digest!=excluded.digest",
                            (
                                hashlib.sha256(before["file"].encode()).digest(),
                                before["file_hash"],
                            ),
                        )
                del row  # 编码新记录前释放旧的 JSON 字符串。
                self.db.execute(
                    "INSERT OR REPLACE INTO partitions VALUES (?, ?)",
                    (key, json.dumps(entry, ensure_ascii=False)),
                )
            if self.cache is not None:
                self.cache[key] = entry
            elif rowid is not None and old_epoch == self.epoch:
                self._replaced_rowids.setdefault(key, rowid)
            return entry

    def predecessor(self, name, partition):
        with self.guard:
            row = self.db.execute(
                "SELECT body FROM partitions WHERE key>=? AND key<? ORDER BY key DESC LIMIT 1",
                (name + "/", name + "/" + partition),
            ).fetchone()
            return json.loads(row[0]) if row else {}
