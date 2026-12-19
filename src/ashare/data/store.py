"""不可变 Parquet 修订版与原子清单；未完成分区永远不当作完成。"""

import copy
import hashlib
import json
import logging
import os
import uuid
from collections.abc import Collection
from contextlib import contextmanager

import polars as pl

from ashare.locks import lock  # noqa: F401  数据层内部沿用 store.lock 这个名字
from ashare.paths import data_root as resolve_data_root
from ashare.paths import dataset_dir

from ._ipc import update_ipc_hash
from .catalog import (
    ALL_DATASETS,
    EQUITY_DATASETS,
    FUND_DATASETS,
    FUTURES_DATASETS,
    VERSIONED_DATASETS,
)
from .etf_coverage import from_store as etf_coverage
from .manifest import Manifest

# cn 是 A 股（含境内期货）；hk、us 是港股、美股的独立数据根（第 2 批，见 overseas_sync）。
MARKETS = ("cn", "hk", "us")
LOG = logging.getLogger(__name__)


def data_root(root=None):
    return resolve_data_root(root)


def assert_no_secret(value):
    secret = os.environ.get("TUSHARE_TOKEN")
    if secret and secret in value:
        raise ValueError("拒绝写入含鉴权信息的内容")


def atomic_json(path, value):
    encoded = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True)
    atomic_text(path, encoded)


def atomic_text(path, encoded):
    assert_no_secret(encoded)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temp.open("w") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        temp.unlink(missing_ok=True)


@contextmanager
def _partition_write(folder):
    # 锁目录本身，避免每个历史分区常驻一个锁文件。不同分区仍可并行。
    import fcntl

    try:
        fd = os.open(folder, os.O_RDONLY)
    except FileNotFoundError:
        folder.mkdir(parents=True, exist_ok=True)
        fd = os.open(folder, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield fd
    finally:
        os.close(fd)


def _stream_hash(stream):
    # 常见日分区一次读完，大分区不再复制整个 Parquet 文件。
    if os.fstat(stream.fileno()).st_size <= 256 * 1024:
        return hashlib.sha256(stream.read()).hexdigest()
    return hashlib.file_digest(stream, "sha256").hexdigest()


def _file_hash(path):
    with path.open("rb", buffering=0) as stream:
        return _stream_hash(stream)


def _matches(path, expected):
    try:
        return bool(expected) and _file_hash(path) == expected
    except (FileNotFoundError, NotADirectoryError, IsADirectoryError):
        return False


def _historical_match(data, table, keys):
    # 未登记摘要的旧档，必须对将要登记的同一份字节做内容检查。
    # Parquet 往返可能改变 Arrow 的物理分块和空值填充，不能重算 IPC 作为依据。
    try:
        stored = pl.read_parquet(data)
    except pl.exceptions.PolarsError:
        return False
    if stored.columns != [*table.columns, "_fetched_at"] or len(stored) != len(table):
        return False
    timestamp = stored["_fetched_at"]
    if (
        timestamp.dtype != pl.String
        or timestamp.null_count()
        or timestamp.n_unique() > 1
    ):
        return False
    left, right = stored.drop("_fetched_at"), table
    if left.schema != right.schema:
        return False
    if not left.equals(right):
        left = left.sort(keys, nulls_last=True)
        right = right.sort(keys, nulls_last=True)
        if not left.equals(right):
            return False
    # equals 把正负零和不同载荷的 NaN 视为相等。空值位置已核对过。
    for name, dtype in right.schema.items():
        if dtype in (pl.Float32, pl.Float64):
            a = left[name].fill_null(0).to_numpy().view("u1")
            b = right[name].fill_null(0).to_numpy().view("u1")
            if not (a == b).all():
                return False
    return True


class Store:
    def __init__(self, root=None, market="cn", *, readonly=False):
        if market not in MARKETS:
            raise ValueError(f"尚不支持市场 {market!r}，可用市场：{', '.join(MARKETS)}")
        self.market = market
        # 保留整根参数，不能从已重定向的数据集目录反推它。
        self.data_root = data_root(root)
        self.root = dataset_dir(market, root=root)
        self._manifest = Manifest(self.root, readonly=readonly)
        self.manifest_path = self._manifest.path
        self._snapshot = None

    @classmethod
    def open_reader(cls, root, market):
        store = cls(root, market, readonly=True)
        store._manifest.pin_reader()
        return store

    def snapshot(self):
        frozen = copy.copy(self)
        frozen._snapshot = dict(self.manifest())
        return frozen

    def manifest(self):
        if self._snapshot is not None:
            return self._snapshot
        return self._manifest.read()

    def get(self, key):
        if self._snapshot is not None:
            return self._snapshot.get(key)
        return self._manifest.get(key)

    def entries(self, name=None):
        if name is None:
            return dict(self.manifest())
        if self._snapshot is None:
            return self._manifest.entries(name)
        return {k: v for k, v in self._snapshot.items() if v.get("dataset") == name}

    def complete(self, key, *, verify_hash=True):
        entry = self.get(key)
        if not entry or entry.get("status") != "complete" or not entry.get("file"):
            return False
        if (
            entry.get("dataset") == "etf_share_size"
            and not entry.get("rows")
            and etf_coverage(self).required(entry["partition"])
        ):
            return False
        path = self.root / entry["file"]
        if not verify_hash:
            return path.is_file()
        return _matches(path, entry.get("file_hash"))

    def mark(self, key, entry):
        if self._snapshot is not None:
            raise PermissionError("冻结快照不能修改清单")
        assert_no_secret(json.dumps(entry, ensure_ascii=False))
        return self._manifest.put(key, entry)

    def export_manifest(self, path):
        """导出兼容旧版本的清单；迁移前的 manifest.json 始终保留。"""
        atomic_json(path, self.manifest())

    def write(self, name, partition, params, result):
        if self._manifest.readonly or self._snapshot is not None:
            raise PermissionError("只读数据句柄不能写入原始分区")
        # 多个写者可以并发，GC 只有拿到独占锁才清理遗留临时文件。
        spec = ALL_DATASETS[name]
        folder = self.root / "raw" / (spec.raw_dir or spec.api) / partition
        with lock(self.root / ".raw.lock", shared=True), _partition_write(folder) as fd:
            return self._write(name, partition, params, result, folder, fd)

    def _write(self, name, partition, params, result, folder, fd):
        spec = ALL_DATASETS[name]
        table = result.table
        key = f"{name}/{partition}"
        previous = self.get(key) or {}
        if (
            spec.partition == "fut_day"
            or name in ("etf_basic", "etf_share_size")
            or name in VERSIONED_DATASETS
        ):
            self.guard_partition_refresh(key, spec, previous, len(table))
        if name in EQUITY_DATASETS:
            from .equity_sync import validate

            validate(name, partition, table)
        elif name in VERSIONED_DATASETS:
            from .research_sync import check_partition

            check_partition(name, partition, table)
        suspicious = (
            spec.partition == "day"
            and not spec.empty_allowed
            and not len(table)
            and (not spec.coverage_start or partition >= spec.coverage_start)
        )
        prior = (
            self._manifest.predecessor(name, partition)
            if spec.partition == "day"
            else {}
        )
        collapsed = (
            not spec.empty_allowed
            and prior.get("rows", 0) >= spec.drop_check_min_rows
            and len(table) > 0
            and len(table) < prior["rows"] * spec.drop_check_ratio
        )
        suspicious = suspicious or collapsed
        if previous.get("quality_state") == "confirmed" and previous.get("rows") == len(
            table
        ):
            suspicious = False
        etf_empty = name == "etf_share_size" and not len(table)
        if etf_empty:
            suspicious = etf_coverage(self).required(partition)
            if suspicious:
                LOG.warning("partition=%s 空响应待核实，保留补抓机会", key)
        if (
            suspicious
            and previous.get("status") == "complete"
            and (not etf_empty or previous.get("rows"))
        ):
            raise ValueError(
                f"{name}/{partition} 刷新返回可疑空表或行数骤降，保留旧修订"
            )
        if not table.columns:
            table = pl.DataFrame(
                schema={
                    c: pl.String
                    for c in (spec.columns.split(",") if spec.columns else spec.keys)
                    if c
                }
            )
        if secret := os.environ.get("TUSHARE_TOKEN"):
            assert_no_secret(result.fetched_at)
            from .sources import _table_json

            if _table_json.contains(table, secret):
                raise ValueError("拒绝写入含鉴权信息的内容")
        # 对原始值排序后求哈希，抓取时间不参与内容版本。
        identity = hashlib.sha256()
        update_ipc_hash(
            identity,
            table.sort([c for c in spec.keys if c in table.columns], nulls_last=True),
        )
        digest = identity.hexdigest()
        same = previous.get("content_hash") == digest and bool(previous.get("file"))
        file_hash = previous.get("file_hash") if same else None
        if file_hash and not _matches(self.root / previous["file"], file_hash):
            file_hash = None
        if file_hash and previous.get("status") == "complete" and not etf_empty:
            first = (
                {"first_seen_at": previous.get("first_seen_at", previous["fetched_at"])}
                if name in VERSIONED_DATASETS
                else {}
            )
            return self.mark(
                key,
                dict(
                    **first,
                    params=params,
                    fetched_at=result.fetched_at,
                    refresh_error=None,
                    calls=result.calls,
                    retries=result.retries,
                ),
            )
        path = folder / f"{digest}.parquet"
        relative = str(path.relative_to(self.root))
        if name in VERSIONED_DATASETS:
            # 回到历史内容时不能把损坏的旧文件重新签成有效修订，也不能用新时间戳
            # 重建已丢失的旧快照，导致历史清单永远无法对账。
            prior_revision = next(
                (
                    r
                    for r in (previous, *previous.get("revisions", ()))
                    if r.get("content_hash") == digest and r.get("file_hash")
                ),
                None,
            )
            if prior_revision and not _matches(path, prior_revision["file_hash"]):
                raise ValueError(f"{key} 已登记的历史文件缺失或校验失败，拒绝覆盖修订")
        if not same or previous["file"] != relative:
            file_hash = None
            if path.is_file():
                expected = self._manifest.revision_hash(relative)
                if expected:
                    if _matches(path, expected):
                        file_hash = expected
                else:
                    data = path.read_bytes()
                    if _historical_match(
                        data, table, [c for c in spec.keys if c in table.columns]
                    ):
                        file_hash = hashlib.sha256(data).hexdigest()
                    del data
        if not file_hash:
            temp = path.with_name(f".{uuid.uuid4().hex}.tmp")
            try:
                table.with_columns(
                    pl.lit(result.fetched_at).alias("_fetched_at")
                ).write_parquet(temp)
                with temp.open("rb", buffering=0) as stream:
                    os.fsync(stream.fileno())
                    file_hash = _stream_hash(stream)
                os.replace(temp, path)
                os.fsync(fd)
            finally:
                temp.unlink(missing_ok=True)
        entry = dict(
            dataset=name,
            partition=partition,
            params=params,
            rows=len(table),
            fetched_at=result.fetched_at,
            status="suspect" if suspicious else "complete",
            quality_state=("empty_unverified" if suspicious else "no_listed_etf")
            if etf_empty
            else "row_collapse"
            if collapsed
            else "empty"
            if suspicious
            else "unchecked",
            content_hash=digest,
            file=relative,
            file_hash=file_hash,
            calls=result.calls,
            retries=result.retries,
            refresh_error=None,
        )
        if name in VERSIONED_DATASETS:
            # 不能仅依赖内容文件内的抓取时间。A→B→A 会复用 A 的文件，
            # 但这次回到 A 必须记为新的观测；同一内容的重复轮询则不改变可见日。
            entry["first_seen_at"] = result.fetched_at
            history = list(previous.get("revisions", ()))
            if previous.get("status") == "complete" and previous.get("file"):
                history.append(
                    {
                        k: previous[k]
                        for k in (
                            "file",
                            "file_hash",
                            "content_hash",
                            "rows",
                            "fetched_at",
                            "first_seen_at",
                        )
                        if k in previous
                    }
                )
            entry["revisions"] = history
        self.mark(key, entry)
        return entry

    @staticmethod
    def guard_partition_refresh(key, spec, previous, rows):
        """期货日分区、研究字段及 ETF 专题表的同分区刷新保护。

        期货各交易日的行数随交易所休市差异、品种上市而大幅变化，与前一交易日比没有意义；
        危险的是「重抓同一天时源偶发空返回或截断，把已完成的好修订覆盖掉」。所以只和
        同一分区上一个完成修订比：变成空表、或行数降到 drop_check_ratio 以下（上一修订
        至少 drop_check_min_rows 行时）一律拒绝写入，旧修订保留，调用方记 refresh_error。
        人工确认过的修订（confirm-partition）同样受保护。ETF 首次空日另核上市区间，
        不能证明合法时记待核实；ETF 主表合并前也用此判据逐状态核对。
        """
        if previous.get("status") != "complete" or not previous.get("rows"):
            return
        before = previous["rows"]
        if rows == 0 or (
            before >= spec.drop_check_min_rows and rows < before * spec.drop_check_ratio
        ):
            LOG.warning(
                "partition=%s rows=%s previous_rows=%s 保留旧修订", key, rows, before
            )
            raise ValueError(
                f"{key} 刷新返回 {rows} 行（上一修订 {before} 行），疑似空返回或截断，保留旧修订"
            )

    def confirm(self, key, reason):
        """人工确认异常分区，只解除质量隔离，不跳过文件完整性检查。"""
        entry = self.get(key) or {}
        path = self.root / entry.get("file", "missing")
        if (
            not reason.strip()
            or not path.is_file()
            or _file_hash(path) != entry.get("file_hash")
        ):
            raise ValueError("确认必须有说明且分区文件完整")
        return self.mark(
            key,
            dict(
                status="complete", quality_state="confirmed", confirmation_reason=reason
            ),
        )

    def validate_partitions(self, names):
        """批次完成后按日期重核，消除并发完成顺序对质量状态的影响。"""
        for name in names:
            spec = ALL_DATASETS[name]
            if name == "etf_share_size":
                coverage = etf_coverage(self)
                for key, entry in self.entries(name).items():
                    if (
                        entry.get("file")
                        and entry.get("rows") == 0
                        and entry.get("status") in ("complete", "suspect")
                    ):
                        required = coverage.required(entry["partition"])
                        self.mark(
                            key,
                            dict(
                                status="suspect" if required else "complete",
                                quality_state="empty_unverified"
                                if required
                                else "no_listed_etf",
                            ),
                        )
                continue  # 同日刷新保护已做；相邻日期的证券数量可以合法变化。
            if spec.partition != "day" or spec.empty_allowed:
                continue
            previous = None
            for key, entry in sorted(self.entries(name).items()):
                if not entry.get("file") or entry.get("status") not in (
                    "complete",
                    "suspect",
                ):
                    continue
                if spec.coverage_start and entry["partition"] < spec.coverage_start:
                    continue
                collapsed = (
                    previous is not None
                    and previous["rows"] >= spec.drop_check_min_rows
                    and entry["rows"] < previous["rows"] * spec.drop_check_ratio
                )
                if entry.get("quality_state") != "confirmed":
                    state = (
                        "empty"
                        if entry["rows"] == 0
                        else "row_collapse"
                        if collapsed
                        else "checked"
                    )
                    status = "complete" if state == "checked" else "suspect"
                    if entry.get("quality_state") != state or entry["status"] != status:
                        self.mark(key, dict(status=status, quality_state=state))
                previous = entry

    def scan(self, name, start=None, end=None, codes=None):
        """codes 只对「代码_年月」分区（指数日线、权重）生效：只打开这些代码的分区。"""
        spec = ALL_DATASETS.get(name)
        monthly = spec is not None and spec.partition in (
            "index_month",
            "index_month_daily",
        )

        def in_range(entry):
            kind = ALL_DATASETS[name].partition
            part = entry["partition"]
            if kind in ("day", "fut_day"):
                return (start is None or part >= start) and (end is None or part <= end)
            if monthly and "_" in part:
                code, month = part.rsplit("_", 1)
                return (
                    (codes is None or code in codes)
                    and (start is None or month >= start[:6])
                    and (end is None or month <= end[:6])
                )
            return True

        # 字符串的子串匹配和单次迭代器的成员判断沿用 in_range 原语义。
        narrowed = (
            monthly
            and self._snapshot is None
            and isinstance(codes, Collection)
            and not isinstance(codes, str)
        )
        partitions = (
            self._manifest.monthly_candidates(name, codes)
            if narrowed
            else self.entries(name)
        )
        entries = [
            v for v in partitions.values() if v["status"] == "complete" and in_range(v)
        ]
        if not entries and (start is not None or end is not None or codes is not None):
            if narrowed:
                sample = self._manifest.first_complete(name)
            else:
                sample = next(
                    (v for v in partitions.values() if v["status"] == "complete"), None
                )
            if sample:
                return pl.scan_parquet(self.root / sample["file"]).head(0)
        if not entries:
            raise FileNotFoundError(
                f"缺少数据集 {name}；请运行 python -m ashare.data sync --datasets {name}"
            )
        nonempty = [e for e in entries if e["rows"]]
        entries = nonempty or entries[:1]
        return pl.concat(
            [pl.scan_parquet(self.root / e["file"]) for e in entries],
            how="diagonal_relaxed",
        )

    def read(self, name, start=None, end=None):
        return self.scan(name, start, end).collect()

    def _version(self, futures):
        values = {
            k: v["content_hash"]
            for k, v in self.manifest().items()
            if v["status"] == "complete"
            and (v.get("dataset") in FUTURES_DATASETS) == futures
            and v.get("dataset") not in FUND_DATASETS  # 基金与可转债另算版本
        }
        return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()

    @property
    def version(self):
        """股票原始库的内容版本；共用清单里的期货条目不参与，加不加期货都不变。"""
        return self._version(False)

    @property
    def futures_version(self):
        """期货原始库（FUTURES_DATASETS）的内容版本，与股票版本互不影响。"""
        return self._version(True)

    @property
    def fund_version(self):
        """场内基金与可转债原始库（FUND_DATASETS）的内容版本，与股票、期货版本互不影响。"""
        values = {
            k: v["content_hash"]
            for k, v in self.manifest().items()
            if v["status"] == "complete" and v.get("dataset") in FUND_DATASETS
        }
        return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()
