"""研究库和旧财报库的只读快照。版本既标识数值，也标识观测顺序。"""

import hashlib
import json
import re
import sqlite3
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, timezone
from functools import cached_property
from pathlib import Path

import polars as pl

from ashare.paths import DataLocationError

from .catalog import EQUITY_DATASETS, VERSIONED_DATASETS
from .equity_sources import LOCAL_DOCS
from .research_sync import research_root
from .store import Store

SHANGHAI = timezone(timedelta(hours=8))
POLICIES = ("disclosed", "observed")


def check_policy(policy):
    if policy not in POLICIES:
        raise ValueError(f"policy 必须是 {POLICIES} 之一")


def timestamp(value):
    """旧清单若只有日期，按北京时间该日处理；无时间戳不推测。"""
    try:
        stamp = datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=SHANGHAI)
    return stamp.astimezone(UTC)


@dataclass(frozen=True)
class Revision:
    partition: str
    path: Path
    digest: str
    seen: datetime | None
    rows: int
    file_hash: str

    @property
    def day(self):
        return self.seen.astimezone(SHANGHAI).strftime("%Y%m%d") if self.seen else None


class ResearchArchive:
    """两个清单均在 Data 打开时固定，后续增量不会被同一句柄看到。"""

    def __init__(self, primary, symbols=()):
        self.primary = primary
        self._symbols = frozenset(symbols)
        self._error = None
        try:
            self._extra = Store.open_reader(research_root(primary.data_root), "cn")
        except (DataLocationError, OSError, sqlite3.Error, json.JSONDecodeError) as exc:
            # 旧行情仍可用。扩展查询必须明确失败，不能改用另一份目录或不完整的历史。
            self._error = str(exc)
        self._sources = {}

    @cached_property
    def bse_aliases(self):
        """只合并底板确实仅保留新号的证券，不以号码相似性推断关系。"""
        seq = self.versions("bse_mapping").get("all")
        if not seq or not seq[-1].rows:
            return {}
        rows = pl.read_parquet(seq[-1].path, columns=["o_code", "n_code"])
        pairs = dict(rows.iter_rows())
        if (
            len(pairs) != rows.height
            or len(set(pairs.values())) != rows.height
            or pairs.keys() & set(pairs.values())
        ):
            raise ValueError("北交所换码需一一对应，不能循环或串联")
        if any(
            not re.fullmatch(r"[0-9]{6}\.BJ", a or "")
            or not re.fullmatch(r"920[0-9]{3}\.BJ", b or "")
            for a, b in pairs.items()
        ):
            raise ValueError("北交所换码表存在非法代码")
        return {
            a: b
            for a, b in pairs.items()
            if b in self._symbols and a not in self._symbols
        }

    @property
    def has_local_sources(self):
        # 失联的研究库不能静默切到下载版，保留原有故障提示。
        return self._error is not None or self._extra.manifest_path.exists()

    @property
    def extra(self):
        if self._error is not None:
            raise RuntimeError(
                f"无法固定研究数据快照，请检查研究库后重新打开。{self._error}"
            )
        return self._extra

    def versions(self, name):
        if name not in VERSIONED_DATASETS and name not in LOCAL_DOCS:
            raise KeyError(name)
        if name in self._sources:
            return self._sources[name]
        groups = defaultdict(list)
        stores = (
            (self.primary,)
            if name in LOCAL_DOCS
            else (self.extra,)
            if name in EQUITY_DATASETS
            else (self.primary, self.extra)
        )
        for store in stores:
            for entry in store.entries(name).values():
                if entry.get("status") != "complete":
                    continue
                part = entry["partition"]
                for rev in (*entry.get("revisions", ()), entry):
                    seen = timestamp(rev.get("first_seen_at", rev.get("fetched_at")))
                    groups[part].append(
                        Revision(
                            part,
                            store.root / rev["file"],
                            rev["content_hash"],
                            seen,
                            rev["rows"],
                            rev["file_hash"],
                        )
                    )
        # 旧库与研究库可能保存相同快照。保留时间最早的一份，A→B→A 三段不能折叠。
        ordered = {}
        for part, rows in sorted(groups.items()):
            seq = []
            for row in sorted(
                rows, key=lambda x: x.seen or datetime.min.replace(tzinfo=UTC)
            ):
                if not seq or seq[-1].digest != row.digest:
                    seq.append(row)
            ordered[part] = tuple(seq)
        self._sources[name] = ordered
        return ordered

    @cached_property
    def fingerprint(self):
        h = hashlib.sha256()
        for module in (
            "catalog",
            "aliases",
            "research_archive",
            "pit/matrix",
            "pit_fields",
            "financial_terms",
            "field_audit",
            "field_context",
            "field_price_audit",
            "equity_sources",
            "equity_fields",
            "equity_day_terms",
            "equity_group_terms",
            "equity_factor_terms",
            "equity_event_terms",
            "equity_read",
            "equity_ops",
            "equity_heavy",
            "equity_minutes",
            "equity_minute_terms",
            "equity_events",
            "equity_restatements",
            "equity_groups",
            "wide_terms",
            "moneyflow",
            "reader",
            "sync",
        ):
            h.update((Path(__file__).parent / (module + ".py")).read_bytes())
        for name in sorted(VERSIONED_DATASETS.union(LOCAL_DOCS)):
            pinned = name in self._sources
            for part, versions in self.versions(name).items():
                for row in versions:
                    h.update(
                        json.dumps(
                            [name, part, row.digest, str(row.seen), row.rows]
                        ).encode()
                    )
            if not pinned:
                self._sources.pop(name, None)
        return h.hexdigest()

    def version(self, base, policy, max_age, custom):
        payload = [base, self.fingerprint, policy, max_age, custom]
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, allow_nan=False).encode()
        ).hexdigest()
