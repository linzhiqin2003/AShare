"""投影扩展档案。日期对齐、修订隔离、换码和上市区间只有一套实现。"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import date, timedelta

import numpy as np
import polars as pl

from .catalog import DATASETS, SYMBOL_ALIASES
from .equity_fields import EQUITY_FIELDS, GROUPS
from .equity_sources import FEEDS
from .research_archive import check_policy

KEYS = ["trade_date", "ts_code"]
ALIASES = {a["old"]: a["new"] for a in SYMBOL_ALIASES}
BSE_PILOT = frozenset(
    "833819.BJ 830799.BJ 831445.BJ 430489.BJ 839167.BJ 834682.BJ".split()
)


@dataclass(frozen=True)
class Window:
    calendar: np.ndarray
    dates: np.ndarray
    symbols: np.ndarray
    listed: np.ndarray
    policy: str = "disclosed"
    bse: dict[str, str] = field(default_factory=dict)

    @property
    def codes(self):
        return ALIASES | self.bse

    def with_codes(self, archive):
        codes = getattr(archive, "bse_aliases", {})
        return replace(self, bse=codes) if codes and self.bse != codes else self

    @property
    def start(self):
        return str(self.dates[0])

    @property
    def end(self):
        return str(self.dates[-1])

    @property
    def before(self):
        pos = self.calendar.searchsorted(self.start)
        # 日历首日前没有可证实的前一交易日，不将更早的历史事件全部堆到首行。
        return str(self.calendar[pos - 1]) if pos else self.start

    def source_start(self, lag):
        return self.before if lag else self.start

    def split(self, step=None):
        # 窗口内可见日不改变全日历。跨年、跨节假日的延迟字段需要前一交易日。
        if not len(self.dates) or not len(self.symbols):
            return
        i = 0
        while i < len(self.dates):
            end = self.dates.searchsorted(self.dates[i][:4] + "1232")
            if step is not None:
                end = min(end, i + step)
            yield Window(
                self.calendar,
                self.dates[i:end],
                self.symbols,
                self.listed[i:end],
                self.policy,
                self.bse,
            )
            i = end

    def scoped(self, days):
        return (date.fromisoformat(self.start) - timedelta(days=days)).strftime(
            "%Y%m%d"
        )


def empty(names):
    return pl.DataFrame(
        schema={
            "trade_date": pl.String,
            "ts_code": pl.String,
            **dict.fromkeys(names, pl.Float64),
        }
    )


def partition_kind(name):
    if name in FEEDS:
        return FEEDS[name].partition
    return DATASETS[name].partition


def revisions(archive, name, w, *, lo=None, hi=None, restrict=True):
    """初次历史导入可以回放。后续快照仅在实际观测以后的区间生效。"""
    check_policy(w.policy)
    versions = archive.versions(name)
    if not versions:
        raise FileNotFoundError(
            f"缺少个股扩展源 {name}，请核对本地归档或下载 cn-fields"
        )
    kind = partition_kind(name)
    hi = hi or w.end
    subset = (
        set(w.symbols.tolist())
        if restrict and kind in ("symbol", "symbol_year")
        else None
    )
    for part, items in versions.items():
        if kind in (
            "day",
            "month",
            "calendar",
            "period",
            "symbol_year",
            "basket_year",
            "week_close",
            "month_close",
        ):
            size = {"month": 6, "calendar": 6, "symbol_year": 4, "basket_year": 4}.get(
                kind, 8
            )
            if part[:size] > hi[:size] or lo and part[:size] < lo[:size]:
                continue
        if subset is not None:
            code = part.split("_", 1)[-1]
            if w.bse.get(code, ALIASES.get(code, code)) not in subset:
                continue
        for idx, rev in enumerate(items):
            if not rev.rows:
                continue
            observed = idx > 0 or w.policy == "observed"
            if observed and (not rev.day or rev.day > w.end):
                continue
            until = items[idx + 1].day if idx + 1 < len(items) else None
            if until is not None and until < w.start:
                continue
            yield rev, (rev.day if observed else None), until


def read_many(records, columns):
    """每个文件仅做必要列投影，兼容整列为空、整数或浮点的不同物理类型。"""
    parts = []
    columns = list(dict.fromkeys(columns))
    for rev, lower, upper in records:
        part = pl.read_parquet(rev.path, columns=columns)
        parts.append(
            part.with_columns(
                pl.lit(lower, dtype=pl.String).alias("_from"),
                pl.lit(upper, dtype=pl.String).alias("_until"),
            )
        )
    if not parts:
        return None
    if len(parts) == 1:
        return parts[0]
    return pl.concat(parts, how="vertical_relaxed", rechunk=False)


def raw(archive, name, w, columns, *, lo=None, hi=None, restrict=True):
    return read_many(
        revisions(archive, name, w, lo=lo, hi=hi, restrict=restrict), columns
    )


def chunks(items, limit=64):
    values = []
    for x in items:
        values.append(x)
        if len(values) == limit:
            yield values
            values = []
    if values:
        yield values


def day(value):
    raw = pl.col(value) if isinstance(value, str) else value
    raw = raw.cast(pl.String).str.strip_chars()
    parsed = raw.str.strptime(pl.Date, "%Y%m%d", strict=False).dt.strftime("%Y%m%d")
    return pl.when(raw == parsed).then(parsed)


def timestamp_day(value):
    expr = pl.col(value).cast(pl.String).str.strip_chars()
    return day(
        expr.str.extract(r"^(\d{4}-?\d{2}-?\d{2})(?:[ T]|$)", 1).str.replace_all(
            "-", ""
        )
    )


def valid_revisions(lag):
    now = pl.col("trade_date")
    lower, upper = pl.col("_from"), pl.col("_until")
    return (lower.is_null() | ((lower < now) if lag else (lower <= now))) & (
        upper.is_null() | ((upper >= now) if lag else (upper > now))
    )


def aliases(f, code="ts_code", *, by="trade_date", identity=(), bse=None):
    # 同日两种代码均存在时，只接纳接缝约定的那一套，不重复加总事件。
    if not f.height:
        return f
    bse = bse or {}
    mapping = ALIASES | bse
    k = pl.col(code)
    special = k.is_in(list(mapping) + list(mapping.values())).fill_null(False)
    if not f.select(special.any()).item():
        return f
    other = f.filter(~special)
    part = f.filter(special)
    preferred = pl.lit(False)
    for a in SYMBOL_ALIASES:
        preferred = (
            preferred
            | ((k == a["old"]) & (pl.col(by) < a["switch"]))
            | ((k == a["new"]) & (pl.col(by) >= a["switch"]))
        )
    if bse:
        # 六只试点 2025-05-06 换号，余下标的 2025-10-09 统一换号。
        pilot = {old: new for old, new in bse.items() if old in BSE_PILOT}
        trial = k.is_in([*pilot, *pilot.values()])
        switched = pl.col(by) >= pl.when(trial).then(pl.lit("20250506")).otherwise(
            pl.lit("20251009")
        )
        preferred |= (k.is_in(list(bse)) & ~switched) | (
            k.is_in(list(bse.values())) & switched
        )
    part = part.with_columns(
        preferred.cast(pl.Int8).alias("_preference"), k.replace(mapping).alias(code)
    )
    part = part.filter(
        pl.col("_preference") == pl.col("_preference").max().over([code, by, *identity])
    ).drop("_preference")
    return pl.concat([other, part], how="vertical")


def effective(f, w, origin, lag, *, ticker="ts_code", identity=(), map_codes=True):
    """把原始日期映射到可见交易日。次日指全市场下一交易日。"""
    src = pl.col(ticker) if isinstance(ticker, str) else ticker
    f = f.with_columns(origin.alias("_origin"), src.cast(pl.String).alias("ts_code"))
    f = f.filter(
        pl.col("_origin").is_between(pl.lit(w.source_start(lag)), pl.lit(w.end))
        & pl.col("ts_code").is_not_null()
    )
    if "trade_date" in f.columns:
        f = f.drop("trade_date")
    if lag:
        days = pl.DataFrame({"trade_date": w.dates}).set_sorted("trade_date")
        # 仅在不同归属日上做日历查找，保留原始记录顺序。
        mapping = (
            f.select("_origin")
            .unique()
            .sort("_origin")
            .join_asof(
                days,
                left_on="_origin",
                right_on="trade_date",
                strategy="forward",
                allow_exact_matches=False,
                coalesce=False,
            )
        )
        f = f.join(mapping, on="_origin", how="left").filter(
            pl.col("trade_date").is_not_null()
        )
    else:
        f = f.with_columns(pl.col("_origin").alias("trade_date")).filter(
            pl.col("trade_date").is_in(w.dates.tolist())
        )
    f = f.filter(valid_revisions(lag))
    if map_codes:
        f = aliases(f, by="_origin", identity=identity, bse=w.bse)
        f = f.filter(pl.col("ts_code").is_in(w.symbols.tolist()))
    return f


def coordinates(f, w):
    # 非全市场、打乱列顺序的投影也能复用。行和列位置只来自读者实际请求的轴。
    if not f.height or not len(w.dates) or not len(w.symbols):
        return f.head(0), np.empty(0, dtype=int), np.empty(0, dtype=int)
    days = pl.DataFrame(
        {"trade_date": w.dates, "_r": np.arange(len(w.dates), dtype=np.int32)}
    )
    codes = pl.DataFrame(
        {"ts_code": w.symbols, "_c": np.arange(len(w.symbols), dtype=np.int32)}
    )
    f = f.join(days, on="trade_date").join(codes, on="ts_code")
    r = f["_r"].to_numpy()
    c = f["_c"].to_numpy()
    good = w.listed[r, c]
    f = f.drop("_r", "_c")
    if not good.all():
        f = f.filter(pl.Series(good))
        r, c = r[good], c[good]
    return f, r, c


def normalized(f, names, w, *, check=True):
    if f is None or not f.height:
        return empty(names)
    # 仅发布已登记的数值，原文、机构名称及其他审计列禁止透传。
    f = f.select(*KEYS, *[pl.col(k).cast(pl.Float64).alias(k) for k in names])
    f = f.with_columns(
        pl.when(pl.col(k).is_finite()).then(pl.col(k)).alias(k) for k in names
    )
    f = f.filter(pl.any_horizontal(pl.col(k).is_not_null() for k in names))
    f, _, _ = coordinates(f, w)
    if check and f.select(pl.struct(KEYS).is_duplicated().any()).item():
        raise ValueError(f"{names[0]} 出现重复证券日，拒绝以末条覆盖")
    return f.sort(KEYS)


def data_block(archive, w, group, names):
    """单个已对齐的交易日大块。发布和原库回放均经此处。"""
    from .equity_ops import daily

    if not names or not len(w.dates) or not len(w.symbols):
        return empty(names)
    w = w.with_codes(archive)
    specs = [group.items[k] for k in names]
    if group.process in ("direct", "roster", "seats"):
        f = daily(archive, w, group, specs)
    elif group.process in ("chips", "provider", "basket", "intraday"):
        from .equity_heavy import large

        f = large(archive, w, group, specs)
    elif group.process == "restatement":
        from .equity_restatements import restatements

        f = restatements(archive, w, group, specs)
    elif group.process in (
        "sector",
        "industry",
        "issuer",
        "member",
        "profile",
        "leader",
    ):
        from .equity_groups import contextual

        f = contextual(archive, w, group, specs)
    else:
        from .equity_events import events

        f = events(archive, w, group, specs)
    return normalized(f, names, w)


class EquityMatrix:
    """只展开被取用的列。单次跨多年调用的额外常驻内存不随登记项数增长。"""

    def __init__(self, archive, published, panel, calendar, names, policy):
        self.archive = archive
        self.published = published
        self.w = Window(
            calendar, panel.dates, panel.symbols, panel["is_listed"], policy
        )
        self.keys = frozenset(names)

    def __getitem__(self, name):
        g = GROUPS[EQUITY_FIELDS[name].group]
        cache = (
            getattr(self.published, "cache", None)
            if self.published is not None
            else None
        )
        if (
            self.published is not None
            and cache is not None
            and len(self.w.dates)
            and len(self.w.symbols)
        ):
            self.published.require()
            if self.published.meta["format"] == "ashare.stock_fields/2":
                years = sorted({str(d)[:4] for d in self.w.dates})
                for year in years:
                    if year in self.published._available_years:
                        self.published.file(f"equity/{g.key}/{year}.parquet")
                cached = cache.get(name, self.w.dates, self.w.symbols)
                if cached is not None:
                    return cached
        out = np.full(self.w.listed.shape, np.nan, dtype=np.float64)
        start = 0
        for w in self.w.split():
            if self.published is not None:
                frame = self.published.equity(g, w, [name])
            else:
                frame = data_block(self.archive, w, g, [name])
            frame, r, c = coordinates(frame, w)
            if len(r):
                out[start + r, c] = frame[name].to_numpy()
            start += len(w.dates)
        out.flags.writeable = False
        if (
            self.published is not None
            and cache is not None
            and len(self.w.dates)
            and len(self.w.symbols)
        ):
            cache.put(name, self.w.dates, self.w.symbols, out)
        return out
