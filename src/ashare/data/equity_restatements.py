"""上年同期重列不是最新报告期余额。逐期找同一张表的旧披露，重列日单独形成事件。"""

from itertools import groupby

import numpy as np
import polars as pl

from .equity_read import KEYS, day
from .equity_sources import REPORT_STREAMS
from .pit import _observations, _ordinal


class Period:
    """对同一档案只投影一个报告期，复用主表的日期、换码、冲突与时点判断。"""

    def __init__(self, archive, period):
        self.archive = archive
        self.bse_aliases = getattr(archive, "bse_aliases", {})
        self.period = period

    def versions(self, name):
        items = self.archive.versions(name).get(self.period)
        return {self.period: items} if items else {}


def _disclosure_windows(archive, source):
    # 仅作分区裁剪，实际可见时间仍逐行计算。避免按年查全部历史宽表。
    if not hasattr(archive, "_report_windows"):
        archive._report_windows = {}
    if source not in archive._report_windows:
        bounds = {}
        for p, versions in archive.versions(source).items():
            for r in versions:
                if not r.rows:
                    continue
                f = pl.scan_parquet(r.path)
                cols = [
                    day(c)
                    for c in ("ann_date", "f_ann_date")
                    if c in f.collect_schema()
                ]
                v = pl.max_horizontal(cols)
                lo, hi = (
                    f.select(v.min().alias("lo"), v.max().alias("hi")).collect().row(0)
                )
                if lo and hi:
                    a, b = bounds.get(p, (lo, hi))
                    bounds[p] = min(a, lo), max(b, hi)
        archive._report_windows[source] = bounds
    return archive._report_windows[source]


def _pairs(f, kind, w):
    """按同一证券、同一期处理。旧值只取严格更早披露，拒绝同日冲突和跨企业类型。"""
    meta = f.select(
        "symbol",
        "visible_after",
        "disclosed_on",
        "kind",
        "revision",
        "entity",
        "applicable",
    )
    # 每个证券按披露时间再按修订序号排序。补采的多年旧重列不产生下载日事件。
    by_ticker = groupby(enumerate(meta.iter_rows()), key=lambda pair: pair[1][0])
    for ticker, group in by_ticker:
        last = None
        same = {}
        for visible, rows in groupby(group, key=lambda pair: pair[1][1]):
            records = list(rows)
            targets = [
                (i, t) for i, t in records if t[3] == kind and t[2] == visible and t[6]
            ]
            if targets and w.before <= visible < w.end:
                i, t = targets[-1]
                previous = tuple(j for j, u in same.values() if u[5] == t[5] and u[6])
                if len(previous) != len(same):
                    previous = ()
                yield (
                    ticker,
                    visible,
                    i,
                    previous,
                    (_ordinal(visible) - _ordinal(last)) if previous else None,
                )
            for i, t in records:
                disclosed = t[2]
                if last is not None and disclosed < last:
                    continue
                if last != disclosed:
                    same = {}
                    last = disclosed
                same[t[3]] = (i, t)


def _one(archive, w, stream, kind, period, cols, specs):
    f = _observations(
        Period(archive, period), (stream, "all"), cols, w.policy, w.end, w.symbols
    )
    if f is None or not f.height:
        return None
    pairs = list(_pairs(f, kind, w))
    if not pairs:
        return None
    symbols, visible, indices, prior, gaps = zip(*pairs, strict=True)
    # 同日有多个原版本时，仅保留所有版本都相同的科目。空值和零不同。
    all_values = f["values"].list.to_array(len(cols)).to_numpy()
    values = all_values[np.asarray(indices)]
    old = np.full_like(values, np.nan)
    has_rows = np.array([len(r) > 0 for r in prior])
    old[has_rows] = all_values[np.asarray([r[0] for r in prior if r], dtype=np.int64)]
    for i, rows in enumerate(prior):
        for r in rows[1:]:
            old[i, old[i] != all_values[r]] = np.nan
    comparable = np.isfinite(old) & np.isfinite(values)
    changed = comparable & (values != old)
    day_index = np.searchsorted(w.dates, np.asarray(visible, dtype="U8"), side="right")
    out = {
        "ts_code": symbols,
        "trade_date": w.dates[day_index],
        "_visible": visible,
        "_period": [period] * len(pairs),
    }
    count = comparable.sum(axis=1)
    extras = {
        "rev_age": np.array(
            [_ordinal(d) - _ordinal(period) for d in visible], dtype=float
        ),
        "rev_gap": np.asarray(gaps, dtype=float),
        "rev_compared": np.where(has_rows, count, np.nan),
        "rev_changed": np.where(count > 0, changed.sum(axis=1), np.nan),
    }
    for s in specs:
        if s.op == "rev_periods":
            continue
        if s.op in extras:
            x = extras[s.op]
        else:
            k = cols.index(s.columns[0])
            x = values[:, k]
            if s.op == "revision_change":
                x = x - old[:, k]
        out[s.name] = x * s.scale
    return pl.DataFrame(out)


def restatements(archive, w, g, specs):
    stream = g.sources[0]
    kind = next(
        k for k, suffix in REPORT_STREAMS[stream][1].items() if suffix == "_restated"
    )
    if not archive.versions(stream + "_restated"):
        raise FileNotFoundError(f"缺少重列报告 {stream}")
    count_all = any(s.op in ("rev_compared", "rev_changed") for s in specs)
    chosen = g.items.values() if count_all else specs
    cols = sorted(
        {s.columns[0] for s in chosen if s.op in ("revised_value", "revision_change")}
    )
    if not cols:
        cols = [next(iter(g.items.values())).columns[0]]
    parts = []
    for period, (lo, hi) in _disclosure_windows(archive, stream + "_restated").items():
        if lo >= w.end or hi < w.before:
            continue
        rows = _one(archive, w, stream, kind, period, cols, specs)
        if rows is not None:
            parts.append(rows)
    if not parts:
        return None
    out = pl.concat(parts)
    for s in specs:
        if s.op == "rev_periods":
            out = out.with_columns(
                pl.col("_period").n_unique().over(KEYS).alias(s.name)
            )
    return out.sort("_period", "_visible").unique(KEYS, keep="last")
