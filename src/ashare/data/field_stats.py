"""逐年股票日覆盖统计。对财报使用区间交集，和逐格读出的有效日完全同口径。"""

from dataclasses import asdict, dataclass

import numpy as np
import polars as pl

from .equity_read import Window, coordinates
from .research_verify import MEMBERS, _members


@dataclass
class Summary:
    count: int = 0
    top: int = 0
    recent: int = 0
    zeros: int = 0
    extreme: int = 0
    first: str | None = None
    last: str | None = None
    low: float | None = None
    high: float | None = None
    days: int = 0
    ge20: int = 0
    ge100: int = 0
    widest: int = 0
    varying_days: int = 0
    varying20: int = 0
    varying100: int = 0
    recent20: int = 0

    def by_day(self, counts, different, recent):
        if int(counts.sum()) != self.count or (counts < 0).any():
            raise ValueError("逐日截面宽度与分年度观测总数不一致")
        self.days = int(np.count_nonzero(counts))
        self.ge20 = int(np.count_nonzero(counts >= 20))
        self.ge100 = int(np.count_nonzero(counts >= 100))
        self.widest = int(counts.max(initial=0))
        self.varying_days = int(np.count_nonzero(different))
        self.varying20 = int(np.count_nonzero(different & (counts >= 20)))
        self.varying100 = int(np.count_nonzero(different & (counts >= 100)))
        self.recent20 = int(np.count_nonzero(different & (counts >= 20) & recent))

    def record(self):
        if hasattr(self, "_daily"):
            self.by_day(self._daily, self._minimum < self._maximum, self._recent_mask)
        return asdict(self)

    def merge(self, other):
        if other.count:
            if not self.count:
                self.first, self.last = other.first, other.last
                self.low, self.high = other.low, other.high
            else:
                self.first = min(self.first, other.first)
                self.last = max(self.last, other.last)
                self.low = min(self.low, other.low)
                self.high = max(self.high, other.high)
            self.count += other.count
            self.top += other.top
            self.recent += other.recent
            self.zeros += other.zeros
            self.extreme += other.extreme
            self.days += other.days
            self.ge20 += other.ge20
            self.ge100 += other.ge100
            self.widest = max(self.widest, other.widest)
            self.varying_days += other.varying_days
            self.varying20 += other.varying20
            self.varying100 += other.varying100
            self.recent20 += other.recent20
        return self

    def add(self, values, dates, pos, top, recent):
        finite = np.isfinite(values)
        n = np.count_nonzero(finite)
        if not n:
            return
        if n != len(values):
            values = values[finite]
            pos, top, recent = pos[finite], top[finite], recent[finite]
        if not hasattr(self, "_daily"):
            self._daily = np.zeros(len(dates), dtype=np.int64)
            self._minimum = np.full(len(dates), np.inf)
            self._maximum = np.full(len(dates), -np.inf)
            self._recent_mask = np.zeros(len(dates), dtype=bool)
        self._daily += np.bincount(pos, minlength=len(dates))
        np.minimum.at(self._minimum, pos, values)
        np.maximum.at(self._maximum, pos, values)
        self._recent_mask[pos[recent]] = True
        self.merge(
            Summary(
                int(n),
                int(np.count_nonzero(top)),
                int(np.count_nonzero(recent)),
                int(np.count_nonzero(values == 0)),
                int(np.count_nonzero(np.abs(values) > 1e20)),
                str(dates[pos.min()]),
                str(dates[pos.max()]),
                float(values.min()),
                float(values.max()),
            )
        )


class Sample:
    """统一按当日上市范围计数，停牌股票日保留。另列历史成分股，不用最新成分回填。"""

    def __init__(self, data):
        p = data.panel(["is_listed", *MEMBERS], include_actions=False)
        self.base = p
        self.w = Window(p.dates, p.dates, p.symbols, p["is_listed"])
        self.windows = {w.start[:4]: w for w in self.w.split()}
        self.top = _members(p)
        self.recent_start = max(0, len(p.dates) - 252)
        self.limits = {}
        self.domains = {}
        start = 0
        for year, w in self.windows.items():
            end = start + len(w.dates)
            self.limits[year] = (start, end)
            self.domains[year] = dict(
                count=int(w.listed.sum()),
                top=int(self.top[start:end].sum()),
                recent=int(self.w.listed[max(self.recent_start, start) : end].sum()),
            )
            start = end

    def table(self, year, names):
        return {k: Summary() for k in names}

    def dense(self, year, stats, arrays):
        w = self.windows[year]
        start, end = self.limits[year]
        r, c = np.nonzero(w.listed)
        top = self.top[r + start, c]
        recent = r + start >= self.recent_start
        for k in stats:
            a = arrays[k]
            if len(a) == len(self.w.dates):
                a = a[start:end]
            stats[k].add(a[r, c], w.dates, r, top, recent)

    def frame(self, year, stats, frame, seen):
        if not len(frame):
            return
        w = self.windows[year]
        f, r, c = coordinates(frame, w)
        if (
            len(f) != len(frame)
            or seen[r, c].any()
            or f.select(pl.struct("trade_date", "ts_code").is_duplicated().any()).item()
        ):
            raise ValueError("扩展字段存在越界、未上市或重复证券日")
        seen[r, c] = True
        first = self.limits[year][0]
        top = self.top[first + r, c]
        recent = r + first >= self.recent_start
        for k in stats:
            stats[k].add(f[k].to_numpy(), w.dates, r, top, recent)

    @staticmethod
    def records(by_year):
        return {
            year: {k: summary.record() for k, summary in stats.items()}
            for year, stats in by_year.items()
        }


def _varying_intervals(left, right, values, n):
    """用区间树求逐日最小、最大值。精确区分相邻浮点数，避免把稀疏财报展开成三维数组。"""
    size = 1 << (int(n) - 1).bit_length()
    low = np.full(2 * size, np.inf)
    high = np.full(2 * size, -np.inf)
    lo, hi = left + size, right + size
    while len(lo):
        for indices, mask in ((lo, lo % 2 == 1), (hi - 1, hi % 2 == 1)):
            idx = indices[mask]
            val = values[mask]
            np.minimum.at(low, idx, val)
            np.maximum.at(high, idx, val)
        lo, hi = (lo + 1) // 2, hi // 2
        keep = lo < hi
        lo, hi, values = lo[keep], hi[keep], values[keep]
    start = 1
    while start < size:
        parent = slice(start, 2 * start)
        child = slice(2 * start, 4 * start)
        low[child] = np.minimum(low[child], np.repeat(low[parent], 2))
        high[child] = np.maximum(high[child], np.repeat(high[parent], 2))
        start *= 2
    return low[size : size + n] < high[size : size + n]


class Intervals:
    """单流的有效区间。用上市掩码后的稀疏索引确定分段，并按同组报告的到期日裁剪。"""

    def __init__(self, matrix, sample, age):
        ind = matrix.index
        # 一列一只股票。停牌不切段，未上市、报告更新、过期均切段。
        change = ind[:-1] != ind[1:]
        valid = ind != 0
        edge = valid.copy()
        edge[1:] &= change
        col, start = np.nonzero(edge.T)
        valid[:-1] &= change
        last_col, last = np.nonzero(valid.T)
        if not np.array_equal(col, last_col) or np.any(last < start):
            raise ValueError("稀疏财报区间不配对")
        row = ind[start, col]
        anchor = matrix.anchors[row, age]
        end = last + 1
        if matrix.max_age_days is not None:
            start = np.maximum(start, np.searchsorted(matrix.days, anchor))
            end = np.minimum(
                end,
                np.searchsorted(
                    matrix.days, anchor + matrix.max_age_days, side="right"
                ),
            )
        ok = start < end
        self.rows = row[ok]
        self.start, self.stop, self.col = start[ok], end[ok], col[ok]
        self.sample = sample
        self.ranges = {}
        # 各年最多 366 天，前缀和仅用于该年的立刻查询。
        for year, (a, b) in sample.limits.items():
            i = np.flatnonzero((self.start < b) & (self.stop > a))
            if not len(i):
                continue
            p = np.maximum(self.start[i], a)
            q = np.minimum(self.stop[i], b)
            c = self.col[i]
            prefix = np.zeros((b - a + 1, len(ind[0])), dtype=np.int16)
            np.cumsum(sample.top[a:b], axis=0, out=prefix[1:])
            top = prefix[q - a, c] - prefix[p - a, c]
            recent = np.maximum(0, q - np.maximum(p, sample.recent_start))
            self.ranges[year] = (i, p, q, top, recent)

    def materialize(self, name, column, by_year):
        values = column[self.rows]
        valid = np.isfinite(values)
        dates, symbols = self.sample.w.dates, self.sample.w.symbols
        for year, (ix, p, q, top, recent) in self.ranges.items():
            ok = valid[ix]
            if not np.any(ok):
                continue
            v = values[ix[ok]]
            start, stop = p[ok], q[ok]
            length = stop - start
            by_year[year][name] = Summary(
                int(length.sum()),
                int(top[ok].sum()),
                int(recent[ok].sum()),
                int(length[v == 0].sum()),
                int(length[np.abs(v) > 1e20].sum()),
                str(dates[start.min()]),
                str(dates[stop.max() - 1]),
                float(v.min()),
                float(v.max()),
            )
            a, b = self.sample.limits[year]
            additions = np.bincount(start - a, minlength=b - a + 1)
            removals = np.bincount(stop - a, minlength=b - a + 1)
            by_year[year][name].by_day(
                np.cumsum(additions - removals)[:-1],
                _varying_intervals(start - a, stop - a, v, b - a),
                np.arange(a, b) >= self.sample.recent_start,
            )
        # 合并同值连续区间，不能跨缺口、跨证券或穿过空值。
        start, stop = self.start[valid], self.stop[valid]
        c, v = self.col[valid], values[valid]
        same = (c[1:] == c[:-1]) & (start[1:] == stop[:-1]) & (v[1:] == v[:-1])
        first, last = np.ones(len(c), bool), np.ones(len(c), bool)
        first[1:] = ~same
        last[:-1] = ~same
        return pl.DataFrame(
            {
                "ts_code": symbols[c[first]],
                "first_date": dates[start[first]],
                "last_date": dates[stop[last] - 1],
                "value": v[first],
            },
            schema={
                "ts_code": pl.String,
                "first_date": pl.String,
                "last_date": pl.String,
                "value": pl.Float64,
            },
        )
