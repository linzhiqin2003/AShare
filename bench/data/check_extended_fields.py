"""独立复核第二版股票包。只读清单、基础面板和实际发布文件，不使用导出端的覆盖统计。"""

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

import ashare.data as ad
from ashare.data.catalog import DATASETS, FIELDS
from ashare.data.equity_fields import GROUPS
from ashare.data.moneyflow import FLOW_HELP
from ashare.data.pit_fields import ALL_PIT, ALL_SPECS
from ashare.data.stock_fields import EXTENDED, read_pointer, validate_release
from ashare.paths import dataset_dir


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _positions(column, axis):
    pos = pc.index_in(column, value_set=pa.array(axis, type=column.type))
    _require(not pos.null_count, "日期或证券不在面板轴上")
    return pos.to_numpy(zero_copy_only=False)


def _ratio(n, d):
    return round(n / d, 10) if d else None


class Grid:
    """从独立的 cn-panel 重新得到在市和指数成员分母。"""

    def __init__(self, data, *, populations=False):
        members = ["member_csi300", "member_csi500", "member_csi1000"]
        p = data.panel(["is_listed", *members], include_actions=False)
        self.data = data
        self.references = {}
        self.listed = p["is_listed"]
        self.top = self.listed & (p[members[0]] | p[members[1]] | p[members[2]])
        self.symbols = p.symbols.tolist()
        self.dates = p.dates.tolist()
        self.population = None
        self.by_market = {}
        if populations:
            markets = ["SH", "SZ", "BJ"]
            self.population = np.array(
                [
                    markets.index(symbol[-2:]) + 3 * int(not active)
                    for symbol, active in zip(
                        self.symbols, self.listed[-1], strict=True
                    )
                ],
                dtype=np.int32,
            )
        self.recent = max(0, len(self.dates) - 252)
        self.years = {}
        for i, d in enumerate(self.dates):
            self.years.setdefault(d[:4], [i, 0])[1] = i + 1
        self.count = self.last = self.train = 0
        self.totals = {}
        for y, (a, b) in self.years.items():
            num, top = int(self.listed[a:b].sum()), int(self.top[a:b].sum())
            self.count += num
            self.last += int(self.listed[max(a, self.recent) : b].sum())
            if "2016" <= y <= "2024":
                self.train += top
            self.totals[y] = (num, top)
            if populations:
                self.by_market[y] = [
                    int(self.listed[a:b, self.population == index].sum())
                    for index in range(6)
                ]

    def _prefix(self):
        if not hasattr(self, "listed_prefix"):
            dtype = np.int16 if len(self.dates) < 32_767 else np.int32
            self.listed_prefix, self.top_prefix = [
                np.zeros((len(self.dates) + 1, len(self.symbols)), dtype=dtype)
                for _ in range(2)
            ]
            np.cumsum(self.listed, axis=0, out=self.listed_prefix[1:])
            np.cumsum(self.top, axis=0, out=self.top_prefix[1:])
        return self.listed_prefix, self.top_prefix

    def fiscal(self, path):
        t = pq.read_table(path, use_threads=False)
        _require(
            t.column_names == ["ts_code", "first_date", "last_date", "value"],
            f"{path.name} 列名异常",
        )
        if not len(t):
            return {y: Measures(self, y) for y in self.years}
        a, b = (_positions(t[k], self.dates) for k in ("first_date", "last_date"))
        c = _positions(t["ts_code"], self.symbols)
        b = b + 1
        v = t["value"].to_numpy()
        _require((b > a).all() and np.isfinite(v).all(), f"{path.name} 值或区间异常")
        if (c[1:] < c[:-1]).any() or ((c[1:] == c[:-1]) & (a[1:] < a[:-1])).any():
            ix = np.lexsort((a, c))
            a, b, c, v = a[ix], b[ix], c[ix], v[ix]
        _require(
            not ((c[1:] == c[:-1]) & (a[1:] < b[:-1])).any(), f"{path.name} 有重叠区间"
        )
        listed, top = self._prefix()
        _require(
            np.array_equal(listed[b, c] - listed[a, c], b - a),
            f"{path.name} 存在未上市区间",
        )
        out = {}
        for y, (left, right) in self.years.items():
            m = out[y] = Measures(self, y)
            hit = (b > left) & (a < right)
            if not hit.any():
                continue
            lo = a[hit].clip(min=left)
            hi = b[hit].clip(max=right)
            col = c[hit]
            inc = np.zeros(right - left + 1, np.int64)
            np.add.at(inc, lo - left, 1)
            np.add.at(inc, hi - left, -1)
            m.daily[:] = np.cumsum(inc)[:-1]
            m.top = int((top[hi, col] - top[lo, col]).sum())
            m.recent = int((hi - lo.clip(min=self.recent)).clip(min=0).sum())
            length = hi - lo
            if self.population is not None:
                m.population += np.bincount(
                    self.population[col], weights=length, minlength=6
                ).astype(np.int64)
            vals = v[hit]
            # 独立计算。将等值映射为同一整数，n*平方和与和的平方相等当且仅当全相同。
            _, labels = np.unique(vals, return_inverse=True)
            labels = labels.reshape(-1).astype(np.int64, copy=False)
            if int(labels.max()) * int(m.daily.max()) > 3_037_000_499:
                raise OverflowError("截面等值核查超出安全整数范围")

            def moments(weights, size=right - left, a=lo - left, b=hi - left):
                diff = np.zeros(size + 1, np.int64)
                np.add.at(diff, a, weights)
                np.add.at(diff, b, -weights)
                return np.cumsum(diff[:-1])

            total = moments(labels)
            m.interval_vary = m.daily * moments(labels * labels) > total * total
            m.zeros = int(length[vals == 0].sum())
            m.extreme = int(length[np.abs(vals) > 1e20].sum())
            m.low = float(vals.min())
            m.high = float(vals.max())
        return out

    def daily(self, path, y, names, *, batch_size=65536):
        left, right = self.years[y]
        # 分时、成品因子有数百列。控制每批转换到 Arrow 的浮点值数，而非一次读整年。
        batch_size = min(batch_size, max(1, 4_194_304 // len(names)))
        out = {k: Measures(self, y) for k in names}
        seen = np.zeros((right - left) * len(self.symbols), bool)
        signals = {}
        external = {self.references[k] for k in names if k in self.references} - set(
            names
        )
        if external:
            _require(
                path.parent.name in {"minute_1_am", "minute_1_pm", "minute_1_post"},
                "非一分钟切片跨组引用核对列",
            )
            ref = pq.read_table(
                path.parent.parent / "minute_1" / path.name,
                columns=["ts_code", "trade_date", *sorted(external)],
                use_threads=False,
            )
            ix = (
                _positions(ref["trade_date"], self.dates[left:right]),
                _positions(ref["ts_code"], self.symbols),
            )
            for k in external:
                signals[k] = np.full((right - left, len(self.symbols)), np.nan)
                signals[k][ix] = ref[k].to_numpy(zero_copy_only=False)
        with pq.ParquetFile(path) as f:
            keys = f.schema_arrow.names
            _require(
                len(keys) == len(names) + 2
                and set(keys) == {"ts_code", "trade_date", *names},
                f"{path} 列集合异常",
            )
            for chunk in f.iter_batches(batch_size=batch_size, use_threads=False):
                d = _positions(chunk["trade_date"], self.dates[left:right])
                c = _positions(chunk["ts_code"], self.symbols)
                code = d * len(self.symbols) + c
                _require(
                    not seen[code].any() and len(np.unique(code)) == len(code),
                    f"{path} 有重复证券日",
                )
                seen[code] = True
                _require(self.listed[left + d, c].all(), f"{path} 有未上市证券日")
                top = self.top[left + d, c]
                recent = left + d >= self.recent
                population = self.population[c] if self.population is not None else None
                checks = {k: v[d, c] for k, v in signals.items()}
                for k, m in out.items():
                    raw = chunk[k].to_numpy(zero_copy_only=False)
                    m.add(
                        raw,
                        d,
                        top,
                        recent,
                        population,
                    )
                    if k in self.references:
                        key = self.references[k]
                        if key not in checks:
                            checks[key] = chunk[key].to_numpy(zero_copy_only=False)
                        volume = _volume(k)
                        v = (
                            chunk[volume].to_numpy(zero_copy_only=False)
                            if volume
                            else None
                        )
                        m.check(raw, checks[key], v, top, recent)
        return out

    def base(self, names):
        out = {k: {} for k in names}
        for y, (a, b) in self.years.items():
            panel = self.data.panel(
                list(names),
                start=self.dates[a],
                end=self.dates[b - 1],
                include_actions=False,
            )
            _require(
                panel.symbols.tolist() == self.symbols
                and panel.dates.tolist() == self.dates[a:b],
                f"基础面板 {y} 坐标不符",
            )
            r, c = np.where(self.listed[a:b])
            top = self.top[a + r, c]
            recent = a + r >= self.recent
            for k in names:
                m = out[k][y] = Measures(self, y)
                m.add(
                    panel[k][r, c],
                    r,
                    top,
                    recent,
                    self.population[c] if self.population is not None else None,
                )
            del panel
        return out


class Measures:
    def __init__(self, grid, year):
        self.offset, b = grid.years[year]
        self.dates = grid.dates
        self.daily = np.zeros(b - self.offset, np.int64)
        self.minima = np.full(len(self.daily), np.inf)
        self.maxima = np.full(len(self.daily), -np.inf)
        self.interval_vary = None
        self.recent_start = grid.recent
        self.top = self.recent = self.zeros = self.extreme = 0
        self.low = self.high = None
        self.population = np.zeros(6, dtype=np.int64)
        self.checked = np.zeros((3, 4), dtype=np.int64)

    def check(self, raw, signal, volume, top, recent):
        """直接按有值、核对结果与同刻量逐项求交，不用组的整体通过率推算。"""
        valid = np.isfinite(raw)
        passed = valid & (signal == 1)
        criteria = [valid & np.isnan(signal), valid & (signal == 0), passed]
        if volume is not None:
            criteria.append(passed & (volume > 0))
        for j, x in enumerate(criteria):
            self.checked[0, j] += np.count_nonzero(x)
            self.checked[1, j] += np.count_nonzero(top & x)
            self.checked[2, j] += np.count_nonzero(recent & x)

    def add(self, vals, d, top, recent, population=None):
        _require(not np.isinf(vals).any(), "出现无穷值")
        valid = ~np.isnan(vals)
        if not valid.any():
            return
        if population is not None:
            self.population += np.bincount(population[valid], minlength=6)
        self.daily += np.bincount(d[valid], minlength=len(self.daily))
        np.minimum.at(self.minima, d[valid], vals[valid])
        np.maximum.at(self.maxima, d[valid], vals[valid])
        self.top += int((top & valid).sum())
        self.recent += int((recent & valid).sum())
        self.zeros += int((vals == 0).sum())
        self.extreme += int((np.abs(vals) > 1e20).sum())
        lo, hi = float(np.nanmin(vals)), float(np.nanmax(vals))
        self.low = lo if self.low is None else min(self.low, lo)
        self.high = hi if self.high is None else max(self.high, hi)

    def record(self):
        days = np.flatnonzero(self.daily)
        diff = (
            self.minima < self.maxima
            if self.interval_vary is None
            else self.interval_vary
        )
        recent = np.arange(len(self.daily)) + self.offset >= self.recent_start
        return dict(
            count=int(self.daily.sum()),
            top=self.top,
            recent=self.recent,
            zeros=self.zeros,
            extreme=self.extreme,
            low=self.low,
            high=self.high,
            first=self.dates[self.offset + days[0]] if len(days) else None,
            last=self.dates[self.offset + days[-1]] if len(days) else None,
            days=len(days),
            ge20=int((self.daily >= 20).sum()),
            ge100=int((self.daily >= 100).sum()),
            widest=int(self.daily.max()),
            varying_days=int(diff.sum()),
            varying20=int((diff & (self.daily >= 20)).sum()),
            varying100=int((diff & (self.daily >= 100)).sum()),
            recent20=int((recent & diff & (self.daily >= 20)).sum()),
        )


def _groups(grid, folder, selected=None, verbose=False):
    def include(k):
        if selected is not None and k not in selected:
            return False
        if verbose:
            print(k, file=sys.stderr, flush=True)
        return True

    if include("base"):
        yield "base", grid.base(FIELDS)
    if include("financial"):
        for i, k in enumerate(ALL_PIT):
            if verbose and i % 100 == 0:
                print("financial", i, k, file=sys.stderr, flush=True)
            path = folder / f"financial/{k}.parquet"
            if path.is_file() or selected is None:
                yield "financial", {k: grid.fiscal(path)}
    for key, names in [
        ("moneyflow", FLOW_HELP),
        *((k, g.items) for k, g in GROUPS.items()),
    ]:
        if not include(key):
            continue
        out = {k: {} for k in names}
        section = folder / ("moneyflow" if key == "moneyflow" else "equity/" + key)
        for y in grid.years:
            path = section / f"{y}.parquet"
            if selected is not None and not path.is_file():
                continue
            for k, m in grid.daily(path, y, names).items():
                out[k][y] = m
        yield key, out


def _load_csv(path, keys):
    result = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for item in csv.DictReader(f):
            key = tuple(item[x] for x in keys)
            _require(key not in result, f"{path.name} 有重复行 {key}")
            result[key] = item
    return result


def _compare(actual, fields, message):
    for k, v in fields.items():
        x = actual[k]
        if v is None:
            ok = x == ""
        elif type(v) is float:
            ok = bool(x) and float(x) == v
        else:
            ok = str(v) == x
        _require(ok, f"{message} 的 {k} 与文件实测不符，登记 {x}，实测 {v}")


def _check_disclosures(folder, quality):
    """三个文件的同批冲突口径应一致，原列组之间不能混用股票日分母。"""
    checks = _load_csv(folder / "financial_checks.csv", ["字段"])
    _require(set(checks) == {(k,) for k in ALL_PIT}, "财报复核行数或名称不符")
    labels = (
        "原科目有值组",
        "原科目同批冲突组",
        "其中北交所双码冲突组",
        "原科目同批冲突率",
    )
    sources = {}
    for (name,), item in quality.items():
        flags = item["质量标记"].split("、")
        if name in ALL_PIT:
            _compare(
                checks[name,],
                {k: item[k] for k in (*labels, "质量标记", "筛选层")},
                name,
            )
        if name not in ALL_SPECS:
            _require(not any(item[k] for k in labels), f"{name} 错用原科目分母")
            continue
        total, conflicts, dual = counts = tuple(int(item[k]) for k in labels[:3])
        spec = ALL_SPECS[name]
        source = (spec.stream, spec.column)
        _require(
            0 <= dual <= conflicts <= total
            and counts == sources.setdefault(source, counts),
            f"{name} 同批冲突计数错误",
        )
        _compare(item, {labels[-1]: _ratio(conflicts, total)}, name)
        concentrated = total >= 100 and conflicts * 20 > total
        _require(
            ("原科目同批冲突" in flags) == bool(conflicts)
            and ("北交所双码冲突" in flags) == bool(dual)
            and ("原科目同批冲突集中" in flags) == concentrated
            and (
                not concentrated or item["非恒定"] == "0" or item["筛选层"] == "需复核"
            ),
            f"{name} 同批冲突标记或层级不符",
        )
    return dict(
        inputs=len(sources),
        groups=sum(r[0] for r in sources.values()),
        conflicts=sum(r[1] for r in sources.values()),
        conflicts_with_both_bse_codes=sum(r[2] for r in sources.values()),
    )


def _compare_year(grid, y, name, values, annual):
    n, ntop = grid.totals[y]
    expected = {
        "在市格数": n,
        "有值格数": values["count"],
        "有值日数": values["days"],
        "至少20只日数": values["ge20"],
        "至少100只日数": values["ge100"],
        "截面有差异日数": values["varying_days"],
        "足20只有差异日数": values["varying20"],
        "足100只有差异日数": values["varying100"],
        "近252日足20只有差异日数": values["recent20"],
        "单日最多只数": values["widest"],
        "覆盖率": _ratio(values["count"], n),
        "TOP1800格数": ntop,
        "TOP1800有值": values["top"],
        "TOP1800覆盖率": _ratio(values["top"], ntop),
        "零值格数": values["zeros"],
        "极端格数": values["extreme"],
        "首日": values["first"],
        "末日": values["last"],
        "最小值": values["low"],
        "最大值": values["high"],
    }
    _compare(annual.pop((name, y)), expected, f"{name}/{y}")


def _markets(grid, name, years, annual):
    result = {}
    weight = 0
    previous = remaining = 0.0
    for j, market in enumerate(("沪市", "深市", "北交所")):
        n = total = 0
        for y, m in years.items():
            size = grid.by_market[y]
            count = m.population.tolist()
            a, b = size[j], size[j + 3]
            u, v = count[j], count[j + 3]
            _require(0 <= u <= a and 0 <= v <= b, f"{name} {y} {market} 有值数越界")
            _compare(
                annual[name, y],
                {
                    market + "在市格数": a + b,
                    market + "有值": u + v,
                    market + "末日不在市组格数": b,
                    market + "末日不在市组有值": v,
                },
                f"{name}/{y}",
            )
            if a and b:
                matched = min(a, b)
                weight += matched
                previous += v / b * matched
                remaining += u / a * matched
            n += u + v
            total += a + b
        result[market + "覆盖率"] = _ratio(n, total)
    gap = round(previous / weight - remaining / weight, 10) if weight else None
    if weight < 10000:
        label = "可比权重不足一万"
    elif gap >= 0.2:
        label = "末日不在市组高至少20个百分点"
    elif gap <= -0.2:
        label = "末日不在市组低至少20个百分点"
    else:
        label = "差距不足20个百分点"
    result.update(
        {
            "同年同市场比较权重": weight,
            "末日仍在市组可比覆盖率": _ratio(remaining, weight),
            "末日不在市组可比覆盖率": _ratio(previous, weight),
            "末日不在市组覆盖差": gap,
            "末日状态事后诊断": label,
        }
    )
    return result


def _volume(name):
    parts = name.split("_")
    if (
        len(parts) == 3
        and parts[0] in ("m1", "m5")
        and parts[1] in ("open", "high", "low", "close")
        and re.fullmatch(r"\d{4}", parts[2])
    ):
        return parts[0] + "_vol_" + parts[2]
    return None


def _check_support(grid, name, years, row, annual):
    has_ref = name in grid.references
    vol = _volume(name)
    _require(not vol or has_ref, f"{name} 分时价格缺少核对参照")
    _compare(row, {"同刻成交量字段": vol}, name)

    def check(r, prefix, observed, den, counts):
        unknown, bad, good, positive = map(int, counts)
        _require(
            not has_ref or unknown + bad + good == observed, f"{name} 有值数无法分解"
        )
        expected = {
            "有值且无法核对": unknown,
            "有值且核对未过": bad,
            "有值且核对通过": good,
            "核对后覆盖率": _ratio(good, den),
            "通过且同刻量正": positive if vol else None,
            "通过且同刻量正覆盖率": _ratio(positive, den) if vol else None,
        }
        _compare(
            r, {prefix + k: v if has_ref else None for k, v in expected.items()}, name
        )

    totals = np.zeros((3, 4), dtype=np.int64)
    for y, m in years.items():
        actual = annual[name, y]
        n, t = grid.totals[y]
        check(actual, "", int(m.daily.sum()), n, m.checked[0])
        check(actual, "TOP1800", m.top, t, m.checked[1])
        totals[0] += m.checked[0]
        if "2016" <= y <= "2024":
            totals[1] += m.checked[1]
        totals[2] += m.checked[2]
    check(row, "全期", int(row["非空格数"]), grid.count, totals[0])
    alerts = set()
    for idx, prefix, den in (
        (1, "训练期TOP1800", grid.train),
        (2, "近252日", grid.last),
    ):
        n = int(row[prefix + "有值"])
        check(row, prefix, n, den, totals[idx])
        threshold = (4 * den + 4) // 5
        if has_ref and n >= threshold > totals[idx, 2]:
            alerts.add("核对后覆盖不足")
        if vol and totals[idx, 2] >= threshold > totals[idx, 3]:
            alerts.add("同刻正量覆盖不足")
        if vol and totals[idx, 2] and not totals[idx, 3]:
            alerts.add(("训练期" if idx == 1 else "近期") + "核对后无同刻正量")
    notes = set(row["质量标记"].split("、"))
    _require(
        notes.intersection(
            {
                "核对后覆盖不足",
                "同刻正量覆盖不足",
                "训练期核对后无同刻正量",
                "近期核对后无同刻正量",
            }
        )
        == alerts
        and not (alerts and row["筛选层"] == "高覆盖候选"),
        f"{name} 核对交集覆盖标记不符",
    )


def _compare_field(grid, name, years, quality, fields, annual):
    _require(years.keys() == grid.years.keys(), f"{name} 年份缺失")
    _check_support(grid, name, years, quality[name,], annual)
    population_checks = _markets(grid, name, years, annual)
    records = {y: m.record() for y, m in years.items()}
    for y, r in records.items():
        _compare_year(grid, y, name, r, annual)

    def total(k):
        return sum(r[k] for r in records.values())

    n, recent = total("count"), total("recent")
    train = sum(r["top"] for y, r in records.items() if "2016" <= y <= "2024")
    present = [v for v in records.values() if v["count"]]
    low = min((s["low"] for s in present), default=None)
    high = max((s["high"] for s in present), default=None)
    expected = {
        "有值": int(n > 0),
        "非恒定": int(low != high),
        "表达式可用": int(name not in ("can_buy_open", "can_sell_open")),
        "首日": present[0]["first"] if present else None,
        "末日": present[-1]["last"] if present else None,
        "有值年份": len(present),
        "非空格数": n,
        "有值日数": total("days"),
        "至少20只日数": total("ge20"),
        "至少100只日数": total("ge100"),
        "截面有差异日数": total("varying_days"),
        "足20只有差异日数": total("varying20"),
        "足100只有差异日数": total("varying100"),
        "近252日足20只有差异日数": total("recent20"),
        "单日最多只数": max(r["widest"] for r in records.values()),
        "有值日平均只数": _ratio(n, total("days")),
        "在市格数": grid.count,
        "全期覆盖率": _ratio(n, grid.count),
        "近252日有值": recent,
        "近252日格数": grid.last,
        "近252日覆盖率": _ratio(recent, grid.last),
        "训练期TOP1800有值": train,
        "训练期TOP1800格数": grid.train,
        "训练期TOP1800覆盖率": _ratio(train, grid.train),
        "零值占比": _ratio(total("zeros"), n),
        "最小值": low,
        "最大值": high,
        "极端格数": total("extreme"),
    }
    row = quality.pop((name,))
    info = fields.pop((name,))
    _compare(row, population_checks, name)
    _compare(row, expected, name)
    _compare(info, {k: row[k] for k in row.keys() & info.keys()}, name)
    for needed, flag in [
        (not n, "全空"),
        (n and low == high == 0, "仅零"),
        (n and low == high != 0, "常数"),
        (n and low != high and not total("varying_days"), "无可区分截面"),
        (n and expected["全期覆盖率"] < 0.05, "极稀疏"),
        (n and expected["全期覆盖率"] < 0.5, "全期低覆盖"),
        (total("extreme") > 0, "极端值"),
    ]:
        _require(
            bool(needed) == (flag in row["质量标记"].split("、")),
            f"{name} 标记不符 {flag}",
        )
    if row["筛选层"] == "高覆盖候选":
        _require(
            min(expected["近252日覆盖率"] or 0, expected["训练期TOP1800覆盖率"] or 0)
            >= 0.8
            and total("recent20") >= 60
            and low != high,
            f"{name} 高覆盖条件不成立",
        )
    return Counter(
        registered=1,
        nonempty=int(n > 0),
        varying=int(low != high),
        expression=expected["表达式可用"],
        varying_expression=expected["表达式可用"] * int(low != high),
        cross_section=expected["表达式可用"] * int(total("varying20") >= 60),
        recent_cross_section=expected["表达式可用"] * int(total("recent20") >= 60),
        finite=n,
    ), row["筛选层"]


def _check_presence(folder, meta, columns, sources, panel):
    """由原列去向反推出应核对的所有分区源列，按最新分区行数验证分母。"""
    records = _load_csv(folder / "source_columns.csv", ["分区源", "原列"])
    expected = {
        (source, col)
        for (_, col), r in columns.items()
        for source in r["分区源"].split()
    }
    _require(
        len(records) == meta["source_columns"] and expected == records.keys(),
        "原列非空检查清单与分区源不符",
    )
    counts = Counter(k.split("/", 1)[0] for k in panel)
    identity = {}
    for (name, col), r in records.items():
        label = f"{name}.{col}"
        state = tuple(
            r[k] for k in ("核对版本", "核对分区", "有行分区", "最近快照行数")
        )
        _require(
            identity.setdefault(name, state) == state, f"{label} 同一归档核对基数不一致"
        )
        if (name,) in sources:
            src = sources[name,]
            parts = int(src["已有分区"]) - int(src["空分区"])
            rows = int(src["最近快照行数"])
            _compare(r, {"核对版本": "分区最新", "核对分区": src["已有分区"]}, label)
        else:
            src = {"接口": DATASETS[name].api}
            _compare(r, {"核对版本": "面板输入", "接口": src["接口"]}, label)
            if r["原列标记"] == "底板输入未匹配":
                _compare(
                    r,
                    {
                        "核对分区": 0,
                        **dict.fromkeys(
                            (
                                "有行分区",
                                "含列分区",
                                "非空分区",
                                "最近快照行数",
                                "含列行数",
                                "非空行数",
                                "非空率",
                            )
                        ),
                    },
                    label,
                )
                continue
            parts, rows = int(r["有行分区"]), int(r["最近快照行数"])
            _require(
                0 < int(r["核对分区"]) == counts[name] and parts <= counts[name],
                f"{label} 面板分区数错误",
            )
        p, n = int(r["含列分区"]), int(r["非空分区"])
        length, valid = int(r["含列行数"]), int(r["非空行数"])
        _require(
            0 <= n <= p <= parts <= rows
            and n <= valid <= length <= rows
            and parts - p <= rows - length
            and p - n <= length - valid
            and bool(p) == bool(length)
            and bool(n) == bool(valid),
            f"{label} 原列非空计数不符",
        )
        flags = []
        if not parts:
            flags.append("整源无行")
        if parts and not p:
            flags.append("有行分区均缺列")
        if 0 < p < parts:
            flags.append("部分分区缺列")
        if p and not n:
            flags.append("已存列全空")
        if 0 < valid * 10 < rows:
            flags.append("非空不足一成")
        _compare(
            r,
            {
                "接口": src["接口"],
                "有行分区": parts,
                "最近快照行数": rows,
                "非空率": round(valid / rows, 10) if rows else None,
                "原列标记": "、".join(flags),
            },
            label,
        )


def _check_mapping(folder, meta, names, panel):
    """按实际登记表双向核对。原始依赖、补充列与未请求列不应重复归入个股列数。"""
    columns = _load_csv(folder / "columns.csv", ["接口", "原列"])
    pages = _load_csv(folder / "scope.csv", ["文档编号"])
    sources = _load_csv(folder / "sources.csv", ["分区源"])
    _check_presence(folder, meta, columns, sources, panel)
    # 仅作为基础面板输入的名册、日历和复权信息由 panel_version 固定。
    panel_inputs = {
        "adj_factor",
        "dividend",
        "index_member",
        "index_weight",
        "stock_basic",
        "trade_cal",
    }
    counts, inputs = Counter(), Counter()
    linked = set()
    for (api, col), row in columns.items():
        refs = row["关联字段"].split()
        label = f"{api}.{col}"
        _require(
            len(refs) == len(set(refs)) == int(row["关联个股字段数"]),
            f"{label} 字段数有误",
        )
        _require(bool(refs) == (row["去向"] == "进入个股字段"), f"{label} 去向有误")
        _require(
            row["分区源"]
            and all(
                (
                    sources[k,]["接口"] == api
                    if (k,) in sources
                    else k in panel_inputs and DATASETS[k].api == api
                )
                for k in row["分区源"].split()
            ),
            f"{label} 归档不符",
        )
        linked.update(refs)
        counts[api] += 1
        inputs[api] += int(bool(refs))
    _require(linked == names, f"反查原列与登记不符 {sorted(names ^ linked)[:5]}")
    by_destination = Counter(x["去向"] for x in columns.values())
    summary = dict(
        apis=len(counts),
        columns=len(columns),
        stock_inputs=sum(inputs.values()),
        financial_numeric=sum(int(x["财报原始数值"]) for x in columns.values()),
        market_series=by_destination["独立市场序列"],
        destinations=by_destination,
    )
    _require(meta["lineage"] == summary, "原列汇总不符")
    found = set()
    for row in pages.values():
        api = row["接口"]
        if row["状态"] != "已登记":
            _require(not int(row["已登记列数"]), f"{api} 接口状态有误")
            continue
        _require(api not in found and api in counts, f"{api} 目录登记重复或遗漏列清单")
        found.add(api)
        extra, absent = row["补充列"].split(), row["未请求列"].split()
        _require(
            all((api, k) in columns for k in extra)
            and not any((api, k) in columns for k in absent),
            f"{api} 列差集错误",
        )
        _compare(
            row,
            {
                "核对列数": counts[api] + len(absent) - len(extra),
                "已登记列数": counts[api],
                "未请求列数": len(absent),
                "关联个股输入列数": inputs[api],
            },
            api,
        )
    _require(found == counts.keys(), "接口总数不符")
    _require(
        len(sources) == meta["source_tables"]
        and sum(int(x["已有分区"]) for x in sources.values())
        == meta["source_partitions"],
        "分区数不符",
    )
    for (key,), row in sources.items():
        _require(
            int(row["已有分区"]) > 0
            and int(row["复核无数据"]) == int(row["缺分区"])
            and not int(row["未核实缺分区"])
            and not int(row["同步异常"]),
            f"{key} 仍有未确认分区",
        )
    return summary


def _independent_vector(grid, folder, name, year, group):
    """用 Arrow 重排到共同坐标，独立复核相同数值与缺失位置。"""
    a, b = grid.years[year]
    dates = grid.dates[a:b]
    listed = grid.listed[a:b]
    if name in FIELDS:
        p = grid.data.panel(
            [name], start=dates[0], end=dates[-1], include_actions=False
        )
        return p[name][listed].astype(np.float64)
    dense = np.full(listed.shape, np.nan)
    if name in ALL_PIT:
        f = pq.read_table(
            folder / f"financial/{name}.parquet",
            filters=[("first_date", "<=", dates[-1]), ("last_date", ">=", dates[0])],
            use_threads=False,
        )
        col = _positions(f["ts_code"], grid.symbols)
        first = _positions(f["first_date"], grid.dates).clip(min=a) - a
        last = _positions(f["last_date"], grid.dates).clip(max=b - 1) - a
        for lo, hi, c, x in zip(first, last, col, f["value"].to_numpy(), strict=True):
            dense[lo : hi + 1, c] = x
    else:
        subdir = "moneyflow" if name in FLOW_HELP else f"equity/{group}"
        f = pq.read_table(
            folder / f"{subdir}/{year}.parquet",
            columns=["trade_date", "ts_code", name],
            use_threads=False,
        )
        dense[
            _positions(f["trade_date"], dates), _positions(f["ts_code"], grid.symbols)
        ] = f[name].to_numpy(zero_copy_only=False)
    return dense[listed]


def _check_reconciliation(grid, quality, annual):
    """按参照列逐年重算组计数。全期通过率以检查有效格为权重。"""
    for (name,), row in quality.items():
        ref = row["核对参照"]
        n = good = 0
        poor = []
        if row["分组"] in ("minute_1_am", "minute_1_pm", "minute_1_post"):
            # 一分钟原列按时段分文件，检查列只存在同源的日内统计文件。
            tick = name.rsplit("_", 1)[-1]
            section = "am" if tick <= "1130" else "pm" if tick <= "1500" else "post"
            suffix = (
                "_" + tick
                if tick in ("1501", "1505")
                else "_1530"
                if section == "post"
                else ""
            )
            group = GROUPS["minute_1_" + section]
            _require(
                row["分组"] == group.key
                and name in group.items
                and group.items[name].source == "minute_1"
                and group.items[name].op == "bar"
                and ref == "m1_volume_ok" + suffix
                and (ref,) in quality
                and quality[ref,]["分组"] == "minute_1",
                f"{name} 一分钟分时核对来源或截点错误",
            )
        elif ref:
            _require(
                (ref,) in quality and quality[ref,]["分组"] == row["分组"],
                f"{name} 跨组核对",
            )
        for y in grid.years:
            actual = annual[name, y]
            cols = {
                "核对参照": ref,
                "组可核对格数": None,
                "组通过格数": None,
                "组通过率": None,
                "组核对标记": "",
            }
            if ref:
                check = annual[ref, y]
                count = int(check["有值格数"])
                failed = int(check["零值格数"])
                if count < 100:
                    cols["组核对标记"] = "不足百例"
                elif failed / count > 0.05:
                    poor.append(y)
                    cols["组核对标记"] = "组核对偏差集中"
                n += count
                good += count - failed
                cols.update(
                    组可核对格数=count,
                    组通过格数=count - failed,
                    组通过率=_ratio(count - failed, count),
                )
            _compare(actual, cols, f"{name}/{y}")
        _compare(
            row,
            {
                "组可核对格数": n if ref else None,
                "组通过格数": good if ref else None,
                "组通过率": _ratio(good, n),
                "组核对异常年份": " ".join(poor),
            },
            name,
        )
        _require(
            ("组核对偏差集中" in row["质量标记"].split("、")) == bool(poor)
            and not (poor and row["筛选层"] == "高覆盖候选"),
            f"{name} 组核对标记不符",
        )


def _check_aliases(grid, folder, meta, quality, annual):
    candidates = {}
    expected = {}
    for (k,), row in quality.items():
        if row["表达式可用"] == row["非恒定"] == "1":
            # 年度覆盖与范围只用于排除不同的列，不能代替逐格比较。
            signature = tuple(
                (
                    y,
                    int(v["有值格数"]),
                    int(v["零值格数"]),
                    float(v["最小值"]),
                    float(v["最大值"]),
                )
                for y in grid.years
                if int((v := annual[k, y])["有值格数"])
            )
            candidates.setdefault(signature, []).append(k)
    for signature, possible in candidates.items():
        groups = [possible]
        for year, *_ in sorted(signature, key=lambda r: -r[1]):
            groups = [g for g in groups if len(g) > 1]
            if not groups:
                break
            refined = []
            for g in groups:
                matched = []
                for k in g:
                    x = _independent_vector(grid, folder, k, year, quality[k,]["分组"])
                    for sample, members in matched:
                        if np.array_equal(x, sample, equal_nan=True):
                            members.append(k)
                            break
                    else:
                        matched.append((x, [k]))
                refined.extend(members for _, members in matched if len(members) > 1)
            groups = refined
        for g in groups:
            if len(g) > 1:
                expected.update(dict.fromkeys(g, min(g)))
    for (k,), row in quality.items():
        _require(
            row["同值参照"] == expected.get(k, "")
            and (k in expected) == ("全期同值" in row["质量标记"].split("、")),
            f"{k} 同值标记有误",
        )
    unique = len(set(expected.values()))
    total = sum(map(len, candidates.values())) - len(expected) + unique
    _require(
        meta["duplicate_members"] == len(expected)
        and meta["duplicate_groups"] == unique
        and meta["distinct_varying_expression"] == total,
        "同值去重汇总不符",
    )
    return total


def verify(data, folder, version, *, verbose=False):
    """从零复核所有在市格、时间边界和元数据。允许基础行情与本地待发包放在不同目录。"""
    meta = validate_release(folder, version)
    _require(
        meta["format"] == EXTENDED and meta["panel_version"] == data.version,
        "基础面板或产品格式不一致",
    )
    grid = Grid(data, populations=True)
    _require(
        json.loads((folder / "axes.json").read_bytes())
        == dict(dates=grid.dates, symbols=grid.symbols),
        "面板坐标不一致",
    )
    _require(
        meta["years"] == list(grid.years) and meta["shape"] == list(grid.listed.shape),
        "面板年或形状不一致",
    )
    annual = _load_csv(folder / "annual.csv", ["字段", "年份"])
    fields = _load_csv(folder / "fields.csv", ["字段"])
    quality = _load_csv(folder / "quality.csv", ["字段"])
    disclosures = _check_disclosures(folder, quality)
    mapping = _check_mapping(folder, meta, {k for (k,) in fields}, data._meta["inputs"])
    gaps = {
        key: row["复核无数据"]
        for (key,), row in _load_csv(folder / "sources.csv", ["分区源"]).items()
        if int(row["复核无数据"])
    }
    for key, spec in fields.items():
        expected = " / ".join(
            f"{k}={n}"
            for k, n in sorted(gaps.items())
            if k in spec["依赖归档"].split(" / ")
        )
        for row in (spec, quality[key]):
            _require(
                row["复核无数据来源"] == expected
                and ("来源含复核无数据分区" in row["质量标记"].split("、"))
                == bool(expected),
                f"{key} 源缺口标记不符",
            )
    _check_reconciliation(grid, quality, annual)
    grid.references = {k: r["核对参照"] for (k,), r in quality.items() if r["核对参照"]}
    distinct = _check_aliases(grid, folder, meta, quality, annual)
    groups = {}
    tiers = Counter()
    counts = Counter()
    for group, values in _groups(grid, folder, verbose=verbose):
        section = groups.setdefault(group, Counter())
        for name, by_year in values.items():
            measured, tier = _compare_field(
                grid, name, by_year, quality, fields, annual
            )
            section.update(measured)
            counts.update(measured)
            tiers[tier] += 1
    _require(not quality and not fields and not annual, "清单有未定义字段或年份")
    finite = counts.pop("finite")
    _require(meta["quality"] == dict(counts, tiers=tiers), "汇总计数不符")
    return dict(
        version=version,
        panel_version=data.version,
        groups=groups,
        quality=meta["quality"],
        distinct_varying_expression=distinct,
        disclosures=disclosures,
        lineage=mapping,
        finite=finite,
        annual_rows=counts["registered"] * len(grid.years),
        objects=len(meta["files"]) + 1,
        size_bytes=sum(v["size"] for v in meta["files"].values())
        + (folder / "manifest.json").stat().st_size,
    )


def check_stage(grid, folder, *, verbose=False):
    """正式发布前可先对单个准备组做同样的数值检查。"""
    meta = json.loads((folder / "stage.json").read_bytes())
    expected = meta["stats"]
    name = folder.parent.name
    sample_key = next(iter(meta["files"]), "")
    group = "base"
    if sample_key:
        parts = sample_key.split("/")
        group = parts[1] if parts[0] == "equity" else parts[0]
    checked = 0
    total = 0
    for _, records in _groups(grid, folder, {group}, verbose):
        for k, data in records.items():
            for y, m in data.items():
                v = m.record()
                ref = expected[y].pop(k)
                if v != ref:
                    raise ValueError(f"{name}/{y}/{k} 分组核对不符 {v} / {ref}")
                checked += 1
                total += v["count"]
    _require(checked and not any(expected.values()), f"{name} 分组年数异常")
    return dict(
        group=name, signature=meta["signature"], field_years=checked, finite=total
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True, help="基础面板所在数据根目录")
    p.add_argument("--verbose", action="store_true")
    options = p.add_mutually_exclusive_group()
    options.add_argument("--stage", nargs="+", type=Path, help="本地阶段目录，可多选")
    options.add_argument(
        "--fields-root", type=Path, help="发布包数据根目录，默认与基础面板相同"
    )
    args = p.parse_args()
    data = ad.open(args.root, stock_fields="raw")
    if args.stage:
        grid = Grid(data)
        for folder in args.stage:
            out = check_stage(grid, folder, verbose=args.verbose)
            print(json.dumps(out, ensure_ascii=False), flush=True)
        return
    parent = dataset_dir("cn", root=args.fields_root or args.root) / "stock_fields"
    version = read_pointer(parent)
    out = verify(data, parent / version, version, verbose=args.verbose)
    print(json.dumps(out, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
