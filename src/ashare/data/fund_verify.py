"""场内基金与可转债原始库、面板的独立校验。

原始库部分只读清单与 Parquet，单位、日历、复权关系都在这里另写一遍，不调用同步和面板构建代码；
面板部分读构建好的 ``fund_panel/<kind>/<版本>/``，用原始表重算后逐格比较。

每项结论（与 `futures_verify` 相同）：``pass`` 没有不符；``explained`` 有不符但每一条都在已知例外
清单（``fund_known_exceptions.json``，逐条写代码、日期、原因编号）里；``fail`` 有清单之外的不符，
或不允许例外的检查（面板重算）有不符；``info`` 只给统计、没有对错。清单只放匹配键与原因，不放
行情算出的数值。总结论为 fail 时命令行 ``verify-funds`` 以非零状态退出。

用法::

    from ashare.data.store import Store
    from ashare.data.fund_verify import verify_funds
    report = verify_funds(Store("/path/to/root", readonly=True))
    report["verdict"], report["checks"]["fund_gap"]["verdict"]
"""

from __future__ import annotations

import hashlib
import itertools
import json
import time
from collections import Counter, defaultdict
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

import numpy as np
import polars as pl

from ._verify_tables import duplicate_keys
from ._verify_tables import read_table as _read
from .etf_coverage import EtfCoverage
from .store import atomic_json

KNOWN_PATH = Path(__file__).with_name("fund_known_exceptions.json")
DAY_SETS = (
    "fund_daily",
    "fund_adj",
    "fund_share",
    "fund_div",
    "cb_daily",
    "etf_share_size",
)
KEYS = {
    "etf_basic": ("ts_code",),
    "etf_share_size": ("ts_code", "trade_date"),
    "fund_basic": ("ts_code",),
    "fund_daily": ("ts_code", "trade_date"),
    "fund_adj": ("ts_code", "trade_date"),
    "fund_share": ("ts_code", "trade_date"),
    "cb_basic": ("ts_code",),
    "cb_daily": ("ts_code", "trade_date"),
    "cb_rate": ("ts_code", "rate_start_date"),
}
# 只有这些原始列参与后续检查，完整分区成功解码后再缩窄常驻表。
_DAILY_COLUMNS = ("ts_code", "trade_date", "vol", "high", "low", "close", "amount")
_REUSED_COLUMNS = {
    "fund_daily": _DAILY_COLUMNS,
    "fund_adj": KEYS["fund_adj"],
    "cb_daily": (*_DAILY_COLUMNS, "open"),
}
EVENT = 0.005  # 面板事件推出的参考价、持有收益与交易所前收盘、复权因子的容差
REGISTER_KEYS = {
    "fund_vwap": ("symbol", "date"),
    "cb_vwap": ("symbol", "date"),
    "fund_gap": ("symbol", "date"),
    "fund_factor": ("symbol", "date"),
    "fund_factor_missing": ("symbol",),
    "cb_traded_outside_life": ("symbol", "date"),
    "fund_code_not_in_table": ("symbol",),
    "cb_conversion_value_source": ("symbol", "date"),
    "fund_price_limits": ("symbol", "date"),
    "partition_missing": ("dataset", "partition"),
}


def load_known(path=KNOWN_PATH):
    if path is None or not Path(path).exists():
        return dict(reasons={}, entries=[], cause_unknown=[])
    return json.loads(Path(path).read_text())


class Register:
    """按检查名与匹配键精确查已知例外；记下用到的条目。"""

    def __init__(self, known):
        self.exact = {}
        for k, e in enumerate(known.get("entries", [])):
            fields = REGISTER_KEYS[e["check"]]
            self.exact[(e["check"], *(e[f] for f in fields))] = k
        self.used = set()

    def hit(self, check, *key):
        k = self.exact.get((check, *key))
        if k is not None:
            self.used.add(k)
        return k

    def stale(self, known):
        entries = known.get("entries", [])
        return [entries[k] for k in range(len(entries)) if k not in self.used]

    def cause_unknown(self, known):
        unknown = set(known.get("cause_unknown", []))
        entries = known.get("entries", [])
        hits = [
            entries[k] for k in sorted(self.used) if entries[k]["reason"] in unknown
        ]
        return dict(count=len(hits), by_reason=dict(Counter(e["reason"] for e in hits)))


def _check(verdict, checked, failed, details=None, note="", explained=0):
    return dict(
        verdict=verdict,
        checked=int(checked),
        failed=int(failed),
        explained=int(explained),
        details=details if details is not None else {},
        note=note,
    )


def _judge(problems, register, check, checked, note="", extra=None):
    fields = REGISTER_KEYS[check]
    unexplained = [
        p for p in problems if register.hit(check, *(p[f] for f in fields)) is None
    ]
    verdict = "fail" if unexplained else ("explained" if problems else "pass")
    details = dict(unexplained=unexplained[:500], unexplained_count=len(unexplained))
    if extra:
        details.update(extra)
    return _check(
        verdict,
        checked,
        len(unexplained),
        details,
        note,
        len(problems) - len(unexplained),
    )


def _strict(problems, checked, note="", extra=None):
    details = dict(examples=problems[:20], count=len(problems))
    if extra:
        details.update(extra)
    return _check("fail" if problems else "pass", checked, len(problems), details, note)


def _entries(store, name):
    return {k: v for k, v in store.manifest().items() if v.get("dataset") == name}


# ------------------------------------------------------------ 原始库


def check_manifest(store):
    bad, checked = [], 0
    for key, entry in sorted(store.manifest().items()):
        if not (entry.get("dataset", "").startswith(("fund_", "cb_", "etf_"))):
            continue
        checked += 1
        path = store.root / entry.get("file", "missing")
        ok = (
            entry.get("status") == "complete"
            and path.is_file()
            and hashlib.sha256(path.read_bytes()).hexdigest() == entry.get("file_hash")
        )
        if not ok:
            bad.append(dict(key=key, status=entry.get("status")))
    return _strict(bad, checked, "每个基金、可转债分区为完成状态，文件存在且哈希一致")


def open_days(store):
    cal = _read(store, "fund_calendar")
    return np.array(
        sorted(
            cal.filter(
                (pl.col("exchange") == "SSE") & (pl.col("is_open").cast(pl.Int64) == 1)
            )["cal_date"].to_list()
        ),
        dtype="U8",
    )


def _reader(store, tables):
    if tables is None:
        return partial(_read, store)

    def read(name):
        columns = _REUSED_COLUMNS.get(name)
        return _read(store, name, tables, retain=columns, columns=columns)

    return read


def check_partitions(store, days, register, *, tables=None):
    read = _reader(store, tables)
    out = {}
    for name in DAY_SETS:
        entries = _entries(store, name)
        if name == "etf_share_size":
            # 日历常含未来整年；有效核验窗口取基金行情范围，不能取 ETF 自身范围掩盖首尾缺日。
            daily = sorted(
                e["partition"] for e in _entries(store, "fund_daily").values()
            )
            window = days[(days >= daily[0]) & (days <= daily[-1])] if daily else days
            coverage = EtfCoverage(read("etf_basic"), read("fund_basic"))
            finite = _etf_finite_dates(read(name), coverage)
            status = {e["partition"]: e for e in entries.values()}
            problems = []
            for day in window:
                if not coverage.required(str(day)):
                    continue
                entry = status.get(str(day), {})
                if (
                    entry.get("status") != "complete"
                    or not entry.get("rows")
                    or str(day) not in finite
                ):
                    problems.append(
                        dict(
                            dataset=name,
                            partition=str(day),
                            status=entry.get("status", "missing"),
                            problem="no_effective_coverage",
                        )
                    )
            out[name] = _strict(
                problems,
                len(window),
                "覆盖期内有应在市 ETF 的交易日，分区完成且两字段均有有效值；空日须有上市区间证据",
            )
            continue
        parts = sorted(e["partition"] for e in entries.values())
        if not parts:
            out[name] = _check("fail", 0, 1, {}, "没有任何分区")
            continue
        window = days[(days >= parts[0]) & (days <= parts[-1])]
        status = {e["partition"]: e for e in entries.values()}
        problems = [
            dict(
                dataset=name,
                partition=str(d),
                status=status.get(str(d), {}).get("status", "missing"),
            )
            for d in window
            if status.get(str(d), {}).get("status") != "complete"
        ]
        out[name] = _judge(
            problems,
            register,
            "partition_missing",
            len(window),
            f"{parts[0]}–{parts[-1]} 间每个上交所开市日都有完成的分区",
        )
    return out


def check_unique(store, *, tables=None):
    problems, checked = [], 0
    for name, keys in KEYS.items():
        if tables is not None and name in tables:
            frame = _read(store, name, tables, columns=keys)
        else:
            frame = _read(store, name)
        if not len(frame):
            continue
        checked += len(frame)
        dup = duplicate_keys(frame, keys)
        if len(dup):
            problems.append(
                dict(
                    dataset=name,
                    rows=len(dup),
                    example=dup.head(3).to_dicts(),
                )
            )
    return _strict(
        problems,
        checked,
        "主键唯一（基金分红、可转债事件表的主键见 catalog，可有同日多条）",
    )


def check_vwap(daily, register, *, check, volume_scale, amount_scale):
    """成交额 ÷ 成交量 折算的均价必须落在当天最高最低价之间（容差：一个价位 + 成交额截断到 1 元）。

    这同时确认了成交量、成交额的单位：单位错一个数量级，几乎每一行都会落到区间外。
    """
    traded = daily.filter(
        (pl.col("vol") > 0) & (pl.col("high") > 0) & (pl.col("low") > 0)
    )
    shares = pl.col("vol") * volume_scale
    frame = traded.with_columns(
        vwap=pl.col("amount") * amount_scale / shares,
        tol=0.0015 + 1.0 / shares,
    )
    bad = frame.filter(
        (pl.col("vwap") < pl.col("low") - pl.col("tol"))
        | (pl.col("vwap") > pl.col("high") + pl.col("tol"))
    )
    problems = [
        dict(symbol=r[0], date=r[1])
        for r in bad.select("ts_code", "trade_date").iter_rows()
    ]
    ratio = frame.select(
        (pl.col("amount") * amount_scale / (shares * pl.col("close"))).median()
    ).item()
    return _judge(
        problems,
        register,
        check,
        len(frame),
        f"成交额折算均价在 [最低, 最高] 内；按成交量 ×{volume_scale:g}、成交额 ×{amount_scale:g} 换算",
        extra=dict(median_amount_over_volume_close=ratio),
    )


def check_zero_rows(daily):
    """可转债的无成交占位行（成交量为 0）计数，以及成交量为正但价格为 0 的行（只统计）。"""
    zero = daily.filter(pl.col("vol") == 0)
    odd = daily.filter(
        (pl.col("vol") > 0) & ((pl.col("open") <= 0) | (pl.col("close") <= 0))
    )
    return _check(
        "info",
        len(daily),
        0,
        dict(
            zero_volume_rows=len(zero),
            zero_volume_rows_with_prices=len(zero.filter(pl.col("open") > 0)),
            positive_volume_zero_price=odd.select("ts_code", "trade_date")
            .head(20)
            .to_dicts(),
            positive_volume_zero_price_count=len(odd),
        ),
        "成交量为 0 的行是源的占位行（上市前、摘牌后、停牌日），面板里开高低置空、不算有行情",
    )


def check_code_reuse(
    fund_basic, fund_daily, fund_adj, fund_div, cb_basic, cb_daily, register
):
    marked = sorted(
        {
            c
            for f in (fund_daily, fund_adj, fund_div)
            if len(f)
            for c in f["ts_code"].unique().to_list()
            if "!" in c
        }
    )
    known = set(fund_basic["ts_code"].to_list())
    problems = [
        dict(symbol=c)
        for c in sorted(set(fund_daily["ts_code"].unique().to_list()) - known)
    ]
    dup_cb = (
        cb_basic.filter(pl.col("ts_code").is_duplicated())["ts_code"].unique().to_list()
    )
    item = _judge(
        problems,
        register,
        "fund_code_not_in_table",
        len(set(fund_daily["ts_code"].unique().to_list())),
        "日线里的基金代码都在基金表里；带 `!` 的复用代码只统计",
        extra=dict(reused_markers=marked, cb_duplicate_codes=dup_cb),
    )
    if dup_cb:
        item["verdict"] = "fail"
    return item


def check_cb_life(cb_daily, cb_basic, register):
    """有成交的行必须在上市日到摘牌日（不含）之间：同一代码复用或证券表日期错会在这里暴露。"""
    life = cb_basic.select("ts_code", "list_date", "delist_date")
    traded = cb_daily.filter((pl.col("vol") > 0) & (pl.col("close") > 0)).join(
        life, on="ts_code", how="left"
    )
    bad = traded.filter(
        pl.col("list_date").is_null()
        | (pl.col("trade_date") < pl.col("list_date"))
        | (
            pl.col("delist_date").is_not_null()
            & (pl.col("trade_date") >= pl.col("delist_date"))
        )
    )
    problems = [
        dict(symbol=r[0], date=r[1])
        for r in bad.select("ts_code", "trade_date").iter_rows()
    ]
    return _judge(
        problems,
        register,
        "cb_traded_outside_life",
        len(traded),
        "有成交的行在上市期内",
    )


def check_cb_after_end(cb_daily, cb_basic, calls, days):
    """到期或强赎后：源的日线、面板的行各还有多少；最后几天的价格与强赎价的关系。"""
    traded = cb_daily.filter((pl.col("vol") > 0) & (pl.col("close") > 0))
    last = traded.group_by("ts_code").agg(
        pl.col("trade_date").max().alias("last_trade"),
        pl.col("close").sort_by("trade_date").last().alias("last_close"),
    )
    rows_after = cb_daily.join(last, on="ts_code").filter(
        pl.col("trade_date") > pl.col("last_trade")
    )
    implemented = (
        calls.filter(pl.col("is_call") == "公告实施强赎")
        .group_by("ts_code")
        .agg(
            pl.col("call_reg_date").max(),
            pl.col("call_price").max(),
            pl.col("ann_date").min(),
        )
    )
    x = last.join(implemented, on="ts_code").filter(pl.col("call_price").is_not_null())
    ratio = (x["last_close"] / x["call_price"]).to_numpy()
    on_record = x.filter(pl.col("last_trade") == pl.col("call_reg_date")).height
    gaps = Counter(
        int(np.searchsorted(days, b) - np.searchsorted(days, a))
        for a, b in zip(
            x["last_trade"].to_list(), x["call_reg_date"].to_list(), strict=True
        )
        if b is not None
    )
    maturity = (
        calls.filter(pl.col("is_call") == "公告到期赎回")
        .group_by("ts_code")
        .agg(pl.col("call_price").max())
    )
    m = last.join(maturity, on="ts_code")
    m_ratio = (m["last_close"] / m["call_price"]).to_numpy()

    def q(a):
        return (
            {}
            if not len(a)
            else {p: float(np.quantile(a, p / 100)) for p in (5, 25, 50, 75, 95)}
        )

    return _check(
        "info",
        len(last),
        0,
        dict(
            placeholder_rows_after_last_trade=len(rows_after),
            bonds_with_rows_after_last_trade=rows_after["ts_code"].n_unique(),
            called_bonds=len(x),
            last_trade_on_record_date=on_record,
            trading_days_from_last_trade_to_record_date={
                str(k): v for k, v in sorted(gaps.items())
            },
            last_close_over_call_price_quantiles=q(ratio),
            last_close_below_call_price=int((ratio < 1).sum()),
            matured_bonds=len(m),
            last_close_over_maturity_price_quantiles=q(m_ratio),
        ),
        "强赎：最后交易日通常就是赎回登记日；未卖出的按强赎价（面值加当期利息）赎回",
    )


# ------------------------------------------------------------ 面板（不允许例外，或只允许按行登记的少数）


def _panel(store, kind):
    base = store.root / "fund_panel" / kind
    current = base / "current.json"
    if not current.exists():
        return None
    path = base / json.loads(current.read_text())["version"]
    meta = json.loads((path / "metadata.json").read_text())
    return path, meta


def _load(path, name):
    return np.load(path / f"{name}.npy")


def check_panel_listing(path, meta, kind):
    has = _load(path, "has_quote")
    listed = _load(path, "is_listed")
    bad = np.argwhere(has & ~listed)
    problems = [
        dict(symbol=meta["symbols"][j], date=meta["dates"][i]) for i, j in bad[:50]
    ]
    return _strict(
        problems if len(bad) else [],
        int(has.sum()),
        f"{kind}：有行情的格子都在上市期内",
        extra=dict(count=int(len(bad))),
    )


def _quote_pairs(has):
    """每列相邻两个有行情日 (p, t)，跨停牌；返回 (列, p, t) 三个数组。"""
    cols, ps, ts = [], [], []
    for j in range(has.shape[1]):
        q = np.flatnonzero(has[:, j])
        if len(q) > 1:
            cols.append(np.full(len(q) - 1, j))
            ps.append(q[:-1])
            ts.append(q[1:])
    if not cols:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty, empty
    return np.concatenate(cols), np.concatenate(ps), np.concatenate(ts)


def _apply_quote_events(close, split, cash, cols, ps, span):
    """按 (p, t] 内真实交易日数推进各报价对。返回参考价和含分红再投资的份数。"""
    mark = close[ps, cols]  # 高级索引已经给出独立副本。
    shares = np.ones(len(cols))

    def advance(live, step):
        rows = ps[live] + step
        symbols = cols[live]
        c = cash[rows, symbols]
        s = split[rows, symbols]
        before = mark[live]
        after = np.maximum(before - c, 0)
        with np.errstate(all="ignore"):
            # 分红按除息后的参考价再投资，再按拆分改份数。
            shares[live] *= np.where(c > 0, before / after, 1.0) * s
        mark[live] = after / s

    # 每对至少推进一天。首日用连续切片限制临时数组，余下只处理跨停牌的报价对。
    block = 65_536
    for start in range(0, len(cols), block):
        advance(slice(start, start + block), 1)
    active = np.flatnonzero(span > 1)
    step = 2
    while len(active):
        advance(active, step)
        active = active[span[active] > step]
        step += 1
    return mark, shares


def check_fund_events(path, meta, register):
    """面板的拆分、分红能不能解释交易所前收盘和复权因子：两条路径，都跨停牌、覆盖全部有行情日。

    对每只基金相邻两个有行情日 p < t，把 (p, t] 里面板的事件按引擎的规则依次作用：
    - 参考价：mark = (mark − 分红) / 拆分，从 p 日收盘开始；要求与 t 日交易所前收盘相差不超过 0.5%
      （``fund_gap``）。漏记拆分、多记分红、事件放错日子都会在这里出现。
    - 持有收益：1 份从 p 日收盘持有到 t 日收盘，拆分改份数，分红按当时的参考价再投资（与复权因子的口径
      相同）；要求与复权因子给出的收益 收盘(t)·因子(t) / (收盘(p)·因子(p)) 相差不超过 0.5%
      （``fund_factor``）。
    - 两天之一没有复权因子的单列计数（``fund_factor_missing``，按代码登记）。
    与面板构建的裁决规则是两条独立的路径：这里不读分红表、不看因子比去找事件。

    注意：面板以复权因子为准记事件，所以 ``fund_factor`` 按构造几乎必然 0 不符，它只防面板写坏；
    真正检验事件对不对的是 ``fund_gap``。两条都用面板里映射过的复权因子，查不出代码映射本身的错，
    那由 `check_duplicate_quotes` 守。

    分级基金（证券表 ``fund_class == "graded"``）整类不进判定：A 份额的定期折算不在复权因子里，
    逐条豁免没有意义；它们的不符只计数（``graded_cells``），`fund_market` 默认也不让交易。
    """
    has = _load(path, "has_quote")
    close = _load(path, "close")
    prev = _load(path, "previous_close")
    adj = _load(path, "adj_factor")
    split = _load(path, "split")
    cash = _load(path, "cash_dividend")
    dates = np.array(meta["dates"])
    symbols = np.array(meta["symbols"])
    securities = pl.read_parquet(path / "securities.parquet")
    graded_codes = set(
        securities.filter(pl.col("fund_class") == "graded")["symbol"].to_list()
    )
    graded = np.array([str(s) in graded_codes for s in symbols])
    cols, ps, ts = _quote_pairs(has)
    span = ts - ps
    mark, shares = _apply_quote_events(close, split, cash, cols, ps, span)
    with np.errstate(all="ignore"):
        gap_dev = mark / prev[ts, cols] - 1
        held = shares * close[ts, cols] / close[ps, cols]
        factor = close[ts, cols] * adj[ts, cols] / (close[ps, cols] * adj[ps, cols])
        factor_dev = held / factor - 1
    has_prev = np.isfinite(prev[ts, cols])
    is_graded = graded[cols]
    gap_all = has_prev & ~(np.abs(gap_dev) <= EVENT)
    gap_bad = gap_all & ~is_graded
    no_factor = ~np.isfinite(factor)
    factor_all = ~no_factor & ~(np.abs(factor_dev) <= EVENT)
    factor_bad = factor_all & ~is_graded

    def cells(mask):
        return [
            dict(symbol=str(symbols[j]), date=str(dates[t]))
            for j, t in zip(cols[mask], ts[mask], strict=True)
        ]

    events = (split != 1) | (cash > 0)
    gap = _judge(
        cells(gap_bad),
        register,
        "fund_gap",
        int(has_prev.sum()),
        "相邻两个有行情日之间（跨停牌）面板的拆分、分红把上一收盘推成交易所前收盘（容差 0.5%）",
        extra=dict(
            over_two_percent=int(
                (has_prev & ~is_graded & (np.abs(gap_dev) > 0.02)).sum()
            ),
            pairs_across_suspension=int((span > 1).sum()),
            graded_cells=int((gap_all & is_graded).sum()),
            graded_symbols=int(graded.sum()),
        ),
    )
    fac = _judge(
        cells(factor_bad),
        register,
        "fund_factor",
        int((~no_factor).sum()),
        "面板事件给出的持有收益与复权因子给出的收益一致（容差 0.5%，跨停牌）",
        extra=dict(
            over_two_percent=int(
                (~no_factor & ~is_graded & (np.abs(factor_dev) > 0.02)).sum()
            ),
            graded_cells=int((factor_all & is_graded).sum()),
            event_cells=int(events.sum()),
            split_cells=int((split != 1).sum()),
            dividend_cells=int((cash > 0).sum()),
        ),
    )
    missing_symbols = sorted({str(s) for s in symbols[cols[no_factor & ~is_graded]]})
    miss = _judge(
        [dict(symbol=s) for s in missing_symbols],
        register,
        "fund_factor_missing",
        len(cols),
        "有行情的日子都有复权因子（按代码登记例外）",
        extra=dict(cells=int(no_factor.sum())),
    )
    return gap, fac, miss


def _tied_amounts(amount, traded, days):
    """只筛掉不可能匹配的格子，返回行主序下的候选。稠密时改为逐日处理。"""
    if amount.dtype != np.float64:
        # 混合整型和浮点型堆叠时可能丢失低位，保留原始类型提升顺序。
        return None
    tied = np.zeros(traded.shape, dtype=bool)
    for day in days:
        cols = np.flatnonzero(traded[day])
        order = cols[np.argsort(amount[day, cols])]
        values = amount[day, order]
        equal = values[1:] == values[:-1]
        if equal.any():
            tied[day, order[:-1][equal]] = True
            tied[day, order[1:][equal]] = True
    # 稀疏分支另需两个下标及六个字段的取值，限制其总量。
    if np.count_nonzero(tied) > traded.size // 8:
        return None
    return np.nonzero(tied)


def _quote_rows(path, traded, volume):
    """六个字段同原顺序堆叠。候选稀疏时，四张价格矩阵依次读入和释放。"""
    amount = _load(path, "amount")
    names = ("open", "high", "low", "close")
    days = np.flatnonzero(traded.sum(axis=1) > 1)
    locations = _tied_amounts(amount, traded, days)
    if locations is None:
        fields = [_load(path, k) for k in names] + [volume, amount]
        for day in days:
            cols = np.flatnonzero(traded[day])
            yield day, cols, np.stack([f[day, cols] for f in fields])
        return

    row, col = locations
    values = [_load(path, k)[row, col] for k in names]
    keys = np.stack([*values, volume[row, col], amount[row, col]])
    del values
    for day, start, count in zip(
        *np.unique(row, return_index=True, return_counts=True), strict=True
    ):
        at = slice(start, start + count)
        yield day, col[at], keys[:, at]


def _equal_quotes(cols, keys):
    # 稳定排序让完全相同的列保持升序。逐元比较保留正负零相等、NaN 不等的规则。
    order = np.lexsort(keys)
    values = keys[:, order]
    equal = (values[:, 1:] == values[:, :-1]).all(axis=0)
    edges = np.flatnonzero(np.diff(equal, prepend=False, append=False))
    for start, end in edges.reshape(-1, 2):
        yield cols[order[start : end + 1]]


def check_duplicate_quotes(path, meta, kind):
    """硬不变量：同一段行情不许出现在两列里（代码复用拆错、七位 / 六位代码重复、别的代码的行情记错地方），
    会让全市场等权之类的配置把同一只证券算两遍。

    两列在同一天开高低收、成交量、成交额都逐元相同（且有成交）记一次「同日相同」。一对列有下面任一情形即失败：
    连续 3 个共同有行情日都相同（一段）；或共同有行情日不少于 2 天且天天相同（两列的重叠就是同一段）。
    零星的单日相同是巧合（货币 ETF 常在 100 元整成交 1 手），只计数。另：七位代码与对应六位代码的重叠
    有行情日必须为 0。不允许例外。
    """
    has = _load(path, "has_quote")
    vol = _load(path, "volume")
    symbols = np.array(meta["symbols"])
    dates = np.array(meta["dates"])
    traded = has & (vol > 0)
    same = defaultdict(list)
    for i, cols, keys in _quote_rows(path, traded, vol):
        day = int(i)
        for group in _equal_quotes(cols, keys):
            for pair in itertools.combinations(group.tolist(), 2):
                same[pair].append(day)
    problems = []
    for (a, b), rows in sorted(same.items()):
        common = np.flatnonzero(traded[:, a] & traded[:, b])
        position = np.searchsorted(common, rows)
        run = longest = 1
        for x, y in zip(position, position[1:], strict=False):
            run = run + 1 if y == x + 1 else 1
            longest = max(longest, run)
        if longest >= 3 or (len(rows) >= 2 and len(rows) == len(common)):
            problems.append(
                dict(
                    symbols=[str(symbols[a]), str(symbols[b])],
                    same_days=len(rows),
                    common_days=len(common),
                    first=str(dates[rows[0]]),
                    last=str(dates[rows[-1]]),
                )
            )
    index = {str(s): j for j, s in enumerate(symbols)}
    overlaps = {}
    for s, j in index.items():
        code, exchange = s.split(".")
        if len(code) == 7 and f"{code[:6]}.{exchange}" in index:
            other = index[f"{code[:6]}.{exchange}"]
            overlaps[s] = int((has[:, j] & has[:, other]).sum())
    bad_overlap = {k: v for k, v in overlaps.items() if v}
    if bad_overlap:
        problems.append(dict(seven_six_overlap=bad_overlap))
    return _strict(
        problems,
        int(has.sum()),
        f"{kind}：没有一段行情同时出现在两列里；七位与六位代码的有行情日不重叠",
        extra=dict(
            seven_digit_pairs=overlaps,
            single_day_matches=sum(len(v) for v in same.values()),
            pairs_with_matches=len(same),
        ),
    )


def check_close_corrections(path, meta):
    """修补过的收盘价（`close_corrected`）逐格等于下一交易日的交易所前收盘；只统计，不允许不符。"""
    marked = _load(path, "close_corrected")
    close = _load(path, "close")
    prev = _load(path, "previous_close")
    dates = np.array(meta["dates"])
    rows, cols = np.nonzero(marked)
    bad = [
        dict(symbol=meta["symbols"][j], date=str(dates[i]))
        for i, j in zip(rows, cols, strict=True)
        if i + 1 >= len(dates) or close[i, j] != prev[i + 1, j]
    ]
    return _strict(
        bad,
        int(len(rows)),
        "对源数据错误的整天修补（见 fund_panel.CLOSE_FIXES）：修补后的收盘等于次日交易所前收盘",
        extra=dict(
            by_date=dict(Counter(str(dates[i]) for i in rows)),
            cells=int(len(rows)),
        ),
    )


def check_fund_limits(path, meta, register):
    """实际涨跌幅不超过按规则分档的涨跌停（上市首日除外）：反查涨跌停档位是否认对。"""
    from .fund_rules import classify

    close = _load(path, "close")
    high = _load(path, "high")
    low = _load(path, "low")
    prev = _load(path, "previous_close")
    has = _load(path, "has_quote")
    securities = pl.read_parquet(path / "securities.parquet")
    order = {s: i for i, s in enumerate(meta["symbols"])}
    classes = classify(securities).sort(
        pl.col("symbol").replace_strict(order, return_dtype=pl.Int64)
    )
    dates = np.array(meta["dates"])
    limit = np.full(close.shape, 0.1)
    for j, r in enumerate(classes.iter_rows(named=True)):
        if r["limit"] > 0.1:
            limit[dates >= (r["limit_from"] or "0"), j] = r["limit"]
        if r["asset_class"] == "reits":
            limit[:, j] = np.maximum(limit[:, j], 0.1)
    first = np.where(has.any(axis=0), has.argmax(axis=0), -1)
    with np.errstate(invalid="ignore", divide="ignore"):
        move = np.fmax(np.fmax(high, close) / prev - 1, 1 - np.fmin(low, close) / prev)
    over = (move > limit + 0.0005 + 0.0015 / np.where(prev > 0, prev, np.nan)) & has
    over[first[first >= 0], np.flatnonzero(first >= 0)] = False
    problems = [
        dict(symbol=meta["symbols"][j], date=meta["dates"][i])
        for i, j in np.argwhere(over)
    ]
    return _judge(
        problems,
        register,
        "fund_price_limits",
        int(has.sum()),
        "涨跌幅不超过规则档位（上市首日除外）",
    )


def check_cb_limits(path, meta):
    """2022-08-01 起实际最高最低价越过按规则算的涨跌停价（超出 0.005 元）的格子：只统计。"""
    from .cb_rules import price_limits

    dates = np.array(meta["dates"])
    listed = _load(path, "is_listed")
    has = _load(path, "has_quote")
    first = listed & ~np.vstack([np.zeros((1, listed.shape[1]), bool), listed[:-1]])
    up, down = price_limits(dates, _load(path, "previous_close"), first)
    high, low = _load(path, "high"), _load(path, "low")
    over = has & ((high > up + 0.005) | (low < down - 0.005))
    checked = int((has & np.isfinite(up)).sum())
    return _check(
        "info",
        checked,
        0,
        dict(
            over=int(over.sum()),
            examples=[
                dict(symbol=meta["symbols"][j], date=meta["dates"][i])
                for i, j in np.argwhere(over)[:20]
            ],
        ),
        "涨跌幅新规（2022-08-01）之后越过规则涨跌停价的格子；面板起点为区间首行时首日按前收盘计，会多出几格",
    )


def known_conversion_price(dates, symbols, basic, changes, listed):
    """按「max(生效日, 公告日的下一交易日)」另算一遍当时可知的转股价（不调用面板代码）。"""
    t = len(dates)
    first = {r["ts_code"]: r["first_conv_price"] for r in basic.iter_rows(named=True)}
    out = np.full((t, len(symbols)), np.nan)
    groups = {}
    for code, pub, chg, after in changes.select(
        "ts_code", "publish_date", "change_date", "convertprice_aft"
    ).iter_rows():
        if after is None:
            continue
        eff = int(np.searchsorted(dates, chg)) if chg else t
        known = int(np.searchsorted(dates, pub, side="right")) if pub else t
        groups.setdefault(code, []).append(
            (max(eff, known), chg or "", pub or "", float(after))
        )
    for j, code in enumerate(symbols):
        value = first.get(code)
        value = np.nan if value is None else float(value)
        events = sorted(groups.get(code, []))
        k = 0
        for i in range(t):
            while k < len(events) and events[k][0] <= i:
                value = events[k][3]
                k += 1
            if listed[i, j]:
                out[i, j] = value
    return out


def check_cb_conversion(store, path, meta, register, *, tables=None):
    dates = np.array(meta["dates"])
    symbols = np.array(meta["symbols"])
    read = _reader(store, tables)
    basic = read("cb_basic").unique("ts_code", keep="last")
    changes = _read(store, "cb_price_chg").unique(
        ["ts_code", "publish_date", "change_date", "convertprice_aft"], keep="last"
    )
    listed = _load(path, "is_listed")
    panel_cp = _load(path, "conversion_price")
    expected = known_conversion_price(dates, symbols, basic, changes, listed)
    diff = ~((expected == panel_cp) | (np.isnan(expected) & np.isnan(panel_cp)))
    strict = _strict(
        [
            dict(symbol=str(symbols[j]), date=str(dates[i]))
            for i, j in np.argwhere(diff)[:50]
        ],
        int(listed.sum()),
        "面板 conversion_price 与原始表重算（当时可知）逐格相同",
        extra=dict(count=int(diff.sum())),
    )
    # 源的转股价值按「生效日」换转股价；另算一遍同口径的转股价值与源比较，确认公式和正股价对得上。
    source_timing = changes.with_columns(publish_date=pl.lit("00000000"))
    cp_source = known_conversion_price(dates, symbols, basic, source_timing, listed)
    stock = _load(path, "stock_close")
    source = _load(path, "source_conversion_value")
    has = _load(path, "has_quote")
    with np.errstate(invalid="ignore", divide="ignore"):
        value = 100.0 / cp_source * stock
        rel = value / source - 1
    compared = has & np.isfinite(rel)
    bad = compared & (np.abs(rel) > 0.01)
    problems = [
        dict(symbol=str(symbols[j]), date=str(dates[i])) for i, j in np.argwhere(bad)
    ]
    with np.errstate(invalid="ignore", divide="ignore"):
        panel_rel = _load(path, "conversion_value") / source - 1
    timing = int((compared & (np.abs(panel_rel) > 0.01) & ~bad).sum())
    loose = _judge(
        problems,
        register,
        "cb_conversion_value_source",
        int(compared.sum()),
        "同口径（按生效日换转股价）算出的转股价值与源相差不超过 1%",
        extra=dict(
            median_abs_relative=float(np.nanmedian(np.abs(rel[compared])))
            if compared.any()
            else None,
            panel_differs_only_by_timing=timing,
        ),
    )
    return strict, loose


def verify_funds(store, *, write=True, known=None):
    """全部校验；返回报告 dict，并写 ``reports/funds_verify.json`` 与 ``.md``。"""
    started = time.perf_counter()
    known = load_known() if known is None else known
    register = Register(known)
    days = open_days(store)
    tables = {}
    read = _reader(store, tables)
    fund_basic = read("fund_basic")
    fund_daily = read("fund_daily")
    checks = {"manifest_files": check_manifest(store)}
    checks.update(check_etf(store, tables=tables))
    for name, item in check_partitions(store, days, register, tables=tables).items():
        checks[f"partitions_{name}"] = item
    # ETF 证券日去重完成后再载入复权和转债表。
    fund_adj = read("fund_adj")
    fund_div = _read(store, "fund_div")
    cb_basic = read("cb_basic")
    cb_daily = read("cb_daily")
    calls = _read(store, "cb_call")
    checks["unique_keys"] = check_unique(store, tables=tables)
    # 后面的面板检查只复用两张基础表和 ETF 专题表。
    for name in ("fund_daily", "fund_adj", "fund_share", "cb_daily"):
        tables.pop(name, None)
    checks["fund_vwap"] = check_vwap(
        fund_daily, register, check="fund_vwap", volume_scale=100, amount_scale=1000
    )
    checks["cb_vwap"] = check_vwap(
        cb_daily, register, check="cb_vwap", volume_scale=10, amount_scale=10000
    )
    checks["cb_zero_rows"] = check_zero_rows(cb_daily)
    checks["code_reuse"] = check_code_reuse(
        fund_basic, fund_daily, fund_adj, fund_div, cb_basic, cb_daily, register
    )
    checks["cb_traded_outside_life"] = check_cb_life(cb_daily, cb_basic, register)
    checks["cb_after_end"] = check_cb_after_end(cb_daily, cb_basic, calls, days)
    # 稠密面板校验会载入多张矩阵，避免同时保留已检查完的原始长表。
    del fund_daily, fund_adj, fund_div, cb_daily, calls
    versions = {}
    for kind in ("fund", "cb"):
        found = _panel(store, kind)
        if found is None:
            checks[f"{kind}_panel"] = _check(
                "fail", 0, 1, {}, f"{kind} 面板尚未构建：先 build-funds"
            )
            continue
        path, meta = found
        versions[kind] = meta["version"]
        checks[f"{kind}_panel_listing"] = check_panel_listing(path, meta, kind)
        if kind == "fund":
            checks["etf_panel"] = check_etf_panel(store, path, meta, tables=tables)
            tables.pop("etf_share_size", None)
            gap, fac, miss = check_fund_events(path, meta, register)
            checks["fund_gap"] = gap
            checks["fund_factor"] = fac
            checks["fund_factor_missing"] = miss
            checks["fund_duplicate_quotes"] = check_duplicate_quotes(path, meta, kind)
            checks["fund_close_corrected"] = check_close_corrections(path, meta)
            checks["fund_price_limits"] = check_fund_limits(path, meta, register)
        else:
            strict, loose = check_cb_conversion(
                store, path, meta, register, tables=tables
            )
            checks["cb_panel_conversion_price"] = strict
            checks["cb_conversion_value_source"] = loose
            checks["cb_price_limits"] = check_cb_limits(path, meta)
    verdicts = Counter(item["verdict"] for item in checks.values())
    report = dict(
        verdict="fail" if verdicts["fail"] else "pass",
        verdicts=dict(verdicts),
        generated_at=datetime.now(UTC).isoformat(),
        elapsed_seconds=time.perf_counter() - started,
        panel_versions=versions,
        raw_version=store.fund_version,
        known_exceptions=dict(
            entries=len(known.get("entries", [])),
            used=len(register.used),
            by_check=dict(Counter(e["check"] for e in known.get("entries", []))),
            cause_unknown=register.cause_unknown(known),
        ),
        stale_exceptions=register.stale(known)[:100],
        checks=checks,
    )
    if write:
        folder = store.root / "reports"
        atomic_json(
            folder / "funds_verify.json", json.loads(json.dumps(report, default=str))
        )
        lines = [
            "# 场内基金与可转债校验",
            "",
            f"总结论：**{report['verdict']}**；生成 {report['generated_at']}；已知例外 "
            f"{report['known_exceptions']['used']} / {report['known_exceptions']['entries']} 条用到，"
            f"其中原因未查明 {report['known_exceptions']['cause_unknown']['count']} 条",
            "",
            "| 检查 | 结论 | 检查数 | 未解释 | 已解释 | 说明 |",
            "|---|---|---|---|---|---|",
        ]
        for name, item in checks.items():
            lines.append(
                f"| {name} | {item['verdict']} | {item['checked']} | {item['failed']} | {item['explained']} | {item['note']} |"
            )
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "funds_verify.md").write_text("\n".join(lines) + "\n")
    return report


__all__ = ["Register", "load_known", "verify_funds"]


def check_etf(store, *, tables=None):
    """专题表覆盖与份额交叉核对；两源差异只报告，不覆盖已有 fund_share。"""
    read = _reader(store, tables)
    basic, size = (
        read("etf_basic"),
        read("etf_share_size"),
    )
    fund_basic, daily = read("fund_basic"), read("fund_daily")
    expected = (
        set(fund_basic.filter(pl.col("name").str.contains("ETF"))["ts_code"])
        if len(fund_basic)
        else set()
    )
    available = set(basic["ts_code"]) if len(basic) else set()
    covered = len(expected & available)
    out = {
        "etf_basic_coverage": _check(
            "info",
            len(expected),
            0,
            dict(
                covered=covered,
                expected=len(expected),
                ratio=covered / len(expected) if expected else None,
                rows=len(basic),
                statuses=dict(Counter(basic["list_status"])) if len(basic) else {},
            ),
            "当前 ETF 主表对基金表中 ETF 的覆盖；含 L/D/P，跟踪指数为现值",
        )
    }
    expected_days = (
        daily.select("ts_code", "trade_date")
        .filter(
            pl.col("ts_code").is_in(sorted(expected | available))
            & (pl.col("trade_date") >= "20090105")
        )
        .unique()
        if len(daily)
        else pl.DataFrame()
    )
    present = (
        size.select("ts_code", "trade_date").unique() if len(size) else pl.DataFrame()
    )
    covered = (
        len(expected_days.join(present, on=["ts_code", "trade_date"], how="semi"))
        if len(expected_days) and len(present)
        else 0
    )
    out["etf_share_size_coverage"] = _check(
        "info",
        len(expected_days),
        0,
        dict(
            covered=covered,
            expected=len(expected_days),
            ratio=covered / len(expected_days) if len(expected_days) else None,
            rows=len(size),
            start=size["trade_date"].min() if len(size) else None,
            end=size["trade_date"].max() if len(size) else None,
        ),
        "2009-01-05 起有行情 ETF 的证券日覆盖；分区缺口另作硬检查",
    )
    del expected_days, present
    share = read("fund_share") if len(size) else pl.DataFrame()
    if len(size) and len(share):
        joined = size.join(
            share.select("ts_code", "trade_date", "fd_share"),
            on=["ts_code", "trade_date"],
            how="inner",
        ).filter(pl.col("total_share").is_finite() & pl.col("fd_share").is_finite())
        bad = joined.filter(
            (pl.col("total_share") - pl.col("fd_share")).abs()
            > pl.max_horizontal(pl.lit(0.0001), pl.col("fd_share").abs() * 1e-6)
        )
    else:
        joined = bad = pl.DataFrame()
    out["etf_share_consistency"] = _check(
        "info",
        len(joined),
        0,
        dict(
            matched=len(joined) - len(bad),
            different=len(bad),
            rate=(len(joined) - len(bad)) / len(joined) if len(joined) else None,
            examples=bad.select("ts_code", "trade_date", "total_share", "fd_share")
            .head(20)
            .to_dicts()
            if len(bad)
            else [],
        ),
        "同股同日原值均为万份；容差 max(0.0001 万份, 1ppm)；差异只报告，不影响判定",
    )
    return out


def _etf_finite_dates(raw, coverage):
    """独立检查原表每天两字段都有在市证券的有限值，不用清单行数替代数据覆盖。"""
    fields = ("total_share", "total_size")
    if not {"trade_date", "ts_code", *fields} <= set(raw.columns):
        return set()
    grouped = raw.group_by("trade_date").agg(
        pl.col("ts_code").filter(pl.col(n).cast(pl.Float64).is_finite()).alias(n)
        for n in fields
    )
    valid = set()
    for row in grouped.iter_rows(named=True):
        eligible = coverage.eligible(row["trade_date"])
        if all(
            set(row[n]) if eligible is None else eligible.intersection(row[n])
            for n in fields
        ):
            valid.add(row["trade_date"])
    return valid


def check_etf_panel(store, path, meta, *, tables=None):
    """独立从原始专题表逐格复算单位，并检查对外说明仍标为次日可知。"""
    fields = ("total_share", "total_size")
    if not set(fields) <= set(meta["fields"]):
        return _check("info", 0, 0, {}, "旧面板没有 ETF 字段；需重建")
    read = _reader(store, tables)
    raw = read("etf_share_size")
    basic = read("etf_basic")
    coverage = EtfCoverage(basic, read("fund_basic"))
    required = [d for d in meta["dates"] if coverage.required(d)]
    finite = _etf_finite_dates(raw, coverage)
    dates = {d: i for i, d in enumerate(meta["dates"])}
    symbols = {s: j for j, s in enumerate(meta["symbols"])}
    expected = {n: np.full((len(dates), len(symbols)), np.nan) for n in fields}
    for row in raw.iter_rows(named=True):
        i, j = dates.get(row["trade_date"]), symbols.get(row["ts_code"])
        if i is None or j is None or row["trade_date"] < "20090105":
            continue
        for name in fields:
            if row[name] is not None:
                expected[name][i, j] = float(row[name]) * 10_000.0
    bad, checked = [], 0
    if required and not len(raw):
        bad.append(dict(table="etf_share_size", problem="empty_source"))
    daily_bad = []  # 汇总问题排在逐日明细前，避免报告截断后丢掉整列为空的原因。
    for day in required:
        if day not in finite:
            daily_bad.append(
                dict(table="etf_share_size", date=day, problem="no_effective_coverage")
            )
    for name in fields:
        got = _load(path, name)
        checked += got.size
        if required and not np.isfinite(got).any():
            bad.append(dict(field=name, problem="no_finite_values"))
        for day in required:
            eligible = coverage.eligible(day)
            columns = [
                j for s, j in symbols.items() if eligible is None or s in eligible
            ]
            if not np.isfinite(got[dates[day], columns]).any():
                daily_bad.append(dict(field=name, date=day, problem="no_finite_day"))
        same = (got == expected[name]) | (np.isnan(got) & np.isnan(expected[name]))
        for i, j in np.argwhere(~same):
            bad.append(
                dict(field=name, date=meta["dates"][i], symbol=meta["symbols"][j])
            )
        if "次日可知" not in meta["fields"][name]["known_at"]:
            bad.append(dict(field=name, problem="known_at"))
    if not len(basic):
        bad.append(dict(table="etf_basic", problem="empty_source"))
    table_path = path / "table_etf_basic.parquet"
    if not table_path.exists():
        bad.append(dict(table="etf_basic", problem="missing"))
    elif len(basic):
        actual = pl.read_parquet(table_path)
        renamed = basic.rename({"ts_code": "symbol", "_fetched_at": "fetched_at"})
        if not actual.sort("symbol").equals(renamed.sort("symbol")):
            bad.append(dict(table="etf_basic", problem="content"))
    return _strict(
        bad + daily_bad,
        checked,
        "ETF 专题原值 × 10000；不移位、不前填，元数据明确次日可知；主表内容一致",
    )
