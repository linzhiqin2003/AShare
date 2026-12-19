"""A 股扩展数据按各自原生粒度抓取。只写显式选择的独立研究分区。"""

import asyncio
import logging
import re
import time
from collections import Counter, deque
from contextlib import ExitStack
from datetime import UTC, date, datetime, timedelta

import polars as pl

from ashare.locks import lock

from .catalog import SYMBOL_ALIASES
from .equity_members import MEMBER_TABLES, member_batches, member_day, member_recheck
from .equity_sources import FEEDS, MARKET_CONTEXT, MINUTE_FEEDS, REALTIME, source_keys
from .research_sync import QUARTERS, day_string, research_root
from .sources import FetchResult, Tushare
from .sources.base import SourceError
from .store import Store
from .sync import months

LOG = logging.getLogger(__name__)


def mapped_symbols(store, kind):
    mapping = "issuer_cb_map" if kind == "bond" else "ths_index"
    ref = store.get(mapping + "/all")
    if not ref or ref.get("status") != "complete":
        raise FileNotFoundError(f"请先同步 {mapping}")
    table = pl.read_parquet(store.root / ref["file"])
    if kind == "board":
        table = table.filter(pl.col("exchange") == "A")
    if table.is_empty():
        raise FileNotFoundError(f"缺少有效代码 {mapping}")
    return sorted(table["ts_code"].to_list())


def plan(name, start, end, dates, symbols, *, listed=None):
    """月分区取完整自然月，不以查询窗口的片段替换现有整月。"""
    s = FEEDS[name]
    start = max(start, s.start)
    end = min(end, s.stop or end)
    if start > end:
        return
    if s.partition in ("week_close", "month_close"):
        # 以完整日历分期，再裁剪查询区间，周中结束查询不能产生伪周末。
        ends = {}
        for d in dates:
            period = (
                date.fromisoformat(d).isocalendar()[:2]
                if s.partition == "week_close"
                else d[:6]
            )
            ends[period] = d
        for d in sorted(ends.values()):
            if start <= d <= end:
                yield d, {"trade_date": d}
    elif s.partition == "day":
        for d in dates:
            if start <= d <= end:
                yield d, {"trade_date": d}
    elif s.partition in ("all", "catalog", "lookup"):
        yield "all", {}
    elif s.partition in ("calendar", "month"):
        for left, right in months(start, end):
            key = left[:6]
            if s.partition == "month":
                yield key, {"start_date": left, "end_date": right}
            else:
                yield key, {"month": key}
    elif s.partition == "period":
        for y in range(int(start[:4]), int(end[:4]) + 1):
            for suf in QUARTERS:
                quarter = str(y) + suf
                if start <= quarter <= end:
                    yield (
                        quarter,
                        {
                            "end_date"
                            if name == "disclosure_date"
                            else "period": quarter
                        },
                    )
    elif s.partition in ("symbol_year", "basket_year"):
        for y in range(int(end[:4]), int(start[:4]) - 1, -1):
            members = listed.get(str(y), ()) if listed is not None else symbols
            if name == "cyq_chips":
                # 三组历史换码均以新码返回旧区间，旧码明确报无此数据。
                # 仅同一年两个代码同时存在才去掉旧码，不能按名称或代码相似性猜测。
                present = set(members)
                skipped = {r["old"] for r in SYMBOL_ALIASES if r["new"] in present}
                members = [m for m in members if m not in skipped]
            for symbol in members:
                # 日清单中有退市历史代码 510680J.SH、159908J.SZ，不能截去后缀并给新基金。
                pattern = (
                    r"[0-9]{6}J?\.(?:SH|SZ)"
                    if s.partition == "basket_year"
                    else r"[0-9]{6}\.(?:SH|SZ|BJ)"
                )
                if not re.fullmatch(pattern, symbol):
                    raise ValueError("非标准证券代码")
                yield (
                    f"{y}_{symbol}",
                    dict(ts_code=symbol, start_date=f"{y}0101", end_date=f"{y}1231"),
                )
    elif s.partition == "board":
        for code in symbols:
            if not re.fullmatch(r"[0-9A-Za-z]{5,9}\.TI", code):
                raise ValueError("非标准板块代码")
            yield code, {"ts_code": code}
    elif s.partition in ("symbol", "fund", "bond"):
        for symbol in symbols:
            # 旧基金有重号追加一位或字母的历史代码。T600018.SH 是旧上市主体的独立代码。
            pattern = (
                r"[0-9A-Z]{6,7}\.(?:SH|SZ|OF)"
                if s.partition == "fund"
                else r"[0-9A-Z]{6}\.(?:SH|SZ)"
                if s.partition == "bond"
                else r"(?:[0-9]{6}\.(?:SH|SZ|BJ)|T600018\.SH)"
            )
            if not re.fullmatch(pattern, symbol):
                raise ValueError("非标准证券代码")
            yield symbol, {"ts_code": symbol}
    else:
        raise ValueError(f"未知分区类型 {s.partition}")


def source_day(name):
    """带时分秒的来源先验证时间，再投到八位交易日。"""
    col = pl.col(FEEDS[name].date).cast(pl.String).str.strip_chars()
    if name == "stk_nineturn" or name in MINUTE_FEEDS:
        col = col.str.strptime(
            pl.Datetime, "%Y-%m-%d %H:%M:%S", strict=False
        ).dt.strftime("%Y%m%d")
    return col


def validate(name, part, data):
    s = FEEDS[name]
    if not len(data):
        # 稀疏、节假日、休市、非适用及已停用源有合法空分区，验收时按源报告。
        return
    missing = set(s.columns.split(",")) - set(data.columns)
    if missing:
        raise ValueError(f"{name}/{part} 缺列 {sorted(missing)}")
    if name == "hm_list":
        labels = data["name"].cast(pl.String).str.strip_chars()
        if (
            labels.n_unique() != len(data)
            or labels.null_count()
            or (labels == "").any()
        ):
            raise ValueError("游资名录有重复或空名称")
        return
    if name == "bse_mapping":
        for k in ("o_code", "n_code"):
            if data[k].n_unique() != len(data) or data[k].null_count():
                raise ValueError("北交所映射缺代码或一对多")
        return
    if s.partition == "catalog":
        if (
            data["factor_name"].n_unique() != len(data)
            or not data.select(
                (pl.col("asset_type") == "STK").fill_null(False).all()
            ).item()
        ):
            raise ValueError("因子库目录存在重复名或非股票记录")
        return
    code = pl.col("ts_code").cast(pl.String)
    day = source_day(name)
    ok = code.str.strip_chars().ne("") if "ts_code" in data.columns else pl.lit(True)
    if name in REALTIME:
        keys = ["ts_code", s.date] if name == "rt_min_daily" else ["ts_code"]
        if data.select(pl.struct(keys).n_unique()).item() != len(data):
            raise ValueError(f"{name} 实时记录重复")
        if name != "rt_k":
            ok &= pl.col("freq").cast(pl.String).str.to_uppercase() == "5MIN"
        if not data.select(ok.fill_null(False).all()).item():
            raise ValueError(f"{name} 实时证券代码或频率无效")
        return
    if name in MARKET_CONTEXT:
        keys = source_keys(name, s).split(",")
        if data.select(pl.struct(keys).n_unique()).item() != len(data):
            raise ValueError(f"{name}/{part} 市场序列键重复")
        if name == "margin":
            ok &= pl.col("exchange_id").is_in(["SSE", "SZSE", "BSE"])
    if s.partition == "month":
        ok &= (
            day.str.starts_with(part)
            & day.str.strptime(pl.Date, "%Y%m%d", strict=False).is_not_null()
        )
    elif s.partition in ("symbol_year", "basket_year"):
        y, symbol = part.split("_", 1)
        ok &= (
            (code == symbol)
            & day.str.starts_with(y)
            & day.str.strptime(pl.Date, "%Y%m%d", strict=False).is_not_null()
        )
    elif s.partition in ("symbol", "fund", "bond", "board"):
        ok &= code == part
    elif s.partition == "all":
        ok &= pl.col("is_new") == s.params["is_new"]
    elif s.partition == "lookup":
        if data["ts_code"].n_unique() != len(data):
            raise ValueError(f"{name} 证券代码重复")
        if s.api == "stock_company":
            ok &= pl.col("exchange") == s.params["exchange"]
        elif name == "stock_ownership":
            ok &= pl.col("list_status") == s.params["list_status"]
    else:
        ok &= day == part
    for param, value in s.params.items():
        if name in MINUTE_FEEDS and param == "freq":
            # 分钟频率只在请求中提交，响应不返回 freq。
            continue
        if param in ("tag", "limit_type") and param in data.columns:
            ok &= pl.col(param).cast(pl.String) == value
        if param in ("type", "report_type", "freq"):
            col = "bz_code" if s.api == "fina_mainbz_vip" else param
            ok &= pl.col(col).cast(pl.String) == value
    if not data.select(ok.fill_null(False).all()).item():
        raise ValueError(f"{name}/{part} 返回的代码、日期或报表类型与请求不符")
    if s.unique and data["ts_code"].n_unique() != len(data):
        raise ValueError(f"{name}/{part} 证券日重复，检查分页")
    if name in MINUTE_FEEDS:
        suffix = r":[0-5][05]:00$" if MINUTE_FEEDS[name] == 5 else r":[0-5][0-9]:00$"
        if (
            data["trade_time"].n_unique() != len(data)
            or not data.select(pl.col("trade_time").str.contains(suffix).all()).item()
        ):
            raise ValueError(f"{name}/{part} 分钟时间重复或不在指定分钟网格")
    if name == "factor_value" and data.select(
        pl.struct("trade_date", "factor_name").n_unique()
    ).item() != len(data):
        raise ValueError(f"{name}/{part} 同日同名因子重复")


async def _index_month(client, part, dates):
    """指数估值实际要求指数或交易日，按月保存整组日请求，失败不落半月。"""
    spec = FEEDS["index_dailybasic"]
    frames = []
    calls = retries = 0
    seen = None
    for day in dates:
        if day[:6] != part:
            continue
        item = await client.fetch(
            spec.api, {"trade_date": day}, fields=spec.columns, page_size=spec.limit
        )
        calls += item.calls
        retries += item.retries
        seen = item.fetched_at
        if len(item.table):
            if not item.table.select(
                (pl.col("trade_date") == day).fill_null(False).all()
            ).item():
                raise ValueError(f"指数估值返回了非请求日 {day} 的记录")
            frames.append(item.table)
    if seen is None:
        raise ValueError(f"指数请求缺少 {part} 的交易日")
    return FetchResult(
        pl.concat(frames, how="vertical_relaxed") if frames else pl.DataFrame(),
        seen,
        calls,
        retries,
    )


async def _realtime(client, name, codes, deadline):
    """只生成可核验的当次快照。分批查询，不把部分成功的实时响应覆盖在旧档上。"""
    spec = FEEDS[name]
    codes = sorted(set(codes))
    if not codes:
        raise ValueError("缺少实时快照对应证券")
    if name == "rt_k":
        queries = ["6*.SH", "0*.SZ", "3*.SZ", "9*.BJ,8*.BJ,4*.BJ"]
    elif name == "rt_min":
        queries = [",".join(codes[i : i + 120]) for i in range(0, len(codes), 120)]
    else:
        queries = codes
    blocks = []
    calls = retries = 0
    seen = None

    async def fetch(query):
        return await client.fetch(
            name, dict(spec.params, ts_code=query), fields=spec.columns
        )

    for start in range(0, len(queries), 5):
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("实时快照超出预算，保留旧档")
        selected = queries[start : start + 5]
        batch = await asyncio.gather(*(fetch(q) for q in selected))
        for query, result in zip(selected, batch, strict=True):
            calls += result.calls
            retries += result.retries
            seen = max(seen or result.fetched_at, result.fetched_at)
            f = result.table
            if not len(f):
                continue
            if len(f) >= spec.limit:
                raise ValueError("实时快照可能被截断")
            if name != "rt_k" and not set(f["ts_code"].to_list()) <= set(
                query.split(",")
            ):
                raise ValueError("实时快照返回请求以外证券")
            blocks.append(f)
    table = pl.concat(blocks, how="vertical_relaxed") if blocks else pl.DataFrame()
    if table.height and name == "rt_k":
        table = table.filter(pl.col("ts_code").is_in(codes))
    return FetchResult(table, seen, calls, retries)


async def _minute_year(client, params, dates, *, name="minute_5"):
    """每块最多 29 × 271 或 138 × 55 行。触及上限递归重查。"""
    spec = FEEDS[name]
    if params.get("freq") != spec.params["freq"]:
        raise ValueError(f"{name} 分钟请求频率不一致")
    span = 29 if MINUTE_FEEDS[name] == 1 else 138
    blocks = []
    calls = retries = 0
    seen = None

    async def read(days):
        nonlocal calls, retries, seen
        query = dict(
            params,
            start_date=date.fromisoformat(days[0]).isoformat() + " 09:00:00",
            end_date=date.fromisoformat(days[-1]).isoformat() + " 16:00:00",
        )
        result = await client.fetch(spec.api, query, fields=spec.columns)
        calls += result.calls
        retries += result.retries
        seen = result.fetched_at
        part = result.table
        if len(part) >= spec.limit:
            mid = len(days) // 2
            if not mid:
                raise ValueError("单证券日分钟行数达到上限")
            await read(days[:mid])
            await read(days[mid:])
        elif len(part):
            if not part.select(
                source_day(name).is_in(days).fill_null(False).all()
            ).item():
                raise ValueError("分钟日期超出请求块")
            blocks.append(part)

    for offset in range(0, len(dates), span):
        await read(dates[offset : offset + span])
    if not seen:
        raise ValueError("缺少分钟数据对应交易日历")
    return FetchResult(
        pl.concat(blocks, how="vertical_relaxed") if blocks else pl.DataFrame(),
        seen,
        calls,
        retries,
    )


async def _bounded_year(client, name, params, dates):
    """当日记录在普通分页时顺序不稳定，按交易日拆成不需要 offset 的区间。"""
    spec = FEEDS[name]
    blocks = []
    calls = 0
    retries = 0
    seen = None

    async def read(days):
        nonlocal calls, retries, seen
        query = dict(params, start_date=days[0], end_date=days[-1], limit=spec.limit)
        result = await client.fetch(spec.api, query, fields=spec.columns)
        calls += result.calls
        retries += result.retries
        seen = result.fetched_at
        part = result.table
        if len(part) >= spec.limit:
            mid = len(days) // 2
            if not mid:
                raise ValueError("单证券日达到接口返回上限")
            await read(days[:mid])
            await read(days[mid:])
            return
        if len(part):
            if not part.select(
                pl.col("trade_date").is_in(days).fill_null(False).all()
            ).item():
                # 少数 PCF 跨周查询会返回周末记录。废弃整个区间响应，按无休市间隔的
                # 日期段重取，不接受超出边界、错日或空日期，不把周末记录延后到周一。
                if (
                    spec.partition == "basket_year"
                    and part.select(
                        pl.col("trade_date")
                        .is_between(pl.lit(days[0]), pl.lit(days[-1]))
                        .fill_null(False)
                        .all()
                    ).item()
                ):
                    cut = 0
                    for pos in range(1, len(days)):
                        if (
                            date.fromisoformat(days[pos])
                            - date.fromisoformat(days[pos - 1])
                        ).days > 1:
                            await read(days[cut:pos])
                            cut = pos
                    if cut:
                        await read(days[cut:])
                        return
                raise ValueError("数据日期超出请求块")
            if name == "factor_value":
                part = part.with_columns(pl.col("factor_value").cast(pl.Float64))
            blocks.append(part)

    # 301 × 20 超过 6000，会造成同样的证券年最多多调 24 次。
    i = 0
    step = 19 if name == "factor_value" else 15
    while i < len(dates):
        now = dates[i : i + step]
        prev = len(blocks)
        await read(now)
        i += len(now)
        if name != "factor_value":
            # 宽基基金与小篮子的行数相差很大，后续查询按上一块的行密度调节。
            n = sum(x.height for x in blocks[prev:])
            step = max(1, min(92, int(0.94 * spec.limit * len(now) / max(n, 1))))
    if not seen:
        raise ValueError("缺少所选年度对应的交易日历")
    return FetchResult(
        pl.concat(blocks, how="vertical_relaxed") if blocks else pl.DataFrame(),
        seen,
        calls,
        retries,
    )


def _no_chips(exc):
    return (
        isinstance(exc, SourceError)
        and exc.api == "cyq_chips"
        and exc.category == "api_error"
        and exc.code == 50101
        and "指定数据不存在" in str(exc)
    )


async def _chip_year(client, params, days, previous):
    """源对部分历史证券报「指定数据不存在」。三种口径交叉核对，绝不生成假空分区。"""
    feed = FEEDS["cyq_chips"]
    try:
        return await client.fetch(
            feed.api, params, fields=feed.columns, page_size=feed.limit
        ), None
    except SourceError as exc:
        if (
            not _no_chips(exc)
            or not days
            or (previous and previous.get("status") == "complete")
        ):
            raise
        probe = days[len(days) // 2]
        for filters in ({"trade_date": probe}, {}):
            try:
                await client.fetch(
                    feed.api,
                    dict(ts_code=params["ts_code"], limit=201, **filters),
                    fields=feed.columns,
                )
            except SourceError as check:
                if not _no_chips(check):
                    raise
            else:
                # 即使返回的是正常空表，也与年度报错矛盾，不能豁免未完成的请求。
                raise ValueError(
                    "筹码分布年度与交叉请求结果矛盾，保留失败分区"
                ) from exc
    return None, {
        "status": "unavailable",
        "dataset": feed.api,
        "partition": params["start_date"][:4] + "_" + params["ts_code"],
        "params": params,
        "refresh_error": None,
        "checked_at": datetime.now(UTC).isoformat(),
        "absence": {
            "period": 50101,
            "single_day": 50101,
            "all_dates": 50101,
            "trade_date": probe,
            "message": "指定数据不存在",
        },
    }


def confirmed_chip_gap(entry, dates):
    """仅认可同一股票年，且含真实交易日探测、无有效快照的三重证据。"""
    if (
        entry.get("dataset") != "cyq_chips"
        or entry.get("status") != "unavailable"
        or entry.get("refresh_error")
        or entry.get("file")
        or entry.get("revisions")
        or not entry.get("checked_at")
    ):
        return False
    try:
        stamp = datetime.fromisoformat(entry["checked_at"])
        year, symbol = entry["partition"].split("_", 1)
        day = entry["absence"]["trade_date"]
    except (KeyError, TypeError, ValueError, AttributeError):
        return False
    return bool(
        stamp.tzinfo is not None
        and isinstance(day, str)
        and day in dates
        and day[:4] == year
        and re.fullmatch(r"[0-9]{6}\.(?:SH|SZ|BJ)", symbol)
        and entry.get("params")
        == {"ts_code": symbol, "start_date": year + "0101", "end_date": year + "1231"}
        and entry["absence"]
        == {
            "period": 50101,
            "single_day": 50101,
            "all_dates": 50101,
            "trade_date": day,
            "message": "指定数据不存在",
        }
    )


def _basket_members(store, name, start, end):
    """用历史日清单和早期份额记录选择查询代码。上市和退市基金同等处理。"""
    exchange = name.split("_")[-1]
    dep = "etf_bs_" + exchange + "_detail"
    years = {}
    for meta in store.entries(dep).values():
        day = meta["partition"]
        if (
            start[:4] <= day[:4] <= end[:4]
            and meta.get("status") == "complete"
            and meta["rows"]
        ):
            years.setdefault(day[:4], []).append(store.root / meta["file"])
    if name == "basket_sh" and start[:4] <= "2007" <= end[:4]:
        # 沪市成分自 2007-05 提供，但两市最小单位表均从 2008 春季才有行。
        # 基金份额记录只决定候选，最终必须有当年清单成分，不能用当前 ETF 名单。
        old = []
        for meta in store.entries("pcf_share").values():
            if (
                meta["partition"].startswith("2007")
                and meta.get("status") == "complete"
                and meta["rows"]
            ):
                old.append(store.root / meta["file"])
        if old:
            years.setdefault("2007", []).extend(old)
        elif "2007" not in years:
            raise FileNotFoundError("2007 年沪市 ETF 篮子需要 pcf_share 份额档案")
    if not years:
        raise FileNotFoundError(f"请先同步 {dep}")
    pool = {}
    for year, paths in years.items():
        values = set()
        for i in range(0, len(paths), 64):
            values.update(
                pl.read_parquet(paths[i : i + 64], columns=["ts_code"])["ts_code"]
                .drop_nulls()
                .unique()
                .to_list()
            )
        pool[year] = sorted(v for v in values if v.endswith("." + exchange.upper()))
    return pool


def _fund_codes(store):
    """合并场内外及清盘名册和已披露的历史持仓代码，保留重号后缀。"""
    found = set()
    for key in ("fund_e_l", "fund_e_d", "fund_o_l", "fund_o_d"):
        record = store.get(key + "/all")
        if not record or record.get("status") != "complete":
            raise FileNotFoundError(f"请先同步 {key}")
        if record["rows"]:
            found.update(
                pl.read_parquet(store.root / record["file"], columns=["ts_code"])[
                    "ts_code"
                ].to_list()
            )
    # 个别旧基金已不在清盘名册。按季档案只补名册，实际聚合只读按基金档案。
    # 只选一段时间同步时允许季度档案不齐，发布前再逐期检查完整性。
    sources = [
        store.root / item["file"]
        for item in store.entries("fund_portfolio").values()
        if item.get("status") == "complete" and item["rows"]
    ]
    for start in range(0, len(sources), 8):
        found.update(
            pl.read_parquet(sources[start : start + 8], columns=["ts_code"])["ts_code"]
            .drop_nulls()
            .unique()
            .to_list()
        )
    return sorted(found)


async def collect(
    client,
    store,
    names,
    *,
    start,
    end,
    dates,
    symbols,
    workers=6,
    force=False,
    refresh_from=None,
    listed=None,
    deadline=None,
    current=None,
):
    """不同源轮转，失败不覆盖成功快照。权限、配额或参数错误只记一次。"""
    if workers < 1 or not names or set(names) - FEEDS.keys() or start > end:
        raise ValueError("数据源、日期或并发数无效")
    names = tuple(dict.fromkeys(names))
    stopped = set()
    pending = {}
    done = Counter()
    errors = []
    with ExitStack() as locks:
        for name in sorted(names):
            locks.enter_context(
                lock(store.root / (".equity-" + name + ".lock"), blocking=False)
            )
            existing = {
                entry["partition"]: entry for entry in store.entries(name).values()
            }
            work = deque()
            members = (
                _basket_members(store, name, start, end)
                if FEEDS[name].partition == "basket_year"
                else listed
            )
            selected = (
                _fund_codes(store) if FEEDS[name].partition == "fund" else symbols
            )
            if FEEDS[name].partition in ("bond", "board"):
                selected = mapped_symbols(store, FEEDS[name].partition)
            for part, params in plan(name, start, end, dates, selected, listed=members):
                prev = existing.get(part)
                refresh = refresh_from and (
                    FEEDS[name].partition
                    in ("symbol", "fund", "bond", "board", "all", "catalog", "lookup")
                    or (
                        part[:4] >= refresh_from[:4]
                        if FEEDS[name].partition in ("symbol_year", "basket_year")
                        else part >= refresh_from[: len(part)]
                    )
                )
                if (
                    prev
                    and prev.get("status") == "complete"
                    and not (force or refresh or prev.get("refresh_error"))
                    and store.complete(f"{name}/{part}")
                ):
                    continue
                work.append((part, params, prev))
            if work:
                pending[name] = work
        order = deque(pending)
        calendar = {}
        for day in dates:
            calendar.setdefault(day[:4], []).append(day)

        overflow = {}

        async def failed(name, part, params, prev, exc):
            key = name + "/" + part
            category = getattr(exc, "category", type(exc).__name__)
            if category in (
                "budget",
                "permission",
                "daily_quota",
                "api_name",
                "api_error",
                "rate_limit",
            ) and not (name == "cyq_chips" and _no_chips(exc)):
                stopped.add(name)
            detail = (
                str(exc)[:280]
                if isinstance(exc, (ValueError, SourceError))
                else category
            )
            error = {
                "partition": part,
                "dataset": name,
                "category": category,
                "detail": detail,
            }
            errors.append(error)
            entry = dict(refresh_error=error)
            if not prev or prev.get("status") != "complete":
                entry.update(
                    status="failed", dataset=name, partition=part, params=params
                )
            await asyncio.to_thread(store.mark, key, entry)
            if len(errors) <= 6:
                LOG.error("扩展源 %s 失败 %s", key, detail)
            if category == "budget":
                order.clear()

        async def worker():
            while order:
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutError("达到采集用时上限，保留已完成分区")
                name = order.popleft()
                if name in stopped:
                    continue
                queue = pending[name]
                part, params, prev = queue.popleft()
                if queue:
                    order.append(name)
                feed = FEEDS[name]
                key = name + "/" + part
                params.update(feed.params)
                try:
                    if name in REALTIME:
                        result = await _realtime(
                            client,
                            name,
                            current if current is not None else symbols,
                            deadline,
                        )
                    elif name in MEMBER_TABLES:
                        result, saturated = await member_day(client, name, part)
                        if saturated:
                            overflow.setdefault(name, {})[part] = (result, params, prev)
                            continue
                    elif name == "index_dailybasic":
                        result = await _index_month(
                            client, part, calendar.get(part[:4], [])
                        )
                    elif name == "cyq_chips":
                        result, evidence = await _chip_year(
                            client, params, calendar.get(part[:4], []), prev
                        )
                        if evidence is not None:
                            await asyncio.to_thread(store.mark, key, evidence)
                            done["cyq_chips_unavailable"] += 1
                            continue
                    elif name in MINUTE_FEEDS:
                        result = await _minute_year(
                            client, params, calendar.get(part[:4], []), name=name
                        )
                    elif name == "factor_value" or feed.partition == "basket_year":
                        result = await _bounded_year(
                            client, name, params, calendar.get(part[:4], [])
                        )
                    else:
                        result = await client.fetch(
                            feed.api, params, fields=feed.columns, page_size=feed.limit
                        )
                    await asyncio.to_thread(store.write, name, part, params, result)
                    done[name] += 1
                    if done[name] % 250 == 0:
                        LOG.info("扩展源 %s 完成 %d 分区", name, done[name])
                except (SourceError, ValueError, pl.exceptions.PolarsError) as exc:
                    await failed(name, part, params, prev, exc)

        await asyncio.gather(*(worker() for _ in range(workers)))
        for name, pending_days in overflow.items():
            for batch in member_batches(pending_days):
                try:
                    if name in stopped:
                        raise ValueError("数据源停止，成分逐股复取未完成")
                    checked = await member_recheck(
                        client,
                        name,
                        {d: pending_days[d][0] for d in batch},
                        symbols,
                        workers,
                        deadline,
                    )
                except (SourceError, ValueError, pl.exceptions.PolarsError) as exc:
                    for day in batch:
                        _, params, prev = pending_days[day]
                        await failed(name, day, params, prev, exc)
                    continue
                for day, result in checked.items():
                    _, params, prev = pending_days[day]
                    try:
                        await asyncio.to_thread(
                            store.write,
                            name,
                            day,
                            dict(params, by_con_code=True),
                            result,
                        )
                        done[name] += 1
                    except (ValueError, pl.exceptions.PolarsError) as exc:
                        await failed(name, day, params, prev, exc)
    if errors:
        sample = [
            e["dataset"] + "/" + e["partition"] + " " + e["detail"] for e in errors[:3]
        ]
        raise RuntimeError(
            f"扩展源 {len(errors)} 个分区失败，完成 {dict(done)}，保留成功分区。{sample}"
        )
    return dict(done)


def add_parser(commands):
    parser = commands.add_parser(
        "sync-equity", help="补充 A 股个股研究数据，独立分区，可断点续传"
    )
    parser.add_argument("--datasets", choices=sorted(FEEDS), nargs="+", required=True)
    parser.add_argument("--start", help="首次全量按各接口起点，缺省仅补最近 90 自然日")
    parser.add_argument("--end", help="默认基础面板末日")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--budget", type=int, default=3000)
    parser.add_argument("--rate", type=float, default=110)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--no-refresh", action="store_true")
    parser.add_argument(
        "--minutes", type=int, help="可选，限制本次采集用时，保留已完成分区"
    )


def listed_by_year(base):
    """每年只请求该年至少一天上市的证券，换码时同时保留旧代码分区。"""
    result = {}
    for year in sorted({s[:4] for s in base.dates.tolist()}):
        first, last = base.dates.searchsorted([year + "0101", year + "1232"])
        codes = set(base.symbols[base["is_listed"][first:last].any(axis=0)].tolist())
        for alias in SYMBOL_ALIASES:
            if alias["new"] in codes and year <= alias["old_last"][:4]:
                codes.add(alias["old"])
        result[year] = sorted(codes)
    return result


def run(args):
    from .reader import Data

    yearly = any(FEEDS[n].partition == "symbol_year" for n in args.datasets)
    data = Data(args.root, stock_fields="raw")
    realtime = bool(REALTIME.intersection(args.datasets))
    base = data.panel(
        ["is_listed"] if yearly or realtime else [], include_actions=False
    )
    dates = base.dates.tolist()
    end = day_string(args.end or dates[-1])
    recent = (date.fromisoformat(end) - timedelta(days=90)).strftime("%Y%m%d")
    start = day_string(args.start or recent)
    if not 0 < args.rate <= 500 or args.workers < 1 or args.budget < 1 or start > end:
        raise ValueError("请求频率、并发、预算、日期无效")
    if args.minutes is not None and args.minutes <= 0:
        raise ValueError("采集用时须为正")
    if end > dates[-1] and any(
        key == "index_dailybasic"
        or FEEDS[key].partition
        in ("day", "symbol_year", "basket_year", "week_close", "month_close")
        for key in args.datasets
    ):
        raise ValueError("请求超出已发布行情交易日历")
    store = Store(research_root(args.root))

    async def execute():
        async with Tushare(
            rate=args.rate,
            concurrency=args.workers,
            budget=args.budget,
            state_path=store.root / "account.json",
            timeout=60,
        ) as client:
            done = await collect(
                client,
                store,
                args.datasets,
                start=start,
                end=end,
                dates=dates,
                symbols=sorted(
                    set(base.symbols.tolist())
                    | set(data._research.bse_aliases)
                    | {
                        item["old"]
                        for item in SYMBOL_ALIASES
                        if item["new"] in base.symbols
                    }
                ),
                workers=args.workers,
                force=args.force,
                refresh_from=None if args.no_refresh else recent,
                listed=listed_by_year(base) if yearly else None,
                current=base.symbols[base["is_listed"][-1]].tolist()
                if realtime
                else None,
                deadline=time.monotonic() + args.minutes * 60 if args.minutes else None,
            )
            return {
                "calls": client.calls,
                "updated": done,
                "start": start,
                "end": end,
                "counts": {
                    name: sum(
                        1
                        for e in store.entries(name).values()
                        if e["status"] == "complete"
                    )
                    for name in args.datasets
                },
            }

    return asyncio.run(execute())
