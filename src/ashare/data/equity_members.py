"""历史板块每日成分。日请求达到服务端分页边界时按成分股分片复取。"""

import asyncio
import time
from datetime import date

import polars as pl

from .equity_sources import FEEDS
from .sources import FetchResult

MEMBER_TABLES = frozenset({"dc_member", "tdx_member"})
MAX_OFFSET = 100_000


async def member_day(client, name, day):
    """返回已取的原始记录和是否仍需按股票核对。满页不是结束标志。"""
    spec = FEEDS[name]
    frames = []
    offset = calls = retries = 0
    while True:
        size = (
            min(spec.limit, MAX_OFFSET - offset) if offset < MAX_OFFSET else spec.limit
        )
        params = dict(trade_date=day, limit=size, offset=offset)
        item = await client.fetch(spec.api, params, fields=spec.columns)
        calls += item.calls
        retries += item.retries
        f = item.table
        if f.height > size:
            raise ValueError(f"{name}/{day} 响应超出请求页长")
        if f.height:
            if not f.select(
                (pl.col("trade_date") == day).fill_null(False).all()
            ).item():
                raise ValueError(f"{name}/{day} 返回其他交易日")
            if frames and f.equals(frames[-1]):
                raise ValueError(f"{name}/{day} 连续重复整页")
            frames.append(f)
        if f.height < size or offset == MAX_OFFSET:
            table = pl.concat(frames, how="vertical_relaxed") if frames else f
            return FetchResult(table, item.fetched_at, calls, retries), f.height == size
        offset += size


def member_batches(days):
    """相近的溢出日共用逐股查询，避免跨多年大范围取数。"""
    batch = []
    for day in sorted(days):
        if batch and (
            len(batch) >= 32
            or (date.fromisoformat(day) - date.fromisoformat(batch[0])).days > 365
        ):
            yield batch
            batch = []
        batch.append(day)
    if batch:
        yield batch


async def member_recheck(client, name, prefixes, symbols, workers, deadline):
    """逐股覆盖研究全集，逐日核验前缀。行情、指数目录均可能缺真实板块。"""
    if not symbols:
        raise ValueError("板块成分复取缺少底板股票清单")
    spec = FEEDS[name]
    days = sorted(prefixes)
    codes = set(symbols)
    for prefix in prefixes.values():
        codes.update(prefix.table["con_code"].unique().to_list())
    if not all(isinstance(c, str) and c.strip() for c in codes):
        raise ValueError("板块成分含空证券代码")
    codes = sorted(codes)
    pieces = []
    calls = retries = 0
    seen = ""

    async def fetch(code):
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("板块逐股复取超时，保留旧档")
        params = dict(con_code=code, start_date=days[0], end_date=days[-1])
        item = await client.fetch(
            spec.api, params, fields=spec.columns, page_size=spec.limit
        )
        f = item.table
        if f.height:
            valid = (
                (pl.col("con_code") == code)
                & pl.col("trade_date").is_between(pl.lit(days[0]), pl.lit(days[-1]))
                & pl.col("ts_code").str.strip_chars().ne("")
            )
            if not f.select(valid.fill_null(False).all()).item():
                raise ValueError(f"{name} 逐股返回其他股票、越界日期或空板块")
            f = f.filter(pl.col("trade_date").is_in(days))
        return item.calls, item.retries, item.fetched_at, f

    # 先在各小批内压实列块。避免为每个溢出日长期保留整年逐股响应。
    for start in range(0, len(codes), workers):
        batch = await asyncio.gather(
            *(fetch(c) for c in codes[start : start + workers])
        )
        frames = []
        for n, r, at, f in batch:
            calls += n
            retries += r
            seen = max(seen, at)
            if f.height:
                frames.append(f)
        if frames:
            pieces.append(pl.concat(frames, how="vertical_relaxed", rechunk=True))
    if not pieces:
        raise ValueError(f"{name} 逐股查询未返回日请求中的记录")
    full = pl.concat(pieces, how="vertical_relaxed", rechunk=True)
    by_day = full.partition_by("trade_date", as_dict=True, maintain_order=False)
    results = {}
    for day in days:
        prior = prefixes[day]
        table = by_day.get((day,))
        keys = ["ts_code", "con_code"]
        if table is None or not prior.table.join(table, on=keys, how="anti").is_empty():
            raise ValueError(f"{name}/{day} 逐股复核缺少日分页中已有的关系")
        # 原生重复在留档中保留，投影层才去重。跨日查询次数只归入首个日期。
        results[day] = FetchResult(
            table,
            max(seen, prior.fetched_at),
            prior.calls + (calls if day == days[0] else 0),
            prior.retries + (retries if day == days[0] else 0),
        )
    return results
