"""前复权和每日更新周月线的核查附表，绝不注册为可回测字段。"""

from __future__ import annotations

from collections import Counter

import polars as pl
import pyarrow.parquet as pq

from .equity_fields import CONVERSION, GROUPS
from .equity_ops import value
from .equity_read import aliases, chunks, coordinates, day
from .equity_sources import FEEDS, PRICE_AUDIT
from .field_sources import reference

KEYS = ("ts_code", "trade_date", "calculation_end", "first_seen", "snapshot")
BASIS = {
    "open": ("开盘价", "元/股"),
    "high": ("最高价", "元/股"),
    "low": ("最低价", "元/股"),
    "close": ("收盘价", "元/股"),
    "pre_close": ("上期收盘价", "元/股"),
    "change": ("涨跌额", "元/股"),
    "pct_chg": ("涨跌幅", "%"),
    "pct_change": ("涨跌幅", "%"),
    "adj_factor": ("复权因子", "倍"),
    "pre_close_qfq": ("前复权昨收", "元/股"),
    "vol": ("成交量", "手"),
    "amount": ("成交额", "千元"),
    "turnover_rate": ("换手率", "%"),
    "pe": ("市盈率", "倍"),
    "pe_ttm": ("滚动市盈率", "倍"),
    "pb": ("市净率", "倍"),
    "ps": ("市销率", "倍"),
    "ps_ttm": ("滚动市销率", "倍"),
    "dv_ratio": ("股息率", "%"),
    "dv_ttm": ("滚动股息率", "%"),
    "total_share": ("总股本", "万股"),
    "float_share": ("流通股本", "万股"),
    "free_share": ("自由流通股本", "万股"),
    "total_mv": ("总市值", "万元"),
    "circ_mv": ("流通市值", "万元"),
}
CAUTION = "仅核查。首次采集不能证明历史可见性，禁止按标签日直接用于回测"


def _terms():
    fields = {item.columns[0]: item for item in GROUPS["stk_factor_pro"].items.values()}
    for key in PRICE_AUDIT:
        values = {}
        for c in FEEDS[key].columns.split(","):
            if c in ("ts_code", "trade_date", "end_date", "freq"):
                continue
            if c in BASIS:
                title, unit = BASIS[c]
            else:
                item = fields[c.replace("qfq", "hfq")]
                title = item.label.replace(
                    "技术指标后复权 · ", "前复权" if "qfq" in c else "后复权"
                )
                unit = item.source_unit
            target, factor = CONVERSION.get(unit, (unit, 1.0))
            values[c] = (title, unit, target, factor)
        yield key, values


TERMS = dict(_terms())


def paths(years):
    return {f"audit/prices/{name}/{y}.parquet" for name in TERMS for y in years}


def _frames(archive, w, name, terms):
    feed = FEEDS[name]
    has_end = "end_date" in feed.columns.split(",")
    records = (
        (rev, i)
        for p, versions in archive.versions(name).items()
        if w.start <= p <= w.end
        for i, rev in enumerate(versions)
        if rev.rows
    )
    for batch in chunks(records, 12):
        pieces = []
        for rev, i in batch:
            if not rev.day:
                raise ValueError(f"行情核查缺采集日 {name}")
            cols = ["ts_code", "trade_date", *terms]
            if has_end:
                cols.append("end_date")
            pieces.append(
                pl.read_parquet(rev.path, columns=cols).with_columns(
                    pl.lit(rev.day).alias("first_seen"),
                    pl.lit(i, dtype=pl.Int32).alias("snapshot"),
                )
            )
        f = pl.concat(pieces, how="vertical_relaxed")
        f = aliases(f, bse=w.bse, identity=("snapshot",))
        f, _, _ = coordinates(f, w)
        if not f.height:
            continue
        f = f.select(
            "ts_code",
            "trade_date",
            (day("end_date") if has_end else pl.lit(None, dtype=pl.String)).alias(
                "calculation_end"
            ),
            "first_seen",
            "snapshot",
            *(
                (value(col) * scale).alias(col)
                for col, (_, _, _, scale) in terms.items()
            ),
        ).sort("trade_date", "snapshot", "ts_code")
        if f.select(
            pl.struct("trade_date", "ts_code", "snapshot").is_duplicated().any()
        ).item():
            raise ValueError(f"同一行情核查版本存在重复证券日 {name}")
        yield f


def _blank(columns):
    return pl.DataFrame(
        schema={
            **dict.fromkeys(KEYS[:-1], pl.String),
            "snapshot": pl.Int32,
            **dict.fromkeys(columns, pl.Float64),
        }
    )


def prices(data, name, year, columns=None):
    """显式指定核查表和年，保留逐次修订。不会通过表达式或个股面板读取。"""
    year = str(year)
    if name not in TERMS or year not in {d[:4] for d in data._meta["dates"]}:
        raise ValueError("未知行情核查表或年份")
    available = TERMS[name]
    chosen = list(available if columns is None else columns)
    if not chosen or len(chosen) != len(set(chosen)) or set(chosen) - available.keys():
        raise ValueError("核查列不存在或重复")
    if data._published is not None:
        data._published.require()
        path = f"audit/prices/{name}/{year}.parquet"
        if path not in data._published.meta["files"]:
            raise ValueError("此版无行情核查附表")
        return pl.read_parquet(data._published.file(path), columns=[*KEYS, *chosen])
    from .field_stats import Sample

    win = Sample(data).windows[year].with_codes(data._research)
    return pl.concat(
        [
            _blank(chosen),
            *_frames(data._research, win, name, {k: available[k] for k in chosen}),
        ]
    )


def export_prices(data, sample, folder):
    """按年顺序写，避免在内存中同时展开多年全市场行情。覆盖率分母为投影后的核查行，含修订。"""
    rows = []
    for name, terms in TERMS.items():
        target = folder / "audit" / "prices" / name
        target.mkdir(parents=True)
        schema = _blank(terms).to_arrow().schema
        for year, window in sample.windows.items():
            path = target / (year + ".parquet")
            counts = Counter()
            low, high = {}, {}
            n = after = missing = 0
            w = window.with_codes(data._research)
            with pq.ParquetWriter(
                path,
                schema,
                compression="zstd",
                use_dictionary=list(KEYS),
                write_statistics=True,
            ) as writer:
                for f in _frames(data._research, w, name, terms):
                    writer.write_table(f.to_arrow())
                    n += f.height
                    after += int((f["calculation_end"] > f["trade_date"]).sum())
                    missing += f["calculation_end"].null_count()
                    for col in terms:
                        x = f[col]
                        if not x.count():
                            continue
                        counts[col] += x.count()
                        low[col] = min(low.get(col, float("inf")), x.min())
                        high[col] = max(high.get(col, float("-inf")), x.max())
            for col, (title, unit, out_unit, scale) in terms.items():
                flags = []
                if not counts[col]:
                    flags.append("全空")
                elif low[col] == high[col]:
                    flags.append("常数")
                if counts[col] and counts[col] < 0.5 * n:
                    flags.append("低覆盖")
                if "qfq" in col:
                    flags.append("前复权基准会变化")
                elif name in ("tech_forward", "tech_classic"):
                    flags.append("行情或估值对照")
                if name.startswith("check_"):
                    if after:
                        flags.append("计算截至日晚于标签日")
                    if missing:
                        flags.append("计算截至日缺失")
                rows.append(
                    {
                        "核查表": name,
                        "年份": year,
                        "接口": FEEDS[name].api,
                        "原列": col,
                        "含义": title,
                        "源单位": unit,
                        "单位": out_unit,
                        "乘数": scale,
                        "记录数": n,
                        "非空": counts[col],
                        "行覆盖率": counts[col] / n if n else None,
                        "最小值": low.get(col),
                        "最大值": high.get(col),
                        "截止日晚于标签行数": after
                        if name.startswith("check_")
                        else None,
                        "质量标记": "、".join(flags) or "仅核查",
                        "使用限制": CAUTION,
                        "文件": path.relative_to(folder).as_posix(),
                        "参考": reference(name),
                    }
                )
    return pl.DataFrame(rows, infer_schema_length=None).write_csv(include_bom=True)
