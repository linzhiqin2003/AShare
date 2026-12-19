"""辅助表单独保存，禁止用今日成分或公司概况回填历史截面。"""

from __future__ import annotations

import json

import numpy as np
import polars as pl

from .equity_events import elapsed, plus
from .equity_ops import ratio, text, total, value
from .equity_read import day
from .equity_sources import FEEDS, MARKET_CONTEXT, REALTIME
from .field_sources import reference
from .market_asof import DELAY, MARKET_KEYS
from .moneyflow import FLOW_HELP, FLOW_RAW, TOTALS
from .moneyflow import files as flow_files

# 名称、来源单位、发布单位。先保留源列名，避免多套接口的同名列混用。
UNITS = {
    "手": ("股", 100.0),
    "亿份": ("份", 1e8),
    "万元": ("元", 10000.0),
    "亿元": ("元", 1e8),
    "百万元": ("元", 1e6),
    "亿单位": ("分品种数量", 1e8),
    "万笔": ("笔", 1e4),
    "万户": ("户", 10000.0),
    "万人": ("人", 10000.0),
    "%": ("比例", 0.01),
}
INFO = {
    "daily_info": (
        "沪深市场分板块",
        "挂牌数 总股本或份额 流通数 总市值 流通市值 成交金额 成交量 成交笔数 平均市盈率 换手率",
        "只 亿单位 亿单位 亿元 亿元 亿元 亿单位 万笔 倍 %",
    ),
    "sz_daily_info": (
        "深圳市场分品种",
        "证券数 成交金额 成交量 总股本或份额 总市值 流通数 流通市值",
        "只 元 分品种数量 分品种数量 元 分品种数量 元",
    ),
    "margin": (
        "交易所两融",
        "融资余额 融资买入额 融资偿还额 融券余额 融券卖出量 两融余额 融券余量",
        "元 元 元 元 混合数量 元 混合数量",
    ),
    "slb_len": (
        "转融资交易",
        "期初余额 竞价成交额 再借成交额 偿还金额 期末余额",
        "亿元 亿元 亿元 亿元 亿元",
    ),
    "margin_mkt_d": (
        "两融市场日统计",
        "融资余额 融券余额 两融余额 占流通市值比重 融资买入额 融券卖出额 两融交易额 交易额占比 证券公司数 营业部数 个人投资者 机构投资者 交易投资者 负债投资者 可充抵证券市值 担保资金 担保物总值 平均维持担保比例",
        "亿元 亿元 亿元 % 亿元 亿元 亿元 % 家 家 万人 家 人 人 亿元 亿元 亿元 %",
    ),
    "margin_mkt_m": (
        "两融市场月统计",
        "标的证券数 融资买入金额 融券卖出金额 两融交易金额 融资余额 融券余额 两融余额 券商数 营业部数 期末账户数 新开户数 股票担保证券市值 债基等担保市值 担保证券市值 担保资金 其他担保物 担保物合计 平均维持担保比例",
        "只 亿元 亿元 亿元 亿元 亿元 亿元 家 家 户 户 亿元 亿元 亿元 亿元 亿元 亿元 %",
    ),
    "moneyflow_mkt_dc": (
        "市场资金流",
        "上证收盘 上证涨跌幅 深证收盘 深证涨跌幅 主力净流入 主力净流入占比 超大单净流入 超大单净流入占比 大单净流入 大单净流入占比 中单净流入 中单净流入占比 小单净流入 小单净流入占比",
        "点 % 点 % 元 % 元 % 元 % 元 % 元 %",
    ),
    "moneyflow_hsgt": (
        "沪深港通资金流",
        "港股通沪 港股通深 沪股通 深股通 北向 南向",
        "百万元 百万元 百万元 百万元 百万元 百万元",
    ),
    "index_dailybasic": (
        "指数基本面",
        "总市值 流通市值 总股本 流通股本 自由流通股本 换手率 自由流通换手率 静态市盈率 滚动市盈率 市净率",
        "元 元 股 股 股 % % 倍 倍 倍",
    ),
    "stk_account": (
        "历史开户周统计",
        "新增账户 期末账户 持仓账户 参与交易账户",
        "万户 万户 万户 万户",
    ),
}
KEYS = {name: k for name, k in MARKET_KEYS.items() if k}
SNAPSHOTS = {
    "fund_terms": {
        "market": ("交易渠道，E 场内、O 场外", "类别"),
        "status": ("当前状态，L 存续、D 退市", "类别"),
        "fund_type": ("基金类型", "类别"),
        "invest_type": ("投资风格", "类别"),
        "type": ("运作方式", "类别"),
        "found_date": ("成立日", "日期"),
        "due_date": ("到期日", "日期"),
        "list_date": ("上市日", "日期"),
        "issue_date": ("发行日", "日期"),
        "delist_date": ("退市日", "日期"),
        "purc_startdate": ("开放申购日", "日期"),
        "redm_startdate": ("开放赎回日", "日期"),
        "issue_amount": ("发行份额", "亿份"),
        "m_fee": ("当前管理费率", "%"),
        "c_fee": ("当前托管费率", "%"),
        "duration_year": ("存续期", "年"),
        "p_value": ("面值", "元/份"),
        "min_amount": ("起点金额", "万元"),
        "exp_return": ("预计收益率，刻度待核", "原刻度"),
        "manager_count": ("同一管理人对应代码数量", "只"),
        "custodian_count": ("同一托管人对应代码数量", "只"),
        "trustee_count": ("同一受托人对应代码数量", "只"),
        "benchmark_chars": ("业绩基准说明字符数", "字符"),
    },
    "bond_details": {
        "guarantor_chars": ("担保人栏字符数", "字符"),
        "rating_firm_count": ("同一评级机构对应转债数", "只"),
        "underwriter_count": ("同一主承销商栏对应转债数", "只"),
        "maturity_put_price": ("旧名称下的到期赎回价格，已停用", "元/张"),
        "maturity_call_price": ("到期赎回价格", "元/张"),
        "maturity_gap": ("旧名称价格减现名价格", "元/张"),
    },
    "rt_k": {
        "quote_at": ("最近行情时间，北京时间", "时间"),
        "pre_close": ("前收盘价", "元/股"),
        "open": ("开盘价", "元/股"),
        "high": ("最高价", "元/股"),
        "low": ("最低价", "元/股"),
        "close": ("最新价", "元/股"),
        "vol": ("累计成交量", "股"),
        "amount": ("累计成交金额", "元"),
        "num": ("累计成交笔数", "笔"),
        "ask_price1": ("卖一报价", "元/股"),
        "ask_volume1": ("卖一挂量", "股"),
        "bid_price1": ("买一报价", "元/股"),
        "bid_volume1": ("买一挂量", "股"),
        "spread": ("卖一与买一价差除以中价", "比例"),
        "imbalance": ("一档买量减卖量除以两者之和", "比例"),
        "mean_trade": ("成交金额除以成交笔数", "元"),
    },
    "rt_min": {
        "quote_at": ("五分钟区间结束时刻，北京时间", "时间"),
        "open": ("最近五分钟开盘价", "元/股"),
        "high": ("最近五分钟最高价", "元/股"),
        "low": ("最近五分钟最低价", "元/股"),
        "close": ("最近五分钟收盘价", "元/股"),
        "vol": ("最近五分钟成交量", "股"),
        "amount": ("最近五分钟成交额", "元"),
        "vwap": ("最近五分钟成交均价", "元/股"),
    },
    "rt_min_daily": {
        "quote_at": ("本次日累计末个五分钟区间结束时刻，北京时间", "时间"),
        "first_at": ("本次首条行情时间，北京时间", "时间"),
        "bars": ("当日已收到五分钟区间数", "次"),
        "open": ("首条开盘价", "元/股"),
        "high": ("当日已见最高价", "元/股"),
        "low": ("当日已见最低价", "元/股"),
        "close": ("最后收盘价", "元/股"),
        "vol": ("当日已见成交量", "股"),
        "amount": ("当日已见成交额", "元"),
        "vwap": ("当日已见成交均价", "元/股"),
    },
    "seat_directory": {
        "active": ("期间明细中的不同游资数", "家"),
        "matched": ("能与当前名录匹配的不同游资数", "家"),
        "matched_share": ("当前名录匹配比例", "比例"),
        "documented": ("已匹配者中有介绍的比例", "比例"),
        "mean_seats": ("已匹配者的平均名录席位数", "家"),
        "max_seats": ("已匹配者中最大的名录席位数", "家"),
    },
    "company_profiles": {
        "province": ("注册省份", "类别"),
        "city": ("注册城市", "类别"),
        "business_chars": ("主营业务介绍字符数", "字符"),
        "scope_chars": ("经营范围字符数", "字符"),
        "introduction_chars": ("公司介绍字符数", "字符"),
    },
    "bond_status": {
        "remain_size": ("当前债券余额", "元"),
        "conv_price": ("最新转股价", "元/股"),
        "newest_rating": ("最新评级", "类别"),
        "conv_stop_date": ("已到达的停转日期", "日期"),
        "delist_date": ("已到达的退市日期", "日期"),
        "value_date": ("现行条款中的起息日", "日期"),
        "maturity_date": ("现行条款中的到期日", "日期"),
        "conv_start_date": ("现行条款中的转股起日", "日期"),
        "conv_end_date": ("现行条款中的转股止日", "日期"),
    },
    "ownership": {
        "act_ent_type": ("实控人企业性质，按原始分类", "类别"),
        "is_hs": ("沪深港通标的，H 沪股通、S 深股通、N 否", "类别"),
        "connect": ("是否沪深股通标的", "标记"),
        "state_owned": ("实控人类型为中央或地方国企", "标记"),
    },
    "companies": {
        "reg_capital": ("公司注册资本", "万元"),
        "employees": ("员工数", "人"),
        "age_days": ("观测日距注册日", "天"),
    },
    "ths_current": {
        "boards": ("可匹配板块数", "次"),
        "concepts": ("概念板块数", "次"),
        "industries": ("行业板块数", "次"),
        "special": ("特色板块数", "次"),
        "declared_size": ("所属板块声明的成分数均值", "次"),
        "latest_share": ("成员记录标为最新的占比", "比例"),
        "mean_weight": ("所属板块有值的成分权重均值，刻度待核", "原刻度"),
        "earliest_in": ("当前成员记录标明的最早纳入日", "日期"),
        "latest_out": ("当前成员记录标明的最晚剔除日", "日期"),
    },
    "bse_codes": {},
}
INPUTS = {
    "flow_exceptions": ("moneyflow", "daily"),
    "fund_terms": ("fund_info_e_l", "fund_info_e_d", "fund_info_o_l", "fund_info_o_d"),
    "bond_details": ("bond_guarantee", "bond_underwriter"),
    "seat_directory": ("hm_list", "hm_detail"),
    "company_profiles": ("profile_sse", "profile_szse", "profile_bse"),
    "bond_status": ("bond_snapshot", "issuer_cb_map"),
    "ownership": ("stock_ownership",),
    "companies": ("company_sse", "company_szse", "company_bse"),
    "ths_current": ("ths_member", "ths_index"),
    "bse_codes": ("bse_mapping",),
}
TERMS = dict(SNAPSHOTS)
FLOW_AUDIT = {k: k.replace("mf_", "audit_", 1) for k in FLOW_RAW}
TERMS["flow_exceptions"] = {
    "is_bse": ("北交所代码", "标记"),
    "has_quote": ("同日有基础行情报价", "标记"),
    **{
        alias: (FLOW_HELP[k][1], "手" if k.endswith("_volume") else "万元")
        for k, alias in FLOW_AUDIT.items()
    },
    **{
        f"{suffix}_{metric}": (label + what + "与日行情之比", "比例")
        for suffix, label in (("buy_ratio", "四档买入"), ("sell_ratio", "四档卖出"))
        for metric, what in (("amount", "额"), ("volume", "量"))
    },
    **{
        f"{mode}_{metric}_ok": (label + what + "与日行情偏差在 1% 以内", "标记")
        for mode, label in (("dual", "买卖两侧各自"), ("sum", "买卖两侧合计"))
        for metric, what in (("amount", "金额"), ("volume", "数量"))
    },
}
for _k, (_title, _labels, _units) in INFO.items():
    _numeric = [c for c in MARKET_CONTEXT[_k][2].split() if c != KEYS.get(_k)]
    TERMS[_k] = {
        c: (_title + " · " + label, unit)
        for c, label, unit in zip(
            _numeric, _labels.split(), _units.split(), strict=True
        )
    }
TABLES = {k: f"context/{k}.parquet" for k in TERMS}
NOTES = {
    "flow_exceptions": "仅含在市且被标准资金流面板排除的北交所或缺行情记录。两侧合计相符不代表各侧相符，不能判定成交方向，不补入标准资金流",
    "fund_terms": "含场内、场外及已清盘基金，分份额代码统计。管理和托管费按百分数解释，当前费率与历史不同。机构按同一完整名称分组，基准不输出原文",
    "bond_details": "按转债代码关联正股，机构栏按整段文字匹配，担保人栏有文字不代表一定有担保。旧 maturity_put_price 已被更名，仅作对照",
    "rt_k": "盘中或最近快照，核查 quote_at。停牌证券可能滞后，零挂量、零报价和缺一侧不得视为可成交",
    "rt_min": "最近已闭合五分钟快照，行情时间不保证为同日同一时段，核查 quote_at",
    "rt_min_daily": "同一股票取最新一日的已见五分钟汇总，含接口实际返回的开盘成交。非交易日可能无记录，不能当作完整一天",
    "seat_directory": "以面板末日为止的最近 252 个交易日去重，与当前名录精确匹配。名录席位数量与实际参与席位不同，无明细的股票不填零",
    "company_profiles": "当前注册地区及业务说明，文本按去除首尾空白后字符数汇总，空白不补零",
    "bond_status": "每券一行，按 stk_code 关联正股。当前余额和转股价格会修订，合同日期可晚于观测日，不代表已发生",
    "ownership": "上市公司当前快照，不回填。实控人性质为无、未填或未识别时，国企标记为空。不含实控人姓名",
    "daily_info": "按市场板块代码保留，分类可嵌套，市场合计不可与分项相加。数量按证券品种区分股、份等。部分板块缺换手率、笔数。市值与个股市值加总有系统差异，不能互换",
    "sz_daily_info": "按品种文字保留，历史上存在板块更名或合并。数量分股、份、张等，非股票类别的数量单位待核。市值与个股市值加总有差异，不能互换",
    "moneyflow_hsgt": "原文档目前不可访问，按旧版百万元口径折算，跨境额度、披露机制有变，近期缺失和零值不可当作无流入",
    "stk_account": "已停更，周报统计口径有变。缺失的持仓和交易账户不补零",
    "margin": "融券余量和卖出量混合股、份、手，禁止与金额直接换算",
    "margin_mkt_d": "交易额和分项之和并非始终一致，部分早期指标缺失",
    "index_dailybasic": "逐指数数据，历史市值和换手率需分指数核对",
    "ths_current": "同花顺 A 股现况汇总，板块可重叠。权重、纳入和剔除日经常缺失，不能据此恢复历史",
    "companies": "无历史生效日，不将最新注册资本或雇员数提前",
    "bse_codes": "新旧代码对应关系。当期代码可作核对，不自动重写历史公司身份",
}
VERIFIED_UNITS = {
    ("margin_mkt_d", "trade_amt_ratio"): (
        "文档称小数，2015–2026 年逐年与全 A 成交额核对为百分数，按实测乘 0.01"
    ),
    ("margin_mkt_d", "maintenance_ratio"): (
        "文档称小数，与月报期末维持担保比例对照为百分数，按实测乘 0.01"
    ),
}


def _converted(name, col):
    _, unit = TERMS[name][col]
    scale = UNITS.get(unit, (unit, 1.0))[1]
    return (value(col) * scale).alias(col)


def _versions(archive, source, *, last=False):
    parts = archive.versions(source)
    if not parts:
        raise FileNotFoundError(f"缺少辅助表来源 {source}")
    for items in parts.values():
        for i, v in enumerate(items):
            if (last and i != len(items) - 1) or not v.rows:
                continue
            if v.day is None:
                raise ValueError(f"辅助表缺少证实的采集日期 {source}")
            yield v, i


def _market(data, name):
    feed = FEEDS[name]
    frames = []
    extra = [KEYS[name]] if name in KEYS else []
    for v, i in _versions(data._research, name):
        f = pl.read_parquet(v.path, columns=feed.columns.split(","))
        if name == "margin_mkt_m":
            d = (
                (text("month") + "01")
                .str.strptime(pl.Date, "%Y%m%d", strict=False)
                .dt.month_end()
                .dt.strftime("%Y%m%d")
            )
        else:
            d = day(feed.date)
        candidate = plus(d, DELAY[name]) if name in DELAY else d
        # 初次历史导入用标明的时点代理，修订要等到本地首次见到才可见。
        known = pl.max_horizontal(candidate, pl.lit(v.day)) if i else candidate
        frames.append(
            f.select(
                d.alias("source_date"),
                known.alias("_known"),
                pl.lit(v.day).alias("first_seen"),
                pl.lit(i, dtype=pl.Int32).alias("snapshot"),
                *(text(k).alias(k) for k in extra),
                *(_converted(name, k) for k in TERMS[name]),
            )
        )
    schema = {
        "source_date": pl.String,
        "available_on": pl.String,
        "first_seen": pl.String,
        "snapshot": pl.Int32,
        **dict.fromkeys(extra, pl.String),
        **dict.fromkeys(TERMS[name], pl.Float64),
    }
    if not frames:
        return pl.DataFrame(schema=schema)
    f = pl.concat(frames, how="vertical_relaxed")
    if f["source_date"].null_count():
        raise ValueError(f"{name} 归属日不合法")
    dates = np.asarray(data._meta["dates"])
    # 查询期最后一行的可用日可能超出日历，保留原值但不将其提前。
    i = dates.searchsorted(np.asarray(f["_known"].to_list()), side="right")
    available = np.append(dates.astype(object), None)[i].tolist()
    f = f.with_columns(pl.Series("available_on", available, dtype=pl.String))
    return f.select(list(schema)).sort(["source_date", *extra, "snapshot"])


def _snapshot(archive, source, columns):
    rows = []
    latest = None
    for v, _ in _versions(archive, source, last=True):
        f = pl.read_parquet(v.path, columns=columns)
        rows.append(f.with_columns(pl.lit(v.day).alias("first_seen")))
        latest = max(latest or v.day, v.day)
    if not rows:
        return pl.DataFrame(
            schema=dict.fromkeys([*columns, "first_seen"], pl.String)
        ), latest
    return pl.concat(rows, how="vertical_relaxed"), latest


def _seat_count(value):
    """仅统计可解析且有定义的席位，空数组和解析失败分开处理。"""
    try:
        seats = json.loads(value)
    except (TypeError, ValueError, RecursionError):
        return None
    if not isinstance(seats, list) or not all(
        isinstance(k, str) and k.strip() for k in seats
    ):
        return None
    return len({k.strip() for k in seats})


def _seat_directory(data):
    archive = data._research
    roster, seen = _snapshot(archive, "hm_list", ["name", "orgs", "desc"])
    roster = roster.select(
        text("name").alias("visitor"),
        pl.lit(1.0).alias("matched"),
        text("desc").is_not_null().cast(pl.Float64).alias("documented"),
        pl.Series("seats", [_seat_count(x) for x in roster["orgs"]], dtype=pl.Float64),
    )
    dates = data._meta["dates"][-252:]
    rows = []
    for v, _ in _versions(archive, "hm_detail", last=True):
        if not dates[0][:6] <= v.partition <= dates[-1][:6]:
            continue
        seen = max(seen or v.day, v.day)
        f = pl.read_parquet(v.path, columns=["trade_date", "ts_code", "hm_name"])
        rows.append(
            f.filter(day("trade_date").is_in(dates)).select(
                pl.col("ts_code").replace(archive.bse_aliases),
                text("hm_name").alias("visitor"),
            )
        )
    if not rows or not len(roster):
        return pl.DataFrame(
            schema={
                "ts_code": pl.String,
                "first_seen": pl.String,
                **dict.fromkeys(TERMS["seat_directory"], pl.Float64),
            }
        )
    members = (
        pl.concat(rows, how="vertical_relaxed")
        .drop_nulls()
        .unique()
        .filter(pl.col("ts_code").is_in(data._meta["symbols"]))
    )
    return (
        members.join(roster, on="visitor", how="left")
        .group_by("ts_code")
        .agg(
            pl.lit(seen, dtype=pl.String).alias("first_seen"),
            pl.len().cast(pl.Float64).alias("active"),
            pl.col("matched").count().cast(pl.Float64).alias("matched"),
            pl.col("matched").is_not_null().mean().alias("matched_share"),
            pl.col("documented").mean().alias("documented"),
            pl.col("seats").mean().alias("mean_seats"),
            pl.col("seats").max().alias("max_seats"),
        )
        .sort("ts_code")
    )


def _quotes(data, name):
    spec = FEEDS[name]
    frame, _ = _snapshot(data._research, name, spec.columns.split(","))
    columns = ["open", "high", "low", "close", "vol", "amount"]
    if name == "rt_k":
        columns.extend(
            [
                "pre_close",
                "num",
                "ask_price1",
                "ask_volume1",
                "bid_price1",
                "bid_volume1",
            ]
        )
    q = frame.filter(pl.col("ts_code").is_in(data._meta["symbols"])).select(
        "ts_code",
        "first_seen",
        text(spec.date).alias("quote_at"),
        *(value(k).alias(k) for k in columns),
    )
    if name == "rt_k":
        ask, bid = pl.col("ask_price1"), pl.col("bid_price1")
        av, bv = pl.col("ask_volume1"), pl.col("bid_volume1")
        q = q.with_columns(
            pl.when((ask >= bid) & (bid > 0))
            .then(ratio(2 * (ask - bid), ask + bid))
            .alias("spread"),
            pl.when((bv >= 0) & (av >= 0))
            .then(ratio(bv - av, bv + av))
            .alias("imbalance"),
            pl.when(pl.col("num") > 0)
            .then(ratio(pl.col("amount"), pl.col("num")))
            .alias("mean_trade"),
        )
    else:
        if name == "rt_min_daily":
            q = q.with_columns(
                pl.col("quote_at")
                .str.extract(r"^(\d{4}-?\d{2}-?\d{2})[ T]", 1)
                .alias("_date")
            )
            q = (
                q.filter(
                    pl.col("_date").eq_missing(pl.col("_date").max().over("ts_code"))
                )
                .sort(["ts_code", "quote_at"])
                .group_by("ts_code")
                .agg(
                    pl.col("first_seen").last(),
                    pl.col("quote_at").last(),
                    pl.col("quote_at").first().alias("first_at"),
                    pl.len().alias("bars"),
                    pl.col("open").first(),
                    pl.col("high").max(),
                    pl.col("low").min(),
                    pl.col("close").last(),
                    total(pl.col("vol")).alias("vol"),
                    total(pl.col("amount")).alias("amount"),
                )
            )
        q = q.with_columns(
            pl.when(pl.col("vol") > 0)
            .then(ratio(pl.col("amount"), pl.col("vol")))
            .alias("vwap")
        )
    if q["ts_code"].n_unique() != len(q):
        raise ValueError(f"{name} 实时快照代码冲突")
    return q.select("ts_code", "first_seen", *TERMS[name]).sort("ts_code")


def _code_count(col):
    key = text(col)
    return pl.when(key.is_not_null()).then(pl.len().over(key)).cast(pl.Float64)


def _fund_terms(archive):
    tables = []
    for source in INPUTS["fund_terms"]:
        frame, _ = _snapshot(archive, source, FEEDS[source].columns.split(","))
        tables.append(frame)
    f = pl.concat(tables, how="vertical_relaxed")
    if f["ts_code"].n_unique() != len(f):
        raise ValueError("基金代码重复，不能将不同渠道的记录拼成同一基金")
    exprs = []
    for key, (_, unit) in TERMS["fund_terms"].items():
        if key.endswith("_count"):
            v = _code_count(
                {
                    "manager_count": "management",
                    "custodian_count": "custodian",
                    "trustee_count": "trustee",
                }[key]
            )
        elif key == "benchmark_chars":
            v = text("benchmark").str.len_chars().cast(pl.Float64)
        elif unit == "日期":
            v = day(key)
        elif unit == "类别":
            v = text(key)
        else:
            v = value(key) * UNITS.get(unit, (unit, 1.0))[1]
        exprs.append(v.alias(key))
    return f.select("ts_code", "first_seen", *exprs).sort("ts_code")


def _bond_details(archive, symbols):
    terms, _ = _snapshot(
        archive, "bond_guarantee", FEEDS["bond_guarantee"].columns.split(",")
    )
    leads, _ = _snapshot(archive, "bond_underwriter", ["ts_code", "lead_underwriter"])
    f = terms.join(leads, on="ts_code", how="left", validate="1:1").filter(
        pl.col("stk_code").is_in(symbols)
    )
    return f.select(
        "ts_code",
        "stk_code",
        pl.max_horizontal("first_seen", "first_seen_right").alias("first_seen"),
        text("guarantor").str.len_chars().cast(pl.Float64).alias("guarantor_chars"),
        _code_count("rating_comp").alias("rating_firm_count"),
        _code_count("lead_underwriter").alias("underwriter_count"),
        value("maturity_put_price").alias("maturity_put_price"),
        value("maturity_call_price").alias("maturity_call_price"),
        (value("maturity_put_price") - value("maturity_call_price")).alias(
            "maturity_gap"
        ),
    ).sort("ts_code")


def _current(data, name):
    archive = data._research
    if name == "fund_terms":
        return _fund_terms(archive)
    if name == "bond_details":
        return _bond_details(archive, data._meta["symbols"])
    if name in REALTIME:
        return _quotes(data, name)
    if name == "seat_directory":
        return _seat_directory(data)
    if name == "bse_codes":
        frame, _ = _snapshot(archive, "bse_mapping", ["o_code", "n_code", "list_date"])
        return frame.select(
            "o_code", "n_code", day("list_date").alias("list_date"), "first_seen"
        ).sort("n_code")
    symbols = data._meta["symbols"]
    if name == "company_profiles":
        rows = []
        for src in INPUTS[name]:
            f, _ = _snapshot(
                archive,
                src,
                [
                    "ts_code",
                    "province",
                    "city",
                    "main_business",
                    "business_scope",
                    "introduction",
                ],
            )
            f = f.filter(pl.col("ts_code").is_in(symbols))
            rows.append(
                f.select(
                    "ts_code",
                    "first_seen",
                    text("province").alias("province"),
                    text("city").alias("city"),
                    *(
                        text(col).str.len_chars().cast(pl.Float64).alias(out)
                        for col, out in (
                            ("main_business", "business_chars"),
                            ("business_scope", "scope_chars"),
                            ("introduction", "introduction_chars"),
                        )
                    ),
                )
            )
        out = pl.concat(rows, how="vertical_relaxed")
    elif name == "bond_status":
        terms = ("value_date", "maturity_date", "conv_start_date", "conv_end_date")
        f, _ = _snapshot(
            archive, "bond_snapshot", FEEDS["bond_snapshot"].columns.split(",")
        )
        dates, _ = _snapshot(archive, "issuer_cb_map", ["ts_code", "stk_code", *terms])
        f = (
            f.filter(pl.col("stk_code").is_in(symbols))
            .join(
                dates.filter(pl.col("stk_code").is_in(symbols)),
                on=["ts_code", "stk_code"],
                how="left",
                validate="1:1",
            )
            .with_columns(
                pl.max_horizontal("first_seen", "first_seen_right").alias("first_seen")
            )
        )
        return f.select(
            "ts_code",
            "stk_code",
            "first_seen",
            value("remain_size").alias("remain_size"),
            value("conv_price").alias("conv_price"),
            text("newest_rating").alias("newest_rating"),
            *(
                pl.when(day(col) <= day("first_seen")).then(day(col)).alias(col)
                for col in ("conv_stop_date", "delist_date")
            ),
            *(day(col).alias(col) for col in terms),
        ).sort("ts_code")
    elif name == "ownership":
        f, _ = _snapshot(
            archive, "stock_ownership", ["ts_code", "act_ent_type", "is_hs"]
        )
        f = f.filter(pl.col("ts_code").is_in(symbols))
        kind, route = text("act_ent_type"), text("is_hs")
        states = ["中央国企", "地方国企"]
        others = ["外资企业", "集体企业", "民营企业", "校办企业", "自然人", "工会性质"]
        out = f.select(
            "ts_code",
            "first_seen",
            kind.alias("act_ent_type"),
            route.alias("is_hs"),
            pl.when(route.is_in(["N", "H", "S"]))
            .then(route != "N")
            .cast(pl.Float64)
            .alias("connect"),
            pl.when(kind.is_in(states + others))
            .then(kind.is_in(states))
            .cast(pl.Float64)
            .alias("state_owned"),
        )
    elif name == "companies":
        rows = []
        for src in INPUTS[name]:
            f, _ = _snapshot(
                archive, src, ["ts_code", "reg_capital", "setup_date", "employees"]
            )
            f = f.filter(pl.col("ts_code").is_in(symbols))
            rows.append(
                f.select(
                    "ts_code",
                    "first_seen",
                    _converted(name, "reg_capital"),
                    _converted(name, "employees"),
                    pl.when(day("setup_date") <= day("first_seen"))
                    .then(elapsed(day("first_seen"), day("setup_date")))
                    .alias("age_days"),
                )
            )
        out = pl.concat(rows, how="vertical_relaxed")
    else:
        board, seen = _snapshot(
            archive, "ths_index", ["ts_code", "exchange", "count", "type"]
        )
        board = board.filter(text("exchange") == "A").drop("exchange", "first_seen")
        members, member_seen = _snapshot(
            archive, "ths_member", FEEDS["ths_member"].columns.split(",")
        )
        asof = max((s for s in (seen, member_seen) if s), default=None)
        matched = members.filter(pl.col("con_code").is_in(symbols)).join(
            board, on="ts_code", validate="m:1"
        )
        if matched.select(
            pl.struct("ts_code", "con_code").is_duplicated().any()
        ).item():
            raise ValueError("当前板块成员存在重复关系")
        out = (
            matched.group_by("con_code")
            .agg(
                pl.len().cast(pl.Float64).alias("boards"),
                *[
                    (text("type") == code).sum().cast(pl.Float64).alias(key)
                    for key, code in (
                        ("concepts", "N"),
                        ("industries", "I"),
                        ("special", "S"),
                    )
                ],
                value("count").mean().alias("declared_size"),
                pl.when(text("is_new").is_in(["Y", "N"]))
                .then((text("is_new") == "Y").cast(pl.Float64))
                .mean()
                .alias("latest_share"),
                value("weight").mean().alias("mean_weight"),
                day("in_date").min().alias("earliest_in"),
                day("out_date").max().alias("latest_out"),
            )
            .rename({"con_code": "ts_code"})
            .with_columns(pl.lit(asof, dtype=pl.String).alias("first_seen"))
        )
    if out["ts_code"].n_unique() != len(out):
        raise ValueError(f"{name} 存在重复公司")
    return out.select("ts_code", "first_seen", *TERMS[name]).sort("ts_code")


def _flow_comparisons(f):
    """每侧须四档齐全，合计核对和双侧核对各自保留。缺行情不使用占位量额。"""
    extra = []
    for metric in ("amount", "volume"):
        q = pl.col(metric)
        valid = pl.col("has_quote") & q.is_finite() & (q > 0)
        sides = []
        for side in ("buy", "sell"):
            value = pl.sum_horizontal(
                [k.replace("amount", metric) for k in TOTALS[side]], ignore_nulls=False
            )
            sides.append(value)
            extra.append(
                pl.when(valid & value.is_finite())
                .then(value / q)
                .alias(f"{side}_ratio_{metric}")
            )
        buy, sell = sides
        comparable = valid & buy.is_finite() & sell.is_finite()
        dual = ((buy - q).abs() <= 0.01 * q) & ((sell - q).abs() <= 0.01 * q)
        combined = (buy + sell - q).abs() <= 0.01 * q
        for label, test in (("dual", dual), ("sum", combined)):
            extra.append(
                pl.when(comparable)
                .then(test)
                .cast(pl.Float64)
                .alias(f"{label}_{metric}_ok")
            )
    return f.select(
        "source_date",
        "ts_code",
        "observed_on",
        pl.col("is_bse", "has_quote").cast(pl.Float64),
        *(pl.col(k).alias(alias) for k, alias in FLOW_AUDIT.items()),
        *extra,
    ).select("source_date", "ts_code", "observed_on", *TERMS["flow_exceptions"])


def _flow_exceptions(data):
    """与标准资金流同一观测快照。按年只关联被市场或报价条件排除的在市证券日。"""
    frames = []
    dates = data._meta["dates"]
    for year in sorted({d[:4] for d in dates}):
        days = [d for d in dates if d.startswith(year)]
        start, end = days[0], days[-1]
        seen = {
            v.partition: v.day
            for v in flow_files(data._research, start, end, "disclosed")
        }
        if not seen:
            continue
        p = data.panel(
            ["is_listed", "has_quote", "amount", "volume"],
            start=start,
            end=end,
            include_actions=False,
        )
        bj = np.char.endswith(p.symbols, ".BJ")
        r, c = np.nonzero(p["is_listed"] & (bj[None, :] | ~p["has_quote"]))
        if not len(r):
            continue
        base = pl.DataFrame(
            {
                "date": p.dates[r],
                "symbol": p.symbols[c],
                "is_bse": bj[c],
                "has_quote": p["has_quote"][r, c],
                "amount": p["amount"][r, c].astype(float),
                "volume": p["volume"][r, c].astype(float),
            }
        )
        rows = data.table(
            "moneyflow", start=start, end=end, policy="disclosed"
        ).collect()
        f = base.join(rows, on=["date", "symbol"], validate="1:1").rename(
            {"date": "source_date", "symbol": "ts_code"}
        )
        if not len(f):
            continue
        observed = pl.Series(
            "observed_on", [seen[d] for d in f["source_date"]], dtype=pl.String
        )
        frames.append(_flow_comparisons(f.with_columns(observed)))
    if not frames:
        return pl.DataFrame(
            schema={
                "source_date": pl.String,
                "ts_code": pl.String,
                "observed_on": pl.String,
                **dict.fromkeys(TERMS["flow_exceptions"], pl.Float64),
            }
        )
    return pl.concat(frames).sort(["source_date", "ts_code"])


def table(data, name):
    """市场表保留修订序列，按 available_on 对齐后才能用于研究。快照只给观测日。"""
    if name not in TABLES:
        raise KeyError(name)
    if data._published is not None:
        data._published.require()
        return pl.read_parquet(data._published.file(TABLES[name]))
    if name == "flow_exceptions":
        return _flow_exceptions(data)
    return _current(data, name) if name in SNAPSHOTS else _market(data, name)


def _quote_notes(f):
    """分开核对行情归属日和均价。零成交报价可能保留上一笔价格。"""
    q = pl.col
    stamp = q("quote_at").str.extract(r"^(\d{4}-?\d{2}-?\d{2})[ T]", 1)
    stale = stamp.str.replace_all("-", "") < q("first_seen")
    available = pl.all_horizontal(q(k) > 0 for k in ("vol", "amount", "low", "high"))
    price = q("amount") / q("vol")
    outside = (price > q("high") + 0.01) | (price < q("low") - 0.01)
    old, n, bad = f.select(
        stale.sum().alias("old"),
        available.sum().alias("n"),
        (available & outside).sum().alias("bad"),
    ).row(0)
    notes = []
    if old:
        notes.append(f"报价早于采集日 {old}/{len(f)}")
    if bad:
        notes.append(f"成交均价超出高低价区间一分钱以上 {bad}/{n}")
    elif not n:
        notes.append("无可比成交均价")
    return notes


def export_context(data, folder):
    (folder / "context").mkdir()
    rows = []
    for name, path in TABLES.items():
        f = table(data, name)
        f.write_parquet(folder / path, compression="zstd")
        is_snapshot = name in SNAPSHOTS
        excluded = name == "flow_exceptions"
        checks = _quote_notes(f) if name in REALTIME else []
        dates = f["first_seen" if is_snapshot else "source_date"]
        sources = INPUTS.get(name, (name,))
        lag = DELAY.get(name, 0)
        timing = (
            "仅观测日现况，不回填"
            if is_snapshot
            else f"归属日加 {lag} 自然日后首个交易日代理，修订不早于观测次交易日"
        )
        if excluded:
            timing = "按归属交易日和实际入库观测日核查，不作历史因子"
            checks.append(
                f"北交所记录 {int(f['is_bse'].sum())}，缺报价记录 {len(f) - int(f['has_quote'].sum())}"
            )
        market = name in MARKET_KEYS
        visible = f["available_on"].is_not_null() if market else None
        general = [
            "可用日代理"
            if market
            else "不进入标准资金流"
            if excluded
            else "现况不可回填"
        ]
        if any(s.startswith("报价早于采集日") for s in checks):
            general.append("报价滞后")
        if any(s.startswith("成交均价超出") for s in checks):
            general.append("成交均价异常")
        for col, (label, unit) in (
            TERMS[name] or {"o_code,n_code": ("代码核对", "代码")}
        ).items():
            output, scale = UNITS.get(unit, (unit, 1.0))
            count = f[col].count() if col in f.columns else len(f)
            usable = (f[col].is_not_null() & visible).sum() if market else None
            quality = general.copy()
            if usable is not None and usable < count:
                quality.append("含尚无可用日的观测")
            flags = [NOTES.get(name, ""), VERIFIED_UNITS.get((name, col), ""), *checks]
            if excluded and count and (f[col] == 0).sum() >= 0.98 * count:
                flags.append("至少98%为零")
                quality.append("零值集中")
            if not count:
                flags.append("全空")
                quality.append("全空" if len(f) else "整表无记录")
            elif col in f.columns and f[col].min() == f[col].max():
                flags.append("常数")
                quality.append("常数")
            if count and count < len(f) / 2:
                flags.append("低覆盖")
                quality.append("低覆盖")
            rows.append(
                {
                    "附表": name,
                    "列": col,
                    "含义": label,
                    "源单位": unit,
                    "单位": output,
                    "乘数": scale,
                    "类别": "资金流排除记录"
                    if excluded
                    else ("仅核对" if is_snapshot else "市场序列"),
                    "时间口径": timing,
                    "记录数": len(f),
                    "非空": count,
                    "表内覆盖率": round(count / len(f), 10) if len(f) else None,
                    "非空且有可用日": usable,
                    "非空且有可用日覆盖率": round(usable / len(f), 10)
                    if market and len(f)
                    else None,
                    "质量标记": "、".join(quality),
                    "首日": dates.min(),
                    "末日": dates.max(),
                    "说明": "、".join(filter(None, flags)),
                    "归档": " / ".join(sources),
                    "文件": path,
                    "参考": reference(sources[0]),
                }
            )
    return pl.DataFrame(rows, infer_schema_length=None).write_csv(include_bom=True)
