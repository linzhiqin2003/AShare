"""将个股公告、财报附表及文本记录投影为首次可见日的数值。"""

import calendar
import csv
import json
from dataclasses import replace
from datetime import date

import polars as pl

from .equity_ops import (
    aggregate,
    common,
    ratio,
    scalar_expr,
    scaled,
    text,
    total,
    value,
    weighted,
)
from .equity_read import (
    KEYS,
    chunks,
    day,
    effective,
    read_many,
    revisions,
    timestamp_day,
)
from .equity_sources import FEEDS

# 原始存档可以含姓名、标题等，仅允许下列数值聚合结果进入发布文件。
KEYWORDS = {
    "forecast": "业绩预告|业绩快报|业绩预增|业绩预亏",
    "filing": "季报|一季|半年报|半年度报告|年报|年度报告|中报|三季|季度报告",
    "dividend": "分红|派息|派现|分派|利润分配|送转",
    "buyback": "回购",
    "cut": "减持",
    "add": "增持",
    "pledge": "质押",
    "unlock": "解禁|解除限售|限售股.*上市流通",
    "investigation": "立案|处罚|公开谴责|纪律处分",
    "inquiry": "问询|监管函|监管工作函|关注函",
    "risk": "风险",
    "litigation": "诉讼|仲裁",
    "contract": "合同|中标",
    "restructuring": "重组|并购|收购|重大资产",
    "correction": "更正|修订|补充披露",
    "guarantee": "担保",
    "financing": "增发|配股|发行股票|发行股份|向特定对象发行",
    "meeting": "股东大会|股东会",
    "changes": "辞职|辞任|聘任|离任",
    "incentive": "股权激励|持股计划|限制性股票",
    "orders": "订单|产能|在手合同",
    "research": "研发|专利|技术",
    "revisions": "上调|下调|调整盈利|修正预测",
    "first": "首次覆盖|首次评级",
}
# 这些源的日期是事件或公告本身。其他日期可能在分区结束后才可见，必须先读再筛。
DATED = {
    "visit_parties",
    "research_text",
    "hot_text",
    "hot_history_text",
    "limit_text",
    "limit_lower_text",
    "limit_break_text",
    "pool_text",
    "pool_auction_text",
    "pool_break_text",
    "pool_down_text",
    "pool_natural_text",
    "stk_holdernumber",
    "stk_managers",
    "manager_education",
    "stk_shock",
    "stk_high_shock",
    "stk_alert",
    "broker_recommend",
    "research_report",
    "stk_surv",
    "repurchase",
}
LATEST = {
    "guidance_text",
    "flash_text",
    "forecast_notice",
    "income_notice",
    "cashflow_notice",
    "balancesheet_notice",
    "stk_holdernumber",
    "fina_audit",
    "stk_rewards",
    "top10_holders",
    "top10_floatholders",
    "pledge_stat",
    "disclosure_date",
}
ISSUE_DATES = (
    "board_approval_dt",
    "sh_approval_dt",
    "sasac_approval_dt",
    "csrc_approval_dt",
    "plan_chg_ann_dt",
    "prospectus_pub_dt",
    "offer_intent_pub_dt",
    "onl_issue_date",
    "new_share_list_dt",
    "apply_date",
    "ex_right_dt",
    "right_reg_dt",
    "uw_end_dt",
    "uw_start_dt",
    "old_sh_pre_plac_dt",
    "pricing_base_dt",
    "first_ann_date",
)


def plus(d, n):
    return (
        d.str.strptime(pl.Date, "%Y%m%d", strict=False) + pl.duration(days=n)
    ).dt.strftime("%Y%m%d")


def elapsed(a, b):
    return (
        (
            a.str.strptime(pl.Date, "%Y%m%d", strict=False)
            - b.str.strptime(pl.Date, "%Y%m%d", strict=False)
        )
        .dt.total_days()
        .cast(pl.Float64)
    )


def _latest(f):
    return f.filter(pl.col("end_date") == pl.col("end_date").max().over(KEYS)).filter(
        pl.col("_origin") == pl.col("_origin").max().over(KEYS)
    )


def _after(required, *optional):
    """缺失的可选日期不阻塞公告。非空但不可解析的日期不得被更早的日期替代。"""
    valid = day(required).is_not_null()
    for k in optional:
        valid = valid & (text(k).is_null() | day(k).is_not_null())
    return pl.when(valid).then(
        pl.max_horizontal([day(k) for k in (required, *optional)])
    )


DIVIDEND_GROUPS = {
    "dividend_preview",
    "dividend_draft",
    "dividend_full",
    "dividend_basis",
}


def _dividend_batch(f, g):
    """先用可见日筛好，再按报告期折叠。不能让晚披露的股本、决议反向影响早期计数。"""
    keys = [*KEYS, "end_date"]
    f = f.filter(pl.col("_origin") == pl.col("_origin").max().over(keys))
    conflict = g.items[next(n for n in g.items if n.endswith("_conflicts"))]
    columns = conflict.columns
    dates = {c for c in columns if c.endswith("date")}
    values = {c: day(c) if c in dates else value(c) for c in columns}
    cleaned = f.with_columns(expr.alias(c) for c, expr in values.items())
    return cleaned.group_by(keys).agg(
        pl.len().alias("_rows"),
        day("ann_date").max().alias("ann_date"),
        (text("div_proc") == "特别分红实施").any().alias("_special"),
        pl.any_horizontal(pl.col(c).drop_nulls().n_unique() > 1 for c in columns).alias(
            "_conflict"
        ),
        *(common(pl.col(c)).alias(c) for c in columns),
    )


def _timing(f, key):
    ann = day("ann_date")
    key = {
        "guidance_text": "forecast_notice",
        "analyst_text": "report_rc",
        "research_text": "research_report",
        "trading_parties": "stk_holdertrade",
        "pledge_parties": "pledge_detail",
        "offering_use": "stk_seasoned",
        "visit_parties": "stk_surv",
    }.get(key, key)
    if key == "flash_text":
        return f.filter(ann >= day("end_date")), ann
    if key.startswith(("limit_", "pool_")) and key.endswith("_text"):
        return f, day("trade_date")
    if key in ("hot_text", "hot_history_text"):
        return f.filter(
            (timestamp_day("rank_time") == day("trade_date"))
            | text("rank_time").str.contains(r"^\d{1,2}:\d{2}:\d{2}$")
        ), day("trade_date")
    if key == "forecast_notice":
        valid = day("end_date").is_not_null() & (
            text("first_ann_date").is_null() | (day("first_ann_date") <= ann)
        )
        return f.filter(valid), ann
    if key in ("income_notice", "balancesheet_notice", "cashflow_notice"):
        pair = ("ann_date", "f_ann_date")
        ok = pl.all_horizontal(text(c).is_null() | day(c).is_not_null() for c in pair)
        when = pl.max_horizontal(day(c) for c in pair)
        return f.filter(ok & (when >= day("end_date"))), when
    if key in (
        "stk_holdernumber",
        "stk_rewards",
        "fina_audit",
        "top10_holders",
        "top10_floatholders",
        "fund_holdings",
    ):
        f = f.with_columns(day("end_date").alias("end_date")).filter(
            ann >= pl.col("end_date")
        )
        return f, ann
    if key == "disclosure_date":
        return f.filter(day("actual_date") >= day("end_date")), _after(
            "actual_date", "ann_date"
        )
    if key == "pledge_stat":
        return f, plus(day("end_date"), 7)
    if key == "pledge_detail":
        return f, _after("ann_date", "start_date")
    if key == "pledge_release":
        return f.filter(text("is_release") == "1"), plus(
            _after("release_date", "ann_date", "start_date"), 7
        )
    if key == "dividend_plan":
        return f, ann
    if key in DIVIDEND_GROUPS:
        # 同一底稿的终态可能仍配预案日期，不能以此宣称表决或停止实施在当日已知。
        f = f.with_columns(day("end_date").alias("end_date")).drop_nulls("end_date")
        stage = text("div_proc")
        if key in ("dividend_preview", "dividend_draft"):
            return f.filter(
                stage == ("预案" if key == "dividend_draft" else "预披露")
            ), ann
        f = f.filter(stage.is_in(["实施", "特别分红实施"]))
        if key == "dividend_basis":
            f = f.filter(day("base_date").is_not_null())
            return f, _after("imp_ann_date", "ann_date", "base_date")
        return f, _after("imp_ann_date", "ann_date")
    if key == "unlock_stock":
        return f, ann
    if key == "unlock_effective":
        return f.filter(day("float_date").is_not_null()), _after(
            "ann_date", "float_date"
        )
    if key == "repurchase":
        return f, ann
    if key == "stk_holdertrade":
        return f, pl.when(text("cur_stage") == "预案").then(ann).otherwise(
            _after("ann_date", "close_date")
        )
    if key == "new_share":
        return f.filter(day("ipo_date").is_not_null()), _after("issue_date", "ipo_date")
    if key == "stk_seasoned":
        return f, _after("ann_date", *(c for c in ISSUE_DATES if c in f.columns))
    if key in ("stk_managers", "manager_education"):
        return f, ann
    if key == "st":
        return f, day("pub_date")
    if key == "namechange":
        return f.filter(day("start_date").is_not_null()), _after(
            "ann_date", "start_date"
        )
    if key == "stk_alert":
        return f, day("start_date")
    if key == "stk_alert_end":
        return f.filter(day("end_date") >= day("start_date")), day("end_date")
    if key in ("stk_shock_end", "stk_high_shock_end"):
        clean = text("period").str.replace_all("[^0-9]", "")
        start, end = day(clean.str.slice(0, 8)), day(clean.str.slice(8, 8))
        valid = (
            (clean.str.len_chars() == 16)
            & (end >= start)
            & day("trade_date").is_not_null()
        )
        return f.filter(valid), pl.max_horizontal(day("trade_date"), end)
    if key in ("stk_shock", "stk_high_shock", "research_report"):
        return f, day("trade_date")
    if key == "stk_surv":
        return f, plus(day("surv_date"), 7)
    if key == "broker_recommend":
        return f, (text("month") + pl.lit("01")).str.strptime(
            pl.Date, "%Y%m%d", strict=False
        ).dt.month_end().dt.strftime("%Y%m%d")
    if key in ("irm_qa_sh", "irm_qa_sz"):
        f = f.filter(
            text("a").is_not_null()
            & day("trade_date").is_not_null()
            & timestamp_day("pub_time").is_not_null()
        )
        return f, pl.max_horizontal(day("trade_date"), timestamp_day("pub_time"))
    if key == "anns_d":
        f = f.filter(
            ann.is_not_null()
            & (text("rec_time").is_null() | timestamp_day("rec_time").is_not_null())
        )
        return f, pl.max_horizontal(ann, timestamp_day("rec_time"))
    if key == "report_rc":
        f = f.filter(
            day("report_date").is_not_null()
            & timestamp_day("create_time").is_not_null()
        )
        return f, pl.max_horizontal(day("report_date"), timestamp_day("create_time"))
    raise ValueError(f"未登记事件可见日 {key}")


def _concept_array(raw):
    """兼容 JSON、CSV 外层转义及短期单引号列表。只接受字符串列表。"""
    if not raw:
        return None, None
    try:
        if raw.startswith('"['):
            values = next(csv.reader([raw], strict=True))
            if len(values) != 1:
                return None, False
            raw = values[0]
        if raw.startswith(r"[\'") and raw.endswith(r"\']") and '"' not in raw:
            raw = raw.replace(r"\'", "'")
        if raw.startswith("['") and raw.endswith("']") and '"' not in raw:
            # 2025 年 8 月的短期异体，仍由 JSON 解析器验证，禁用表达式求值。
            raw = raw.replace("'", '"')
        values = json.loads(raw)
    except (csv.Error, ValueError, RecursionError, StopIteration):
        return None, False
    if not isinstance(values, list) or any(not isinstance(v, str) for v in values):
        return None, False
    labels = {v.strip() for v in values} - {"", "-", "--", "无", "暂无"}
    return ("、".join(sorted(labels)) or None), True


def _board_text(f):
    if "concept" in f.columns:
        f = f.with_columns(text("concept").alias("_encoded"))
        pairs = [
            (raw, *_concept_array(raw)) for raw in f["_encoded"].unique().drop_nulls()
        ]
        f = (
            f.drop("concept")
            .join(
                pl.DataFrame(
                    pairs,
                    schema={
                        "_encoded": pl.String,
                        "concept": pl.String,
                        "_concept_ok": pl.Boolean,
                    },
                    orient="row",
                ),
                on="_encoded",
                how="left",
                validate="m:1",
            )
            .drop("_encoded")
        )
    return f.with_columns(
        pl.when(~text(k).is_in(["无", "暂无", "-", "--", "无明显原因"]))
        .then(text(k))
        .alias(k)
        for k in ("theme", "lu_desc", "rank_reason")
        if k in f.columns
    )


def _event_batches(records, w, name, limit):
    """同一实际股票可能在相距很远的两个分区。跨批次再计算时不能重复累计。"""
    if name not in FEEDS or FEEDS[name].partition != "symbol":
        yield from chunks(records, limit)
        return
    mapping = w.codes
    by_code = {}
    for item in records:
        raw = item[0].partition
        by_code.setdefault(mapping.get(raw, raw), []).append(item)
    for batch in chunks(by_code.values(), limit):
        yield [item for versions in batch for item in versions]


def _read_events(archive, w, g):
    key = g.key
    name = g.sources[0]
    decl = (
        FEEDS[name].columns
        if name in FEEDS
        else "ts_code,start_date,ann_date,change_reason"
    )
    columns = [c for c in decl.split(",") if c not in ("resume", "name")]
    if key in ("income_notice", "balancesheet_notice", "cashflow_notice"):
        columns = ["ts_code", "end_date", "ann_date", "f_ann_date", "comp_type"]
    lo = (
        (w.scoped(14) if key in ("stk_surv", "visit_parties") else w.before)
        if key in DATED
        else None
    )
    parts = []
    records = revisions(
        archive,
        name,
        w,
        lo=lo,
        hi="99991231" if key in ("forecast_notice", "guidance_text") else None,
    )
    for batch in _event_batches(
        records,
        w,
        name,
        12
        if name
        in (
            "anns_d",
            "report_rc",
            "analyst_text",
            "research_text",
            "irm_qa_sh",
            "irm_qa_sz",
            "top10_holders",
            "top10_floatholders",
        )
        else 128,
    ):
        f = read_many(batch, columns)
        if "trade_date" in f.columns:
            f = f.with_columns(day("trade_date").alias("_source_day"))
        f, origin = _timing(f, key)
        f = effective(f, w, origin, 1)
        if f.height:
            parts.append(f)
    if not parts:
        return None
    f = pl.concat(parts, how="vertical_relaxed")
    if key in DIVIDEND_GROUPS:
        return _dividend_batch(f, g)
    if key.startswith(("limit_", "pool_", "hot_")) and key.endswith("_text"):
        f = _board_text(f)
    if key in LATEST:
        f = _latest(f)
    if key in ("anns_d", "research_report"):
        by = ["inst_csname"] if key == "research_report" else []
        f = f.filter(text("title").is_not_null()).unique(
            [*KEYS, "_origin", "title", *by]
        )
    if key in ("irm_qa_sh", "irm_qa_sz"):
        f = f.unique([*KEYS, "q", "a", "pub_time"])
    if key == "analyst_text":
        f = f.unique([*KEYS, "report_date", "org_name", "author_name", "report_title"])
    if key == "research_text":
        f = f.unique([*KEYS, "_origin", "title", "inst_csname", "author", "abstr"])
    if key in ("top10_holders", "top10_floatholders"):
        f = f.unique(
            [*KEYS, "holder_name", "hold_amount", "hold_ratio", "hold_float_ratio"]
        )
    return f


def _matching(pattern, s):
    return pl.when(s.count() > 0).then(s.str.contains(pattern).sum())


def _shock(s, op):
    # “涨跌幅偏离值累计达 20%”只是条件。显式带符号的值及方向词可以判向。
    s = (
        s.str.replace_all(r"\s+", "")
        .str.replace_all("％", "%")
        .str.replace_all("[－−]", "-")
        .str.replace_all("＋", "+")
        .str.replace_all(r"\+/?-", "±")
    )
    if op in ("shock_up", "shock_down", "shock_directed"):
        tokens = s.str.replace_all("涨跌|升跌", "")
        up = tokens.str.contains(r"上涨|涨幅|向上|正向|偏离值[^%]*\+\d")
        down = tokens.str.contains(r"下跌|跌幅|向下|负向|偏离值[^%]*-\d")
        directed = up != down
        if op == "shock_directed":
            return directed.max()
        return pl.when(directed).then(up if op == "shock_up" else down).max()
    if op == "shock_turnover":
        return s.str.contains("换手率").max()
    if op == "shock_repetitions":
        match = s.str.extract(r"(\d+)次出现同[正负]向", 1)
    elif op == "shock_lookback":
        match = (
            s.str.replace_all("三个交易日", "3个交易日")
            .str.replace_all("两个交易日", "2个交易日")
            .str.extract(r"(?:最近|连续)(\d+)个?(?:有成交的)?交易日", 1)
        )
    elif op == "shock_deviation":
        match = s.str.extract(
            r"偏离值(?:累计)?(?:达到|达|超过)?[±+-]?(\d+(?:\.\d+)?)%", 1
        )
    else:
        raise ValueError(f"未登记的异动字段 {op}")
    return match.cast(pl.Float64, strict=False).max()


def _event_calc(spec):
    op = spec.op
    cols = spec.columns
    key = cols[0]
    x = value(key)
    s = text(key)
    if op.startswith("div_"):
        if op == "div_sum":
            return pl.when(x.count() == pl.len()).then(x.sum())
        if op == "div_rows":
            return pl.col("_rows").sum()
        if op == "div_periods":
            return pl.len()
        if op == "div_conflicts":
            return pl.col("_conflict").sum()
        if op == "div_special":
            return pl.col("_special").max()
        if op == "div_deferred":
            return (day(key) > day(cols[1])).max()
        if op == "div_unusual":
            series = [value(c) for c in cols]
            present = pl.any_horizontal(v.is_not_null() for v in series)
            flags = [(v < 0) | (v > (3 if i < 3 else 30)) for i, v in enumerate(series)]
            flags.append(series[3] > series[4] + 1e-7)
            return (
                pl.when(present).then(pl.any_horizontal(flags).fill_null(False)).max()
            )
        if op == "div_split_check":
            shares, stock, conversion = (value(c) for c in cols)
            delta = shares - stock.fill_null(0) - conversion.fill_null(0)
            return (
                pl.when(stock.is_not_null() | conversion.is_not_null())
                .then(delta.abs() <= 1e-4)
                .min()
            )
        raise ValueError(f"未登记分红计算 {op}")
    single = scalar_expr(spec)
    if single is not None:
        return common(single)
    agg = aggregate(spec)
    if agg is not None:
        return agg
    if op.startswith("shock_") and op != "shock_span":
        return _shock(s, op)
    if op.startswith("transition_"):
        from .equity_event_terms import ST_TRANSITIONS

        key = op.removeprefix("transition_")
        terms = list(v[0] for v in ST_TRANSITIONS.values())
        normalized = s.str.replace_all(r"\s+", "").str.replace_all(
            "撤销\\*ST并实行ST", "撤消*ST并实行ST"
        )
        return (
            pl.when(normalized.is_in(terms))
            .then(normalized == ST_TRANSITIONS[key][0])
            .max()
        )
    if op.startswith("reason_"):
        from .equity_event_terms import ST_REASONS

        return s.str.contains(ST_REASONS[op.removeprefix("reason_")][0]).max()
    if op in ("days", "age"):
        return elapsed(day(key), day(cols[1])).mean()
    if op.startswith("issue_"):
        pattern = {
            "issue_terminated": "^终止$",
            "issue_adjusted": "^方案调整$",
            "issue_asset": "购买资产",
            "issue_related": "关联交易",
        }[op]
        return s.str.contains(pattern).max()
    if op.startswith("mentions_"):
        from .equity_event_terms import MENTIONS

        return s.str.contains(MENTIONS[op.removeprefix("mentions_")][1]).max()
    if op == "concept_valid":
        return pl.col("_concept_ok").min()
    if op.startswith("topic_"):
        from .equity_event_terms import TOPICS

        return s.str.contains(TOPICS[op.removeprefix("topic_")][1]).max()
    if op == "token_count":
        delimiter = "+" if key == "lu_desc" else "、"
        tokens = s.str.split(delimiter).explode().str.strip_chars()
        known = tokens.filter(
            tokens.is_not_null() & ~tokens.is_in(["", "无", "--", "暂无", "-"])
        )
        return pl.when(known.count() > 0).then(known.n_unique())
    if op == "persons":
        persons = s.str.replace_all(r"[、，,；;/\s]+", ",").str.split(",").explode()
        return pl.when(s.count() > 0).then(
            persons.filter(persons.is_not_null() & (persons != "")).n_unique()
        )
    if op in ("tag_days", "tag_height", "tag_first"):
        if op == "tag_first":
            return (s == "首板").max()
        raw = s.str.extract(r"(\d+)天" if op == "tag_days" else r"(\d+)板", 1).cast(
            pl.Float64, strict=False
        )
        return pl.when(s == "首板").then(1.0).otherwise(raw).max()
    if op == "party_share":
        return ratio(x.max(), total(x))
    if op == "party_hhi":
        return ratio(total(x.pow(2)), total(x).pow(2))
    if op in ("buyers", "sellers"):
        actual = (text("cur_stage") != "预案") & (
            text("in_de") == ("IN" if op == "buyers" else "DE")
        )
        return pl.when(s.count() > 0).then(s.filter(actual).drop_nulls().n_unique())
    if op == "notice_age":
        return common(elapsed(pl.col("_origin"), day(key)))
    if op.startswith("guidance_"):
        from .equity_event_terms import FORECAST_TYPES

        category = FORECAST_TYPES[op.removeprefix("guidance_")]
        return common(
            pl.when(s.is_in(list(FORECAST_TYPES.values()))).then(s == category)
        )
    if op == "later":
        return common(day(key) > day(cols[1]))
    if op in ("range_width", "range_mid"):
        y = value(cols[1])
        return common(
            pl.when(x >= y).then(x - y if op == "range_width" else (x + y) / 2)
        )
    if op == "pct_hhi":
        return total((x * 0.01).pow(2))
    if op in ("positive", "negative"):
        return total(((x > 0) if op == "positive" else (x < 0)).cast(pl.Float64))
    if op in ("person_ratio", "fund_ratio", "north_ratio"):
        pattern = {
            "person_ratio": "自然人|个人",
            "fund_ratio": "基金",
            "north_ratio": "香港中央结算",
        }[op]
        which = text(cols[1])
        return pl.when((which.count() > 0) & (x.count() > 0)).then(
            x.filter(which.str.contains(pattern)).sum()
        )
    if op in (
        "clean",
        "modified",
        "qualified",
        "disclaimer",
        "adverse",
        "emphasis",
        "going_concern",
        "audit_explanation",
    ):
        standard = s.is_in(["标准无保留意见", "标准无保留", "无保留意见"])
        known = standard | s.str.contains(
            "非标|强调|保留|否定|无法表示|拒绝表示|其他事项|持续经营重大不确定性|解释性说明"
        )
        flag = {
            "clean": standard,
            "modified": ~standard,
            "qualified": s.str.contains("保留") & ~s.str.contains("无保留"),
            "disclaimer": s.str.contains("无法表示|拒绝表示"),
            "adverse": s.str.contains("否定"),
            "emphasis": s.str.contains("强调事项"),
            "going_concern": s.str.contains("持续经营重大不确定性"),
            "audit_explanation": s.str.contains("解释性说明"),
        }[op]
        return pl.when(known).then(flag).max()
    counts = {
        "person": "自然人|个人",
        "executive": "高管",
        "board": "董事会",
        "independent": "独立董事",
        "supervisor": "监事",
        "tech": "核心技术",
        "fund_mentions": "基金",
        "broker_mentions": "证券",
        "plan_count": "预案",
    }
    if op in counts:
        return _matching(counts[op], s)
    flags = {
        "alert_priority": "重点提示",
        "severe": "严重",
        "st_added": "^\\*?ST$",
        "st_removed": "撤[销消].*ST",
        "visit": "现场",
        "phone": "电话",
        "proposal": "预案",
        "active": "^实施$",
        "completed": "完成",
        "private": "非公开",
    }
    if op in flags:
        return s.str.contains(flags[op]).max()
    if op == "tenure":
        n = elapsed(day("ann_date"), day("begin_date"))
        return n.filter(n >= 0).mean()
    if op.startswith("edu_"):
        recognized = s.is_in(
            ["博士", "硕士", "本科", "大专", "高中", "中专", "初中", "小学"]
        ).fill_null(False)
        if op == "edu_records":
            return recognized.sum()
        if op == "edu_coverage":
            return recognized.mean()
        desired = {
            "edu_bachelor": ["本科", "硕士", "博士"],
            "edu_graduate": ["硕士", "博士"],
            "edu_phd": ["博士"],
        }[op]
        return s.is_in(desired).filter(recognized).mean()
    if op == "revised":
        return (day("modify_date") <= day("actual_date")).max()
    if op == "periods":
        return text("end_date").drop_nulls().n_unique()
    if op == "executed":
        known = text("proc").is_in(["实施", "完成"]) & (
            text("end_date").is_null() | (day("end_date") <= day("ann_date"))
        )
        return x.filter(known).max()
    if spec.group == "stk_holdertrade":
        code = text("in_de")
        plan = text("cur_stage") == "预案"
        actual = text("cur_stage").is_in(["实施", "完成"])
        if op in ("plan_in", "plan_out", "increase", "decrease"):
            stage = plan if op.startswith("plan_") else actual
            direction = "IN" if op in ("plan_in", "increase") else "DE"
            return total(x.abs().filter(stage & (code == direction)))
        if op in ("signed", "officer_net", "company_net", "individual_net"):
            signs = pl.when(code == "IN").then(1.0).when(code == "DE").then(-1.0)
            if op != "signed":
                actual = actual & (
                    text("holder_type")
                    == {"officer_net": "G", "company_net": "C", "individual_net": "P"}[
                        op
                    ]
                )
            return total((x.abs() * signs).filter(actual))
        if op == "actual_max":
            return x.filter(actual).max()
        if op == "actual_avg":
            return weighted(x, pl.when(actual).then(value(cols[1]).abs()))
        if op == "actual_span":
            return elapsed(day(key), day(cols[1])).filter(actual).mean()
    if op == "shock_span":
        clean = s.str.replace_all("[^0-9]", "")
        start, end = day(clean.str.slice(0, 8)), day(clean.str.slice(8, 8))
        return (
            elapsed(end, start)
            .filter((end >= start) & (end <= pl.col("_origin")))
            .max()
        )
    if op == "avg_len":
        return s.str.len_chars().mean()
    if op == "longest":
        return s.str.len_chars().max()
    if op == "clock_count":
        return _matching(
            r" (?:[01]\d|2[0-3]):[0-5]\d:[0-5]\d$",
            s.filter(~s.str.ends_with("00:00:00")),
        )
    if op == "qa_delay":
        return elapsed(timestamp_day(key), pl.col("_source_day")).mean()
    if op.startswith("keyword_"):
        return _matching(KEYWORDS[op[8:]], s)
    if op in ("positive_ratings", "negative_ratings", "attention"):
        rule = {
            "positive_ratings": "买入|增持|推荐|强推|跑赢|优于",
            "negative_ratings": "卖出|减持|回避|跑输|弱于",
            "attention": "高关注",
        }[op]
        return pl.when(s.count() > 0).then(
            text("org_name").filter(s.str.contains(rule)).drop_nulls().n_unique()
        )
    if op == "creation_delay":
        return elapsed(timestamp_day("create_time"), day("report_date")).mean()
    raise ValueError(f"未实现事件汇总 {op}")


def _expectations(f, specs):
    """以研报当年为基准分开估计期；同机构当日多篇只占一票。"""
    basic = [s for s in specs if not s.op.startswith(("fy_", "org_", "q_"))]
    stats = [s for s in specs if s not in basic]
    out = (
        f.group_by(KEYS).agg([scaled(_event_calc(s), s) for s in basic])
        if basic
        else f.select(KEYS).unique()
    )
    if not stats:
        return out
    code = text("quarter")
    f = f.with_columns(
        (
            code.str.extract(r"^(\d{4})Q[1-4]$", 1).cast(pl.Int32, strict=False)
            - text("report_date").str.slice(0, 4).cast(pl.Int32, strict=False)
        ).alias("_fy"),
        code.str.extract(r"^\d{4}Q([1-4])$", 1)
        .cast(pl.Int32, strict=False)
        .alias("_q"),
        text("org_name").alias("org_name"),
    ).filter(pl.col("org_name").is_not_null() & pl.col("_fy").is_between(0, 2))
    if not f.height:
        return out.with_columns(
            pl.lit(None, dtype=pl.Float64).alias(s.name) for s in stats
        )
    measures = sorted({s.columns[0] for s in stats if not s.op.startswith("org_")})
    f = f.group_by([*KEYS, "org_name", "_fy", "_q"]).agg(
        value(k).sort().mean().alias(k) for k in measures
    )
    expressions = []
    for s in stats:
        parts = s.op.split("_")
        i = int(parts[1])
        when = (pl.col("_fy") == (0 if parts[0] == "q" else i)) & (
            pl.col("_q") == (i if parts[0] == "q" else 4)
        )
        if parts[0] == "org":
            expr = pl.when(when.any()).then(when.sum())
        else:
            # 先固定机构内部均值、再固定跨机构样本的求值顺序。接近的预测值
            # 计算标准差时会放大散列表随机次序对应的舍入差。
            v = pl.col(s.columns[0]).filter(when).sort()
            expr = {"mean": v.mean(), "std": v.std(ddof=1), "median": v.median()}[
                parts[2]
            ]
        expressions.append(scaled(expr, s))
    return out.join(f.group_by(KEYS).agg(expressions), on=KEYS, how="left")


def _segment_levels(f, code):
    """按首个可见日和证券确定层级。只消除确有父项的下层行，保留孤立前缀。"""
    from .equity_event_terms import SEGMENT_NAMES, SEGMENT_TYPES

    name = text("bz_item").str.replace_all(r"\s*[:：]\s*", "：")
    f = f.with_columns(name.alias("_item"))
    item = pl.col("_item")
    header = item.eq(SEGMENT_TYPES[code]).fill_null(False)
    parents = (
        f.filter(~header & item.is_not_null())
        .select(*KEYS, item.alias("_parent"))
        .unique()
    )
    sub = f.filter(item.str.contains("：")).select(*KEYS, "_item").unique()
    if sub.height:
        # 逐级向上匹配。中间层缺失但存在祖先时也不得重复计入。
        ancestor = sub.with_columns(item.alias("_parent"))
        matches = []
        while ancestor.height:
            ancestor = ancestor.filter(
                pl.col("_parent").str.contains("：")
            ).with_columns(
                pl.col("_parent").str.replace(r"：[^：]*$", "").alias("_parent")
            )
            if ancestor.height:
                matches.append(
                    ancestor.join(parents, on=[*KEYS, "_parent"], how="semi").drop(
                        "_parent"
                    )
                )
        hit = pl.concat(matches).unique().with_columns(pl.lit(True).alias("_nested"))
        f = f.join(hit, on=[*KEYS, "_item"], how="left").with_columns(
            pl.col("_nested").fill_null(False)
        )
    else:
        f = f.with_columns(pl.lit(False).alias("_nested"))
    main = ~header & ~pl.col("_nested")
    adjust = item.str.contains(r"^合计特别调整$|抵[消销减]|^减：").fill_null(False)
    detail = main & ~adjust
    primary = item.str.split("：").list.first()
    return f.with_columns(
        header.alias("_header"),
        main.alias("_net"),
        (main & adjust).alias("_adjustment"),
        detail.alias("_detail"),
        *[
            (detail & primary.str.contains(pattern).fill_null(False)).alias("_" + group)
            for group, (_, pattern) in SEGMENT_NAMES.get(code, {}).items()
        ],
    ).sort([*KEYS, "_item", "bz_sales", "bz_profit", "bz_cost"])


def _segment_stat(spec):
    op = spec.op.removeprefix("segment_")
    detail = pl.col("_detail")
    x = value(spec.columns[0])
    if op == "items":
        return pl.col("_item").filter(detail).drop_nulls().n_unique()
    if op in ("nested_items", "adjustment_items"):
        return pl.col("_" + op.removesuffix("_items")).sum()
    if op == "header":
        return common(x.filter(pl.col("_header")))
    if op in ("net", "adjustment", "detail"):
        return total(x.filter(pl.col("_" + op)))
    if op in ("sales_gap", "reconciled"):
        revenue = common(pl.col("_sales"))
        amount = total(x.filter(pl.col("_net")))
        if op == "reconciled":
            return pl.when(revenue != 0).then(
                (amount - revenue).abs() <= revenue.abs() * 0.05
            )
        return ratio(amount, revenue) - 1
    active = detail
    if op.startswith(("domestic_", "overseas_", "direct_", "dealer_")):
        group, op = op.split("_", 1)
        active = pl.col("_" + group)
    if op == "sum":
        return total(x.filter(active))
    if op == "max":
        return x.filter(detail).max()
    if op in ("loss_items", "loss_amount"):
        known = detail & x.is_not_null()
        loss = detail & (x < 0)
        amount = loss.sum() if op == "loss_items" else x.filter(loss).sum()
        return pl.when(known.any()).then(amount)
    if op == "margin":
        sales = value("bz_sales")
        ok = active & x.is_not_null() & sales.is_not_null()
        return ratio(x.filter(ok).sum(), sales.filter(ok).sum())
    positive = detail & (x > 0)
    pos = x.filter(positive)
    if op == "hhi":
        return ratio(pos.pow(2).sum(), pos.sum().pow(2))
    if op == "largest_ratio":
        return ratio(pos.max(), pos.sum())
    if op == "second_ratio":
        return ratio(pos.sort(descending=True).get(1, null_on_oob=True), pos.sum())
    if op == "top3_ratio":
        return ratio(pos.sort(descending=True).head(3).sum(), pos.sum())
    if op in ("margin_coverage", "loss_exposure"):
        profit = value("bz_profit")
        known = x.filter(positive & profit.is_not_null())
        if op == "loss_exposure":
            return ratio(x.filter(positive & (profit < 0)).sum(), known.sum())
        return ratio(known.sum(), pos.sum())
    if op == "share":
        return pl.when((active & x.is_not_null()).any()).then(
            ratio(x.filter(active & positive).sum(), pos.sum())
        )
    raise ValueError(f"未知分部计算 {op}")


def _segments(archive, w, g, specs):
    """主营业务未给公告时间，取完全同证券、同报告期的合并利润表披露代理。"""
    code = g.key.rsplit("_", 1)[1]
    buffers = []
    periods = archive.versions(g.sources[1])
    for batch in chunks(revisions(archive, g.sources[0], w), 6):
        a = read_many(batch, FEEDS[g.sources[0]].columns.split(","))
        if a.filter(text("bz_code").str.to_lowercase() != code).height:
            raise ValueError(f"分部类别与查询不一致 {g.key}")
        a = a.filter(text("curr_type").is_in(["CNY", "RMB", "人民币"])).with_columns(
            pl.col("ts_code").replace(w.codes), day("end_date").alias("end_date")
        )
        if not a.height:
            continue
        wanted = set(a["end_date"].to_list()) & periods.keys()
        filings = []
        for period in wanted:
            for idx, v in enumerate(periods[period]):
                if not v.rows:
                    continue
                if (idx or w.policy == "observed") and (not v.day or v.day >= w.end):
                    continue
                filings.append(
                    (
                        v,
                        v.day if idx or w.policy == "observed" else None,
                        periods[period][idx + 1].day
                        if idx + 1 < len(periods[period])
                        else None,
                    )
                )
        if not filings:
            continue
        b = read_many(
            filings,
            ["ts_code", "ann_date", "f_ann_date", "end_date", "revenue", "report_type"],
        )
        b = b.filter(text("report_type") == "1").with_columns(
            pl.col("ts_code").replace(w.codes),
            _after("ann_date", "f_ann_date").alias("_filing"),
            day("end_date").alias("end_date"),
        )
        b = b.filter(
            (pl.col("_filing") >= pl.col("end_date"))
            & (pl.col("_from").is_null() | (pl.col("_from") <= pl.col("_filing")))
            & (pl.col("_until").is_null() | (pl.col("_until") > pl.col("_filing")))
        )
        # 按最早一次确有报告的日子关联，不把日后更正结果带入对账。
        b = b.filter(
            pl.col("_filing") == pl.col("_filing").min().over("ts_code", "end_date")
        )
        b = b.group_by("ts_code", "end_date").agg(
            pl.col("_filing").min(), common(value("revenue")).alias("_sales")
        )
        f = a.join(b, on=["ts_code", "end_date"], how="inner")
        f = effective(f, w, pl.col("_filing"), 1)
        if f.height:
            buffers.append(f)
    if not buffers:
        return None
    f = _latest(pl.concat(buffers, how="vertical_relaxed")).unique(
        ["ts_code", "trade_date", "bz_item", "bz_sales", "bz_profit", "bz_cost"]
    )
    return (
        _segment_levels(f, code)
        .group_by(KEYS)
        .agg(scaled(_segment_stat(s), s) for s in specs)
    )


def _funds(archive, w, g, specs):
    """基金清盘及历史持仓均纳入。先按基金拆批，将同一证券、同日公告的批次汇总。"""
    items = []
    for batch in chunks(revisions(archive, g.sources[0], w, restrict=False), 64):
        f = read_many(batch, FEEDS[g.sources[0]].columns.split(","))
        f = f.with_columns(pl.col("ts_code").alias("_fund"))
        f, origin = _timing(f, g.key)
        f = effective(f, w, origin, 1, ticker="symbol", identity=("_fund", "end_date"))
        if not f.height:
            continue
        f = f.with_columns(elapsed(day("ann_date"), day("end_date")).alias("_age"))
        cols = ["mkv", "amount", "stk_mkv_ratio", "stk_float_ratio", "_age"]
        f = f.group_by([*KEYS, "_fund", "end_date"]).agg(
            common(value(k)).alias(k) for k in cols
        )
        # 每个基金恰在一个分区，若多个报告同日公布仅取最新报告期。
        f = f.filter(
            pl.col("end_date") == pl.col("end_date").max().over([*KEYS, "_fund"])
        )
        part = [pl.len().alias("_n")]
        for k in cols:
            part.extend(
                [
                    pl.col(k).sum().alias(k + "_sum"),
                    pl.col(k).count().alias(k + "_n"),
                    pl.col(k).max().alias(k + "_max"),
                ]
            )
        items.append(f.group_by(KEYS).agg(part))
    if not items:
        return None
    exprs = []
    for s in specs:
        if s.op == "fund_count":
            expr = pl.col("_n").sum()
        else:
            k = "_age" if s.op == "age" else s.columns[0]
            n = pl.col(k + "_n").sum()
            amount = pl.col(k + "_sum").sum()
            expr = {
                "sum": pl.when(n > 0).then(amount),
                "max": pl.col(k + "_max").max(),
                "mean": ratio(amount, n),
                "age": ratio(amount, n),
            }[s.op]
        exprs.append(scaled(expr, s))
    return pl.concat(items, how="vertical_relaxed").group_by(KEYS).agg(exprs)


def _fund_cutoff(period, delta):
    end = date.fromisoformat(period)
    if (
        end.month not in (3, 6, 9, 12)
        or end.day != calendar.monthrange(end.year, end.month)[1]
    ):
        raise ValueError("基金持仓期末不是季末")
    y, m = divmod(end.month + delta - 1, 12)
    year = end.year + y
    return date(year, m + 1, calendar.monthrange(year, m + 1)[1]).strftime("%Y%m%d")


def _fund_period(archive, w, g, specs):
    """只有截止日已见的公告参与。按基金最后一批整体替换，再选择股票。"""
    source = g.sources[0]
    cols = ["mkv", "amount", "stk_mkv_ratio", "stk_float_ratio"]
    result = []
    # 如果首个可见日是周一，周日才观测到的修订不能抹去周六月末的历史版本。
    history = replace(
        w,
        dates=w.calendar[
            w.calendar.searchsorted(w.before) : w.calendar.searchsorted(w.end, "right")
        ],
    )
    for rev, lower, upper in revisions(
        archive, source, history, lo=history.scoped(100)
    ):
        period = rev.partition
        raw = None
        for delta in (1, 3):
            if delta == 3 and period[4:] not in ("0630", "1231"):
                continue
            chosen = [s for s in specs if s.op.startswith(f"cut{delta}_")]
            if not chosen:
                continue
            cutoff = _fund_cutoff(period, delta)
            if not w.before <= cutoff < w.end:
                continue
            if (lower and lower > cutoff) or (upper and upper <= cutoff):
                continue
            if raw is None:
                # 快照在月末判断，不能因周末出现新版本而覆盖截面。
                raw = read_many([(rev, None, None)], FEEDS[source].columns.split(","))
                raw = raw.with_columns(
                    pl.col("ts_code").alias("_fund"),
                    day("ann_date").alias("ann_date"),
                    day("end_date").alias("end_date"),
                ).filter((pl.col("end_date") == period) & pl.col("_fund").is_not_null())
            f = raw.filter(
                pl.col("ann_date").is_between(pl.lit(period), pl.lit(cutoff))
            )
            f = f.filter(pl.col("ann_date") == pl.col("ann_date").max().over("_fund"))
            f = effective(f, w, pl.lit(cutoff), 1, ticker="symbol", identity=("_fund",))
            if not f.height:
                continue
            f = f.group_by([*KEYS, "_fund"]).agg(
                *(common(value(k)).alias(k) for k in cols),
                pl.any_horizontal(
                    value(k).drop_nulls().n_unique() > 1 for k in cols
                ).alias("_conflict"),
                elapsed(day("ann_date"), day("end_date")).max().alias("_age"),
            )
            price = pl.col("mkv")
            weight = pl.col("stk_mkv_ratio")
            positive = price.filter(price > 0)
            calculations = {
                "funds": pl.len(),
                "value": total(price),
                "shares": total(pl.col("amount")),
                "float_ratio": total(pl.col("stk_float_ratio")),
                "mean_weight": weight.mean(),
                "max_weight": weight.max(),
                "largest": price.max(),
                "top_share": ratio(positive.max(), positive.sum()),
                "hhi": ratio(positive.pow(2).sum(), positive.sum().pow(2)),
                "age": pl.col("_age").mean(),
                "conflicts": pl.col("_conflict").sum(),
            }
            result.append(
                f.group_by(KEYS).agg(
                    scaled(calculations[s.op.split("_", 1)[1]], s) for s in chosen
                )
            )
    if not result:
        return None
    out = pl.concat(result, how="diagonal_relaxed")
    for s in specs:
        if s.name not in out.columns:
            out = out.with_columns(pl.lit(None, dtype=pl.Float64).alias(s.name))
    return out


def events(archive, w, g, specs):
    if g.process == "fund_period":
        return _fund_period(archive, w, g, specs)
    if g.process == "business":
        return _segments(archive, w, g, specs)
    if g.process == "fund":
        return _funds(archive, w, g, specs)
    f = _read_events(archive, w, g)
    if f is None or not f.height:
        return None
    if g.process == "forecast":
        return _expectations(f, specs)
    return f.group_by(KEYS).agg(scaled(_event_calc(s), s) for s in specs)
