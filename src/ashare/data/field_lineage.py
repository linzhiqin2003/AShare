"""按接口和原列去重的去向清单。发布数值、计算键、市场序列和核对列分别计数。"""

from collections import Counter, defaultdict

import polars as pl

from .catalog import DATASETS, FIELDS
from .equity_fields import EQUITY_FIELDS, GROUPS
from .equity_minute_terms import GRIDS
from .equity_sources import FEEDS, MARKET_CONTEXT
from .field_context import TERMS
from .field_sources import BASE_DOCS, USABLE, reference, source_name
from .moneyflow import FLOW_DIFF, FLOW_HELP, FLOW_RAW, MAIN, TOTALS
from .pit_fields import ALL_PIT, ALL_SPECS, RATIOS

# 只登记直接输入和可复查的计算依赖。后复权、比率、衍生字段不重复充当原始列。
BASE_INPUTS = {
    "daily": {
        "amount": "vwap",
        "vol": "vwap tradable",
        "close": "has_quote tradable can_buy_open can_sell_open action_source split cash_dividend",
        "open": "can_buy_open can_sell_open",
        "high": "can_buy_open can_sell_open",
        "low": "can_buy_open can_sell_open",
    },
    "stock_basic": {
        "list_date": "is_listed listing_age",
        "delist_date": "delist is_listed",
    },
    "stock_st": {"ts_code": "is_st"},
    "trade_cal": {"cal_date": "listing_age delist", "is_open": "listing_age delist"},
    "suspend_d": dict.fromkeys(
        ("ts_code", "suspend_type", "suspend_timing"),
        "is_suspended can_buy_open can_sell_open",
    ),
    "stk_limit": {"up_limit": "can_buy_open", "down_limit": "can_sell_open"},
    "adj_factor": {"adj_factor": "split cash_dividend action_source"},
    "index_member": dict.fromkeys(
        ("index_code", "con_code", "in_date", "out_date"), "industry industry_source"
    ),
    "index_member_all": {
        "l1_code": "industry industry_source",
        "in_date": "industry industry_source",
        "out_date": "industry industry_source",
    },
    "dividend": dict.fromkeys(
        ("stk_div", "cash_div_tax", "ex_date", "div_proc", "imp_ann_date", "ann_date"),
        "split cash_dividend action_source",
    ),
    "index_weight": {
        "weight": " ".join(n for n in FIELDS if n.startswith("weight_")),
        **dict.fromkeys(
            ("index_code", "con_code", "trade_date"),
            " ".join(n for n in FIELDS if n.startswith(("member_", "weight_"))),
        ),
    },
}
BASE_ORIGINS = defaultdict(list)
for _source, _items in BASE_INPUTS.items():
    for _column, _fields in _items.items():
        for _field in _fields.split():
            BASE_ORIGINS[_field].append((_source, _column))
DUPLICATES = {
    "stk_nineturn": {"open", "high", "low", "close", "amount", "vol"},
    "daily_basic": {"close"},
    "stk_factor_pro": {"vol", "adj_factor", "turnover_rate_f", "volume_ratio"},
    "moneyflow_ind_dc": {"close", "pct_change"},
}
NOTES = {
    ("stk_managers", "resume"): "管理层履历只留私有档案，个人信息不作信号",
    ("stock_basic", "industry"): "当前行业不能用于历史回填，采用有区间的成分表",
    ("stock_basic", "area"): "现时地区不能回填，历史统计使用当日快照",
    ("bak_basic", "list_date"): "上市日由基础证券主表维护",
    ("stock_st", "type_name"): "类型文字与分类代码重叠",
    ("stock_basic", "list_status"): "当前状态仅用于证券范围，历史按上市和退市区间",
    ("factor_list", "factor_desc"): "用于核对成品因子名称，不传出供应商原文",
}
SOURCE_KEYS = set(
    "ts_code con_code stk_code sub_code hk_code exchange symbol index_code trade_market market_type market data_type freq asset_type status list_status exchange_id o_code n_code".split()
)
META = set(
    "update_flag report_type end_type comp_type is_new is_release factor_name factor_type bz_code curr_type category content_type limit_type type type_name".split()
)
TEXT = set("name ts_name l1_name l2_name l3_name lead_stock".split())
CONTROL = set(
    "ann_date f_ann_date end_date trade_date trade_time month date pretrade_date cal_date is_open".split()
)
STOCK = "进入个股字段"
MARKET = "独立市场序列"
SNAPSHOT = "仅现况核对"


def declared_columns():
    """按实际请求口径收集每个接口原列对应的分区源。"""
    registry = defaultdict(set)
    for name in sorted(USABLE | BASE_DOCS.keys()):
        source = FEEDS.get(name) or DATASETS[name]
        api = source.api
        cols = source.columns.split(",")
        if not source.columns:
            # 老档案用默认响应；同时保留早期实测存在、当前显式列不含的更新标签。
            cols = (
                FEEDS[name.split("_")[0] + "_wide"].columns.split(",")
                if name.startswith(("income", "balancesheet", "cashflow"))
                else FEEDS[name + "_wide"].columns.split(",")
            )
            if name in ("express", "forecast"):
                cols.append("update_flag")
        for col in cols:
            if col:
                registry[api, col].add(name)
    return registry


def _uses():
    links = defaultdict(set)
    for k, s in FIELDS.items():
        if s.raw:
            links[source_name(s.dataset), s.raw].add(k)
    for src, items in BASE_INPUTS.items():
        for col, fields in items.items():
            links[source_name(src), col].update(fields.split())
    for name, (col, _) in FLOW_RAW.items():
        links["moneyflow", col].add(name)
    for name, pair in FLOW_DIFF.items():
        for leaf in pair:
            raw = links["moneyflow", FLOW_RAW[leaf][0]]
            raw.add(name)
            if name in MAIN:
                raw.add("mf_net_main_amount")
    for side in TOTALS.values():
        for leaf in side:
            links["moneyflow", FLOW_RAW[leaf][0]].add("mf_reconciled")
    links["daily", "amount"].add("mf_reconciled")
    for name, spec in ALL_SPECS.items():
        links[source_name(spec.source), spec.column].add(name)
    for name, deps in RATIOS.items():
        for field in deps[:3]:
            if field:
                spec = ALL_SPECS[field]
                links[source_name(spec.source), spec.column].add(name)
    for name, spec in EQUITY_FIELDS.items():
        for c in spec.columns:
            links[source_name(spec.source), c].add(name)
        group = GROUPS[spec.group]
        primary = source_name(group.sources[0])
        if group.process == "leader":
            # 上榜股票由当日名称唯一匹配。板块行情、资金与命中次数均依赖这次匹配。
            column = (
                "buy_sm_amount_stock" if spec.group == "dc_flow_lead" else "lead_stock"
            )
            links[primary, column].add(name)
            links["bak_basic", "name"].add(name)
            if spec.op == "leader_matched":
                links["daily", "close"].add(name)
        if group.process == "profile":
            for column in ("area", "industry"):
                if name.startswith(f"bak_{column}_"):
                    links["bak_basic", column].add(name)
            links["daily", "vol"].add(name)
        if group.process == "industry":
            for column in ("in_date", "out_date"):
                links[primary, column].add(name)
            for level in (1, 2, 3):
                if spec.op.startswith(f"industry_{level}_"):
                    links[primary, f"l{level}_code"].add(name)
        if group.process == "member":
            for column in ("ts_code", "con_code"):
                links[primary, column].add(name)
        if spec.group == "pledge_release":
            links[primary, "is_release"].add(name)
        if spec.group in (
            "dividend_full",
            "dividend_basis",
            "dividend_draft",
            "dividend_preview",
        ):
            for col in ("div_proc", "ann_date", "end_date"):
                links[primary, col].add(name)
            if spec.group in ("dividend_full", "dividend_basis"):
                links[primary, "imp_ann_date"].add(name)
            if spec.group == "dividend_basis":
                links[primary, "base_date"].add(name)
        if spec.group in ("tdx_themes", "dc_themes"):
            stem = spec.group.split("_")[0]
            if spec.op.startswith(("return_", "slice_", "class_")):
                links[stem + "_index", "idx_type"].add(name)
            if spec.op.startswith("ref_"):
                links[stem + "_index", spec.columns[0]].add(name)
            for c in ("ts_code", "con_code", "trade_date"):
                links[stem + "_member", c].add(name)
        if spec.group.startswith("business_"):
            for c in (
                "bz_code",
                "bz_item",
                "curr_type",
                "ts_code",
                "end_date",
                "bz_sales",
                "bz_profit",
                "bz_cost",
            ):
                links[source_name(spec.source), c].add(name)
            for c in ("ts_code", "end_date", "ann_date", "f_ann_date", "report_type"):
                links[source_name("income_wide"), c].add(name)
            if spec.op in ("segment_sales_gap", "segment_reconciled"):
                links[source_name("income_wide"), "revenue"].add(name)
        if spec.group == "top_inst":
            for c in ("reason", "exalter", "side", "buy", "sell", "net_buy"):
                links["top_inst", c].add(name)
    for grid in GRIDS.values():
        for suffix in grid.checkpoints:
            for col in ("amount", "vol", "close"):
                links["daily", col].add(grid.prefix + col + "_gap" + suffix)
            for col in ("amount", "vol"):
                links["daily", col].update(
                    grid.prefix + check + suffix for check in ("volume_ok", "valid")
                )
    links["stk_mins", "trade_time"].update(
        n for n, s in EQUITY_FIELDS.items() if s.source in GRIDS
    )
    return links


def _treatment(api, col, targets):
    if targets:
        if api == "bak_basic" and col in ("industry", "area"):
            return (
                STOCK,
                "用归属日快照分组，只纳入当日有成交量的股票，不使用当前分类回填",
            )
        if api == "pledge_detail" and col == "is_release":
            return STOCK, "筛选解押记录，还需核对实际解押、公告、质押起始日期和可见时点"
        if api == "factor_value":
            return (
                STOCK,
                "长表按目录名称透视，名称和值共同映射。成品因子不计作财报原始科目",
            )
        if col in SOURCE_KEYS or col in TEXT or col == "buy_sm_amount_stock":
            return STOCK, "仅参与去重、计数、匹配或分组，不输出人员或机构标识"
        return STOCK, "投影或汇总，详见各字段的口径、单位及时间限制"
    if (
        api in ("stk_weekly_monthly", "stk_week_month_adj")
        or api in ("stk_factor", "stk_factor_pro")
        and "qfq" in col
    ):
        return (
            "仅行情核查",
            "前复权基准会变化或计算截至日晚于交易日，禁止提前用于历史回测",
        )
    if api in ("stk_factor", "stk_factor_pro") and col not in SOURCE_KEYS | CONTROL:
        return "其他接口已覆盖", "与主行情或估值同义，仅在行情核查表保留本接口口径"
    if api in MARKET_CONTEXT and col in TERMS[api]:
        return MARKET, "按时间或市场分组，保留修订和可用日，不平铺到个股"
    if (api, col) in NOTES:
        return "不单独构造", NOTES[api, col]
    if api in ("rt_k", "rt_min", "rt_min_daily"):
        return (
            SNAPSHOT,
            "实时快照保留行情标记时刻，按面板末日证券范围查询，不能按当前记录倒推历史",
        )
    if api == "fund_basic" and col != "ts_code":
        return (
            SNAPSHOT,
            "基金档案按代码保留当前口径，机构与基准只统计覆盖或规模，不能用于历史持仓回填",
        )
    if api in ("cb_basic", "cb_issue") and col in (
        "maturity_put_price",
        "guarantor",
        "rating_comp",
        "lead_underwriter",
    ):
        return SNAPSHOT, "旧版到期价格与新字段对照，担保及机构信息仅计数或标注可用性"
    if api == "hm_list":
        return (
            SNAPSHOT,
            "当前名录按名称与交易明细匹配，仅保留去重计数及描述覆盖，不传出原文和席位名称",
        )
    if api == "cb_basic" and col in (
        "remain_size",
        "conv_price",
        "newest_rating",
        "conv_stop_date",
        "delist_date",
        "maturity_date",
        "conv_start_date",
        "conv_end_date",
        "value_date",
    ):
        return SNAPSHOT, "转债当前状态，未提供可复查的完整历史版本"
    if api in {"stock_company", "ths_index", "ths_member", "bse_mapping"} or (
        api == "stock_basic" and col in ("act_ent_type", "is_hs")
    ):
        return SNAPSHOT, "按采集日核查，不能回填历史"
    if col in DUPLICATES.get(api, set()):
        return "其他接口已覆盖", "同义数量或价格，选取主行情或相应板块表"
    if col in CONTROL or col.endswith(("_date", "_dt", "_time")):
        return "时点键", "归属、公告、交易日历或有效期依赖，不把日期整数当数值"
    if col in SOURCE_KEYS:
        return "关联键", "筛选市场和证券范围、去重或匹配，不把标识当连续变量"
    if col in META:
        return "版本或分类", "用于筛选或核对版本、分类、币种与统计口径"
    if col in TEXT:
        return "名称或说明", "按代码归并或匹配名称，文字不直接用作数值"
    raise ValueError(f"未标明列去向 {api}.{col}")


def lineage():
    registry = declared_columns()
    linked = _uses()
    registered = set(FIELDS) | set(ALL_PIT) | set(FLOW_HELP) | set(EQUITY_FIELDS)
    matched = set().union(*linked.values())
    if matched != registered:
        raise ValueError(f"原列映射与个股字段登记不符 {sorted(matched ^ registered)}")
    unknown = set(linked) - registry.keys()
    if unknown:
        raise ValueError(f"研究字段引用未声明列 {sorted(unknown)}")
    rows = []
    financial = {(source_name(s.source), s.column) for s in ALL_SPECS.values()}
    for (api, col), names in sorted(registry.items()):
        fields = sorted(linked.get((api, col), ()))
        treatment, note = _treatment(api, col, fields)
        rows.append(
            {
                "接口": api,
                "原列": col,
                "去向": treatment,
                "关联个股字段数": len(fields),
                "财报原始数值": int((api, col) in financial),
                "关联字段": " ".join(fields),
                "说明": note,
                "分区源": " ".join(sorted(names)),
                "参考": reference(min(names)),
            }
        )
    categories = Counter(r["去向"] for r in rows)
    counts = {
        "apis": len({r["接口"] for r in rows}),
        "columns": len(rows),
        "stock_inputs": categories[STOCK],
        "financial_numeric": len(financial),
        "market_series": categories[MARKET],
        "destinations": dict(categories),
    }
    return counts, pl.DataFrame(rows).write_csv(include_bom=True)
