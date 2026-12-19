"""股票目录和相邻数据页的列差集。只登记文档元数据，不保存原始响应。"""

import csv
import io
from collections import defaultdict

import polars as pl

# 2026-12-13 复核。剔除目录标题，保留 SDK 说明页和旧接口，避免拿接口数量代替覆盖率。
STOCK = frozenset(
    map(
        int,
        (
            "25 329 26 397 423 398 100 112 193 194 375 123 262 27 372 370 374 457 144 145 146 336 365 28 32 109 183 214 48 255 33 36 44 45 46 "
            "103 79 80 81 162 451 452 453 61 62 110 111 124 160 161 164 165 166 175 494 292 293 294 296 328 353 354 364 399 275 267 58 59 326 332 "
            "331 333 334 539 540 541 170 348 349 371 343 344 345 106 107 355 298 356 357 259 260 261 362 363 382 369 311 312 320 321 376 377 378 347 351"
        ).split(),
    )
)
EXCEPTIONS = {
    109: (
        "pro_bar",
        "SDK 组合",
        "通用行情为客户端组合入口，单列底层行情、复权及技术指标，未另计接口",
    ),
    146: (
        "pro_bar",
        "SDK 组合",
        "复权行情为客户端组合结果。行情、复权因子和对照价分别列出",
    ),
    165: ("stk_account_old", "接口不可用", "请求返回 40101，不把新开户序列向前拼接"),
}
# 文档编号 -> 采集接口、核对口径的列数、未请求的原列名。少数旧页面以镜像或实际返回核对。
REVIEWED = {
    19: ("fund_basic", 25, "name"),
    25: ("stock_basic", 17, "act_name cnspell curr_type enname fullname"),
    26: ("trade_cal", 4, ""),
    27: ("daily", 13, ""),
    28: ("adj_factor", 3, ""),
    32: ("daily_basic", 19, ""),
    33: ("income_vip", 94, ""),
    36: ("balancesheet_vip", 158, ""),
    44: ("cashflow_vip", 97, ""),
    45: ("forecast_vip", 12, ""),
    46: ("express_vip", 32, ""),
    47: ("moneyflow_hsgt", 7, ""),
    48: ("hsgt_top10", 11, "name"),
    58: ("margin", 9, ""),
    59: ("margin_detail", 11, "name"),
    61: ("top10_holders", 9, ""),
    62: ("top10_floatholders", 9, ""),
    79: ("fina_indicator_vip", 167, ""),
    80: ("fina_audit", 7, ""),
    81: ("fina_mainbz_vip", 9, ""),
    96: ("index_weight", 4, ""),
    100: ("namechange", 6, ""),
    103: ("dividend", 16, ""),
    106: ("top_list", 15, "name"),
    107: ("top_inst", 10, ""),
    110: ("pledge_stat", 7, ""),
    111: ("pledge_detail", 14, ""),
    112: (
        "stock_company",
        18,
        "chairman com_id com_name email manager office secretary website",
    ),
    121: ("fund_portfolio", 8, ""),
    123: ("new_share", 12, "name"),
    124: ("repurchase", 9, ""),
    127: ("fund_daily", 11, ""),
    128: ("index_dailybasic", 12, ""),
    144: ("weekly", 11, ""),
    145: ("monthly", 11, ""),
    160: ("share_float", 7, ""),
    161: ("block_trade", 7, ""),
    162: ("disclosure_date", 6, ""),
    164: ("stk_account", 5, ""),
    166: ("stk_holdernumber", 4, ""),
    170: ("moneyflow", 20, ""),
    175: ("stk_holdertrade", 14, ""),
    176: ("anns_d", 6, "name url"),
    182: ("index_member", 7, "con_name index_name"),
    183: ("stk_limit", 7, "asset_type exchange"),
    185: (
        "cb_basic",
        38,
        "bond_full_name bond_short_name cb_code exchange stk_short_name",
    ),
    186: ("cb_issue", 35, "onl_code onl_name shd_ration_code shd_ration_name"),
    187: ("cb_daily", 15, ""),
    188: ("hk_hold", 7, "code name"),
    193: ("stk_managers", 12, "birthday gender name national"),
    194: ("stk_rewards", 7, "name"),
    199: ("fund_adj", 3, ""),
    207: ("fund_share", 3, ""),
    214: ("suspend_d", 4, ""),
    215: ("daily_info", 14, "exchange ts_name"),
    246: ("cb_price_chg", 7, "bond_short_name"),
    247: ("cb_share", 15, "bond_short_name"),
    255: ("bak_daily", 31, "area industry name"),
    259: ("ths_index", 6, "name"),
    260: ("ths_daily", 14, ""),
    261: ("ths_member", 7, "con_name"),
    262: ("bak_basic", 24, ""),
    267: ("broker_recommend", 4, "name"),
    268: ("sz_daily_info", 9, ""),
    269: ("cb_call", 11, ""),
    275: ("stk_surv", 10, ""),
    292: ("report_rc", 23, "name"),
    293: ("cyq_perf", 11, ""),
    294: ("cyq_chips", 4, ""),
    296: ("stk_factor", 35, ""),
    298: ("limit_list_d", 18, "industry name"),
    305: ("cb_rate", 5, ""),
    308: ("ci_daily", 11, ""),
    311: ("hm_list", 3, ""),
    312: ("hm_detail", 9, "ts_name"),
    320: ("ths_hot", 11, "ts_name"),
    321: ("dc_hot", 8, "ts_name"),
    326: ("margin_secs", 4, ""),
    327: ("sw_daily", 15, "name"),
    328: ("stk_factor_pro", 261, ""),
    329: ("stk_premarket", 7, ""),
    331: ("slb_len", 6, ""),
    332: ("slb_sec", 7, "name"),
    333: ("slb_sec_detail", 6, "name"),
    334: ("slb_len_mm", 7, "name"),
    335: ("index_member_all", 11, ""),
    336: ("stk_weekly_monthly", 13, ""),
    343: ("moneyflow_ind_ths", 12, "industry"),
    344: ("moneyflow_ind_dc", 18, "name"),
    345: ("moneyflow_mkt_dc", 15, ""),
    347: ("kpl_list", 24, "name"),
    348: ("moneyflow_ths", 13, "name"),
    349: ("moneyflow_dc", 15, "name"),
    351: ("kpl_concept_cons", 7, "con_name name"),
    353: ("stk_auction_o", 9, ""),
    354: ("stk_auction_c", 9, ""),
    355: ("limit_list_ths", 24, "name"),
    356: ("limit_step", 4, "name"),
    357: ("limit_cpt_list", 9, "name"),
    362: ("dc_index", 13, "leading name"),
    363: ("dc_member", 4, "name"),
    364: ("stk_nineturn", 13, ""),
    365: ("stk_week_month_adj", 21, ""),
    366: ("irm_qa_sh", 6, "name"),
    367: ("irm_qa_sz", 7, "industry name"),
    369: ("stk_auction", 9, ""),
    370: ("stk_mins", 8, ""),
    371: ("moneyflow_cnt_ths", 12, "name"),
    372: ("rt_k", 15, "name"),
    373: ("ci_index_member", 11, "l1_name l2_name l3_name name"),
    374: ("rt_min", 8, ""),
    375: ("bse_mapping", 4, "name"),
    376: ("tdx_index", 9, "name"),
    377: ("tdx_member", 4, "con_name"),
    378: ("tdx_daily", 38, ""),
    382: ("dc_daily", 13, ""),
    392: (
        "cb_factor_pro",
        89,
        "amount change close high low open pct_change pre_close vol",
    ),
    397: ("stock_st", 5, ""),
    398: ("stock_hsgt", 5, "name type_name"),
    399: ("stk_ah_comparison", 11, "hk_name name"),
    408: ("etf_share_size", 8, "etf_name exchange"),
    415: ("research_report", 10, "ind_name name url"),
    423: ("st", 7, "name"),
    451: ("stk_shock", 6, "name"),
    452: ("stk_high_shock", 6, "name"),
    453: ("stk_alert", 5, "name"),
    457: ("rt_min_daily", 9, ""),
    458: ("cb_rating", 8, ""),
    459: ("top10_cb_holders", 6, ""),
    471: ("etf_sh_cons", 10, "con_name"),
    472: ("etf_sz_cons", 11, "con_name"),
    486: ("factor_list", 4, ""),
    490: ("factor_value", 4, ""),
    491: ("etf_limit", 7, "asset_type exchange"),
    493: ("etf_auction", 7, ""),
    494: ("stk_seasoned", 69, ""),
    518: ("ci_index_weight_d", 5, ""),
    535: ("etf_bs_sh_detail", 16, "comp_name etf_name"),
    536: ("etf_bs_sz_detail", 15, "comp_name etf_name"),
    539: ("margin_mkt_d", 19, ""),
    540: ("margin_mkt_m", 19, ""),
    541: ("margin_coll", 10, "name seq_no"),
}
ADDED = {45: "update_flag", 46: "update_flag", 321: "hot", 374: "freq"}
NOTES = {
    19: "剔除基金名称。基金费率等只保存当前值",
    25: "名称、拼音、币种及实际控制人姓名不作为可回测数值",
    47: "旧版字段对照，参考券商镜像",
    112: "联系信息、姓名、名称和企业标识不发布",
    182: "旧版行业成员字段对照，参考券商镜像",
    188: "旧页面不可用。按接口实际返回核对，历史覆盖有中断",
    193: "姓名、出生日期、性别和国籍不导出",
    392: "九个债券行情列与 cb_daily 同类，采用后者，涨跌幅列名为 pct_chg",
    541: "名称及行号不作连续数值",
}


def scope(mapping, sources):
    """以文档页为单位核对请求列数和差集，防止静默增减。不能从这里推断实际非空。"""
    by_api = defaultdict(list)
    for row in csv.DictReader(io.StringIO(mapping.lstrip("\ufeff"))):
        by_api[row["接口"]].append(row)
    flags = defaultdict(set)
    for src in sources:
        if src["标记"]:
            flags[src["接口"]].add(src["标记"])
    if set(by_api) != {a for a, _, _ in REVIEWED.values()}:
        raise ValueError("接口范围有变，请重新核对股票目录")
    if set(EXCEPTIONS) & REVIEWED.keys() or STOCK - EXCEPTIONS.keys() - REVIEWED.keys():
        raise ValueError("存在重复或未核查的股票数据页")
    rows = []
    for doc in sorted(REVIEWED.keys() | EXCEPTIONS.keys()):
        url = f"https://tushare.pro/document/2?doc_id={doc}"
        if doc in EXCEPTIONS:
            api, state, note = EXCEPTIONS[doc]
            n, missing, extra, items = None, "", "", []
        else:
            api, n, missing = REVIEWED[doc]
            extra = ADDED.get(doc, "")
            state = "已登记"
            note = NOTES.get(doc, "名称、文字或分类标识未单独导出" if missing else "")
            items = by_api[api]
            cols = {r["原列"] for r in items}
            skipped = set(missing.split())
            additional = set(extra.split())
            refs = {r["参考"] for r in items}
            if (
                len(cols) != len(items)
                or skipped & cols
                or not additional <= cols
                or len(cols | skipped) != n + len(additional)
                or len(refs) != 1
                or not next(iter(refs)).endswith(f"doc_id={doc}")
            ):
                raise ValueError(f"{api} 接口列或参考页有变，请复核列差集")
            url = next(iter(refs))
        rows.append(
            {
                "目录": "股票" if doc in STOCK else "关联接口",
                "文档编号": doc,
                "接口": api,
                "状态": state,
                "核对列数": n,
                "已登记列数": len(items),
                "关联个股输入列数": sum(int(r["关联个股字段数"]) > 0 for r in items),
                "未请求列数": len(missing.split()),
                "未请求列": missing,
                "补充列": extra,
                "说明": note,
                "分区标记": " / ".join(sorted(flags[api])),
                "参考": url,
            }
        )
    return pl.DataFrame(rows, infer_schema_length=None).write_csv(include_bom=True)
