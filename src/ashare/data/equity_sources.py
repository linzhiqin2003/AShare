"""A 股可选扩展源。目录与行情日更分离，所有请求列显式固定。"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Feed:
    api: str
    doc: int
    start: str
    partition: str
    date: str
    limit: int
    columns: str
    params: dict = field(default_factory=dict)
    stop: str | None = None
    unique: bool = False


FEEDS: dict[str, Feed] = {}


def _add(
    api,
    doc,
    start,
    partition,
    date,
    limit,
    columns,
    *,
    name=None,
    params=None,
    stop=None,
    unique=False,
):
    key = name or api
    if key in FEEDS:
        raise ValueError(f"扩展源重复 {key}")
    FEEDS[key] = Feed(
        api,
        doc,
        start,
        partition,
        date,
        limit,
        ",".join(columns.split()),
        params or {},
        stop,
        unique,
    )


# 利润表
INCOME_COLUMNS = (
    "ts_code ann_date f_ann_date end_date report_type comp_type end_type basic_eps "
    "diluted_eps total_revenue revenue int_income prem_earned comm_income "
    "n_commis_income n_oth_income n_oth_b_income prem_income out_prem une_prem_reser "
    "reins_income n_sec_tb_income n_sec_uw_income n_asset_mg_income oth_b_income "
    "fv_value_chg_gain invest_income ass_invest_income forex_gain total_cogs oper_cost "
    "int_exp comm_exp biz_tax_surchg sell_exp admin_exp fin_exp assets_impair_loss "
    "prem_refund compens_payout reser_insur_liab div_payt reins_exp oper_exp "
    "compens_payout_refu insur_reser_refu reins_cost_refund other_bus_cost "
    "operate_profit non_oper_income non_oper_exp nca_disploss total_profit income_tax "
    "n_income n_income_attr_p minority_gain oth_compr_income t_compr_income "
    "compr_inc_attr_p compr_inc_attr_m_s ebit ebitda insurance_exp undist_profit "
    "distable_profit rd_exp fin_exp_int_exp fin_exp_int_inc transfer_surplus_rese "
    "transfer_housing_imprest transfer_oth adj_lossgain withdra_legal_surplus "
    "withdra_legal_pubfund withdra_biz_devfund withdra_rese_fund withdra_oth_ersu "
    "workers_welfare distr_profit_shrhder prfshare_payable_dvd comshare_payable_dvd "
    "capit_comstock_div net_after_nr_lp_correct credit_impa_loss "
    "net_expo_hedging_benefits oth_impair_loss_assets total_opcost amodcost_fin_assets "
    "oth_income asset_disp_income continued_net_profit end_net_profit update_flag"
)
# 资产负债表
BALANCESHEET_COLUMNS = (
    "ts_code ann_date f_ann_date end_date report_type comp_type end_type total_share "
    "cap_rese undistr_porfit surplus_rese special_rese money_cap trad_asset "
    "notes_receiv accounts_receiv oth_receiv prepayment div_receiv int_receiv "
    "inventories amor_exp nca_within_1y sett_rsrv loanto_oth_bank_fi premium_receiv "
    "reinsur_receiv reinsur_res_receiv pur_resale_fa oth_cur_assets total_cur_assets "
    "fa_avail_for_sale htm_invest lt_eqt_invest invest_real_estate time_deposits "
    "oth_assets lt_rec fix_assets cip const_materials fixed_assets_disp "
    "produc_bio_assets oil_and_gas_assets intan_assets r_and_d goodwill lt_amor_exp "
    "defer_tax_assets decr_in_disbur oth_nca total_nca cash_reser_cb depos_in_oth_bfi "
    "prec_metals deriv_assets rr_reins_une_prem rr_reins_outstd_cla rr_reins_lins_liab "
    "rr_reins_lthins_liab refund_depos ph_pledge_loans refund_cap_depos "
    "indep_acct_assets client_depos client_prov transac_seat_fee invest_as_receiv "
    "total_assets lt_borr st_borr cb_borr depos_ib_deposits loan_oth_bank trading_fl "
    "notes_payable acct_payable adv_receipts sold_for_repur_fa comm_payable "
    "payroll_payable taxes_payable int_payable div_payable oth_payable acc_exp "
    "deferred_inc st_bonds_payable payable_to_reinsurer rsrv_insur_cont "
    "acting_trading_sec acting_uw_sec non_cur_liab_due_1y oth_cur_liab total_cur_liab "
    "bond_payable lt_payable specific_payables estimated_liab defer_tax_liab "
    "defer_inc_non_cur_liab oth_ncl total_ncl depos_oth_bfi deriv_liab depos "
    "agency_bus_liab oth_liab prem_receiv_adva depos_received ph_invest reser_une_prem "
    "reser_outstd_claims reser_lins_liab reser_lthins_liab indept_acc_liab pledge_borr "
    "indem_payable policy_div_payable total_liab treasury_share ordin_risk_reser "
    "forex_differ invest_loss_unconf minority_int total_hldr_eqy_exc_min_int "
    "total_hldr_eqy_inc_min_int total_liab_hldr_eqy lt_payroll_payable oth_comp_income "
    "oth_eqt_tools oth_eqt_tools_p_shr lending_funds acc_receivable st_fin_payable "
    "payables hfs_assets hfs_sales cost_fin_assets fair_value_fin_assets cip_total "
    "oth_pay_total long_pay_total debt_invest oth_debt_invest oth_eq_invest "
    "oth_illiq_fin_assets oth_eq_ppbond receiv_financing use_right_assets lease_liab "
    "contract_assets contract_liab accounts_receiv_bill accounts_pay oth_rcv_total "
    "fix_assets_total update_flag"
)
# 现金流量表
CASHFLOW_COLUMNS = (
    "ts_code ann_date f_ann_date end_date comp_type report_type end_type net_profit "
    "finan_exp c_fr_sale_sg recp_tax_rends n_depos_incr_fi n_incr_loans_cb "
    "n_inc_borr_oth_fi prem_fr_orig_contr n_incr_insured_dep n_reinsur_prem "
    "n_incr_disp_tfa ifc_cash_incr n_incr_disp_faas n_incr_loans_oth_bank "
    "n_cap_incr_repur c_fr_oth_operate_a c_inf_fr_operate_a c_paid_goods_s "
    "c_paid_to_for_empl c_paid_for_taxes n_incr_clt_loan_adv n_incr_dep_cbob "
    "c_pay_claims_orig_inco pay_handling_chrg pay_comm_insur_plcy oth_cash_pay_oper_act "
    "st_cash_out_act n_cashflow_act oth_recp_ral_inv_act c_disp_withdrwl_invest "
    "c_recp_return_invest n_recp_disp_fiolta n_recp_disp_sobu stot_inflows_inv_act "
    "c_pay_acq_const_fiolta c_paid_invest n_disp_subs_oth_biz oth_pay_ral_inv_act "
    "n_incr_pledge_loan stot_out_inv_act n_cashflow_inv_act c_recp_borrow "
    "proc_issue_bonds oth_cash_recp_ral_fnc_act stot_cash_in_fnc_act free_cashflow "
    "c_prepay_amt_borr c_pay_dist_dpcp_int_exp incl_dvd_profit_paid_sc_ms "
    "oth_cashpay_ral_fnc_act stot_cashout_fnc_act n_cash_flows_fnc_act eff_fx_flu_cash "
    "n_incr_cash_cash_equ c_cash_equ_beg_period c_cash_equ_end_period "
    "c_recp_cap_contrib incl_cash_rec_saims uncon_invest_loss prov_depr_assets "
    "depr_fa_coga_dpba amort_intang_assets lt_amort_deferred_exp decr_deferred_exp "
    "incr_acc_exp loss_disp_fiolta loss_scr_fa loss_fv_chg invest_loss "
    "decr_def_inc_tax_assets incr_def_inc_tax_liab decr_inventories decr_oper_payable "
    "incr_oper_payable others im_net_cashflow_oper_act conv_debt_into_cap "
    "conv_copbonds_due_within_1y fa_fnc_leases im_n_incr_cash_equ net_dism_capital_add "
    "net_cash_rece_sec credit_impa_loss use_right_asset_dep oth_loss_asset end_bal_cash "
    "beg_bal_cash end_bal_cash_equ beg_bal_cash_equ update_flag"
)
# 财务指标数据
FINA_INDICATOR_COLUMNS = (
    "ts_code ann_date end_date eps dt_eps total_revenue_ps revenue_ps capital_rese_ps "
    "surplus_rese_ps undist_profit_ps extra_item profit_dedt gross_margin current_ratio "
    "quick_ratio cash_ratio invturn_days arturn_days inv_turn ar_turn ca_turn fa_turn "
    "assets_turn op_income valuechange_income interst_income daa ebit ebitda fcff fcfe "
    "current_exint noncurrent_exint interestdebt netdebt tangible_asset working_capital "
    "networking_capital invest_capital retained_earnings diluted2_eps bps ocfps "
    "retainedps cfps ebit_ps fcff_ps fcfe_ps netprofit_margin grossprofit_margin "
    "cogs_of_sales expense_of_sales profit_to_gr saleexp_to_gr adminexp_of_gr "
    "finaexp_of_gr impai_ttm gc_of_gr op_of_gr ebit_of_gr roe roe_waa roe_dt roa npta "
    "roic roe_yearly roa2_yearly roe_avg opincome_of_ebt investincome_of_ebt "
    "n_op_profit_of_ebt tax_to_ebt dtprofit_to_profit salescash_to_or ocf_to_or "
    "ocf_to_opincome capitalized_to_da debt_to_assets assets_to_eqt dp_assets_to_eqt "
    "ca_to_assets nca_to_assets tbassets_to_totalassets int_to_talcap eqt_to_talcapital "
    "currentdebt_to_debt longdeb_to_debt ocf_to_shortdebt debt_to_eqt eqt_to_debt "
    "eqt_to_interestdebt tangibleasset_to_debt tangasset_to_intdebt "
    "tangibleasset_to_netdebt ocf_to_debt ocf_to_interestdebt ocf_to_netdebt "
    "ebit_to_interest longdebt_to_workingcapital ebitda_to_debt turn_days roa_yearly "
    "roa_dp fixed_assets profit_prefin_exp non_op_profit op_to_ebt nop_to_ebt "
    "ocf_to_profit cash_to_liqdebt cash_to_liqdebt_withinterest op_to_liqdebt "
    "op_to_debt roic_yearly total_fa_trun profit_to_op q_opincome q_investincome "
    "q_dtprofit q_eps q_netprofit_margin q_gsprofit_margin q_exp_to_sales "
    "q_profit_to_gr q_saleexp_to_gr q_adminexp_to_gr q_finaexp_to_gr q_impair_to_gr_ttm "
    "q_gc_to_gr q_op_to_gr q_roe q_dt_roe q_npta q_opincome_to_ebt "
    "q_investincome_to_ebt q_dtprofit_to_profit q_salescash_to_or q_ocf_to_sales "
    "q_ocf_to_or basic_eps_yoy dt_eps_yoy cfps_yoy op_yoy ebt_yoy netprofit_yoy "
    "dt_netprofit_yoy ocf_yoy roe_yoy bps_yoy assets_yoy eqt_yoy tr_yoy or_yoy q_gr_yoy "
    "q_gr_qoq q_sales_yoy q_sales_qoq q_op_yoy q_op_qoq q_profit_yoy q_profit_qoq "
    "q_netprofit_yoy q_netprofit_qoq equity_yoy rd_exp update_flag"
)
# 业绩快报
EXPRESS_COLUMNS = (
    "ts_code ann_date end_date revenue operate_profit total_profit n_income "
    "total_assets total_hldr_eqy_exc_min_int diluted_eps diluted_roe yoy_net_profit bps "
    "yoy_sales yoy_op yoy_tp yoy_dedu_np yoy_eps yoy_roe growth_assets yoy_equity "
    "growth_bps or_last_year op_last_year tp_last_year np_last_year eps_last_year "
    "open_net_assets open_bps is_audit"
)
# 业绩预告
FORECAST_COLUMNS = (
    "ts_code ann_date end_date type p_change_min p_change_max net_profit_min "
    "net_profit_max last_parent_net first_ann_date"
)

for _source, _doc, _cols in (
    ("income", 33, INCOME_COLUMNS),
    ("balancesheet", 36, BALANCESHEET_COLUMNS),
    ("cashflow", 44, CASHFLOW_COLUMNS),
    ("fina_indicator", 79, FINA_INDICATOR_COLUMNS),
    ("express", 46, EXPRESS_COLUMNS),
    ("forecast", 45, FORECAST_COLUMNS),
):
    _kinds = (
        {"": "1", "_restated": "4", "_original": "5"}
        if _doc in {33, 36, 44}
        else {"": None}
    )
    for _suffix, _kind in _kinds.items():
        _add(
            _source + "_vip",
            _doc,
            "20041231",
            "period",
            "end_date",
            2500,
            _cols,
            name=_source + "_wide" + _suffix,
            params={"report_type": _kind} if _kind else {},
        )

# 按供应商报表类型拆流。11 和 12 的说明不足以证明与 5、10 可互换，
# 仅保留各自的原始更正前表，禁止按默认优先级混排。
FAMILIES = {
    "consolidated": {"1": "", "4": "_restated", "5": "_original"},
    "parent": {"6": "", "9": "_restated", "10": "_original"},
    "quarter": {"2": "", "3": "_restated"},
    "parent_quarter": {"7": "", "8": "_restated"},
    "type11": {"11": ""},
    "type12": {"12": ""},
}
REPORT_STREAMS = {}
for _source in ("income", "balancesheet", "cashflow"):
    _base = FEEDS[_source + "_wide"]
    for _family, _series in FAMILIES.items():
        if _source == "balancesheet" and "quarter" in _family:
            continue
        _key = _source + "_wide" + ("" if _family == "consolidated" else "_" + _family)
        REPORT_STREAMS[_key] = (_source, _series)
        if _family != "consolidated":
            for _kind, _suffix in _series.items():
                _add(
                    _base.api,
                    _base.doc,
                    _base.start,
                    "period",
                    "end_date",
                    _base.limit,
                    _base.columns.replace(",", " "),
                    name=_key + _suffix,
                    params={"report_type": _kind},
                )
WIDE = frozenset(FEEDS)

REALTIME = frozenset(("rt_k", "rt_min", "rt_min_daily"))
_add(
    "rt_k",
    372,
    "20070101",
    "lookup",
    "trade_time",
    6000,
    "ts_code pre_close open high low close vol amount num ask_price1 ask_volume1 bid_price1 bid_volume1 trade_time",
)
for _api, _doc in (("rt_min", 374), ("rt_min_daily", 457)):
    _add(
        _api,
        _doc,
        "20070101",
        "lookup",
        "time",
        1000,
        "ts_code freq time open close high low vol amount",
        params={"freq": "5MIN"},
    )

MINUTE_FEEDS = {"minute_5": 5, "minute_1": 1}
for _key, _step in MINUTE_FEEDS.items():
    _add(
        "stk_mins",
        370,
        "20100101",
        "symbol_year",
        "trade_time",
        8000,
        "ts_code trade_time open high low close vol amount",
        name=_key,
        params={"freq": f"{_step}min"},
    )

# 涉及前复权基准的原价只作核查。实际研究使用同一股票日的分布形状。
_add(
    "cyq_chips",
    294,
    "20180101",
    "symbol_year",
    "trade_date",
    6000,
    "ts_code trade_date price percent",
)

# 融资融券交易明细
_add(
    "margin_detail",
    59,
    "20100329",
    "day",
    "trade_date",
    6000,
    "trade_date ts_code rzye rqye rzmre rqyl rzche rqchl rqmcl rzrqye",
    unique=True,
)

# 股票开盘集合竞价数据
_add(
    "stk_auction_o",
    353,
    "20070101",
    "day",
    "trade_date",
    9700,
    "ts_code trade_date close open high low vol amount vwap",
    unique=True,
)

# 股票收盘集合竞价数据
_add(
    "stk_auction_c",
    354,
    "20070101",
    "day",
    "trade_date",
    9700,
    "ts_code trade_date close open high low vol amount vwap",
    unique=True,
)

# 个股资金流向（DC）
_add(
    "moneyflow_dc",
    349,
    "20230911",
    "day",
    "trade_date",
    6000,
    "trade_date ts_code pct_change close net_amount net_amount_rate buy_elg_amount "
    "buy_elg_amount_rate buy_lg_amount buy_lg_amount_rate buy_md_amount "
    "buy_md_amount_rate buy_sm_amount buy_sm_amount_rate",
    unique=True,
)

# 个股资金流向（THS）
_add(
    "moneyflow_ths",
    348,
    "20070101",
    "day",
    "trade_date",
    6000,
    "trade_date ts_code pct_change latest net_amount net_d5_amount buy_lg_amount "
    "buy_lg_amount_rate buy_md_amount buy_md_amount_rate buy_sm_amount "
    "buy_sm_amount_rate",
    unique=True,
)

# 每日股本（盘前）
_add(
    "stk_premarket",
    329,
    "20070101",
    "day",
    "trade_date",
    7900,
    "trade_date ts_code total_share float_share pre_close up_limit down_limit",
    unique=True,
)

# 开盘竞价成交（当日）
_add(
    "stk_auction",
    369,
    "20250116",
    "day",
    "trade_date",
    7900,
    "ts_code trade_date vol price amount pre_close turnover_rate volume_ratio "
    "float_share",
    unique=True,
)

# 备用行情
_add(
    "bak_daily",
    255,
    "20170101",
    "day",
    "trade_date",
    6800,
    "ts_code trade_date pct_change close change open high low pre_close vol_ratio "
    "turn_over swing vol amount selling buying total_share float_share pe float_mv "
    "total_mv avg_price strength activity avg_turnover attack interval_3 interval_6",
    unique=True,
)

# 股票历史列表
_add(
    "bak_basic",
    262,
    "20160101",
    "day",
    "trade_date",
    7000,
    "trade_date ts_code pe float_share total_share total_assets liquid_assets "
    "fixed_assets reserved reserved_pershare eps bvps pb list_date undp per_undp "
    "rev_yoy profit_yoy gpr npr holder_num",
    unique=True,
)

# 神奇九转指标
_add(
    "stk_nineturn",
    364,
    "20070101",
    "day",
    "trade_date",
    10000,
    "ts_code trade_date freq open high low close vol amount up_count down_count "
    "nine_up_turn nine_down_turn",
    params={"freq": "daily"},
    unique=True,
)

# 龙虎榜每日统计单
_add(
    "top_list",
    106,
    "20070101",
    "day",
    "trade_date",
    9000,
    "trade_date ts_code close pct_change turnover_rate amount l_sell l_buy l_amount "
    "net_amount net_rate amount_rate float_values reason",
)

# 龙虎榜机构交易单
_add(
    "top_inst",
    107,
    "20070101",
    "day",
    "trade_date",
    9000,
    "trade_date ts_code exalter side buy buy_rate sell sell_rate net_buy reason",
)

# AH股比价
_add(
    "stk_ah_comparison",
    399,
    "20250812",
    "day",
    "trade_date",
    1000,
    "hk_code ts_code trade_date hk_pct_chg hk_close close pct_chg ah_comparison "
    "ah_premium",
)

# 沪深港通股票列表
_add(
    "stock_hsgt",
    398,
    "20250812",
    "day",
    "trade_date",
    2000,
    "ts_code trade_date type",
    params={"type": "HK_SH"},
    name="connect_sh",
)

# 沪深港通股票列表
_add(
    "stock_hsgt",
    398,
    "20250812",
    "day",
    "trade_date",
    2000,
    "ts_code trade_date type",
    params={"type": "HK_SZ"},
    name="connect_sz",
)

# THS热榜
_add(
    "ths_hot",
    320,
    "20230101",
    "day",
    "trade_date",
    2000,
    "trade_date data_type ts_code rank pct_change current_price hot rank_time",
    params={"market": "热股", "is_new": "Y"},
)

# DC热榜
_add(
    "dc_hot",
    321,
    "20240101",
    "day",
    "trade_date",
    2000,
    "trade_date data_type ts_code rank pct_change current_price hot rank_time",
    params={"market": "A股市场", "is_new": "Y"},
)

# DC热榜
_add(
    "dc_hot",
    321,
    "20240101",
    "day",
    "trade_date",
    2000,
    "trade_date data_type ts_code rank pct_change current_price hot rank_time",
    params={"market": "A股市场", "hot_type": "飙升榜", "is_new": "Y"},
    name="dc_rising",
)

# 历史沪深港通持股接口，仅取北向 A 股，按源实际披露的日期保留间隔。
_add(
    "hk_hold",
    188,
    "20160101",
    "day",
    "trade_date",
    3600,
    "trade_date ts_code vol ratio exchange",
)

# 股票技术面因子(专业版）
_add(
    "stk_factor_pro",
    328,
    "20070101",
    "day",
    "trade_date",
    9500,
    "ts_code trade_date open_hfq high_hfq low_hfq close_hfq vol turnover_rate_f "
    "volume_ratio adj_factor asi_hfq asit_hfq atr_hfq bbi_hfq bias1_hfq bias2_hfq "
    "bias3_hfq boll_lower_hfq boll_mid_hfq boll_upper_hfq brar_ar_hfq brar_br_hfq "
    "cci_hfq cr_hfq dfma_dif_hfq dfma_difma_hfq dmi_adx_hfq dmi_adxr_hfq dmi_mdi_hfq "
    "dmi_pdi_hfq downdays updays dpo_hfq madpo_hfq ema_hfq_10 ema_hfq_20 ema_hfq_250 "
    "ema_hfq_30 ema_hfq_5 ema_hfq_60 ema_hfq_90 emv_hfq maemv_hfq expma_12_hfq "
    "expma_50_hfq kdj_hfq kdj_d_hfq kdj_k_hfq ktn_down_hfq ktn_mid_hfq ktn_upper_hfq "
    "lowdays topdays ma_hfq_10 ma_hfq_20 ma_hfq_250 ma_hfq_30 ma_hfq_5 ma_hfq_60 "
    "ma_hfq_90 macd_hfq macd_dea_hfq macd_dif_hfq mass_hfq ma_mass_hfq mfi_hfq mtm_hfq "
    "mtmma_hfq obv_hfq psy_hfq psyma_hfq roc_hfq maroc_hfq rsi_hfq_12 rsi_hfq_24 "
    "rsi_hfq_6 taq_down_hfq taq_mid_hfq taq_up_hfq trix_hfq trma_hfq vr_hfq wr_hfq "
    "wr1_hfq xsii_td1_hfq xsii_td2_hfq xsii_td3_hfq xsii_td4_hfq",
    unique=True,
)

# 仅为确实有不复权版本的技术指标登记第二种口径。前复权按未来基准换算，禁止纳入历史信号。
_tech = [
    s.replace("hfq", "bfq")
    for s in FEEDS["stk_factor_pro"].columns.split(",")
    if "hfq" in s and s not in ("open_hfq", "high_hfq", "low_hfq", "close_hfq")
]
_add(
    "stk_factor_pro",
    328,
    "20070101",
    "day",
    "trade_date",
    9500,
    "ts_code trade_date " + " ".join(_tech),
    name="tech_raw",
    unique=True,
)

# 前复权只能用于核查。同一接口内与其他行情重复的经济量也可用于交叉核验。
QFQ = tuple(
    s.replace("hfq", "qfq")
    for s in FEEDS["stk_factor_pro"].columns.split(",")
    if "hfq" in s
)
_add(
    "stk_factor_pro",
    328,
    "20070101",
    "day",
    "trade_date",
    9500,
    "ts_code trade_date open high low close pre_close change pct_chg amount "
    "turnover_rate pe pe_ttm pb ps ps_ttm dv_ratio dv_ttm total_share float_share "
    "free_share total_mv circ_mv " + " ".join(QFQ),
    name="tech_forward",
    unique=True,
)
for _freq in ("week", "month"):
    for _api, _ref, _tag, _more in (
        ("stk_weekly_monthly", 336, "basis", ""),
        (
            "stk_week_month_adj",
            365,
            "adjusted",
            " open_qfq high_qfq low_qfq close_qfq open_hfq high_hfq low_hfq close_hfq",
        ),
    ):
        _add(
            _api,
            _ref,
            "20070101",
            _freq + "_close",
            "trade_date",
            5900,
            "ts_code trade_date end_date freq open high low close pre_close vol amount change pct_chg"
            + _more,
            name="check_" + _freq + "_" + _tag,
            params={"freq": _freq},
            unique=True,
        )
_add(
    "stk_factor",
    296,
    "20070101",
    "day",
    "trade_date",
    9500,
    "ts_code trade_date open close high low pre_close change pct_change amount vol adj_factor "
    "open_hfq close_hfq high_hfq low_hfq open_qfq close_qfq high_qfq low_qfq pre_close_qfq",
    name="tech_classic",
    unique=True,
)
PRICE_AUDIT = (
    "tech_classic",
    "tech_forward",
    "check_week_basis",
    "check_week_adjusted",
    "check_month_basis",
    "check_month_adjusted",
)

# 财务审计意见
_add(
    "fina_audit",
    80,
    "20070101",
    "symbol",
    "ann_date",
    1000,
    "ts_code ann_date end_date audit_result audit_fees audit_agency audit_sign",
)

# 管理层薪酬和持股
_add(
    "stk_rewards",
    194,
    "20070101",
    "symbol",
    "ann_date",
    1000,
    "ts_code ann_date end_date title reward hold_vol",
)

# 前十大股东
_add(
    "top10_holders",
    61,
    "20061231",
    "period",
    "end_date",
    4500,
    "ts_code ann_date end_date holder_name hold_amount hold_ratio hold_float_ratio "
    "hold_change holder_type",
)

# 前十大流通股东
_add(
    "top10_floatholders",
    62,
    "20061231",
    "period",
    "end_date",
    4500,
    "ts_code ann_date end_date holder_name hold_amount hold_ratio hold_float_ratio "
    "hold_change holder_type",
)

# 主营业务构成
_add(
    "fina_mainbz_vip",
    81,
    "20061231",
    "period",
    "end_date",
    4500,
    "ts_code end_date bz_item bz_code bz_sales bz_profit bz_cost curr_type update_flag",
    name="business_p",
    params={"type": "P"},
)

# 主营业务构成
_add(
    "fina_mainbz_vip",
    81,
    "20061231",
    "period",
    "end_date",
    4500,
    "ts_code end_date bz_item bz_code bz_sales bz_profit bz_cost curr_type update_flag",
    name="business_d",
    params={"type": "D"},
)

# 主营业务构成
_add(
    "fina_mainbz_vip",
    81,
    "20061231",
    "period",
    "end_date",
    4500,
    "ts_code end_date bz_item bz_code bz_sales bz_profit bz_cost curr_type update_flag",
    name="business_i",
    params={"type": "I"},
)

# 财报披露日期表
_add(
    "disclosure_date",
    162,
    "20061231",
    "period",
    "end_date",
    2500,
    "ts_code ann_date end_date pre_date actual_date modify_date",
)

# 股东人数
_add(
    "stk_holdernumber",
    166,
    "20060101",
    "month",
    "ann_date",
    2900,
    "ts_code ann_date end_date holder_num",
)

# 股票回购
_add(
    "repurchase",
    124,
    "20070101",
    "month",
    "ann_date",
    1800,
    "ts_code ann_date end_date proc exp_date vol amount high_limit low_limit",
)

# 限售股解禁
_add(
    "share_float",
    160,
    "20070101",
    "month",
    "float_date",
    1600,
    "ts_code ann_date float_date float_share float_ratio share_type",
)

# 股权质押明细数据
_add(
    "pledge_detail",
    111,
    "20070101",
    "month",
    "ann_date",
    900,
    "ts_code ann_date pledge_amount start_date end_date is_release release_date "
    "holding_amount pledged_amount p_total_ratio h_total_ratio is_buyback",
)

# 股东增减持
_add(
    "stk_holdertrade",
    175,
    "20070101",
    "month",
    "ann_date",
    1600,
    "ts_code ann_date holder_type in_de change_vol change_ratio after_share after_ratio "
    "avg_price total_share begin_date close_date cur_stage",
)

# IPO新股上市
_add(
    "new_share",
    123,
    "20000101",
    "month",
    "ipo_date",
    1800,
    "ts_code sub_code ipo_date issue_date amount market_amount price pe limit_amount "
    "funds ballot",
)

# 大宗交易
_add(
    "block_trade",
    161,
    "20070101",
    "month",
    "trade_date",
    950,
    "ts_code trade_date price vol amount buyer seller",
)

# 券商盈利预测数据
_add(
    "report_rc",
    292,
    "20100101",
    "month",
    "report_date",
    2900,
    "ts_code report_date report_type classify org_name quarter op_rt op_pr tp np eps pe "
    "rd roe ev_ebitda rating max_price min_price imp_dg create_time",
)

# 涨跌停和炸板数据
_add(
    "limit_list_d",
    298,
    "20200101",
    "month",
    "trade_date",
    2400,
    "trade_date ts_code close pct_chg amount limit_amount float_mv total_mv "
    "turnover_ratio fd_amount first_time last_time open_times up_stat limit_times limit",
)

# 转融券交易明细(停）
_add(
    "slb_sec_detail",
    333,
    "20130101",
    "month",
    "trade_date",
    4500,
    "trade_date ts_code tenor fee_rate lent_qnt",
    stop="20240930",
)

# 游资交易每日明细
_add(
    "hm_detail",
    312,
    "20220801",
    "month",
    "trade_date",
    1800,
    "trade_date ts_code buy_amount sell_amount net_amount hm_name hm_orgs tag",
)
_add("hm_list", 311, "20070101", "lookup", "name", 1800, "name desc orgs")

# 沪深股通十大成交股
_add(
    "hsgt_top10",
    48,
    "20141117",
    "month",
    "trade_date",
    350,
    "trade_date ts_code close change rank market_type amount net_amount buy sell",
)

# 个股异常波动
_add(
    "stk_shock",
    451,
    "20240101",
    "month",
    "trade_date",
    1000,
    "ts_code trade_date trade_market reason period",
)

# 个股严重异常波动
_add(
    "stk_high_shock",
    452,
    "20240101",
    "month",
    "trade_date",
    1000,
    "ts_code trade_date trade_market reason period",
)

# 交易所重点提示证券
_add(
    "stk_alert",
    453,
    "20240101",
    "month",
    "start_date",
    1000,
    "ts_code start_date end_date type",
)

# 股票增发
_add(
    "stk_seasoned",
    494,
    "20070101",
    "month",
    "ann_date",
    1900,
    "ts_code ann_date first_ann_date proj_info_source board_approval_dt sh_approval_dt "
    "sasac_approval_dt csrc_approval_dt fo_type fo_stock_type cur_stage valid_st_dt "
    "valid_end_dt plan_chg_type plan_chg_ann_dt pricing_method pricing_base_dt "
    "price_basis fo_vol_high fo_vol_low fo_price_high fo_price_low fo_price_ratio "
    "fo_raise_total sub_method fo_price_act fo_vol_act fo_raise_total_act "
    "fo_raise_net_act fo_exp_total uw_fee fo_exp_audit fo_exp_legal fo_exp_inst "
    "fo_exp_pub fo_exp_reg fo_exp_other fo_exp_per_share issue_obj_type pe_issue "
    "pub_plac_qty onl_pch_vol onl_pch_num onl_pch_excess onl_winning_rate inst_plac_qty "
    "inst_sub_eff_total inst_sub_eff_cnt inst_oversub_times a_inv_plac_qty "
    "b_inv_plac_qty old_sh_pre_plac_qty old_sh_pre_plac_ratio clw_between_inst_pub "
    "prospectus_pub_dt offer_intent_pub_dt apply_date old_sh_pre_plac_dt onl_issue_date "
    "uw_start_dt uw_end_dt uw_mode new_share_list_dt list_circ_qty right_reg_dt "
    "ex_right_dt update_flag",
)

# 上市公司管理层
_add(
    "stk_managers",
    193,
    "20070101",
    "month",
    "ann_date",
    1800,
    "ts_code ann_date lev title begin_date end_date resume",
)
_add(
    "stk_managers",
    193,
    "20070101",
    "month",
    "ann_date",
    1800,
    "ts_code ann_date lev title edu begin_date",
    name="manager_education",
)

# 机构调研数据
_add(
    "stk_surv",
    275,
    "20100101",
    "month",
    "surv_date",
    1800,
    "ts_code name surv_date rece_mode rece_org org_type content",
)

# 券商月度金股
_add(
    "broker_recommend",
    267,
    "20170101",
    "calendar",
    "month",
    900,
    "month broker ts_code",
)

# 股权质押统计数据
_add(
    "pledge_stat",
    110,
    "20150101",
    "symbol",
    "end_date",
    1000,
    "ts_code end_date pledge_count unrest_pledge rest_pledge total_share pledge_ratio",
)

# THS涨跌停榜单
_add(
    "limit_list_ths",
    355,
    "20231101",
    "day",
    "trade_date",
    3900,
    "trade_date ts_code price pct_chg open_num limit_type tag status first_lu_time "
    "last_lu_time first_ld_time last_ld_time limit_order limit_amount turnover_rate "
    "free_float lu_limit_order limit_up_suc_rate turnover rise_rate sum_float "
    "market_type",
    name="ths_upper",
    params={"limit_type": "涨停池"},
)

# THS涨跌停榜单
_add(
    "limit_list_ths",
    355,
    "20231101",
    "day",
    "trade_date",
    3900,
    "trade_date ts_code price pct_chg open_num limit_type tag status first_lu_time "
    "last_lu_time first_ld_time last_ld_time limit_order limit_amount turnover_rate "
    "free_float lu_limit_order limit_up_suc_rate turnover rise_rate sum_float "
    "market_type",
    name="ths_lower",
    params={"limit_type": "跌停池"},
)

# THS涨跌停榜单
_add(
    "limit_list_ths",
    355,
    "20231101",
    "day",
    "trade_date",
    3900,
    "trade_date ts_code price pct_chg open_num limit_type tag status first_lu_time "
    "last_lu_time first_ld_time last_ld_time limit_order limit_amount turnover_rate "
    "free_float lu_limit_order limit_up_suc_rate turnover rise_rate sum_float "
    "market_type",
    name="ths_break",
    params={"limit_type": "炸板池"},
)

# 供应商“连扳池”确用扌旁。传入“连板池”会成功响应却返回零行。
for _pool, _label in (("ths_streak", "连扳池"), ("ths_sprint", "冲刺涨停")):
    _add(
        "limit_list_ths",
        355,
        "20231101",
        "day",
        "trade_date",
        3900,
        FEEDS["ths_upper"].columns.replace(",", " ") + " lu_desc",
        name=_pool,
        params={"limit_type": _label},
    )

# 涨停股票连板天梯
_add(
    "limit_step",
    356,
    "20220101",
    "day",
    "trade_date",
    2000,
    "ts_code trade_date nums",
)

# 榜单数据（KP）
_add(
    "kpl_list",
    347,
    "20170101",
    "day",
    "trade_date",
    7000,
    "ts_code trade_date lu_time ld_time open_time last_time tag net_change bid_amount "
    "status bid_change bid_turnover lu_bid_vol pct_chg bid_pct_chg rt_pct_chg "
    "limit_order amount turnover_rate free_float lu_limit_order",
)
for _tag, _pool in (
    ("炸板", "break"),
    ("跌停", "down"),
    ("自然涨停", "natural"),
    ("竞价", "auction"),
):
    _add(
        "kpl_list",
        347,
        "20170101",
        "month",
        "trade_date",
        7500,
        FEEDS["kpl_list"].columns.replace(",", " "),
        name="kpl_" + _pool,
        params={"tag": _tag},
    )

# 默认日线、估值接口中未返回的列。保留量价与分母用于独立对账。
_add(
    "daily",
    27,
    "20190722",
    "day",
    "trade_date",
    5800,
    "ts_code trade_date close ah_vol ah_amount",
    name="after_hours",
    unique=True,
)
_add(
    "daily_basic",
    32,
    "20070101",
    "day",
    "trade_date",
    5800,
    "ts_code trade_date turnover_rate_f volume_ratio limit_status",
    name="basic_extra",
    unique=True,
)
_add(
    "margin_coll",
    541,
    "20130101",
    "day",
    "trade_date",
    5800,
    "trade_date ts_code pre_qty change_qty qty guar_mcap total_mcap guar_ratio",
    unique=True,
)
_add(
    "fund_portfolio",
    121,
    "20061231",
    "period",
    "end_date",
    4000,
    "ts_code ann_date end_date symbol mkv amount stk_mkv_ratio stk_float_ratio",
)
_add(
    "fina_mainbz_vip",
    81,
    "20061231",
    "period",
    "end_date",
    4500,
    "ts_code end_date bz_item bz_code bz_sales bz_profit bz_cost curr_type update_flag",
    name="business_s",
    params={"type": "S"},
)
_add(
    "dividend",
    103,
    "20000101",
    "symbol",
    "ann_date",
    1800,
    "ts_code end_date ann_date div_proc stk_div stk_bo_rate stk_co_rate cash_div "
    "cash_div_tax record_date ex_date pay_date div_listdate imp_ann_date base_date base_share",
    name="dividend_full",
)
_add(
    "st",
    423,
    "20000101",
    "symbol",
    "pub_date",
    1000,
    "ts_code pub_date imp_date st_type st_reason st_explain",
)
_add(
    "dc_member",
    363,
    "20241220",
    "day",
    "trade_date",
    7000,
    "trade_date ts_code con_code",
)
_add(
    "tdx_member",
    377,
    "20250328",
    "day",
    "trade_date",
    3000,
    "trade_date ts_code con_code",
)
_add(
    "kpl_concept_cons",
    351,
    "20210101",
    "day",
    "trade_date",
    3000,
    "trade_date ts_code con_code hot_num",
)
_add(
    "kpl_concept_cons",
    351,
    "20210101",
    "day",
    "trade_date",
    3000,
    "trade_date ts_code con_code desc",
    name="kpl_reasons",
)
for _active in ("Y", "N"):
    _add(
        "ci_index_member",
        373,
        "20050101",
        "all",
        "in_date",
        4500,
        "l1_code l2_code l3_code ts_code in_date out_date is_new",
        name="ci_" + _active.lower(),
        params={"is_new": _active},
    )

# 同日才可匹配的板块及其行情，不使用当前成分表回填。
_add(
    "dc_index",
    362,
    "20241220",
    "day",
    "trade_date",
    1800,
    "trade_date ts_code leading_code pct_change leading_pct total_mv turnover_rate up_num down_num idx_type level",
)
_add(
    "dc_daily",
    382,
    "20220101",
    "day",
    "trade_date",
    1800,
    "trade_date ts_code close open high low change pct_change vol amount swing turnover_rate category",
)
_add(
    "moneyflow_ind_dc",
    344,
    "20220101",
    "day",
    "trade_date",
    4000,
    "trade_date content_type ts_code pct_change close net_amount net_amount_rate "
    "buy_elg_amount buy_elg_amount_rate buy_lg_amount buy_lg_amount_rate "
    "buy_md_amount buy_md_amount_rate buy_sm_amount buy_sm_amount_rate rank",
)
_add(
    "moneyflow_ind_dc",
    344,
    "20220101",
    "day",
    "trade_date",
    4000,
    "trade_date ts_code buy_sm_amount_stock content_type net_amount net_amount_rate rank",
    name="dc_flow_lead",
)
_add(
    "tdx_index",
    376,
    "20250328",
    "day",
    "trade_date",
    900,
    "trade_date ts_code idx_type idx_count total_share float_share total_mv float_mv",
)
_add(
    "tdx_daily",
    378,
    "20250328",
    "day",
    "trade_date",
    2900,
    "trade_date ts_code close open high low pre_close change pct_change vol amount rise vol_ratio turnover_rate "
    "swing up_num down_num limit_up_num limit_down_num lu_days 3day 5day 10day 20day 60day mtd ytd 1year "
    "pe pb float_mv ab_total_mv float_share total_share bm_buy_net bm_buy_ratio bm_net bm_ratio",
)
for _name in ("ths_hot", "dc_hot", "dc_rising"):
    _base = FEEDS[_name]
    _add(
        _base.api,
        _base.doc,
        _base.start,
        "day",
        "trade_date",
        1800,
        _base.columns.replace(",", " "),
        name=_name + "_history",
        params=dict(_base.params, is_new="N"),
    )

# 行业指数，使用各自的历史成分库。
_add(
    "sw_daily",
    327,
    "20070101",
    "day",
    "trade_date",
    3800,
    "ts_code trade_date open low high close change pct_change vol amount pe pb float_mv total_mv",
)
_add(
    "ci_daily",
    308,
    "20070101",
    "day",
    "trade_date",
    3600,
    "ts_code trade_date open low high close pre_close change pct_change vol amount",
)


_add(
    "ci_index_weight_d",
    518,
    "20070101",
    "day",
    "trade_date",
    7800,
    "ts_code con_code trade_date index_type weight",
)
_add(
    "anns_d",
    176,
    "20070101",
    "month",
    "ann_date",
    1950,
    "ann_date ts_code title rec_time",
)
_add(
    "research_report",
    415,
    "20170101",
    "month",
    "trade_date",
    950,
    "trade_date ts_code title report_type inst_csname",
    params={"report_type": "个股研报"},
)
for _market, _doc, _start in (("sh", 366, "20200301"), ("sz", 367, "20101001")):
    _add(
        "irm_qa_" + _market,
        _doc,
        _start,
        "month",
        "trade_date",
        2900,
        "ts_code trade_date pub_time q a",
    )
_add(
    "etf_sh_cons",
    471,
    "20070501",
    "basket_year",
    "trade_date",
    3000,
    "trade_date ts_code con_code qty sub_flag cpr rdr sca exchange",
    name="basket_sh",
)
_add(
    "etf_sz_cons",
    472,
    "20080401",
    "basket_year",
    "trade_date",
    3000,
    "trade_date ts_code con_code qty sub_flag cpr rdr sub_cc red_cc exchange",
    name="basket_sz",
)


# 用独立源保留历史快照，不能借用当前场内基金主表回填成分。
for _api, _doc, _key, _start, _limit, _fields in (
    (
        "etf_share_size",
        408,
        "pcf_size",
        "20090105",
        4900,
        "total_share total_size nav close",
    ),
    ("fund_share", 207, "pcf_share", "20070101", 2000, "fd_share"),
    (
        "fund_daily",
        127,
        "pcf_quote",
        "20070101",
        4900,
        "pre_close open high low close change pct_chg vol amount",
    ),
    ("fund_adj", 199, "pcf_adjust", "20070101", 2000, "adj_factor"),
    ("etf_limit", 491, "pcf_limit", "20070501", 2900, "pre_close up_limit down_limit"),
    (
        "etf_auction",
        493,
        "pcf_auction",
        "20250101",
        2900,
        "vol price amount pre_close volume_ratio",
    ),
):
    _add(
        _api,
        _doc,
        _start,
        "day",
        "trade_date",
        _limit,
        "ts_code trade_date " + _fields,
        name=_key,
        unique=True,
    )

# 供应商成品因子与原始观测分开。长表按证券、交易日和因子唯一。
_add(
    "factor_list",
    486,
    "20100101",
    "catalog",
    "factor_name",
    1500,
    "factor_name asset_type factor_type factor_desc",
    params={"asset_type": "STK"},
)
_add(
    "factor_value",
    490,
    "20100101",
    "symbol_year",
    "trade_date",
    6000,
    "ts_code trade_date factor_name factor_value",
)

for _mkt, _doc in (("sh", 535), ("sz", 536)):
    _add(
        "etf_bs_" + _mkt + "_detail",
        _doc,
        "20070101",
        "day",
        "trade_date",
        4900,
        "ts_code trade_date ann_date pre_cash_component navpercu nav estimated_cash_component "
        "max_cash_ratio creation_limit redemption_limit creation_redemption_unit",
    )
# 转债行情按正股聚合。证券关系以发行时确立的代码为准。
_add(
    "cb_daily",
    187,
    "20070101",
    "day",
    "trade_date",
    1900,
    "ts_code trade_date pre_close open high low close change pct_chg vol amount bond_value bond_over_rate cb_value cb_over_rate",
    name="issuer_cb_daily",
    unique=True,
)
_add(
    "cb_basic",
    185,
    "20070101",
    "lookup",
    "list_date",
    1900,
    "ts_code stk_code maturity par issue_price issue_size value_date maturity_date list_date conv_start_date conv_end_date first_conv_price",
    name="issuer_cb_map",
)

# DC 默认请求会同时返回人气和飙升两张榜，显式区分人气榜。
for _latest, _suffix in (("Y", ""), ("N", "_history")):
    _add(
        "dc_hot",
        321,
        "20240101",
        "day",
        "trade_date",
        1800,
        "trade_date data_type ts_code rank pct_change current_price rank_time",
        params={"market": "A股市场", "hot_type": "人气榜", "is_new": _latest},
        name="dc_popular" + _suffix,
    )


# 基础归档中可用于个股扩展的来源。
LOCAL_DOCS = {
    "daily": 27,
    "daily_basic": 32,
    "margin_secs": 326,
    "cyq_perf": 293,
    "index_member_all": 335,
    "suspend_d": 214,
    "namechange": 100,
}

# 逐户解禁容易单月超过全市场偏移上限，按股票取完整历史。
_add(
    "share_float",
    160,
    "20070101",
    "symbol",
    "float_date",
    10000,
    "ts_code ann_date float_date float_share float_ratio share_type holder_name",
    name="unlock_stock",
)


# 单季全市场基金持仓超过服务端的偏移上限。存续、已清盘与交易所基金均需入池。
for _m in ("E", "O"):
    for _life in ("L", "D"):
        _add(
            "fund_basic",
            19,
            "20000101",
            "lookup",
            "found_date",
            15000,
            "ts_code market status found_date due_date",
            params={"market": _m, "status": _life},
            name=f"fund_{_m.lower()}_{_life.lower()}",
        )
        _add(
            "fund_basic",
            19,
            "20000101",
            "lookup",
            "found_date",
            15000,
            "ts_code market status fund_type invest_type type found_date due_date list_date issue_date "
            "delist_date issue_amount m_fee c_fee duration_year p_value min_amount exp_return "
            "purc_startdate redm_startdate management custodian trustee benchmark",
            params={"market": _m, "status": _life},
            name=f"fund_info_{_m.lower()}_{_life.lower()}",
        )
_add(
    "fund_portfolio",
    121,
    "20061231",
    "fund",
    "end_date",
    8000,
    "ts_code ann_date end_date symbol mkv amount stk_mkv_ratio stk_float_ratio",
    name="fund_holdings",
)

# 转债事件以转债代码取全量公告，按公告时的正股建立数值关系。
for _api, _doc, _date, _names in (
    (
        "cb_call",
        269,
        "ann_date",
        "call_type is_call ann_date call_date call_price call_price_tax call_vol call_amount payment_date call_reg_date",
    ),
    (
        "cb_price_chg",
        246,
        "publish_date",
        "publish_date change_date convert_price_initial convertprice_bef convertprice_aft",
    ),
    (
        "cb_share",
        247,
        "publish_date",
        "publish_date end_date issue_size convert_price_initial convert_price convert_val convert_vol convert_ratio acc_convert_val acc_convert_vol acc_convert_ratio remain_size total_shares",
    ),
    (
        "cb_issue",
        186,
        "res_ann_date",
        "ann_date res_ann_date plan_issue_size issue_size issue_price issue_type issue_cost "
        "onl_date onl_size onl_pch_vol onl_pch_num onl_pch_excess onl_winning_rate shd_ration_date shd_ration_record_date "
        "shd_ration_pay_date shd_ration_price shd_ration_ratio shd_ration_size shd_ration_vol shd_ration_num "
        "shd_ration_excess offl_size offl_deposit offl_pch_vol offl_pch_num offl_pch_excess offl_winning_rate lead_underwriter_vol",
    ),
    (
        "cb_rating",
        458,
        "ann_date",
        "ann_date rating_date rating_com_name rating_way rating_type rating rating_outlook",
    ),
    (
        "top10_cb_holders",
        459,
        "end_date",
        "end_date holder_rank holder_name hold_amount hold_ratio",
    ),
):
    _add(
        _api,
        _doc,
        "20070101",
        "bond",
        _date,
        1000,
        "ts_code " + _names,
        name="issuer_" + _api,
    )

# 完整周、月未复权栏只以实际期末为键。每日更新版混有日后截至日，不纳入。
for _freq, _doc, _size in (("week", 144, 6000), ("month", 145, 4500)):
    _add(
        _freq + "ly",
        _doc,
        "20070101",
        _freq + "_close",
        "trade_date",
        _size,
        "ts_code trade_date close open high low pre_close change pct_chg vol amount",
        unique=True,
    )
_add(
    "stk_factor",
    296,
    "20070101",
    "day",
    "trade_date",
    9500,
    "ts_code trade_date pre_close_hfq macd_dif macd_dea macd kdj_k kdj_d kdj_j rsi_6 rsi_12 rsi_24 boll_upper boll_mid boll_lower cci",
    unique=True,
)
_add(
    "bak_basic",
    262,
    "20160101",
    "day",
    "trade_date",
    7000,
    "trade_date ts_code name industry area",
    name="bak_profile",
    unique=True,
)
for _api, _doc, _close in (
    ("moneyflow_ind_ths", 343, "close"),
    ("moneyflow_cnt_ths", 371, "industry_index"),
):
    _add(
        _api,
        _doc,
        "20240101",
        "day",
        "trade_date",
        4900,
        "trade_date ts_code lead_stock close_price pct_change "
        + _close
        + " company_num pct_change_stock net_buy_amount net_sell_amount net_amount",
    )
_add(
    "limit_cpt_list",
    357,
    "20240101",
    "day",
    "trade_date",
    1900,
    "ts_code trade_date days up_stat cons_nums up_nums pct_chg rank",
)
_add(
    "ths_daily",
    260,
    "20240101",
    "day",
    "trade_date",
    3000,
    "ts_code trade_date close open high low pre_close avg_price change pct_change vol turnover_rate total_mv float_mv",
)
LOCAL_DOCS.update({"stk_limit": 183, "stock_st": 397})

# 数值表以外的补充信息只做摘要，历史财报首次快照不因补充文本而改变。
_add(
    "cb_basic",
    185,
    "20070101",
    "lookup",
    "list_date",
    1900,
    "ts_code stk_code list_date cb_type rate_type coupon_rate add_rate pay_per_year maturity_call_price issue_rating guarantee_type rate_clause put_clause reset_clause call_clause conv_clause",
    name="issuer_cb_terms",
)
_add(
    "cb_basic",
    185,
    "20070101",
    "lookup",
    "ts_code",
    1900,
    "ts_code stk_code remain_size conv_price newest_rating conv_stop_date delist_date",
    name="bond_snapshot",
)
_add(
    "cb_basic",
    185,
    "20070101",
    "lookup",
    "ts_code",
    1900,
    "ts_code stk_code guarantor rating_comp maturity_call_price maturity_put_price",
    name="bond_guarantee",
)
_add(
    "cb_issue",
    186,
    "20070101",
    "lookup",
    "ts_code",
    1900,
    "ts_code lead_underwriter",
    name="bond_underwriter",
)
for _exchange, _id in [("sh", 535), ("sz", 536)]:
    _add(
        f"etf_bs_{_exchange}_detail",
        _id,
        "20070101",
        "day",
        "trade_date",
        4900,
        "ts_code trade_date ann_date creation_redemption publish_iopv"
        + (" etf_class" if _exchange == "sh" else ""),
        name="pcf_flags_" + _exchange,
    )
for _field, _key, _extra in [
    (
        "forecast_wide",
        "guidance_text",
        "ann_date first_ann_date end_date change_reason summary",
    ),
    ("express_wide", "flash_text", "ann_date end_date perf_summary remark"),
    (
        "report_rc",
        "analyst_text",
        "report_date create_time author_name report_title org_name",
    ),
    (
        "research_report",
        "research_text",
        "trade_date title report_type inst_csname author abstr",
    ),
    (
        "pledge_detail",
        "pledge_parties",
        "ann_date start_date holder_name pledgor pledge_amount",
    ),
    (
        "stk_holdertrade",
        "trading_parties",
        "ann_date close_date cur_stage in_de holder_name change_vol",
    ),
    (
        "stk_seasoned",
        "offering_use",
        "ann_date first_ann_date fo_investor fo_purpose board_approval_dt sh_approval_dt sasac_approval_dt csrc_approval_dt plan_chg_ann_dt prospectus_pub_dt offer_intent_pub_dt onl_issue_date new_share_list_dt apply_date ex_right_dt right_reg_dt uw_end_dt",
    ),
    (
        "stk_surv",
        "visit_parties",
        "surv_date fund_visitors comp_rece rece_place rece_org",
    ),
    ("ths_hot", "hot_text", "trade_date rank_time rank_reason concept"),
    ("ths_hot_history", "hot_history_text", "trade_date rank_time rank_reason concept"),
    ("ths_upper", "limit_text", "trade_date tag lu_desc"),
    ("ths_lower", "limit_lower_text", "trade_date limit_type tag lu_desc"),
    ("ths_break", "limit_break_text", "trade_date limit_type tag lu_desc"),
    ("kpl_list", "pool_text", "trade_date tag lu_desc theme"),
    ("kpl_break", "pool_break_text", "trade_date tag lu_desc theme status"),
    ("kpl_down", "pool_down_text", "trade_date tag lu_desc theme status"),
    ("kpl_natural", "pool_natural_text", "trade_date tag lu_desc theme status"),
    ("kpl_auction", "pool_auction_text", "trade_date tag lu_desc theme status"),
]:
    _s = FEEDS[_field]
    _p = "month" if _key.startswith(("limit_", "pool_")) else _s.partition
    _add(
        _s.api,
        _s.doc,
        _s.start,
        _p,
        _s.date,
        _s.limit,
        "ts_code " + _extra,
        name=_key,
        params=_s.params,
    )

# 名称含汇总，实际是逐股证券日。停用后的空分区也要留证。
for _api, _doc, _first in (
    ("slb_sec", 332, "20130101"),
    ("slb_len_mm", 334, "20220101"),
):
    _add(
        _api,
        _doc,
        _first,
        "day",
        "trade_date",
        4900,
        "trade_date ts_code ope_inv lent_qnt cls_inv end_bal",
        unique=True,
    )
_add(
    "cb_rate",
    305,
    "20070101",
    "bond",
    "rate_start_date",
    1900,
    "ts_code rate_freq rate_start_date rate_end_date coupon_rate",
    name="issuer_cb_rate",
)
_add(
    "cb_factor_pro",
    392,
    "20070101",
    "day",
    "trade_date",
    9500,
    "ts_code trade_date lowdays topdays updays downdays " + " ".join(_tech),
    unique=True,
    name="issuer_cb_factor",
)

# 不属于股票截面的时间序列。保留独立键，不虚构占位证券。
MARKET_CONTEXT = {
    "daily_info": (
        215,
        "20070101",
        "ts_code com_count total_share float_share total_mv float_mv amount vol trans_count pe tr",
    ),
    "sz_daily_info": (
        268,
        "20080101",
        "ts_code count amount vol total_share total_mv float_share float_mv",
    ),
    "margin": (58, "20100101", "exchange_id rzye rzmre rzche rqye rqmcl rzrqye rqyl"),
    "slb_len": (331, "20120101", "ob auc_amount repo_amount repay_amount cb"),
    "margin_mkt_d": (
        539,
        "20100101",
        "fin_balance sec_balance total_balance balance_ratio fin_buy_amt sec_sell_amt total_trade_amt trade_amt_ratio "
        "broker_num branch_num individual_investor_num institution_investor_num trading_investor_num debt_investor_num "
        "collateral_sec_mcap collateral_cash collateral_total maintenance_ratio",
    ),
    "moneyflow_mkt_dc": (
        345,
        "20070101",
        "close_sh pct_change_sh close_sz pct_change_sz net_amount net_amount_rate buy_elg_amount buy_elg_amount_rate "
        "buy_lg_amount buy_lg_amount_rate buy_md_amount buy_md_amount_rate buy_sm_amount buy_sm_amount_rate",
    ),
    "moneyflow_hsgt": (0, "20141101", "ggt_ss ggt_sz hgt sgt north_money south_money"),
    "index_dailybasic": (
        128,
        "20070101",
        "ts_code total_mv float_mv total_share float_share free_share turnover_rate turnover_rate_f pe pe_ttm pb",
    ),
    "stk_account": (164, "20150101", "weekly_new total weekly_hold weekly_trade"),
    "margin_mkt_m": (
        540,
        "20100101",
        "tgt_sec_cnt rzmre rq_mre_amt rzrq_mre_amt rzye rqye rzrqye broker_cnt dept_cnt end_acct_cnt new_acct_cnt "
        "margin_stk_val margin_bond_fund margin_sec_val margin_cash margin_other_val margin_total_val avg_maint_ratio",
    ),
}
for _api, (_doc, _first, _cols) in MARKET_CONTEXT.items():
    _date = {"stk_account": "date", "margin_mkt_m": "month"}.get(_api, "trade_date")
    _add(
        _api,
        _doc,
        _first,
        "calendar" if _date == "month" else "month",
        _date,
        950,
        _date + " " + _cols,
    )

# 只有当前状态。按实际观测时间单列，不回填历史。
_add(
    "stock_basic",
    25,
    "20070101",
    "lookup",
    "ts_code",
    4900,
    "ts_code list_status act_ent_type is_hs",
    params={"list_status": "L"},
    name="stock_ownership",
)
for _market in ("SSE", "SZSE", "BSE"):
    _add(
        "stock_company",
        112,
        "20070101",
        "lookup",
        "ts_code",
        4500,
        "ts_code exchange reg_capital setup_date employees",
        params={"exchange": _market},
        name="company_" + _market.lower(),
    )
    _add(
        "stock_company",
        112,
        "20070101",
        "lookup",
        "ts_code",
        4500,
        "ts_code exchange province city main_business business_scope introduction",
        params={"exchange": _market},
        name="profile_" + _market.lower(),
    )
_add(
    "bse_mapping",
    375,
    "20070101",
    "lookup",
    "list_date",
    950,
    "o_code n_code list_date",
)
_add(
    "ths_index",
    259,
    "20070101",
    "lookup",
    "ts_code",
    5000,
    "ts_code count exchange list_date type",
)
_add(
    "ths_member",
    261,
    "20070101",
    "board",
    "ts_code",
    4900,
    "ts_code con_code weight in_date out_date is_new",
)


def source_keys(name, spec):
    if name == "bse_mapping":
        return "o_code,n_code"
    if name == "margin":
        return "exchange_id," + spec.date
    if "ts_code" not in spec.columns.split(",") or spec.date == "ts_code":
        return "ts_code,con_code" if name == "ths_member" else spec.date
    return "ts_code," + spec.date
