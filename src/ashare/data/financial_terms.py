"""高覆盖原始科目的单位与经济口径。说明中的实测对照不用于替换供应商数值。"""

from dataclasses import dataclass

DOC_IDS = {
    "balancesheet": 36,
    "income": 33,
    "cashflow": 44,
    "fina_indicator": 79,
    "forecast": 45,
    "express": 46,
    "moneyflow": 170,
}


def source_reference(source):
    return f"https://tushare.pro/document/2?doc_id={DOC_IDS[source]}"


@dataclass(frozen=True)
class Term:
    source: str
    column: str
    basis: str
    source_unit: str
    label: str
    mode: str = "value"

    @property
    def unit(self):
        return "比例" if self.source_unit == "%" else self.source_unit

    @property
    def scale(self):
        return 0.01 if self.source_unit == "%" else 1.0

    @property
    def reference(self):
        return source_reference(self.source)


TERMS: dict[str, Term] = {}


def _register(source, basis, source_unit, items, *, mode="value"):
    prefix = "fi" if source == "fina_indicator" else "fin"
    for column, key, label in items:
        name = f"{prefix}_{key}"
        if name in TERMS:
            raise ValueError(f"重复的财报字段 {name}")
        TERMS[name] = Term(source, column, basis, source_unit, label, mode)


_register(
    "balancesheet",
    "期末",
    "元",
    (
        ("accounts_pay", "notes_and_accounts_payable", "应付票据及应付账款合计"),
        (
            "accounts_receiv_bill",
            "notes_and_accounts_receivable",
            "应收票据及应收账款合计",
        ),
        ("cap_rese", "capital_reserve", "资本公积"),
        ("defer_tax_assets", "deferred_tax_assets", "递延所得税资产"),
        (
            "oth_pay_total",
            "other_payables_total",
            "其他应付款合计，含按当期报表合并列报的项目",
        ),
        (
            "oth_rcv_total",
            "other_receivables_total",
            "其他应收款合计，含按当期报表合并列报的项目",
        ),
        ("surplus_rese", "surplus_reserve", "盈余公积"),
        (
            "total_liab_hldr_eqy",
            "liabilities_and_equity",
            "负债和股东权益总计，与资产总计对账",
        ),
        ("total_nca", "noncurrent_assets", "非流动资产合计"),
        ("total_ncl", "noncurrent_liabilities", "非流动负债合计"),
    ),
)
_register(
    "balancesheet",
    "期末",
    "股",
    (("total_share", "shares_end", "财报期末总股本，按股计，区别于日频股本"),),
)

_register(
    "income",
    "年初至报告期末",
    "元/股",
    (
        ("basic_eps", "basic_eps", "利润表基本每股收益，加权股数口径"),
        ("diluted_eps", "diluted_eps", "利润表稀释每股收益，考虑稀释性潜在普通股"),
    ),
)
_register(
    "income",
    "年初至报告期末",
    "元",
    (
        (
            "total_cogs",
            "total_cost_ytd",
            "供应商营业总成本，含减值影响，区别于剔除减值的 total_opcost",
        ),
        (
            "biz_tax_surchg",
            "taxes_surcharges_ytd",
            "直接披露的税金及附加，不含所得税费用，不能用总成本残差替代",
        ),
        ("non_oper_exp", "nonoperating_expense_ytd", "营业外支出，保留报表原符号"),
        ("non_oper_income", "nonoperating_income_ytd", "营业外收入"),
        ("total_profit", "pretax_profit_ytd", "所得税前利润总额"),
        ("t_compr_income", "comprehensive_income_ytd", "综合收益总额，含其他综合收益"),
        (
            "compr_inc_attr_p",
            "parent_comprehensive_income_ytd",
            "归属母公司股东的综合收益总额",
        ),
    ),
    mode="ytd",
)

_register(
    "cashflow",
    "年初",
    "元",
    (
        (
            "c_cash_equ_beg_period",
            "cash_equivalents_begin",
            "本年期初现金及现金等价物余额",
        ),
    ),
)
_register(
    "cashflow",
    "期末",
    "元",
    (
        (
            "c_cash_equ_end_period",
            "cash_equivalents_end",
            "期末现金及现金等价物余额，与货币资金口径有别",
        ),
    ),
)
_register(
    "cashflow",
    "年初至报告期末",
    "元",
    (
        ("c_fr_oth_operate_a", "other_operating_inflow_ytd", "收到的其他经营活动现金"),
        ("c_inf_fr_operate_a", "operating_inflow_ytd", "经营活动现金流入小计"),
        (
            "n_incr_cash_cash_equ",
            "cash_equivalents_change_ytd",
            "现金及现金等价物净增加额，含汇率影响",
        ),
        (
            "oth_cash_pay_oper_act",
            "other_operating_outflow_ytd",
            "支付的其他经营活动现金",
        ),
        ("st_cash_out_act", "operating_outflow_ytd", "经营活动现金流出小计"),
        ("stot_cashout_fnc_act", "financing_outflow_ytd", "筹资活动现金流出小计"),
        ("stot_inflows_inv_act", "investing_inflow_ytd", "投资活动现金流入小计"),
        ("stot_out_inv_act", "investing_outflow_ytd", "投资活动现金流出小计"),
    ),
    mode="ytd",
)


def _indicators(basis, unit, items):
    # fi_gross_margin 已用于毛利率。原件 gross_margin 是金额。
    _register(
        "fina_indicator",
        basis,
        unit,
        (
            (column, "gross_profit" if column == "gross_margin" else column, label)
            for column, label in items
        ),
    )


_indicators(
    "期末",
    "元",
    (
        ("current_exint", "无息流动负债"),
        ("noncurrent_exint", "无息非流动负债"),
        ("interestdebt", "带息债务，含流动和非流动部分"),
        ("netdebt", "净债务，带息债务扣货币资金，可为负"),
        ("tangible_asset", "有形资产指标，实测接近扣除无形资产、商誉等的归母权益"),
        ("working_capital", "营运资金，流动资产减流动负债"),
        ("invest_capital", "投入资本，带息债务加全部股东权益"),
        ("retained_earnings", "留存收益，盈余公积加未分配利润"),
        ("fixed_assets", "固定资产综合指标，实测含在建工程及投资性房地产"),
    ),
)
_indicators(
    "年初至报告期末",
    "元",
    (
        ("extra_item", "归母净利润中列入非经常性损益的金额"),
        ("profit_dedt", "扣除非经常性损益后的归母净利润"),
        ("gross_margin", "毛利金额，营业收入减营业成本"),
        ("op_income", "经营活动净收益，营业总收入减供应商营业总成本 total_cogs"),
        ("ebit", "息税前利润，采用供应商利息口径"),
    ),
)
_indicators(
    "期末",
    "元/股",
    (
        ("capital_rese_ps", "每股资本公积"),
        ("surplus_rese_ps", "每股盈余公积"),
        ("undist_profit_ps", "每股未分配利润"),
        ("retainedps", "每股留存收益"),
    ),
)
_indicators(
    "年初至报告期末",
    "元/股",
    (
        ("dt_eps", "稀释每股收益，指标表口径"),
        ("diluted2_eps", "按期末股本摊薄的每股归母净利润"),
        ("total_revenue_ps", "每股营业总收入"),
        ("revenue_ps", "每股营业收入"),
        ("ocfps", "每股经营活动净现金流"),
        ("cfps", "每股现金及现金等价物净增加额"),
        ("ebit_ps", "每股息税前利润"),
    ),
)
_indicators(
    "年初至报告期末",
    "次",
    (
        ("ar_turn", "应收账款周转次数，以营业收入衡量"),
        ("ca_turn", "流动资产周转次数"),
        ("fa_turn", "固定资产周转次数"),
        ("assets_turn", "总资产周转次数，未年化"),
    ),
)
_indicators("报告期", "天", (("turn_days", "营业周期，应收账款与存货周转天数之和"),))
_indicators(
    "期末",
    "倍",
    (
        ("current_ratio", "流动资产相对流动负债的倍数，指标表口径"),
        ("assets_to_eqt", "权益乘数，总资产除以全部股东权益"),
        ("debt_to_eqt", "产权比率，总负债除以全部股东权益"),
        ("eqt_to_debt", "归母股东权益对总负债的覆盖倍数"),
        ("tangibleasset_to_debt", "指标表有形资产对总负债的覆盖倍数"),
    ),
)
_indicators(
    "年初至报告期末",
    "倍",
    (
        ("dp_assets_to_eqt", "杜邦权益乘数，平均总资产除以平均归母权益"),
        ("ocf_to_shortdebt", "累计经营净现金流除以期末流动负债"),
        ("ocf_to_debt", "累计经营净现金流除以期末总负债"),
    ),
)

_indicators(
    "期末",
    "%",
    (
        ("debt_to_assets", "资产负债率，指标表口径"),
        ("ca_to_assets", "总资产中的流动资产占比"),
        ("nca_to_assets", "总资产中的非流动资产占比"),
        ("tbassets_to_totalassets", "指标表有形资产占总资产的比例"),
        ("int_to_talcap", "带息债务占投入资本的比例"),
        ("eqt_to_talcapital", "归母权益占投入资本的比例"),
        ("currentdebt_to_debt", "流动负债占总负债的比例"),
        ("longdeb_to_debt", "非流动负债占总负债的比例"),
    ),
)
_indicators(
    "年初至报告期末",
    "%",
    (
        ("cogs_of_sales", "营业成本率，分母为营业收入"),
        ("expense_of_sales", "期间费用率，实测含销售、管理、研发及财务费用"),
        ("profit_to_gr", "含少数股东损益的净利润占营业总收入的比例"),
        ("saleexp_to_gr", "销售费用占营业总收入的比例"),
        ("adminexp_of_gr", "管理费用率，实测含单列的研发费用，分母为营业总收入"),
        ("finaexp_of_gr", "财务费用占营业总收入的比例"),
        ("gc_of_gr", "供应商营业总成本 total_cogs 占营业总收入的比例"),
        ("op_of_gr", "营业利润占营业总收入的比例"),
        ("ebit_of_gr", "息税前利润占营业总收入的比例"),
        ("profit_to_op", "供应商税前利润率，文档写营业收入，实测分母更符合营业总收入"),
        ("roe_waa", "加权平均净资产收益率，按披露权重计算"),
        ("roe_dt", "以扣非归母净利润衡量的净资产收益率"),
        ("npta", "合并净利润相对于平均总资产的收益率"),
        ("roic", "投入资本回报率，供应商税后经营利润口径"),
        ("roa_dp", "杜邦总资产净利率，实测分子为归母净利润"),
    ),
)
_indicators(
    "年化",
    "%",
    (
        ("roe_yearly", "年化净资产收益率，累计值折算一年"),
        ("roa2_yearly", "年化总资产报酬率，分子按息税前利润"),
        ("roa_yearly", "年化总资产净利率，分子按合并净利润"),
    ),
)
_indicators(
    "单季",
    "%",
    (
        ("q_saleexp_to_gr", "单季销售费用占当季营业总收入的比例"),
        ("q_gc_to_gr", "单季供应商营业总成本 total_cogs 占当季营业总收入的比例"),
        ("q_roe", "单季净资产收益率"),
        ("q_dt_roe", "单季扣非净资产收益率"),
        ("q_npta", "单季合并净利润相对于季初末平均总资产的收益率"),
        ("q_ocf_to_sales", "单季经营净现金流占当季营业收入的比例"),
    ),
)
_indicators(
    "累计同比",
    "%",
    (
        ("basic_eps_yoy", "基本每股收益同比增速"),
        ("dt_eps_yoy", "稀释每股收益同比增速"),
        ("cfps_yoy", "每股经营净现金流同比增速，基准列为 ocfps"),
        ("op_yoy", "营业利润同比增速"),
        ("ebt_yoy", "利润总额同比增速"),
        ("netprofit_yoy", "归母净利润同比增速"),
        ("dt_netprofit_yoy", "扣非归母净利润同比增速"),
        ("ocf_yoy", "经营净现金流同比增速"),
        ("roe_yoy", "期末摊薄净资产收益率同比增速，按相对变化计"),
        ("tr_yoy", "营业总收入同比增速"),
        ("or_yoy", "营业收入同比增速"),
    ),
)
_indicators(
    "较上年末", "%", (("bps_yoy", "每股净资产相对上年末的增速，年中基准仍为上年末"),)
)
_indicators("期末同比", "%", (("equity_yoy", "归母净资产较上年同期末的增速"),))
_indicators("单季同比", "%", (("q_sales_yoy", "单季营业收入同比增速"),))
_indicators("单季环比", "%", (("q_op_qoq", "单季营业利润相对上一财季的增速"),))
