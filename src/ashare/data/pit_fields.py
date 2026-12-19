"""财报字段约定。复用一个源科目的多个观察口径，不生成永久的逐日副本。"""

import math
import re
from dataclasses import dataclass

from .catalog import FINANCIAL, STATEMENTS
from .equity_sources import REPORT_STREAMS
from .financial_terms import TERMS
from .wide_terms import wide_fields

FLOW_TABLES = ("income", "cashflow")
NONADDITIVE = {
    "basic_eps",
    "diluted_eps",
    "c_cash_equ_end_period",
    "c_cash_equ_beg_period",
    "end_bal_cash",
    "beg_bal_cash",
    "end_bal_cash_equ",
    "beg_bal_cash_equ",
    "undist_profit",
    "distable_profit",
    "distr_profit_shrhder",
    "conv_copbonds_due_within_1y",
}
MODES = {
    "value": "披露值",
    "ytd": "本年累计",
    "quarter": "单季",
    "ttm": "过去十二个月",
    "yoy": "同比增速",
    "quarter_yoy": "单季同比增速",
    "ttm_yoy": "过去十二个月同比增速",
}
GROWTH = ("yoy", "quarter_yoy", "ttm_yoy")


@dataclass(frozen=True)
class PITField:
    """自定义数值科目。lag 按真实财季回溯，scale 乘到原值；增长率统一用比例。"""

    source: str
    column: str
    mode: str = "value"
    lag: int = 0
    scale: float = 1.0
    unit: str = "元"
    label: str = ""
    company_type: str | None = None
    wide: bool = False
    family: str = "consolidated"

    def __post_init__(self):
        if self.source not in FINANCIAL or not re.fullmatch(
            r"[a-z][a-z0-9_]*", self.column
        ):
            raise ValueError("财报来源或数值列名无效")
        if self.column in {
            "ann_date",
            "f_ann_date",
            "end_date",
            "comp_type",
            "end_type",
            "report_type",
            "update_flag",
            "first_ann_date",
            "ts_code",
            "revision",
            "period_end",
            "observed_at",
            "disclosed_on",
            "visible_after",
            "available_on",
            "kind",
            "applicable",
            "company_type",
            "symbol",
            "ann",
            "actual",
            "barrier",
            "conflict",
            "values",
        }:
            raise ValueError("标识和日期不能当作财报数值")
        if self.mode not in MODES:
            raise ValueError(f"不支持 {self.mode!r} 财报口径")
        if type(self.wide) is not bool:
            raise ValueError("wide 必须是布尔值")
        if self.family != "consolidated" and (
            not self.wide
            or not isinstance(self.family, str)
            or self.source + "_wide_" + self.family not in REPORT_STREAMS
        ):
            raise ValueError("报表分组不存在，母公司和原报单季须指定 wide=True")
        if self.company_type is not None and (
            self.source not in STATEMENTS
            or not isinstance(self.company_type, str)
            or not re.fullmatch(r"(?:[1-9][0-9]*|all)", self.company_type)
        ):
            raise ValueError("只有三张主表可指定数字字符串形式的企业类型或 all")
        if self.mode not in ("value", "yoy") and (
            self.source not in FLOW_TABLES
            or self.column in NONADDITIVE
            or self.family not in ("consolidated", "parent")
        ):
            raise ValueError("累计、单季和 TTM 只支持可加总的利润表或现金流量表流量")
        if type(self.lag) is not int or self.lag < 0:
            raise ValueError("lag 必须是非负整数财季数")
        if not math.isfinite(self.scale) or self.scale <= 0 or not self.unit.strip():
            raise ValueError("单位非空且换算系数必须有限为正")

    @property
    def stream(self):
        """同一企业类型、同一张表独立推进报告期。"""
        source = self.source + ("_wide" if self.wide else "")
        if self.family != "consolidated":
            source += "_" + self.family
        if self.source in STATEMENTS:
            return source, self.company_type or "1"
        return source, None

    @property
    def help(self):
        unit = "比例" if self.mode in GROWTH else self.unit
        return unit, f"{self.label or self.column}（{MODES[self.mode]}）"


PIT_FIELDS = {}
for key, col, label in (
    ("assets", "total_assets", "总资产"),
    ("liabilities", "total_liab", "总负债"),
    ("equity", "total_hldr_eqy_exc_min_int", "归母权益"),
    ("equity_total", "total_hldr_eqy_inc_min_int", "股东权益合计"),
    ("cash", "money_cap", "货币资金"),
    ("receivables", "accounts_receiv", "应收账款"),
    ("payables", "acct_payable", "应付账款"),
    ("inventory", "inventories", "存货"),
    ("current_assets", "total_cur_assets", "流动资产合计"),
    ("current_liabilities", "total_cur_liab", "流动负债合计"),
    ("fixed_assets", "fix_assets", "固定资产"),
    ("fixed_assets_total", "fix_assets_total", "固定资产合计"),
    ("intangibles", "intan_assets", "无形资产"),
    ("construction", "cip_total", "在建工程合计"),
    ("prepayments", "prepayment", "预付款项"),
    ("retained_profit", "undistr_porfit", "未分配利润"),
    ("taxes_payable", "taxes_payable", "应交税费"),
    ("payroll_payable", "payroll_payable", "应付职工薪酬"),
):
    PIT_FIELDS[f"fin_{key}"] = PITField("balancesheet", col, label=label)
    if key in ("assets", "equity", "receivables", "inventory", "cash"):
        PIT_FIELDS[f"fin_{key}_yoy"] = PITField("balancesheet", col, "yoy", label=label)

for source, items in (
    (
        "income",
        (
            ("revenue", "revenue", "营业收入"),
            ("total_revenue", "total_revenue", "营业总收入"),
            ("profit", "n_income", "净利润，含少数股东损益"),
            ("parent_profit", "n_income_attr_p", "归母净利润"),
            ("operating_profit", "operate_profit", "营业利润"),
            ("cost", "oper_cost", "营业成本"),
            ("selling", "sell_exp", "销售费用"),
            ("admin", "admin_exp", "管理费用"),
            ("finance", "fin_exp", "财务费用"),
            ("rd", "rd_exp", "研发费用"),
            ("income_tax", "income_tax", "所得税费用"),
            ("investment_income", "invest_income", "投资收益"),
        ),
    ),
    (
        "cashflow",
        (
            ("operating_cf", "n_cashflow_act", "经营现金流净额"),
            (
                "capex",
                "c_pay_acq_const_fiolta",
                "购建固定资产、无形资产和其他长期资产支付的现金",
            ),
            ("cash_sales", "c_fr_sale_sg", "销售商品和提供劳务收到的现金"),
            ("cash_purchases", "c_paid_goods_s", "购买商品和接受劳务支付的现金"),
            ("payroll", "c_paid_to_for_empl", "支付给职工以及为职工支付的现金"),
            ("investing_cf", "n_cashflow_inv_act", "投资现金流净额"),
            ("financing_cf", "n_cash_flows_fnc_act", "筹资现金流净额"),
            ("cash_taxes", "c_paid_for_taxes", "支付的各项税费"),
        ),
    ),
):
    for key, col, label in items:
        modes = {"ttm": "ttm", "q": "quarter"}
        if key in (
            "revenue",
            "profit",
            "parent_profit",
            "operating_profit",
            "operating_cf",
            "capex",
        ):
            modes.update(ytd="ytd", yoy="yoy", q_yoy="quarter_yoy")
        for suffix, mode in modes.items():
            PIT_FIELDS[f"fin_{key}_{suffix}"] = PITField(source, col, mode, label=label)

for source, items in (
    (
        "fina_indicator",
        (
            ("fi_roe", "roe", "净资产收益率", 0.01, "比例"),
            ("fi_roa", "roa", "总资产报酬率", 0.01, "比例"),
            ("fi_eps", "eps", "基本每股收益", 1.0, "元/股"),
            ("fi_bps", "bps", "每股净资产", 1.0, "元/股"),
            ("fi_quick_ratio", "quick_ratio", "速动比率", 1.0, "倍"),
            ("fi_gross_margin", "grossprofit_margin", "销售毛利率", 0.01, "比例"),
            ("fi_net_margin", "netprofit_margin", "销售净利率", 0.01, "比例"),
        ),
    ),
    (
        "forecast",
        (
            ("forecast_profit_low", "net_profit_min", "预告净利润下限", 10000.0, "元"),
            ("forecast_profit_high", "net_profit_max", "预告净利润上限", 10000.0, "元"),
            ("forecast_growth_low", "p_change_min", "预告变动下限", 0.01, "比例"),
            ("forecast_growth_high", "p_change_max", "预告变动上限", 0.01, "比例"),
        ),
    ),
    (
        "express",
        (
            ("express_revenue", "revenue", "快报营业收入", 1.0, "元"),
            ("express_profit", "n_income", "快报净利润", 1.0, "元"),
            ("express_assets", "total_assets", "快报总资产", 1.0, "元"),
            ("express_roe", "diluted_roe", "快报摊薄净资产收益率", 0.01, "比例"),
        ),
    ),
):
    for key, col, label, scale, unit in items:
        PIT_FIELDS[key] = PITField(source, col, scale=scale, unit=unit, label=label)


# (分子正项、分子减项、分母、说明)。计算前必须检查三者所属报告期完全相同。
RATIOS = {
    "fin_debt_assets": ("fin_liabilities", None, "fin_assets", "总负债 / 总资产"),
    "fin_cash_assets": ("fin_cash", None, "fin_assets", "货币资金 / 总资产"),
    "fin_receivables_assets": (
        "fin_receivables",
        None,
        "fin_assets",
        "应收账款 / 总资产",
    ),
    "fin_inventory_assets": ("fin_inventory", None, "fin_assets", "存货 / 总资产"),
    "fin_current_ratio": (
        "fin_current_assets",
        None,
        "fin_current_liabilities",
        "流动资产 / 流动负债",
    ),
    "fin_operating_margin_ttm": (
        "fin_operating_profit_ttm",
        None,
        "fin_revenue_ttm",
        "TTM 营业利润率",
    ),
    "fin_gross_margin_ttm": (
        "fin_revenue_ttm",
        "fin_cost_ttm",
        "fin_revenue_ttm",
        "TTM 毛利率",
    ),
    "fin_cf_sales_ttm": (
        "fin_operating_cf_ttm",
        None,
        "fin_revenue_ttm",
        "TTM 经营现金流净额 / 营业收入",
    ),
    "fin_cash_conversion_ttm": (
        "fin_cash_sales_ttm",
        None,
        "fin_revenue_ttm",
        "TTM 销售回款 / 营业收入",
    ),
    "fin_accruals_assets": (
        "fin_profit_ttm",
        "fin_operating_cf_ttm",
        "fin_assets",
        "TTM 净利润减经营现金流净额 / 期末总资产",
    ),
}
for name, term in TERMS.items():
    if name in PIT_FIELDS or name in RATIOS:
        raise ValueError(f"财报字段重名 {name}")
    PIT_FIELDS[name] = PITField(
        term.source,
        term.column,
        term.mode,
        scale=term.scale,
        unit=term.unit,
        label=term.label,
    )

PIT_HELP = {name: spec.help for name, spec in PIT_FIELDS.items()}
PIT_HELP.update({name: ("比例", values[-1]) for name, values in RATIOS.items()})

# 第一版目录仍作为固定下载契约。完整报表由另一套独立的首次快照回放。
WIDE_FIELDS, WIDE_META = wide_fields(PITField, PIT_FIELDS)
WIDE_HELP = {name: spec.help for name, spec in WIDE_FIELDS.items()}
ALL_SPECS = PIT_FIELDS | WIDE_FIELDS
ALL_PIT = PIT_HELP | WIDE_HELP
