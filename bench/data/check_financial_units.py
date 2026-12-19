"""按公司和报告期对齐实测单位。独立于因子时点回放，不用于生成交易信号。"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl

import ashare.data as ad
from ashare.data.catalog import SYMBOL_ALIASES

SOURCES = {"i": "income", "b": "balancesheet", "c": "cashflow", "f": "fina_indicator"}
ALIASES = {a["old"]: a["new"] for a in SYMBOL_ALIASES}


def originals(ds, src, *, wide=False):
    scans = []
    key = src + "_wide" if wide else src
    for part, vs in ds._research.versions(key).items():
        if not "20140331" <= part <= "20241231" or not vs[0].rows:
            continue
        df = pl.scan_parquet(vs[0].path)
        if src != "fina_indicator":
            df = df.filter(
                (pl.col("comp_type") == "1") & (pl.col("report_type") == "1")
            )
        scans.append(df)
    if not scans:
        raise ValueError(f"缺少 {src} 归档")
    df = pl.concat(scans, how="diagonal_relaxed")
    columns = [
        k
        for k, dtype in df.collect_schema().items()
        if dtype.is_numeric() and k not in ("update_flag", "end_type", "f_ann_date")
    ]
    keys = ["ts_code", "end_date"]
    return (
        df.filter(pl.col("ann_date") >= pl.col("end_date"))
        .select(
            pl.col("ts_code").replace(ALIASES),
            "end_date",
            "ann_date",
            *(["f_ann_date"] if src == "income" else []),
            *[pl.col(k).cast(pl.Float64) for k in columns],
        )
        .sort(*keys, "ann_date", maintain_order=True)
        .unique(keys, keep="first", maintain_order=True)
        .collect()
    )


class Samples:
    def __init__(self, ds, *, wide=False):
        keys = ["ts_code", "end_date"]
        data = {abbr: originals(ds, src, wide=wide) for abbr, src in SOURCES.items()}
        base = data["b"].select(keys)
        for abbr, frame in data.items():
            a = base.join(
                frame, on=keys, how="left", maintain_order="left", validate="1:1"
            )
            setattr(
                self,
                abbr,
                SimpleNamespace(
                    **{k: a[k].to_numpy() for k in a.columns if k not in keys}
                ),
            )
        periods = base["end_date"].cast(pl.Int64).to_numpy()
        self.periods = periods
        self.codes = base["ts_code"].to_numpy()
        self.q = periods // 100 % 100 // 3
        self.sample = periods >= 20160101
        self.ix = (
            np.unique(self.codes, return_inverse=True)[1] * 100000
            + periods // 10000 * 4
            + self.q
        )
        assert np.all(np.diff(self.ix) > 0)
        self.indexers = {}

    def lag(self, x, k=1):
        key = k if isinstance(k, int) else "start"
        if key not in self.indexers:
            t = self.ix - k
            j = self.ix.searchsorted(t)
            self.indexers[key] = (self.ix[j] == t, j)
        valid, j = self.indexers[key]
        return np.where(valid, x[j], np.nan)

    def before(self, x):
        return self.lag(x, self.q)

    def avg(self, x):
        return (x + self.before(x)) / 2

    def single(self, x):
        return np.where(self.q == 1, x, x - self.lag(x))

    def growth(self, x, lag=4):
        prior = self.lag(x, lag)
        return (x - prior) / np.abs(prior)


def checks(t):
    i, b, c, f = t.i, t.b, t.c, t.f
    ta = b.total_assets
    equity = b.total_hldr_eqy_inc_min_int
    parent = b.total_hldr_eqy_exc_min_int
    debt = b.total_liab
    current = b.total_cur_assets
    short = b.total_cur_liab
    shares = b.total_share
    sales = i.revenue
    revenue = i.total_revenue
    profit = i.n_income
    attributable = i.n_income_attr_p
    cash = c.n_cashflow_act
    avg = t.avg
    g = t.growth
    q = t.single

    # 只在独立复算的可选加项中按报表空列为零近似，绝不修改待核字段本身。
    def n(x):
        return np.where(np.isnan(x), 0, x)

    def mean_quarter(x):
        return (x + t.lag(x)) / 2

    def source(table, items):
        for name, (ref, reason) in items.items():
            yield table, name, ref, reason

    yield from source(
        "balancesheet",
        {
            "accounts_pay": (
                n(b.notes_payable) + n(b.acct_payable),
                "应付票据与应付账款相加",
            ),
            "accounts_receiv_bill": (
                n(b.notes_receiv) + n(b.accounts_receiv),
                "应收票据与应收账款相加",
            ),
            "cap_rese": (shares * f.capital_rese_ps, "期末股本乘每股资本公积"),
            "defer_tax_assets": (
                parent
                - n(b.intan_assets)
                - n(b.goodwill)
                - n(b.lt_amor_exp)
                - n(b.r_and_d)
                - f.tangible_asset,
                "从归母权益扣除无形资产、商誉、长期待摊、开发支出和指标表有形资产反推",
            ),
            "oth_pay_total": (
                n(b.oth_payable) + n(b.int_payable) + n(b.div_payable),
                "其他应付款及应付利息、股利之和，受列报差异影响",
            ),
            "oth_rcv_total": (
                n(b.oth_receiv) + n(b.int_receiv) + n(b.div_receiv),
                "其他应收款及应收利息、股利之和，受列报差异影响",
            ),
            "surplus_rese": (shares * f.surplus_rese_ps, "期末股本乘每股盈余公积"),
            "total_liab_hldr_eqy": (ta, "与总资产核对资产负债恒等式"),
            "total_nca": (ta - current, "总资产减流动资产"),
            "total_ncl": (debt - short, "总负债减流动负债"),
            "total_share": (
                revenue / f.total_revenue_ps,
                "营业总收入除以每股营业总收入",
            ),
        },
    )
    yield from source(
        "income",
        {
            "basic_eps": (f.eps, "指标表基本每股收益"),
            "diluted_eps": (f.dt_eps, "指标表稀释每股收益"),
            "total_cogs": (revenue - f.op_income, "营业总收入减指标表经营净收益"),
            "biz_tax_surchg": (
                i.total_cogs
                - i.oper_cost
                - n(i.fin_exp)
                - n(i.sell_exp)
                - n(i.admin_exp)
                - n(i.rd_exp)
                - np.where(t.periods < 20190101, n(i.assets_impair_loss), 0),
                "营业总成本扣除营业成本及费用，旧报表另扣减值",
            ),
            "non_oper_exp": (
                i.operate_profit + n(i.non_oper_income) - i.total_profit,
                "营业利润加营业外收入减利润总额",
            ),
            "non_oper_income": (
                i.total_profit + n(i.non_oper_exp) - i.operate_profit,
                "利润总额加营业外支出减营业利润",
            ),
            "total_profit": (profit + i.income_tax, "含少数股东的净利润加所得税"),
            "t_compr_income": (
                profit + n(i.oth_compr_income),
                "合并净利润加其他综合收益",
            ),
            "compr_inc_attr_p": (
                i.t_compr_income - n(i.compr_inc_attr_m_s),
                "综合收益总额减少数股东综合收益",
            ),
        },
    )
    yield from source(
        "cashflow",
        {
            "c_cash_equ_beg_period": (
                c.c_cash_equ_end_period - c.n_incr_cash_cash_equ,
                "期末余额减年内净增加额",
            ),
            "c_cash_equ_end_period": (
                c.c_cash_equ_beg_period + c.n_incr_cash_cash_equ,
                "期初余额加年内净增加额",
            ),
            "c_fr_oth_operate_a": (
                c.c_inf_fr_operate_a - n(c.c_fr_sale_sg) - n(c.recp_tax_rends),
                "经营流入减销售回款和税费返还",
            ),
            "c_inf_fr_operate_a": (cash + c.st_cash_out_act, "经营净现金流加经营流出"),
            "n_incr_cash_cash_equ": (
                cash
                + c.n_cashflow_inv_act
                + c.n_cash_flows_fnc_act
                + n(c.eff_fx_flu_cash),
                "经营、投资、筹资净流量及汇率影响之和",
            ),
            "oth_cash_pay_oper_act": (
                c.st_cash_out_act
                - n(c.c_paid_goods_s)
                - n(c.c_paid_to_for_empl)
                - n(c.c_paid_for_taxes),
                "经营流出减采购、职工及税费支付",
            ),
            "st_cash_out_act": (c.c_inf_fr_operate_a - cash, "经营流入减经营净现金流"),
            "stot_cashout_fnc_act": (
                c.stot_cash_in_fnc_act - c.n_cash_flows_fnc_act,
                "筹资流入减筹资净现金流",
            ),
            "stot_inflows_inv_act": (
                c.n_cashflow_inv_act + c.stot_out_inv_act,
                "投资净现金流加投资流出",
            ),
            "stot_out_inv_act": (
                c.stot_inflows_inv_act - c.n_cashflow_inv_act,
                "投资流入减投资净现金流",
            ),
        },
    )

    # 以下指标对照式统一以目标单位表示。百分数换算由登记表单独提供。
    yield from source(
        "fina_indicator",
        {
            "dt_eps": (i.diluted_eps, "利润表稀释每股收益"),
            "total_revenue_ps": (revenue / shares, "营业总收入除以期末股本"),
            "revenue_ps": (sales / shares, "营业收入除以期末股本"),
            "capital_rese_ps": (b.cap_rese / shares, "资本公积除以期末股本"),
            "surplus_rese_ps": (b.surplus_rese / shares, "盈余公积除以期末股本"),
            "undist_profit_ps": (b.undistr_porfit / shares, "未分配利润除以期末股本"),
            "extra_item": (attributable - f.profit_dedt, "归母净利润减扣非归母净利润"),
            "profit_dedt": (attributable - f.extra_item, "归母净利润减非经常性损益"),
            "gross_margin": (sales - i.oper_cost, "营业收入减营业成本"),
            "current_ratio": (current / short, "流动资产除以流动负债"),
            "ar_turn": (sales / avg(b.accounts_receiv), "营业收入除以平均应收账款"),
            "ca_turn": (revenue / avg(current), "营业总收入除以平均流动资产"),
            "fa_turn": (revenue / avg(b.fix_assets), "营业总收入除以平均固定资产"),
            "assets_turn": (revenue / avg(ta), "营业总收入除以平均总资产"),
            "op_income": (revenue - i.total_cogs, "营业总收入减营业总成本"),
            "ebit": (f.ebit_of_gr * revenue / 100, "息税前利润率乘营业总收入"),
            "current_exint": (
                short
                - n(b.st_borr)
                - n(b.non_cur_liab_due_1y)
                - n(b.st_bonds_payable)
                - n(b.trading_fl),
                "流动负债扣除短借、一年内到期部分、短期债券和交易性金融负债",
            ),
            "noncurrent_exint": (
                debt - f.interestdebt - f.current_exint,
                "总负债减带息债务与无息流动负债",
            ),
            "interestdebt": (
                debt - f.current_exint - f.noncurrent_exint,
                "总负债减两类无息负债",
            ),
            "netdebt": (f.interestdebt - b.money_cap, "带息债务减货币资金"),
            "tangible_asset": (
                parent
                - n(b.intan_assets)
                - n(b.goodwill)
                - n(b.lt_amor_exp)
                - n(b.defer_tax_assets)
                - n(b.r_and_d),
                "归母权益减无形资产、商誉、长期待摊、递延所得税资产及开发支出",
            ),
            "working_capital": (current - short, "流动资产减流动负债"),
            "invest_capital": (
                f.interestdebt + equity,
                "带息债务加含少数股东权益的股东权益",
            ),
            "retained_earnings": (
                n(b.undistr_porfit) + n(b.surplus_rese),
                "未分配利润加盈余公积",
            ),
            "diluted2_eps": (attributable / shares, "归母净利润除以期末股本"),
            "ocfps": (cash / shares, "经营净现金流除以期末股本"),
            "retainedps": (f.retained_earnings / shares, "留存收益除以期末股本"),
            "cfps": (
                c.n_incr_cash_cash_equ / shares,
                "现金及现金等价物净增加额除以期末股本",
            ),
            "ebit_ps": (f.ebit / shares, "息税前利润除以期末股本"),
        },
    )

    yield from source(
        "fina_indicator",
        {
            "cogs_of_sales": (i.oper_cost / sales, "营业成本占营业收入"),
            "expense_of_sales": (
                (n(i.admin_exp) + n(i.sell_exp) + n(i.rd_exp) + n(i.fin_exp)) / sales,
                "销售、管理、研发、财务费用之和占营业收入",
            ),
            "profit_to_gr": (profit / revenue, "合并净利润占营业总收入"),
            "saleexp_to_gr": (i.sell_exp / revenue, "销售费用占营业总收入"),
            "adminexp_of_gr": (
                (i.admin_exp + n(i.rd_exp)) / revenue,
                "管理费用和研发费用之和占营业总收入",
            ),
            "finaexp_of_gr": (i.fin_exp / revenue, "财务费用占营业总收入"),
            "gc_of_gr": (i.total_cogs / revenue, "营业总成本占营业总收入"),
            "op_of_gr": (i.operate_profit / revenue, "营业利润占营业总收入"),
            "ebit_of_gr": (f.ebit / revenue, "息税前利润占营业总收入"),
            "roe_waa": (
                attributable / avg(parent),
                "以平均归母权益作量级对照，加权分母不能从期末数严格重建",
            ),
            "roe_dt": (f.profit_dedt / avg(parent), "扣非归母净利润除以平均归母权益"),
            "npta": (profit / avg(ta), "合并净利润除以平均总资产"),
            "roic": (
                f.ebit * (1 - i.income_tax / i.total_profit) / avg(f.invest_capital),
                "按实际所得税率估算税后息税前利润，除以平均投入资本",
            ),
            "roe_yearly": (f.roe / 100 * 4 / t.q, "累计净资产收益率按已过季度折算一年"),
            "roa2_yearly": (
                f.ebit / avg(ta) * 4 / t.q,
                "息税前利润除以平均总资产后年化",
            ),
            "debt_to_assets": (debt / ta, "总负债占总资产"),
            "assets_to_eqt": (ta / equity, "总资产除以全部股东权益"),
            "dp_assets_to_eqt": (avg(ta) / avg(parent), "平均总资产除以平均归母权益"),
            "ca_to_assets": (current / ta, "流动资产占总资产"),
            "nca_to_assets": (b.total_nca / ta, "非流动资产占总资产"),
            "tbassets_to_totalassets": (
                f.tangible_asset / ta,
                "指标表有形资产占总资产",
            ),
            "int_to_talcap": (f.interestdebt / f.invest_capital, "带息债务占投入资本"),
            "eqt_to_talcapital": (parent / f.invest_capital, "归母权益占投入资本"),
            "currentdebt_to_debt": (short / debt, "流动负债占总负债"),
            "longdeb_to_debt": (b.total_ncl / debt, "非流动负债占总负债"),
            "ocf_to_shortdebt": (cash / short, "经营净现金流除以流动负债"),
            "debt_to_eqt": (debt / equity, "总负债除以全部股东权益"),
            "eqt_to_debt": (parent / debt, "归母权益除以总负债"),
            "tangibleasset_to_debt": (
                f.tangible_asset / debt,
                "指标表有形资产除以总负债",
            ),
            "ocf_to_debt": (cash / debt, "经营净现金流除以总负债"),
            "turn_days": (
                90 * t.q * (1 / f.ar_turn + avg(b.inventories) / i.oper_cost),
                "按每季 90 天估算应收账款与存货周转天数之和",
            ),
            "roa_yearly": (
                profit / avg(ta) * 4 / t.q,
                "合并净利润除以平均总资产后年化",
            ),
            "roa_dp": (attributable / avg(ta), "归母净利润除以平均总资产"),
            "fixed_assets": (
                n(b.fix_assets_total) + n(b.cip_total) + n(b.invest_real_estate),
                "固定资产合计、在建工程合计和投资性房地产相加",
            ),
            "profit_to_op": (
                i.total_profit / revenue,
                "利润总额除以营业总收入，另做分母差异检验",
            ),
            "q_saleexp_to_gr": (
                q(i.sell_exp) / q(revenue),
                "单季销售费用占单季营业总收入",
            ),
            "q_gc_to_gr": (
                q(i.total_cogs) / q(revenue),
                "单季营业总成本占单季营业总收入",
            ),
            "q_roe": (
                q(attributable) / mean_quarter(parent),
                "单季归母净利润除以季初末平均归母权益",
            ),
            "q_dt_roe": (
                q(f.profit_dedt) / mean_quarter(parent),
                "单季扣非归母净利润除以季初末平均归母权益",
            ),
            "q_npta": (
                q(profit) / mean_quarter(ta),
                "单季合并净利润除以季初末平均总资产",
            ),
            "q_ocf_to_sales": (q(cash) / q(sales), "单季经营净现金流除以单季营业收入"),
            "basic_eps_yoy": (g(i.basic_eps), "基本每股收益同比"),
            "dt_eps_yoy": (g(i.diluted_eps), "稀释每股收益同比"),
            "cfps_yoy": (g(f.ocfps), "每股经营现金流同比，对照列为 ocfps"),
            "op_yoy": (g(i.operate_profit), "营业利润同比"),
            "ebt_yoy": (g(i.total_profit), "利润总额同比"),
            "netprofit_yoy": (g(attributable), "归母净利润同比"),
            "dt_netprofit_yoy": (g(f.profit_dedt), "扣非归母净利润同比"),
            "ocf_yoy": (g(cash), "经营净现金流同比"),
            "roe_yoy": (g(attributable / parent), "期末摊薄净资产收益率同比增速"),
            "bps_yoy": (g(f.bps, t.q), "每股净资产较上年末的变化"),
            "tr_yoy": (g(revenue), "营业总收入同比"),
            "or_yoy": (g(sales), "营业收入同比"),
            "q_sales_yoy": (g(q(sales)), "单季营业收入同比"),
            "q_op_qoq": (g(q(i.operate_profit), 1), "单季营业利润环比"),
            "equity_yoy": (g(parent), "归母股东权益同比"),
        },
    )


def compare(actual, ref, mask):
    # 排除两边为零或接近零的对照组，避免全零样本主导换算判断。
    valid = (
        mask
        & np.isfinite(actual)
        & np.isfinite(ref)
        & (np.abs(ref) > 1e-6)
        & (np.abs(actual) > 1e-6)
    )
    ratio = actual[valid] / ref[valid]
    if ratio.size == 0:
        raise ValueError("缺少非零可比样本")
    return dict(
        comparable=int(ratio.size),
        median_ratio=float(np.median(ratio)),
        within_5pct=float(np.mean(np.abs(ratio - 1) <= 0.05)),
        within_1permil=float(np.mean(np.abs(ratio - 1) <= 0.001)),
    )


def audit(t, specs):
    tables = {k: getattr(t, v) for v, k in SOURCES.items()}
    out = []
    with np.errstate(divide="ignore", invalid="ignore"):
        for table, col, ref, note in checks(t):
            actual = getattr(tables[table], col)
            scale = specs[table, col]
            scaled = actual * scale
            metrics = compare(scaled, ref, t.sample)
            # 防止样本内单位发生切换，整段中位数却刚好接近 1。
            metrics["years"] = {
                str(year): compare(scaled, ref, t.periods // 10000 == year)
                for year in range(2016, 2025)
            }
            if col == "biz_tax_surchg":
                metrics["through_2018"] = compare(
                    actual * scale, ref, t.sample & (t.periods < 20190101)
                )
                metrics["since_2019"] = compare(
                    actual * scale, ref, t.sample & (t.periods >= 20190101)
                )
            usable = t.sample & np.isfinite(actual)
            out.append(
                dict(
                    source=table,
                    column=col,
                    scale=scale,
                    reference=note,
                    finite=int(usable.sum()),
                    zeros=int((usable & (actual == 0)).sum()),
                    **metrics,
                )
            )
        separate = t.sample & (
            np.abs(t.i.revenue - t.i.total_revenue) > 0.01 * np.abs(t.i.total_revenue)
        )
        contrast = {
            name: compare(
                t.f.profit_to_op / 100, t.i.total_profit / getattr(t.i, name), separate
            )
            for name in ("revenue", "total_revenue")
        }
    if len(out) != len(specs) or set((x["source"], x["column"]) for x in out) != set(
        specs
    ):
        raise ValueError("待核实的源列与核对式不一致")
    return dict(samples=int(t.sample.sum()), items=out, profit_to_op=contrast)


async def cost_check(t, source=None, *, archive=None):
    """只为核对税金补查默认未返回的另一种总成本。对不上原始披露的记录不参与。"""
    if (source is None) == (archive is None):
        raise ValueError("总成本核对需要且只接受一种来源")
    local_versions = archive.versions("income_wide") if archive is not None else {}
    ids = ["ts_code", "end_date", "ann_date", "f_ann_date"]
    cols = [
        "total_cogs",
        "oper_cost",
        "sell_exp",
        "admin_exp",
        "rd_exp",
        "fin_exp",
        "biz_tax_surchg",
    ]
    extra = ["total_opcost", "credit_impa_loss", "assets_impair_loss"]
    fields = ",".join([*ids, "report_type", "comp_type", *cols, *extra])
    frames = []
    calls = 0
    for year in range(2019, 2025):
        for quarter in ("0331", "0630", "0930", "1231"):
            period = f"{year}{quarter}"
            if archive is not None:
                revisions = local_versions.get(period)
                if not revisions or not revisions[0].rows:
                    raise ValueError(f"缺少利润表宽表首版 {period}")
                part = pl.read_parquet(revisions[0].path, columns=fields.split(","))
            else:
                fetched = await source.fetch(
                    "income_vip",
                    {"period": period, "report_type": "1"},
                    fields=fields,
                    page_size=5000,
                    timeout=120,
                )
                calls += fetched.calls
                part = fetched.table
            if (
                not part.height
                or not part["end_date"].eq(period).fill_null(False).all()
            ):
                raise ValueError(f"利润表补充核对分区不完整 {period}")
            frames.append(
                part.filter(
                    (pl.col("report_type") == "1") & (pl.col("comp_type") == "1")
                ).select(
                    pl.col("ts_code").replace(ALIASES),
                    "end_date",
                    "ann_date",
                    "f_ann_date",
                    *[pl.col(k).cast(pl.Float64) for k in cols + extra],
                )
            )
    # 只有证券、财季、两种公告日期及七个原始科目都吻合，且补充数字没有歧义才纳入。
    keys = ids + cols
    supplemental = (
        pl.concat(frames)
        .unique()
        .filter(pl.len().over(*keys) == 1)
        .with_columns(pl.lit(True).alias("matched"))
    )
    local = pl.DataFrame(
        {
            "ts_code": t.codes,
            "end_date": t.periods.astype("U8"),
            "ann_date": t.i.ann_date.tolist(),
            "f_ann_date": t.i.f_ann_date.tolist(),
            **{k: getattr(t.i, k) for k in cols},
        }
    ).with_columns(pl.col(pl.Float64).fill_nan(None))
    aligned = local.join(
        supplemental,
        on=keys,
        how="left",
        nulls_equal=True,
        validate="m:1",
        maintain_order="left",
    )
    i = t.i

    def z(a):
        return np.where(np.isnan(a), 0, a)

    costs = aligned["total_opcost"].to_numpy()
    newer = t.periods >= 20190101
    comparison = np.where(newer, costs, i.total_cogs - z(i.assets_impair_loss))
    tax = (
        comparison
        - i.oper_cost
        - z(i.sell_exp)
        - z(i.admin_exp)
        - z(i.rd_exp)
        - z(i.fin_exp)
    )
    have = aligned["matched"].fill_null(False).to_numpy()
    recorded = aligned["ann_date"].is_not_null().to_numpy()
    # 不推断方向，不替代原值。按正负号分列观察，防止把减值损失当成费用再扣一次。
    gap = i.total_cogs - costs
    impairments = z(aligned["credit_impa_loss"].to_numpy()) + z(
        aligned["assets_impair_loss"].to_numpy()
    )
    yearly = {}
    for year in range(2016, 2025):
        mask = t.periods // 10000 == year
        row = compare(i.biz_tax_surchg, tax, mask)
        if year >= 2019:
            row.update(
                local=int(np.sum(mask & recorded)),
                matched=int(np.sum(mask & have)),
                alternate_cost=int(np.sum(mask & np.isfinite(costs))),
                gap_vs_impairment=compare(gap, impairments, mask),
                gap_vs_negative_impairment=compare(gap, -impairments, mask),
            )
        yearly[str(year)] = row
    return dict(
        source="income_wide" if archive is not None else "income_vip",
        periods=24,
        calls=calls,
        reference="2016–2018 营业总成本扣减值，2019 年起用不含两类减值的 total_opcost，再减营业成本及四项费用",
        years=yearly,
        quarters={
            str(p): compare(i.biz_tax_surchg, tax, t.periods == p)
            for p in np.unique(t.periods[newer & t.sample])
        },
        since_2019=compare(i.biz_tax_surchg, tax, newer),
        overall=compare(i.biz_tax_surchg, tax, t.sample),
        gap_vs_impairment=compare(gap, impairments, newer),
        gap_vs_negative_impairment=compare(gap, -impairments, newer),
    )


async def check_remote_cost(t):
    from ashare.data.sources import Tushare

    async with Tushare(rate=60, concurrency=1, budget=100, retries=2) as client:
        return await cost_check(t, client)


def main():
    from ashare.data.financial_terms import TERMS

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path)
    cost = p.add_mutually_exclusive_group()
    cost.add_argument(
        "--with-local-cost-check",
        action="store_true",
        help="用独立归档的利润表宽表首版复核补充总成本，不联网",
    )
    cost.add_argument(
        "--with-cost-check",
        action="store_true",
        help="联网只读核对 2019–2024 年利润表第二种营业总成本，不写档案",
    )
    args = p.parse_args()
    ds = ad.open(args.root, stock_fields="raw")
    samples = Samples(ds)
    specs = {(item.source, item.column): item.scale for item in TERMS.values()}
    result = audit(samples, specs)
    if args.with_cost_check:
        result["cost_check"] = asyncio.run(check_remote_cost(samples))
    if args.with_local_cost_check:
        result["cost_check"] = asyncio.run(cost_check(samples, archive=ds._research))
    result["version"] = ds.research_version
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    if "cost_check" in result:
        for year, row in result["cost_check"]["years"].items():
            if not (0.95 <= row["median_ratio"] <= 1.05 and row["within_5pct"] > 0.80):
                raise SystemExit(f"需人工核查 {year} 税金及附加对照式")
    # 关注数量级：每个非零样本中位比应接近 1，不能偏到 0.01、100 等。
    # 税金及附加另看可比列报期，后期总成本不再假设可完整拆分。
    for row in result["items"]:
        score = row.get("through_2018", row)
        if not (0.95 <= score["median_ratio"] <= 1.05 and score["within_5pct"] > 0.80):
            raise SystemExit(f"需人工核查 {row['source']}.{row['column']}")


if __name__ == "__main__":
    main()
