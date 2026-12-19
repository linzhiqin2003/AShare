"""对全列接口中易混淆的指标做独立尺度核对。只读原始档案，不建交易信号。"""

import argparse
import json

import numpy as np

import ashare.data as ad
from ashare.data.pit_fields import WIDE_FIELDS
from bench.data.check_financial_units import Samples, compare


def references(t):
    i, c, b, f = t.i, t.c, t.b, t.f
    q = t.single

    def n(x):
        return np.nan_to_num(x, nan=0.0)

    net = i.n_income_attr_p
    sales = i.revenue
    rev = i.total_revenue
    cash = c.n_cashflow_act
    inv = b.inventories
    income = i.operate_profit
    pretax = i.total_profit
    debt = b.total_liab
    cur = b.total_cur_liab
    # 不用这些近似残差补缺。以候选式分开辨认供应商定义与单位。
    return {
        "cash_ratio": (
            n(b.money_cap) + n(b.trad_asset) + n(b.notes_receiv) + n(b.accounts_receiv)
        )
        / cur,
        "invturn_days": 90 * t.q / f.inv_turn,
        "arturn_days": 90 * t.q / f.ar_turn,
        "inv_turn": i.oper_cost / t.avg(inv),
        "valuechange_income": n(i.fv_value_chg_gain)
        + n(i.invest_income)
        + n(i.forex_gain),
        "interst_income": f.ebit - pretax,
        "daa": n(c.depr_fa_coga_dpba)
        + n(c.amort_intang_assets)
        + n(c.lt_amort_deferred_exp),
        "ebitda": f.ebit + f.daa,
        "fcff": f.fcff_ps * b.total_share,
        "fcfe": f.fcfe_ps * b.total_share,
        "networking_capital": b.total_cur_assets - n(b.money_cap) - f.current_exint,
        "fcff_ps": f.fcff / b.total_share,
        "fcfe_ps": f.fcfe / b.total_share,
        "impai_ttm": i.assets_impair_loss / rev,
        "roe_avg": f.roe / 100,
        "opincome_of_ebt": f.op_income / pretax,
        "investincome_of_ebt": f.valuechange_income / pretax,
        "n_op_profit_of_ebt": (n(i.non_oper_income) - n(i.non_oper_exp)) / pretax,
        "tax_to_ebt": i.income_tax / pretax,
        "dtprofit_to_profit": f.profit_dedt / net,
        "salescash_to_or": c.c_fr_sale_sg / sales,
        "ocf_to_or": cash / sales,
        "ocf_to_opincome": cash / f.op_income,
        "capitalized_to_da": c.c_pay_acq_const_fiolta / f.daa,
        "eqt_to_interestdebt": b.total_hldr_eqy_exc_min_int / f.interestdebt,
        "tangasset_to_intdebt": f.tangible_asset / f.interestdebt,
        "tangibleasset_to_netdebt": f.tangible_asset / f.netdebt,
        "ocf_to_interestdebt": cash / f.interestdebt,
        "ocf_to_netdebt": cash / f.netdebt,
        "ebit_to_interest": f.ebit / f.interst_income,
        "longdebt_to_workingcapital": b.total_ncl / f.working_capital,
        "ebitda_to_debt": f.ebitda / debt,
        "profit_prefin_exp": income + n(i.fin_exp),
        "non_op_profit": pretax - income,
        "op_to_ebt": income / pretax,
        "nop_to_ebt": f.non_op_profit / pretax,
        "ocf_to_profit": cash / income,
        "cash_to_liqdebt": b.money_cap / cur,
        "cash_to_liqdebt_withinterest": b.money_cap / (cur - f.current_exint),
        "op_to_liqdebt": income / cur,
        "op_to_debt": income / debt,
        "roic_yearly": f.roic / 100 * 4 / t.q,
        "total_fa_trun": rev / t.avg(f.fixed_assets),
        "q_opincome": q(f.op_income),
        "q_investincome": q(f.valuechange_income),
        "q_dtprofit": q(f.profit_dedt),
        "q_eps": q(net) / b.total_share,
        "q_netprofit_margin": q(i.n_income) / q(sales),
        "q_gsprofit_margin": 1 - q(i.oper_cost) / q(sales),
        "q_exp_to_sales": q(n(i.admin_exp) + n(i.rd_exp) + n(i.sell_exp) + n(i.fin_exp))
        / q(sales),
        "q_profit_to_gr": q(i.n_income) / q(rev),
        "q_adminexp_to_gr": q(i.admin_exp + n(i.rd_exp)) / q(rev),
        "q_finaexp_to_gr": q(i.fin_exp) / q(rev),
        "q_impair_to_gr_ttm": q(i.assets_impair_loss) / q(rev),
        "q_op_to_gr": q(income) / q(rev),
        "q_opincome_to_ebt": f.q_opincome / q(pretax),
        "q_investincome_to_ebt": f.q_investincome / q(pretax),
        "q_dtprofit_to_profit": f.q_dtprofit / q(net),
        "q_salescash_to_or": q(c.c_fr_sale_sg) / q(sales),
        "q_ocf_to_or": q(cash) / f.q_opincome,
        "assets_yoy": b.total_assets / t.before(b.total_assets) - 1,
        "eqt_yoy": b.total_hldr_eqy_exc_min_int / t.before(b.total_hldr_eqy_exc_min_int)
        - 1,
        "q_gr_yoy": t.growth(q(rev)),
        "q_gr_qoq": t.growth(q(rev), 1),
        "q_sales_qoq": t.growth(q(sales), 1),
        "q_op_yoy": t.growth(q(income)),
        "q_profit_yoy": t.growth(q(i.n_income)),
        "q_profit_qoq": t.growth(q(i.n_income), 1),
        "q_netprofit_yoy": t.growth(q(net)),
        "q_netprofit_qoq": t.growth(q(net), 1),
        "rd_exp": i.rd_exp,
    }


def examine(ds):
    t = Samples(ds, wide=True)
    result = {}
    with np.errstate(all="ignore"):
        for col, ref in references(t).items():
            src = getattr(t.f, col)
            spec = WIDE_FIELDS["fi_" + col]
            actual = src * spec.scale
            result[col] = dict(
                source_scale=spec.scale,
                overall=compare(actual, ref, t.sample),
                yearly={
                    str(y): compare(actual, ref, t.periods // 10000 == y)
                    for y in range(2016, 2025)
                },
            )
    expected = {
        spec.column for spec in WIDE_FIELDS.values() if spec.source == "fina_indicator"
    }
    if set(result) != expected:
        raise ValueError("完整列指标独立对照有遗漏")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root")
    args = p.parse_args()
    print(
        json.dumps(
            examine(ad.open(args.root, stock_fields="raw")),
            ensure_ascii=False,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
