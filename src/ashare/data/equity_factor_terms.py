"""成品因子以供应商因子名查询。经济主题与数值刻度分开，避免与原始财务指标混淆。"""


def _terms():
    yield "量价公式", {f"alpha101_{i}": f"Alpha101 第 {i} 式" for i in range(1, 102)}
    yield (
        "规模",
        {"size": "总市值负对数", "float_size": "流通市值规模", "nl_size": "非线性规模"},
    )
    yield (
        "反转",
        {
            "price_dist": "距上方整数价位的距离",
            "rsi": "相对强弱反转",
            "small_cap_reversal_21d": "小市值月度反转",
        },
    )
    yield (
        "成长",
        {
            "asset_growth_qoq": "总资产环比",
            "eaa": "每股收益增长加速度",
            "eap": "每股收益相对股价加速度",
            "gross_margin_qoq": "滚动毛利率季度增长",
            "np_ttm_qoq": "滚动净利润环比",
            "pa": "资产回报增长加速度",
            "peg_252d": "成长调整市盈率",
            "sa": "每股收入增长加速度",
            **{
                "yoy_" + k: v + "同比"
                for k, v in [
                    ("net_asset", "净资产"),
                    ("net_profit", "净利润"),
                    ("ocf", "经营现金流"),
                    ("revenue", "收入"),
                    ("roa", "总资产收益率"),
                    ("roe", "净资产收益率"),
                    ("total_asset", "总资产"),
                ]
            },
        },
    )
    yield (
        "估值",
        {
            "book_to_market": "账面市值比",
            "dividend_yield_3y_avg": "三年平均股息率",
            "earnings_cut_to_market": "扣非盈利市值比",
            "earnings_to_price": "盈利价格比",
            "ebitda_to_ev": "息税折旧摊销前利润与企业价值之比",
            "ebitda_to_market": "息税折旧摊销前利润与市值之比",
            "etp5": "五年平均盈利与平均期末市值之比",
            "fcf_to_market": "自由现金流市值比",
            "ncf_to_market": "净现金流市值比",
            "ocf_to_market": "经营现金流市值比",
            "pegh5": "五年增长调整估值反向指标",
            "sales_to_market": "收入市值比",
        },
    )
    yield (
        "风险",
        {
            "adjusted_sharpe_750d": "750 日调整夏普比率",
            "beta_consistency_1320d_000300": "长期沪深 300 贝塔一致性",
            "days_beyond_upper_lower_21d": "21 日价格偏离上下界天数差",
            "log_price": "后复权股价对数",
            "volume_beta_120d_000300": "120 日成交量对沪深 300 的贝塔",
            **{
                f"beta_{n}d_000300": f"{n} 日沪深 300 贝塔"
                for n in (60, 125, 250, 500, 1000)
            },
            "beta_1320d_000001": "1320 日上证综指贝塔",
            "sigma_1320d_000001": "1320 日对上证综指的残差风险",
            "sigma_1320d_000300": "1320 日对沪深 300 的残差风险",
            **{f"sharpe_{n}d": f"{n} 日夏普比率" for n in (60, 750)},
            **{
                f"{k}_{n}d": f"{n} 日" + v
                for n in (21, 42, 63, 126, 252)
                for k, v in (("high_low", "净值高低比"), ("return_std", "收益波动率"))
            },
        },
    )
    yield (
        "动量",
        {
            "MACD": "异同移动平均柱",
            "dea": "平滑信号线",
            "dif": "均线差",
            "ma_20d": "20 日均线",
            "days_down_up": "连续涨跌长度",
            "price_position_ir_60d": "60 日价格位置动量",
            "rsrs": "阻力支撑相对强度",
            **{
                f"alpha_{n}d_000300": f"{n} 日对沪深 300 的回归截距"
                for n in (125, 250, 500, 1000)
            },
            **{
                f"alpha_{n}d_000001": f"{n} 日对上证综指的回归截距"
                for n in (528, 792, 1320)
            },
            **{f"return_{n}d": f"{n} 日收益" for n in (5, 21, 42, 63, 126, 252)},
            **{
                f"mmt_{k}_{s}": period + v
                for s, period in (("A", "年度"), ("M", "月度"))
                for k, v in (
                    ("avg", "均价偏离"),
                    ("discrete", "离散动量"),
                    ("intraday", "日内动量"),
                    ("off_limit", "剔除涨跌停动量"),
                    ("overnight", "隔夜动量"),
                    ("range", "区间动量"),
                    ("route", "路径效率"),
                    ("sec_rank", "截面收益排名均值"),
                )
            },
            "mmt_highest_days_A": "年度高点距离",
            "mmt_normal_A": "年度常规动量",
            "mmt_time_rank_M": "月度时间序列排名",
        },
    )
    yield (
        "流动性",
        {
            "amount_ma_20d": "20 日成交额均线",
            "sum_abs_rtn_amount_20d": "20 日绝对收益与成交额冲击",
            "turnover_ma_20d": "20 日换手均线",
            "turnover_ma_20d_120d": "短长换手均线比",
            "volume_alpha_300d_000001": "300 日上证综指成交量回归截距",
            "volume_alpha_300d_000300": "300 日沪深 300 成交量回归截距",
            **{
                f"avg_turnover_{n}d": f"{n} 日平均换手"
                for n in (5, 10, 20, 21, 42, 63, 126, 252)
            },
            **{
                f"std_turnover_{n}d": f"{n} 日换手标准差"
                for n in (21, 42, 63, 126, 252)
            },
            **{
                f"bias_{k}_{n}d_{m}d": f"{n} 日相对 {m} 日" + v + "偏离"
                for n in (21, 42, 63, 126)
                for m in (252, 504)
                for k, v in (("turn", "换手"), ("std_turn", "换手波动"))
            },
            **{
                f"corr_{k}{shift}_1M": "月度" + v + kind + "相关"
                for k, v in (
                    ("price_turn", "价格与换手"),
                    ("ret_turn", "收益与换手"),
                    ("ret_turnd", "收益与换手变动"),
                )
                for shift, kind in (("", "同步"), ("_prior", "前移"), ("_post", "后移"))
            },
        },
    )
    yield (
        "质量",
        {
            "ar_ap_to_revenue": "应收应付与收入",
            "asset_turnover": "资产周转率",
            "cash_profit_ratio": "现金利润比",
            "cash_ratio": "现金比率",
            "cfcr": "现金流利息保障",
            "current_ratio": "流动比率",
            "de": "负债权益比",
            "debt_asset_ratio": "资产负债率",
            "equity_turnover": "权益周转率",
            "financial_leverage": "财务杠杆",
            "fixed_asset_turnover": "固定资产周转率",
            "icr": "利息保障倍数",
            "inventory_turnover": "存货周转率",
            "market_value_leverage": "市值杠杆",
            "npm_tsh": "归母净利与总股本之比",
            "opt_tpro": "营业利润与利润总额之比",
            "quality_composite": "质量综合得分",
            "quick_ratio": "速动比率",
            "receivable_turnover": "应收周转率",
            "roe_ttm_lag63d": "滞后 63 日滚动净资产收益率",
            **{
                f"delta_{k}": v + "变化"
                for k, v in (
                    ("asset_turnover", "资产周转率"),
                    ("cash_ratio", "现金比率"),
                    ("current_ratio", "流动比率"),
                    ("de", "负债权益比"),
                    ("gpm", "毛利率"),
                    ("inventory_turnover", "存货周转率"),
                    ("npm", "净利率"),
                    ("opm", "营业利润率"),
                    ("quick_ratio", "速动比率"),
                    ("roa", "资产回报率"),
                    ("roe", "净资产收益率"),
                )
            },
            **{
                f"{k}_{s}": period + v
                for k, v in (
                    ("eps", "每股收益"),
                    ("gpm", "毛利率"),
                    ("npm", "净利率"),
                    ("opm", "营业利润率"),
                    ("roa", "资产回报率"),
                    ("roe", "净资产收益率"),
                )
                for s, period in (("q", "单季"), ("ttm", "滚动"), ("y", "年度"))
                if s != "q" or k not in ("opm", "roe")
            },
            **{
                f"{k}_yoy": v + "同比"
                for k, v in (
                    ("expenses_to_equity", "费用权益比"),
                    ("income_tax", "所得税"),
                    ("lra", "长期应收款"),
                    ("np_to_deferred_tax", "净利与递延税项"),
                    ("np_to_fixed_assets", "净利与固定资产"),
                    ("np_to_inventory", "净利与存货"),
                    ("np_to_salary", "净利与薪酬"),
                    ("np_to_total_expenses", "净利与总费用"),
                    ("tax_surcharge", "税金及附加"),
                )
            },
            "gpm_qoq": "滚动毛利率环比",
            "npm_q_qoq": "单季净利率环比",
            "npm_ttm_qoq": "滚动净利率环比",
        },
    )


def install(group):
    g = group(
        "factor_value",
        "Tushare 成品因子",
        "factor_value factor_list",
        process="provider",
        lag=1,
        timing="归属日后首个交易日，仅作研究对照",
        caution="供应商成品，可能为截面排名，保留原刻度；历史计算及修订时点未经独立复现",
    )
    for section, terms in _terms():
        for key, label in terms.items():
            g.add(
                "tq_" + key.lower(),
                "factor_name factor_value",
                "原刻度",
                section + " · " + label,
                "provider",
                vendor=key,
                caution="存在超大绝对值，先做有限性与极值过滤"
                if key == "alpha101_84"
                else "",
            )
