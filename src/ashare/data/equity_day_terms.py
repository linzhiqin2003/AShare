"""按交易日归属的个股字段。金额、数量、比值分别登记，未确认的刻度明确提示。"""


def install(group):
    _periodic(group)
    g = group("daily", "未复权日线")
    g.fields(
        "day_",
        [
            ("change", "change", "元/股", "收盘价相对除权昨收的涨跌额"),
            ("return", "pct_chg", "%", "基于除权昨收的涨跌幅"),
        ],
    )
    g = group("daily_basic", "每日指标")
    g.fields(
        "",
        [
            ("free_turnover", "turnover_rate_f", "%", "以自由流通股为分母的换手率"),
            ("volume_ratio", "volume_ratio", "倍", "成交量与近期平均量之比"),
        ],
    )
    g = group("basic_extra", "收盘涨跌状态", caution="状态编码是类别，不能按大小比较")
    g.fields(
        "close_",
        [
            (
                "limit_status",
                "limit_status",
                "级",
                "0 平，1 涨，2 涨停，3 一字涨停，4 跌，5 跌停，6 一字跌停",
            ),
            ("up_limit", "limit_status", "标记", "收盘涨停，含一字板", "limit_up"),
            ("down_limit", "limit_status", "标记", "收盘跌停，含一字板", "limit_down"),
            ("one_price_up", "limit_status", "标记", "一字涨停", "one_up"),
            ("one_price_down", "limit_status", "标记", "一字跌停", "one_down"),
        ],
    )
    g = group(
        "after_hours",
        "盘后固定价格交易",
        caution="仅适用开通盘后交易的证券，源空不补零",
    )
    g.fields(
        "after_hours_",
        [
            ("volume", "ah_vol", "手", "盘后成交量"),
            ("amount", "ah_amount", "千元", "盘后成交额"),
            (
                "matched",
                "close ah_vol ah_amount",
                "标记",
                "盘后量价与成交额误差在 1% 内",
                "ah_check",
            ),
        ],
    )
    g = group(
        "margin_detail",
        "融资融券明细",
        lag=1,
        caution="交易所按次日公布处理，仅对应披露证券",
    )
    g.fields(
        "margin_",
        [
            ("financing_balance", "rzye", "元", "融资余额"),
            ("short_balance", "rqye", "元", "融券余额"),
            ("financing_buy", "rzmre", "元", "融资买入额"),
            ("short_shares", "rqyl", "股", "融券余量"),
            ("financing_repay", "rzche", "元", "融资偿还额"),
            ("short_repay", "rqchl", "股", "融券偿还量"),
            ("short_sell", "rqmcl", "股", "融券卖出量，仅股票"),
            ("total_balance", "rzrqye", "元", "融资融券余额"),
            ("financing_net", "rzmre rzche", "元", "融资买入减偿还", "diff"),
            ("short_net", "rqmcl rqchl", "股", "融券卖出减偿还", "diff"),
            (
                "matched",
                "rzye rqye rzrqye",
                "标记",
                "两项余额与合计误差在 1 元内",
                "balance_check",
            ),
        ],
    )
    g = group("margin_coll", "两融担保证券", lag=1)
    g.fields(
        "collateral_",
        [
            ("prev", "pre_qty", "万股", "上一交易日担保证券数量"),
            ("change", "change_qty", "万股", "担保证券数量变动"),
            ("shares", "qty", "万股", "担保证券数量"),
            ("value", "guar_mcap", "亿元", "担保证券市值"),
            ("cap", "total_mcap", "亿元", "对应证券总市值"),
            ("ratio", "guar_ratio", "%", "担保证券市值占总市值比例"),
        ],
    )
    for key, title, name in (
        ("margin_secs", "两融标的", "margin_eligible"),
        ("connect_sh", "沪股通", "connect_sh_eligible"),
        ("connect_sz", "深股通", "connect_sz_eligible"),
    ):
        g = group(
            key,
            title,
            process="roster",
            timing="盘前当日名单" if key == "margin_secs" else "当日名单，盘后使用",
            caution="仅在来源有完整名单的交易日将未入选记为 0",
        )
        g.add(name, "ts_code", "标记", "当日列入标的名单", "member")
    g = group("suspend_d", "停复牌", caution="盘后汇总，临时停牌不等同于全天不可交易")
    g.fields(
        "halt_",
        [
            ("count", "suspend_type", "次", "当日停牌记录数", "halts"),
            ("resumptions", "suspend_type", "次", "当日复牌记录数", "resumes"),
            ("partial", "suspend_timing", "标记", "有盘中停牌时段", "intraday_halt"),
        ],
    )
    g = group(
        "hk_hold",
        "北向持股",
        lag=1,
        caution="披露频率已变化，只在实际有个股记录时出现，不续填",
    )
    g.fields(
        "north_",
        [
            ("hold_shares", "vol", "股", "沪深股通持股量"),
            ("hold_ratio", "ratio", "%", "持股占比"),
        ],
    )
    g = group("stk_premarket", "盘前股本及价格", timing="当日盘前快照")
    g.fields(
        "premarket_",
        [
            ("shares", "total_share", "万股", "总股本"),
            ("float_shares", "float_share", "万股", "流通股本"),
            ("prev_close", "pre_close", "元/股", "昨收"),
            ("limit_up", "up_limit", "元/股", "涨停价"),
            ("limit_down", "down_limit", "元/股", "跌停价"),
        ],
    )
    for key, kind, prefix in (
        ("stk_auction_o", "开盘", "open_auction_"),
        ("stk_auction_c", "收盘", "close_auction_"),
    ):
        g = group(
            key,
            kind + "集合竞价",
            timing="当日盘后更新，不能用于当日" + kind + "竞价",
            caution="接口说明自 2010 年起提供，更早返回的记录需单独核查。历史竞价统计窗口须区分交易所",
        )
        g.fields(
            prefix,
            [
                ("open", "open", "元/股", "窗口起始价"),
                ("high", "high", "元/股", "窗口最高价"),
                ("low", "low", "元/股", "窗口最低价"),
                ("close", "close", "元/股", "窗口末价"),
                ("volume", "vol", "股", "成交量"),
                ("amount", "amount", "元", "成交额"),
                ("vwap", "vwap", "元/股", "成交均价"),
                (
                    "matched",
                    "vwap vol amount",
                    "标记",
                    "均价乘成交量与成交额误差在 1% 内",
                    "trade_check",
                ),
            ],
        )
    g = group(
        "stk_auction", "盘前竞价快照", timing="当日竞价撮合之后，不能用于本次竞价成交"
    )
    g.fields(
        "bid_",
        [
            ("volume", "vol", "股", "成交股数"),
            ("price", "price", "元/股", "成交均价"),
            ("amount", "amount", "元", "成交金额"),
            ("prev_close", "pre_close", "元/股", "昨收"),
            ("turnover", "turnover_rate", "%", "竞价换手率"),
            ("volume_ratio", "volume_ratio", "倍", "量比"),
            ("float_shares", "float_share", "万股", "流通股本"),
            (
                "matched",
                "price vol amount",
                "标记",
                "量价与成交金额误差在 1% 内",
                "trade_check",
            ),
        ],
    )
    for key, source, prefix in (
        ("moneyflow_dc", "东方财富", "dc_flow_"),
        ("moneyflow_ths", "同花顺", "ths_flow_"),
    ):
        dc = key == "moneyflow_dc"
        g = group(
            key,
            source + "资金流",
            caution="各家分单口径不同，原 buy 字段为净额，不代表单边买入"
            + ("" if dc else "。2024 年末前仅零星覆盖，不能视为全市场"),
        )
        g.fields(
            prefix,
            [
                ("return", "pct_change", "%", "行情快照涨跌幅"),
                ("close", "close" if dc else "latest", "元/股", "行情快照最新价"),
                ("net", "net_amount", "万元", "主力净额" if dc else "各档合计净流入"),
            ],
        )
        if dc:
            g.add(prefix + "net_rate", "net_amount_rate", "%", "主力净流入占比")
        else:
            g.add(prefix + "net_5d", "net_d5_amount", "万元", "近五日主力净额")
        parts = []
        for abbr, en, cn in [
            ("elg", "xlarge", "超大单"),
            ("lg", "large", "大单"),
            ("md", "medium", "中单"),
            ("sm", "small", "小单"),
        ]:
            if abbr == "elg" and not dc:
                continue
            src = "buy_" + abbr + "_amount"
            g.add(prefix + en + "_net", src, "万元", cn + "净流入")
            g.add(prefix + en + "_rate", src + "_rate", "%", cn + "净流入占比")
            if not dc or abbr in ("elg", "lg"):
                parts.append(src)
        g.add(
            prefix + "matched",
            "net_amount " + " ".join(parts),
            "标记",
            "总净额与对应分档求和误差不超过 300 元或 0.1%",
            "flow_check",
        )
    g = group("bak_daily", "备用行情", caution="备用快照，和交易所日线可能不同")
    g.fields(
        "bak_",
        [
            ("return", "pct_change", "%", "涨跌幅"),
            ("close", "close", "元/股", "收盘价"),
            ("change", "change", "元/股", "涨跌额"),
            ("open", "open", "元/股", "开盘价"),
            ("high", "high", "元/股", "最高价"),
            ("low", "low", "元/股", "最低价"),
            ("prev_close", "pre_close", "元/股", "昨收"),
            ("volume_ratio", "vol_ratio", "倍", "量比"),
            ("turnover", "turn_over", "%", "换手率"),
            ("amplitude", "swing", "%", "振幅"),
            ("volume", "vol", "手", "成交量"),
            ("amount", "amount", "万元", "成交额"),
            ("inner_volume", "selling", "手", "内盘，主动卖出量"),
            ("outer_volume", "buying", "手", "外盘，主动买入量"),
            ("total_shares", "total_share", "亿股", "总股本"),
            ("float_shares", "float_share", "亿股", "流通股本"),
            ("pe", "pe", "倍", "动态市盈率"),
            ("float_cap", "float_mv", "亿元", "流通市值"),
            ("total_cap", "total_mv", "亿元", "总市值"),
            ("vwap", "avg_price", "元/股", "均价"),
            ("strength", "strength", "%", "强弱度"),
            (
                "activity",
                "activity",
                "原刻度",
                "活跃度，源值",
                "direct",
                "文档百分号与样本量级不符，尺度待核",
            ),
            (
                "avg_trade_turnover",
                "avg_turnover",
                "原刻度",
                "笔换手",
                "direct",
                "单位待核",
            ),
            ("attack", "attack", "%", "攻击波"),
            ("return_3m", "interval_3", "%", "近三个月涨幅"),
            ("return_6m", "interval_6", "%", "近六个月涨幅"),
        ],
    )
    g = group(
        "bak_basic",
        "历史股票列表",
        caution="供应商当日快照，财务报告期不透明，不替代财报 PIT",
    )
    g.fields(
        "snapshot_",
        [
            ("pe", "pe", "倍", "动态市盈率"),
            ("pb", "pb", "倍", "市净率"),
            ("float_shares", "float_share", "亿股", "流通股本"),
            ("shares", "total_share", "亿股", "总股本"),
            ("assets", "total_assets", "亿元", "总资产"),
            ("liquid_assets", "liquid_assets", "亿元", "流动资产"),
            ("fixed_assets", "fixed_assets", "亿元", "固定资产"),
            ("reserves", "reserved", "亿元", "公积金"),
            ("reserves_ps", "reserved_pershare", "元/股", "每股公积金"),
            ("eps", "eps", "元/股", "每股收益"),
            ("bps", "bvps", "元/股", "每股净资产"),
            ("undistributed", "undp", "亿元", "未分配利润"),
            ("undistributed_ps", "per_undp", "元/股", "每股未分配利润"),
            ("revenue_yoy", "rev_yoy", "%", "收入同比"),
            ("profit_yoy", "profit_yoy", "%", "利润同比"),
            ("gross_margin", "gpr", "%", "毛利率"),
            ("net_margin", "npr", "%", "净利率"),
            ("holders", "holder_num", "户", "股东人数"),
        ],
    )
    g = group(
        "stk_ah_comparison",
        "A/H 比价",
        lag=1,
        caution="两地交易日与收盘时点不同，仅双重上市",
    )
    g.fields(
        "ah_",
        [
            ("hk_return", "hk_pct_chg", "%", "H 股涨跌幅"),
            ("hk_close", "hk_close", "港元/股", "H 股收盘价"),
            ("a_close", "close", "元/股", "A 股收盘价"),
            ("a_return", "pct_chg", "%", "A 股涨跌幅"),
            ("ratio", "ah_comparison", "倍", "供应商折算后 A 股与 H 股比价"),
            ("premium", "ah_premium", "%", "A 股相对 H 股溢价"),
        ],
    )
    g = group(
        "stk_nineturn", "九转", caution="取自供应商日频指标，触发字段无记录不记 0"
    )
    g.fields(
        "nine_",
        [
            ("up_count", "up_count", "次", "上九转连续计数"),
            ("down_count", "down_count", "次", "下九转连续计数"),
            ("up_signal", "nine_up_turn", "级", "上九转触发值 +9"),
            ("down_signal", "nine_down_turn", "级", "下九转触发值 −9"),
            (
                "direction",
                "up_count down_count",
                "次",
                "上九转减下九转计数，两侧均正或计数非法时留空",
                "nine_direction",
            ),
            (
                "first_turn",
                "up_count down_count",
                "级",
                "当日计数恰为 9，向上 1、向下 −1、其余 0",
                "nine_first",
            ),
            (
                "regime",
                "up_count down_count",
                "级",
                "计数达到 9 的方向，向上 1、向下 −1、其余 0",
                "nine_regime",
            ),
            (
                "signed_trigger",
                "nine_up_turn nine_down_turn",
                "级",
                "原触发标记方向，上九转 9，下九转 −9，未触发留空",
                "nine_trigger",
            ),
            (
                "matched",
                "up_count down_count nine_up_turn nine_down_turn",
                "标记",
                "两侧原触发值与达到 9 的计数一致",
                "nine_check",
            ),
        ],
    )
    _technical(group)
    _chips(group)
    _lists(group)


def _technical(group):
    labels = {
        "open": "开盘价",
        "high": "最高价",
        "low": "最低价",
        "close": "收盘价",
        "asi": "振动升降指标",
        "asit": "振动升降移动线",
        "atr": "平均真实波幅",
        "bbi": "多空均线",
        "bias1": "短期乖离率",
        "bias2": "中期乖离率",
        "bias3": "长期乖离率",
        "boll_lower": "布林下轨",
        "boll_mid": "布林中轨",
        "boll_upper": "布林上轨",
        "brar_ar": "人气指标 AR",
        "brar_br": "意愿指标 BR",
        "cci": "顺势指标",
        "cr": "价格动量 CR",
        "dfma_dif": "平行线差",
        "dfma_difma": "平行线差均线",
        "dmi_adx": "平均趋向指数",
        "dmi_adxr": "趋势评级",
        "dmi_mdi": "负向动向",
        "dmi_pdi": "正向动向",
        "dpo": "区间震荡线",
        "madpo": "区间震荡均线",
        "emv": "简易波动",
        "maemv": "简易波动均线",
        "expma_12": "12 日 EXPMA",
        "expma_50": "50 日 EXPMA",
        "kdj": "随机指标 J 线",
        "kdj_k": "随机指标 K 线",
        "kdj_d": "随机指标 D 线",
        "ktn_down": "肯特纳下轨",
        "ktn_mid": "肯特纳中轨",
        "ktn_upper": "肯特纳上轨",
        "macd": "MACD 柱",
        "macd_dea": "MACD 信号线",
        "macd_dif": "MACD 快慢线差",
        "mass": "梅斯线",
        "ma_mass": "梅斯线均值",
        "mfi": "资金流量指标",
        "mtm": "价格动量",
        "mtmma": "动量均线",
        "obv": "能量潮",
        "psy": "心理线",
        "psyma": "心理线均值",
        "roc": "变动率",
        "maroc": "变动率均值",
        "taq_down": "唐奇安下轨",
        "taq_mid": "唐奇安中轨",
        "taq_up": "唐奇安上轨",
        "trix": "三重指数平滑变动率",
        "trma": "三重指数平滑变动率均值",
        "vr": "容量比率",
        "wr": "威廉指标",
        "wr1": "第二威廉指标",
        **{"xsii_td" + str(i): f"薛斯通道 II 第 {i} 线" for i in range(1, 5)},
    }
    price = set(
        "open high low close atr bbi boll_lower boll_mid boll_upper dfma_dif dfma_difma dpo madpo expma_12 expma_50 ktn_down ktn_mid ktn_upper macd macd_dea macd_dif mtm mtmma taq_down taq_mid taq_up xsii_td1 xsii_td2 xsii_td3 xsii_td4".split()
    )
    bond = group(
        "issuer_cb_factor",
        "关联转债技术指标",
        "issuer_cb_factor issuer_cb_map",
        process="issuer",
        caution="仅覆盖可匹配正股的转债，同日多债取等权均值。供应商历史计算，未复权，技术指标保留原刻度",
    )
    for basis, src, kind in (
        ("hfq", "stk_factor_pro", "后复权"),
        ("bfq", "tech_raw", "未复权"),
    ):
        g = group(
            src,
            "技术指标" + kind,
            caution="供应商历史计算，指标点数保留算法原刻度"
            + (
                "，换码时后复权基准可能跳变" if basis == "hfq" else "，除权附近可能跳变"
            ),
        )
        for key, label in labels.items():
            if basis == "bfq" and key in ("open", "high", "low", "close"):
                continue
            col = key + "_" + basis
            unit = "元/股" if key in price else "点"
            g.add("ta_" + col, col, unit, label)
        for key, label in (
            ("ema", "指数移动均线"),
            ("ma", "简单移动均线"),
            ("rsi", "相对强弱指标"),
        ):
            for window in [6, 12, 24] if key == "rsi" else [5, 10, 20, 30, 60, 90, 250]:
                col = f"{key}_{basis}_{window}"
                g.add(
                    "ta_" + col,
                    col,
                    "点" if key == "rsi" else "元/股",
                    f"{window} 日" + label,
                )
        if basis == "hfq":
            for key, label in (
                ("lowdays", "本次低点创低的回看长度"),
                ("topdays", "本次高点创高的回看长度"),
                ("updays", "连涨天数"),
                ("downdays", "连跌天数"),
            ):
                g.add("ta_" + key, key, "天", label)
        for feature in g.items.values():
            if basis == "hfq" and feature.unit != "天":
                continue
            col = feature.columns[0]
            bond.add(
                "cb_ta_" + col,
                col,
                "元/张" if feature.unit == "元/股" else feature.unit,
                feature.label.split(" · ", 1)[1],
                "mean",
            )


def _chips(group):
    risk = "筹码历史可能重写，复权价格基准未核，只用同日无量纲统计"
    g = group("cyq_perf", "筹码成本", caution=risk)
    g.add("chip_winner", "winner_rate", "%", "源胜率")
    for col, label in [
        ("his_low", "历史低点"),
        ("his_high", "历史高点"),
        ("cost_5pct", "5% 成本"),
        ("cost_15pct", "15% 成本"),
        ("cost_50pct", "成本中位数"),
        ("cost_85pct", "85% 成本"),
        ("cost_95pct", "95% 成本"),
    ]:
        g.add(
            "chip_" + col + "_rel",
            col + " weight_avg",
            "倍",
            label + "与同日加权成本之比",
            "ratio",
        )
    for lo, hi in [(5, 95), (15, 85)]:
        g.add(
            f"chip_width_{lo}_{hi}",
            f"cost_{hi}pct cost_{lo}pct",
            "比例",
            f"{lo}% 至 {hi}% 分位成本之差除以两者之和",
            "width",
        )
    g = group(
        "cyq_chips",
        "筹码分布",
        process="chips",
        caution=risk + "，合计偏离 100% 超过 2 个百分点时仅留审计值",
    )
    for name, unit, label in [
        ("levels", "次", "不同价位数"),
        ("mass", "比例", "原始权重之和"),
        ("valid", "标记", "价位与权重有效、无重复价位且权重和在 98% 至 102%"),
        ("max_weight", "比例", "最大单档权重"),
        ("top5_weight", "比例", "权重最大的五档合计"),
        ("hhi", "比例", "归一权重平方和"),
        ("entropy", "点", "归一权重的信息熵，自然对数"),
        ("effective_levels", "倍", "权重平方和倒数"),
        ("relative_std", "比例", "加权标准差除以加权均价"),
        ("skew", "倍", "加权价位偏度"),
        ("upper_weight", "比例", "加权均价以上权重"),
        ("lower_weight", "比例", "加权均价以下权重"),
        ("within_5pct", "比例", "距加权均价在 5% 以内的权重"),
        ("within_10pct", "比例", "距加权均价在 10% 以内的权重"),
        ("peak_rel", "倍", "最大权重档与均价之比，并列取较低价"),
    ]:
        g.add("chip_dist_" + name, "price percent", unit, label, "chip_" + name)


def _lists(group):
    g = group("block_trade", "大宗交易", caution="按证券日汇总，营业部名称仅用于分组")
    g.fields(
        "block_",
        [
            ("trades", "price", "次", "成交记录数", "count"),
            ("amount", "amount", "万元", "合计成交额", "sum"),
            ("volume", "vol", "万股", "合计成交量", "sum"),
            ("high", "price", "元/股", "最高成交价", "max"),
            ("low", "price", "元/股", "最低成交价", "min"),
            ("avg_price", "price", "元/股", "各笔算术均价", "mean"),
            ("vwap", "price vol", "元/股", "成交量加权均价", "weighted"),
            ("largest", "amount", "万元", "最大一笔成交额", "max"),
            ("buyers", "buyer", "家", "买方不同席位名称数", "nunique"),
            ("sellers", "seller", "家", "卖方不同席位名称数", "nunique"),
            ("same_seat", "buyer seller", "次", "买卖席位同名记录数", "same_seat"),
        ],
    )
    for src, title in (("slb_sec", "转融券汇总"), ("slb_len_mm", "做市借券汇总")):
        g = group(
            src,
            title,
            lag=1,
            caution="历史业务阶段性停用，缺记录不能推断无借券。没有独立的公告时间，次日作为代理",
        )
        g.fields(
            src + "_",
            [
                ("open", "ope_inv", "万股", "期初余量"),
                ("lent", "lent_qnt", "万股", "融出股数"),
                ("close", "cls_inv", "万股", "期末余量"),
                ("balance", "end_bal", "万元", "期末余额"),
            ],
        )
    g = group("slb_sec_detail", "转融券明细", lag=1, caution="已停用接口，末期后不填")
    g.fields(
        "slb_",
        [
            ("volume", "lent_qnt", "万股", "当日融出总量", "sum"),
            ("records", "tenor", "次", "融出记录数", "count"),
            ("tenor", "tenor lent_qnt", "天", "按数量加权期限", "weighted"),
            ("rate", "fee_rate lent_qnt", "%", "按数量加权费率", "weighted"),
            ("min_rate", "fee_rate", "%", "最低费率", "min"),
            ("max_rate", "fee_rate", "%", "最高费率", "max"),
        ],
    )
    g = group(
        "top_list",
        "龙虎榜",
        caution="单日与多日上榜原因可能并存，同一数值按记录均值保留，禁止重复累加",
    )
    g.fields(
        "lhb_",
        [
            ("reasons", "reason", "次", "不同上榜原因数", "nunique"),
            ("multiday", "reason", "标记", "含多日累计上榜原因", "multiday"),
            ("reason_up", "reason", "标记", "上榜原因明确提及涨幅或正向波动", "lhb_up"),
            (
                "reason_down",
                "reason",
                "标记",
                "上榜原因明确提及跌幅或负向波动",
                "lhb_down",
            ),
            ("reason_turnover", "reason", "标记", "上榜原因提及换手率", "lhb_turnover"),
            ("reason_amplitude", "reason", "标记", "上榜原因提及振幅", "lhb_amplitude"),
            (
                "reason_unlimited",
                "reason",
                "标记",
                "上榜原因提及无涨跌幅限制",
                "lhb_unlimited",
            ),
            (
                "reason_deviation",
                "reason",
                "标记",
                "上榜原因提及偏离值",
                "lhb_deviation",
            ),
            ("close", "close", "元/股", "榜单收盘价", "mean"),
            ("return", "pct_change", "%", "源涨跌幅", "mean"),
            ("turnover", "turnover_rate", "%", "源换手率", "mean"),
            ("market_amount", "amount", "元", "源总成交额", "mean"),
            ("sell", "l_sell", "元", "上榜卖出额", "mean"),
            ("buy", "l_buy", "元", "上榜买入额", "mean"),
            ("amount", "l_amount", "元", "上榜总成交额", "mean"),
            ("net", "net_amount", "元", "净买入额", "mean"),
            ("net_ratio", "net_rate", "%", "净买额占比", "mean"),
            ("amount_ratio", "amount_rate", "%", "上榜成交额占比", "mean"),
            ("float_cap", "float_values", "元", "当日流通市值", "mean"),
        ],
    )
    for period, label in (
        ("cumulative", "含连续或累计字样的原因"),
        ("other", "未明确标出多日的其他原因"),
    ):
        for suffix, col, unit, title in (
            ("buy", "l_buy", "元", "上榜买入额"),
            ("sell", "l_sell", "元", "上榜卖出额"),
            ("amount", "l_amount", "元", "上榜总成交额"),
            ("market_amount", "amount", "元", "市场总成交额"),
            ("net", "net_amount", "元", "净买入额"),
            ("net_ratio", "net_rate", "%", "净买额占比"),
            ("amount_ratio", "amount_rate", "%", "上榜成交额占比"),
        ):
            g.add(
                "lhb_" + period + "_" + suffix,
                col + " reason",
                unit,
                label + "对应的" + title + "均值",
                "lhb_" + period,
                caution="按原因文字区分，不推算实际累计交易日数。缺原因时不归类，其他原因不保证仅含单日",
            )
    g = group(
        "top_inst",
        "龙虎榜席位",
        process="seats",
        caution="买卖榜会重叠，同一原因内先去跨侧重复，再按原因取均值，机构专用为名称匹配",
    )
    g.fields(
        "seat_",
        [
            ("names", "exalter", "家", "不同营业部名称数", "nunique"),
            ("records", "side", "次", "去重席位记录数", "count"),
            ("buy", "buy", "元", "席位买入额", "sum"),
            ("sell", "sell", "元", "席位卖出额", "sum"),
            ("net", "net_buy", "元", "席位净买入额", "sum"),
            ("max_buy", "buy", "元", "最大买入额", "max"),
            ("max_sell", "sell", "元", "最大卖出额", "max"),
            ("buy_ratio", "buy_rate", "%", "席位买入占比合计", "sum"),
            ("sell_ratio", "sell_rate", "%", "席位卖出占比合计", "sum"),
            ("inst_count", "exalter", "次", "机构专用席位记录数", "institution"),
            ("inst_net", "net_buy exalter", "元", "机构专用席位净买入", "inst_sum"),
            ("inst_buy", "buy exalter", "元", "机构专用席位买入额", "inst_sum"),
            ("inst_sell", "sell exalter", "元", "机构专用席位卖出额", "inst_sum"),
            (
                "connect_buy",
                "buy exalter",
                "元",
                "沪深股通专用席位买入额",
                "connect_sum",
            ),
            (
                "connect_sell",
                "sell exalter",
                "元",
                "沪深股通专用席位卖出额",
                "connect_sum",
            ),
            ("connect_count", "exalter", "次", "沪深股通专用席位数", "connect_count"),
            ("residual_buy", "buy exalter", "元", "其他有名席位买入额", "residual_sum"),
            (
                "residual_sell",
                "sell exalter",
                "元",
                "其他有名席位卖出额",
                "residual_sum",
            ),
            (
                "residual_net",
                "net_buy exalter",
                "元",
                "其他有名席位净买入额",
                "residual_sum",
            ),
            ("buy_hhi", "buy", "比例", "榜内席位买入额份额的平方和", "seat_hhi"),
            ("sell_hhi", "sell", "比例", "榜内席位卖出额份额的平方和", "seat_hhi"),
            (
                "buy_top_share",
                "buy",
                "比例",
                "榜内最大席位买入额占比",
                "seat_max_share",
            ),
            (
                "sell_top_share",
                "sell",
                "比例",
                "榜内最大席位卖出额占比",
                "seat_max_share",
            ),
            ("positive", "net_buy", "次", "净买入额为正的席位数", "seat_positive"),
            ("negative", "net_buy", "次", "净买入额为负的席位数", "seat_negative"),
            ("max_net", "net_buy", "元", "最大席位净买入额", "max"),
            ("min_net", "net_buy", "元", "最小席位净买入额", "min"),
            (
                "cumulative_share",
                "reason",
                "比例",
                "明确含多日累计字样的原因比例",
                "multiday",
            ),
            (
                "connect_net",
                "net_buy exalter",
                "元",
                "沪深股通专用席位净买入",
                "connect_sum",
            ),
        ],
    )
    g = group(
        "hm_detail", "游资明细", lag=1, caution="归属口径来自供应商，席位可能重叠"
    )
    g.fields(
        "hot_money_",
        [
            ("buy", "buy_amount", "元", "归属买入金额", "sum"),
            ("sell", "sell_amount", "元", "归属卖出金额", "sum"),
            ("net", "net_amount", "元", "归属净买入金额", "sum"),
            ("count", "hm_name", "家", "不同游资名称数", "nunique"),
            ("seats", "hm_orgs", "家", "不同关联席位组合数", "nunique"),
            ("tags", "tag", "次", "不同标签数", "nunique"),
            ("max_net", "net_amount", "元", "最大单条净买入额", "max"),
        ],
    )
    g = group(
        "hsgt_top10",
        "沪深股通十大成交",
        lag=1,
        caution="只覆盖上榜个股，历史披露规则有变化",
    )
    g.fields(
        "north_top_",
        [
            ("rank", "rank", "名次", "榜单名次", "min"),
            ("amount", "amount", "元", "成交总额", "max"),
            ("net", "net_amount", "元", "净成交额", "mean"),
            ("buy", "buy", "元", "买入额", "max"),
            ("sell", "sell", "元", "卖出额", "max"),
            ("change", "change", "元/股", "源涨跌额", "mean"),
            ("close", "close", "元/股", "源收盘价", "mean"),
        ],
    )
    _hot(group)
    _limits(group)


def _hot(group):
    for src, name in [
        ("ths_hot", "同花顺热股"),
        ("dc_hot", "东方财富两榜合并"),
        ("dc_popular", "东方财富人气榜"),
        ("dc_rising", "东方财富飙升榜"),
    ]:
        warning = "夜间更新，使用下个交易日，未上榜不记零"
        if src == "dc_hot":
            warning += "，合并榜的最高名次不能当作单独人气排名"
        for hist in [False, True]:
            key = src + ("_history" if hist else "")
            g = group(
                key, name + ("日内统计" if hist else "末次快照"), lag=1, caution=warning
            )
            if hist:
                g.fields(
                    src + "_",
                    [
                        ("samples", "rank", "次", "上榜记录数", "count"),
                        ("best", "rank", "名次", "日内最佳名次", "min"),
                        ("worst", "rank", "名次", "日内最差名次", "max"),
                        ("avg_rank", "rank", "名次", "平均名次", "mean"),
                        (
                            "first_minute",
                            "rank_time",
                            "分钟",
                            "首次采样时刻，距零时",
                            "first_clock",
                        ),
                        (
                            "last_minute",
                            "rank_time",
                            "分钟",
                            "末次采样时刻，距零时",
                            "last_clock",
                        ),
                        ("top10_count", "rank", "次", "前十名采样数", "top10"),
                        ("max_return", "pct_change", "%", "采样最高涨跌幅", "max"),
                        ("min_return", "pct_change", "%", "采样最低涨跌幅", "min"),
                        ("max_price", "current_price", "元/股", "采样最高价", "max"),
                        ("min_price", "current_price", "元/股", "采样最低价", "min"),
                    ],
                )
                if src == "ths_hot":
                    g.add("ths_hot_peak", "hot", "点", "日内最高热度", "max")
                elif src != "dc_popular":
                    g.add(
                        src + "_peak",
                        "hot",
                        "原刻度",
                        "日内最高热度",
                        "max",
                        caution="部分历史接口不返回热度，不能以排名反推",
                    )
            else:
                g.fields(
                    src + "_",
                    [
                        ("rank", "rank", "名次", "上榜名次，合并时取最佳", "min"),
                        ("return", "pct_change", "%", "快照涨跌幅", "mean"),
                        ("price", "current_price", "元/股", "快照价格", "mean"),
                        (
                            "minute",
                            "rank_time",
                            "分钟",
                            "采集时刻，距零时",
                            "last_clock",
                        ),
                    ],
                )
                if src == "ths_hot":
                    g.add("ths_hot_score", "hot", "点", "热度值", "max")
                elif src != "dc_popular":
                    g.add(
                        src + "_score",
                        "hot",
                        "原刻度",
                        "快照热度，合并时取最大",
                        "max",
                        caution="部分历史接口不返回热度，不能以排名反推",
                    )


def _limits(group):
    g = group(
        "limit_list_d",
        "涨跌停及炸板",
        caution="不含 ST 统计，只有入榜股票有值，首次和末次为盘后信息",
    )
    g.fields(
        "limit_",
        [
            ("is_up", "limit", "标记", "收盘封涨停", "is_up"),
            ("is_down", "limit", "标记", "收盘封跌停", "is_down"),
            ("is_broken", "limit", "标记", "当日炸板", "is_broken"),
            ("close", "close", "元/股", "榜单收盘价"),
            ("return", "pct_chg", "%", "榜单涨跌幅"),
            ("day_amount", "amount", "元", "当日总成交额"),
            ("trade_amount", "limit_amount", "元", "板上成交金额"),
            ("float_cap", "float_mv", "元", "流通市值"),
            ("total_cap", "total_mv", "元", "总市值"),
            ("turnover", "turnover_ratio", "%", "换手率"),
            ("sealed_amount", "fd_amount", "元", "封单金额"),
            ("first_minute", "first_time", "分钟", "首次封板，距零时", "first_clock"),
            ("last_minute", "last_time", "分钟", "最后封板，距零时", "last_clock"),
            ("open_times", "open_times", "次", "当日开板次数"),
            ("up_count", "up_stat", "次", "统计期涨停数", "fraction_left"),
            ("window", "up_stat", "天", "涨停统计期天数", "fraction_right"),
            ("streak", "limit_times", "天", "连续封板天数"),
        ],
    )
    g = group("limit_step", "连板天梯")
    g.add("limit_step_days", "nums", "天", "榜单连板天数", "max")
    for key, title in [
        ("ths_upper", "涨停池"),
        ("ths_lower", "跌停池"),
        ("ths_break", "炸板池"),
        ("ths_streak", "连板池"),
        ("ths_sprint", "冲刺涨停"),
    ]:
        g = group(
            key,
            "同花顺" + title,
            caution="限定上榜个股，特殊封单列的单位视数据质量标记",
        )
        g.fields(
            key + "_",
            [
                ("seen", "ts_code", "标记", "出现在榜单", "present"),
                ("price", "price", "元/股", "收盘价", "mean"),
                ("return", "pct_chg", "%", "涨跌幅", "mean"),
                ("open_count", "open_num", "次", "开板次数", "max"),
                (
                    "first_up",
                    "first_lu_time",
                    "分钟",
                    "首次涨停，距零时",
                    "first_clock",
                ),
                ("last_up", "last_lu_time", "分钟", "末次涨停，距零时", "last_clock"),
                (
                    "first_down",
                    "first_ld_time",
                    "分钟",
                    "首次跌停，距零时",
                    "first_clock",
                ),
                ("last_down", "last_ld_time", "分钟", "末次跌停，距零时", "last_clock"),
                (
                    "sealed_qty",
                    "limit_order",
                    "股",
                    "封单量",
                    "max",
                    "按封单金额与股价核对数量",
                ),
                ("sealed_amount", "limit_amount", "元", "封单金额", "max"),
                (
                    "sealed_matched",
                    "limit_amount price limit_order",
                    "标记",
                    "封单金额与股价乘封单量相差不超过 1%，多条须全部通过",
                    "seal_check",
                ),
                ("turnover", "turnover_rate", "%", "换手率", "mean"),
                (
                    "float_cap",
                    "free_float",
                    "元",
                    "流通市值，与日频流通市值对照",
                    "mean",
                ),
                (
                    "peak_order",
                    "lu_limit_order",
                    "原刻度",
                    "最大封单",
                    "max",
                    "单位待核",
                ),
                ("success", "limit_up_suc_rate", "比例", "近一年涨停封板率", "mean"),
                ("amount", "turnover", "元", "成交额", "max", "有零值占位风险"),
                ("rise", "rise_rate", "原刻度", "涨速", "mean", "单位待核"),
                ("total_cap", "sum_float", "元", "总市值，按同日行情核对", "mean"),
                ("one_price", "status", "标记", "状态中含一字板", "one_price"),
                ("t_shape", "status", "标记", "状态中含 T 字板", "t_shape"),
                ("rotating", "status", "标记", "明确为换手板", "turnover_board"),
                ("streak", "tag", "天", "首板或连续涨停天数，间断标签留空", "streak"),
                ("span", "tag", "天", "标签覆盖天数，首板按一天", "board_span"),
                ("height", "tag", "次", "标签覆盖期内的板数", "board_height"),
                ("broken_run", "tag", "标记", "窗口天数超过涨停板数", "board_gap"),
                ("main", "market_type", "标记", "榜单标注沪深主板", "board_main"),
                ("gem", "market_type", "标记", "榜单标注创业板", "board_gem"),
                ("star", "market_type", "标记", "榜单标注科创板", "board_star"),
            ],
        )
    for key, pool in [
        ("kpl_list", "涨停"),
        ("kpl_break", "炸板"),
        ("kpl_down", "跌停"),
        ("kpl_natural", "自然涨停"),
        ("kpl_auction", "竞价"),
    ]:
        g = group(
            key,
            "开盘啦" + pool,
            lag=1,
            caution="供应商榜单，同日多条取极值或均值，未确认的金额和数量保留原刻度",
        )
        g.fields(
            key + "_",
            [
                ("seen", "ts_code", "标记", "榜单出现", "present"),
                ("first_up", "lu_time", "分钟", "涨停时刻，距零时", "first_clock"),
                ("first_down", "ld_time", "分钟", "跌停时刻，距零时", "first_clock"),
                ("opened", "open_time", "分钟", "开板时刻，距零时", "first_clock"),
                ("last", "last_time", "分钟", "最后涨停时刻，距零时", "last_clock"),
                ("net", "net_change", "元", "主力净额", "mean"),
                ("bid_amount", "bid_amount", "元", "竞价成交额", "max"),
                ("streak", "status", "天", "状态文本中的连板天数", "streak"),
                ("span", "status", "天", "状态覆盖天数，首板按一天", "board_span"),
                ("height", "status", "次", "状态所列天数内的板数", "board_height"),
                ("broken_run", "status", "标记", "窗口天数超过涨停板数", "board_gap"),
                ("ipo_not_open", "status", "标记", "明确为新上市未开板", "board_new"),
                ("bid_net", "bid_change", "原刻度", "竞价净额", "mean", "单位待核"),
                ("bid_turnover", "bid_turnover", "%", "竞价换手率", "mean"),
                ("up_bid", "lu_bid_vol", "原刻度", "涨停委买额", "max", "单位待核"),
                ("return", "pct_chg", "%", "涨跌幅", "mean"),
                ("bid_return", "bid_pct_chg", "%", "竞价涨跌幅", "mean"),
                ("rt_return", "rt_pct_chg", "%", "榜单记录的实时涨跌幅", "mean"),
                ("order", "limit_order", "原刻度", "封单", "max", "单位待核"),
                ("amount", "amount", "元", "日成交额", "max"),
                ("turnover", "turnover_rate", "%", "换手率", "mean"),
                (
                    "float_cap",
                    "free_float",
                    "元",
                    "供应商实际流通市值",
                    "mean",
                    "与自由流通股数乘股价不完全一致，勿当作同花顺流通市值",
                ),
                (
                    "peak_order",
                    "lu_limit_order",
                    "原刻度",
                    "最大封单",
                    "max",
                    "单位待核",
                ),
            ],
        )


def _periodic(group):
    for key, title in [("weekly", "周线"), ("monthly", "月线")]:
        g = group(
            key,
            title,
            timing="期末最后交易日盘后，仅该交易日",
            caution="期末序列，不续填。原价不复权，除权附近可能跳变。成交量为股、金额为元，涨跌幅为小数",
        )
        for col, unit, label in [
            ("open", "元/股", "开盘"),
            ("high", "元/股", "最高"),
            ("low", "元/股", "最低"),
            ("close", "元/股", "收盘"),
            ("pre_close", "元/股", "前一期收盘"),
            ("change", "元/股", "涨跌额"),
            ("pct_chg", "比例", "涨跌幅"),
            ("vol", "股", "成交量"),
            ("amount", "元", "成交额"),
        ]:
            g.add(key + "_" + col, col, unit, label)
    g = group("stk_limit", "涨跌停表", timing="盘前")
    g.add("limit_ref_price", "pre_close", "元/股", "昨收参考价，保留涨跌停表口径")
    g = group(
        "stock_st",
        "风险警示简称",
        timing="盘前，仅警示名单中的股票",
        caution="由当日简称识别，仅用于区分名单内标记，名单外缺失",
    )
    for op, label in (
        ("star", "简称含星号 ST"),
        ("plain", "简称含 ST 且无星号"),
        ("exit", "简称含退字"),
    ):
        g.add("risk_name_" + op, "name", "标记", label, "risk_" + op)
    g = group(
        "stk_factor",
        "基础技术指标",
        caution="独立的旧版技术面接口，计算基准及历史修订待核。勿与专业版跨源混接",
    )
    for name, label in (
        ("pre_close_hfq", "后复权昨收"),
        ("macd_dif", "快慢均线差"),
        ("macd_dea", "平滑信号线"),
        ("macd", "异同移动平均柱"),
        ("kdj_k", "随机指标 K"),
        ("kdj_d", "随机指标 D"),
        ("kdj_j", "随机指标 J"),
        ("rsi_6", "6 日相对强弱"),
        ("rsi_12", "12 日相对强弱"),
        ("rsi_24", "24 日相对强弱"),
        ("boll_upper", "布林上轨"),
        ("boll_mid", "布林中轨"),
        ("boll_lower", "布林下轨"),
        ("cci", "顺势指标"),
    ):
        g.add(
            "legacy_ta_" + name,
            name,
            "元/股" if name == "pre_close_hfq" else "原刻度",
            label,
        )
