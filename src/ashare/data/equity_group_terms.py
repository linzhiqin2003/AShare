"""由历史成员关系映射到当日个股的行业、板块、ETF 和转债统计。"""


def install(group):
    _snapshot(group)
    for prefix, label, feed, members in [
        ("sw", "申万", "sw_daily", "index_member_all"),
        ("ci", "中信", "ci_daily", "ci_y ci_n"),
    ]:
        src = members.split()[0]
        g = group(
            prefix + "_industry",
            label + "行业",
            members + " " + feed,
            process="industry",
            caution="按当日有效成员关系匹配，历史分类可能修订。同层重叠且冲突留空，代码只用于分组",
        )
        for level, kind in ((1, "一级"), (2, "二级"), (3, "三级")):
            stem = f"{prefix}{level}_"
            g.add(
                stem + "code",
                f"l{level}_code",
                "行业编码",
                kind + "行业代码的数字部分",
                f"industry_{level}_code",
                source=src,
            )
            for raw, unit, desc in (
                ("open", "点", "开盘"),
                ("close", "点", "收盘"),
                ("high", "点", "最高"),
                ("low", "点", "最低"),
                ("pre_close", "点", "昨收"),
                ("change", "点", "涨跌点数"),
                ("pct_change", "%", "涨跌幅"),
                ("vol", "万股", "成交股数"),
                ("amount", "万元", "成交额"),
                ("pe", "倍", "市盈率"),
                ("pb", "倍", "市净率"),
                ("float_mv", "万元", "流通市值"),
                ("total_mv", "万元", "总市值"),
            ):
                if (
                    raw == "pre_close"
                    and prefix == "sw"
                    or raw in ("pe", "pb", "total_mv", "float_mv")
                    and prefix == "ci"
                ):
                    continue
                g.add(
                    stem + raw,
                    raw,
                    unit,
                    kind + "指数" + desc,
                    f"industry_{level}_quote",
                    source=feed,
                    caution="中信部分时段停止披露"
                    if prefix == "ci"
                    and raw in ("open", "high", "low", "vol", "amount")
                    else "",
                )
        g.add(
            prefix + "_industry_days",
            "in_date",
            "天",
            "距当次纳入日的自然天数",
            "industry_age",
        )
    g = group(
        "ci_index_weight_d",
        "中信日度成分",
        process="member",
        caution="直接来自指数成分快照，和历史起止日表分开；同层多行业重叠时不强选",
    )
    for level in (1, 2, 3):
        g.add(
            f"ci{level}_weight",
            "weight index_type",
            "比例",
            f"{level} 级行业内个股权重，原值为比例",
            f"member_{level}_weight",
        )
        g.add(
            f"ci{level}_daily_code",
            "ts_code index_type",
            "行业编码",
            f"{level} 级行业日度快照代码",
            f"member_{level}_code",
        )
    g = group(
        "kpl_concept_cons",
        "开盘啦题材",
        lag=1,
        process="member",
        caution="仅覆盖来源当日收录的题材",
    )
    g.fields(
        "kpl_theme_",
        [
            ("count", "ts_code", "次", "所属题材数量", "theme_count"),
            ("hot_mean", "hot_num", "点", "题材人气均值", "mean"),
            ("hot_max", "hot_num", "点", "题材人气最大值", "max"),
        ],
    )
    from .equity_event_terms import MENTIONS

    g = group(
        "kpl_reasons",
        "开盘啦题材说明",
        lag=1,
        process="member",
        caution="仅覆盖来源收录的股票和题材。按题材去重，说明缺失不等于未提及，文字命中不代表事实成立",
    )
    g.fields(
        "kpl_reason_",
        [
            ("count", "desc", "次", "有说明的题材数", "theme_described"),
            ("share", "desc", "比例", "所属题材中有说明的比例", "theme_documented"),
            ("length", "desc", "次", "有说明的题材平均字符数", "theme_length"),
            ("longest", "desc", "次", "最长说明字符数", "longest"),
        ],
    )
    for k in "order overseas merger capacity research earnings policy approval price cost volume repurchase".split():
        g.add(
            "kpl_reason_" + k,
            "desc",
            "标记",
            "题材说明涉及" + MENTIONS[k][0],
            "mentions_" + k,
        )
    for key, source in (("dc", "东方财富"), ("tdx", "通达信")):
        extra = " moneyflow_ind_dc" if key == "dc" else ""
        g = group(
            key + "_themes",
            source + "板块",
            key + "_member " + key + "_index " + key + "_daily" + extra,
            process="sector",
            caution="按同日板块成员去重，跨所属板块等权汇总；板块相互重叠，不代表独立样本",
        )
        stem = key + "_sector_"
        _sector_checks(g, key, stem)
        if key == "dc":
            for level in (1, 2, 3):
                g.add(
                    stem + f"l{level}_count",
                    "level",
                    "次",
                    f"所属东财{level}级行业数量",
                    f"level_{level}",
                    source="dc_index",
                )
                g.add(
                    stem + f"l{level}_return",
                    "pct_change level",
                    "%",
                    f"所属东财{level}级行业平均涨跌幅",
                    f"levelret_{level}",
                    source="dc_index",
                )
                g.add(
                    stem + f"l{level}_turnover",
                    "turnover_rate level",
                    "%",
                    f"所属东财{level}级行业平均换手率",
                    f"levelturn_{level}",
                    source="dc_index",
                )
        g.add(stem + "count", "ts_code", "次", "所属板块数", "sector_count")
        g.add(
            stem + "priced",
            "close",
            "次",
            "匹配到行情的板块数",
            "sector_priced",
            source=key + "_daily",
        )
        for scope, title in [
            ("industry", "行业"),
            ("concept", "概念"),
            ("area", "地域"),
            ("style", "风格"),
        ]:
            if key == "dc" and scope == "style":
                continue
            g.add(
                stem + scope + "_count",
                "idx_type",
                "次",
                title + "板块数量",
                "sector_" + scope,
                source=key + "_index",
            )
            g.add(
                stem + scope + "_return",
                "pct_change",
                "%",
                title + "板块的平均涨跌幅",
                "return_" + scope,
                source=key + "_daily",
            )
            _sector_slice(g, key, stem + scope + "_", scope, title)
        for col, unit, title in (
            ("open", "点", "开盘指数"),
            ("high", "点", "最高指数"),
            ("low", "点", "最低指数"),
            ("close", "点", "收盘指数"),
            ("change", "点", "点数变动"),
            ("pct_change", "%", "涨跌幅"),
            ("turnover_rate", "%", "换手率"),
            ("swing", "%", "振幅"),
            ("amount", "元" if key == "dc" else "万元", "成交金额"),
            ("vol", "手", "成交量"),
        ):
            g.add(
                stem + col,
                col,
                unit,
                "所属板块平均" + title,
                "mean",
                source=key + "_daily",
                caution=(
                    "板块点位刻度未统一，仅作诊断"
                    if unit == "点"
                    else "文档标股，实测按手。以成分股日成交量之和核对"
                    if key == "dc" and col == "vol"
                    else ""
                ),
            )
        for op, desc in (("max", "最高"), ("min", "最低"), ("std", "标准差")):
            g.add(
                stem + "return_" + op,
                "pct_change",
                "%",
                "所属板块涨跌幅" + desc,
                op,
                source=key + "_daily",
            )
        g.add(
            stem + "positive",
            "pct_change",
            "比例",
            "上涨板块占可观察板块比例",
            "share_up",
            source=key + "_daily",
        )
        for col, desc in (("up_num", "上涨家数"), ("down_num", "下跌家数")):
            g.add(
                stem + col,
                col,
                "家",
                "板块平均" + desc,
                "mean",
                source=key + ("_index" if key == "dc" else "_daily"),
            )
        g.add(
            stem + "breadth",
            "up_num down_num",
            "比例",
            "各板块上涨家数占涨跌家数的均值",
            "breadth",
            source=key + ("_index" if key == "dc" else "_daily"),
        )
        if key == "dc":
            g.add(
                stem + "leader",
                "leading_code",
                "次",
                "自身作为领涨股的板块数",
                "leader",
                source="dc_index",
            )
            g.add(
                stem + "leading_return",
                "leading_pct",
                "%",
                "领涨股平均涨跌幅",
                "mean",
                source="dc_index",
            )
            g.add(
                stem + "market_cap",
                "total_mv",
                "万元",
                "板块平均总市值",
                "mean",
                source="dc_index",
            )
            for p, label in (
                ("net", "主力"),
                ("buy_elg", "超大单"),
                ("buy_lg", "大单"),
                ("buy_md", "中单"),
                ("buy_sm", "小单"),
            ):
                g.add(
                    stem + p + "_amount",
                    p + "_amount",
                    "元",
                    "板块平均" + label + "净额",
                    "mean",
                    source="moneyflow_ind_dc",
                )
                g.add(
                    stem + p + "_ratio",
                    p + "_amount_rate",
                    "%",
                    "板块平均" + label + "净占比",
                    "mean",
                    source="moneyflow_ind_dc",
                )
            g.add(
                stem + "best_rank",
                "rank",
                "名次",
                "所属板块最佳资金流排名",
                "min",
                source="moneyflow_ind_dc",
            )
        else:
            for col, unit, label in (
                ("pre_close", "点", "昨收指数"),
                ("vol_ratio", "倍", "量比"),
                ("rise", "%", "涨速"),
                ("limit_up_num", "家", "涨停家数"),
                ("limit_down_num", "家", "跌停家数"),
                ("lu_days", "天", "连涨天数"),
                ("pe", "倍", "市盈率"),
                ("pb", "倍", "市净率"),
                ("float_mv", "亿元", "流通市值"),
                ("ab_total_mv", "亿元", "AB 股总市值"),
                ("float_share", "亿股", "流通股本"),
                ("total_share", "亿股", "总股本"),
                ("bm_buy_net", "万元", "主动买入净额"),
                ("bm_buy_ratio", "%", "主动买入比例"),
                ("bm_net", "万元", "主力净额"),
                ("bm_ratio", "%", "主力比例"),
            ):
                g.add(
                    stem + col,
                    col,
                    unit,
                    "板块平均" + label,
                    "mean",
                    source="tdx_daily",
                    caution=_sector_net_note(col),
                )
            for k in ("3day", "5day", "10day", "20day", "60day", "mtd", "ytd", "1year"):
                label = {"mtd": "月初至今", "ytd": "年初至今", "1year": "近一年"}.get(
                    k, k.replace("day", " 日")
                )
                g.add(
                    stem + "return_" + k,
                    k,
                    "%",
                    "板块平均" + label + "涨跌幅",
                    "mean",
                    source="tdx_daily",
                )
            for col, unit, label in (
                ("idx_count", "家", "成分数"),
                ("total_share", "亿股", "总股本"),
                ("float_share", "亿股", "流通股本"),
                ("total_mv", "亿元", "总市值"),
                ("float_mv", "亿元", "流通市值"),
            ):
                g.add(
                    stem + "ref_" + col,
                    col,
                    unit,
                    "基础信息表平均" + label,
                    "mean",
                    source="tdx_index",
                )
    _baskets(group)
    _bonds(group)


def _sector_net_note(col):
    if col == "bm_buy_net":
        return "文档标元，实测按万元。以板块成交额与主买占比核对"
    if col == "bm_net":
        return "实测按万元。以板块成交额与主力占比核对"
    return ""


def _sector_checks(g, key, stem):
    index = key + "_index"
    daily = key + "_daily"
    for label, col, unit, desc, op, source in (
        ("classified", "idx_type", "次", "概览有分类的板块数", "classified", index),
        (
            "classification_coverage",
            "idx_type",
            "比例",
            "概览有分类的板块占所属板块比例",
            "class_coverage",
            index,
        ),
        (
            "price_coverage",
            "close",
            "比例",
            "有收盘行情的板块占所属板块比例",
            "price_coverage",
            daily,
        ),
        (
            "flow_count",
            "net_amount" if key == "dc" else "bm_net",
            "次",
            "有主力净额的板块数",
            "flow_count",
            "moneyflow_ind_dc" if key == "dc" else daily,
        ),
    ):
        g.add(stem + label, col, unit, desc, op, source=source)
    if key == "dc":
        for label, unit, desc in (
            ("class_pairs", "次", "概览和日线均有分类的板块数"),
            ("class_only_daily", "次", "仅日线有分类的板块数"),
            ("class_matched", "标记", "分类可比板块是否全部一致，无可比板块留空"),
        ):
            g.add(stem + label, "category", unit, desc, label, source=daily)
    else:
        for col, title in (
            ("float_mv", "流通市值"),
            ("total_share", "总股本"),
            ("float_share", "流通股本"),
        ):
            g.add(
                stem + col + "_pairs",
                col,
                "次",
                "概览和日线均有" + title + "的板块数",
                "ref_pairs",
                source=daily,
            )
            g.add(
                stem + col + "_matched",
                col,
                "标记",
                title + "可比板块是否全部一致，无可比板块留空",
                "ref_matched",
                source=daily,
            )


def _sector_slice(g, key, stem, scope, title):
    daily = key + "_daily"
    cash = "moneyflow_ind_dc" if key == "dc" else daily
    amount = "net_amount" if key == "dc" else "bm_net"
    for suffix, col, unit, desc, op, src in (
        ("return_count", "pct_change", "次", "有涨跌幅的板块数", "count", daily),
        (
            "positive",
            "pct_change",
            "比例",
            "上涨占有涨跌幅板块的比例",
            "positive",
            daily,
        ),
        ("strongest", "pct_change", "%", "最高涨跌幅", "max", daily),
        ("weakest", "pct_change", "%", "最低涨跌幅", "min", daily),
        ("turnover", "turnover_rate", "%", "平均换手率", "mean", daily),
        (
            "amount",
            "amount",
            "元" if key == "dc" else "万元",
            "平均成交金额",
            "mean",
            daily,
        ),
        (
            "breadth",
            "up_num down_num",
            "比例",
            "板块上涨家数占涨跌家数的均值",
            "breadth",
            key + "_index" if key == "dc" else daily,
        ),
        ("flow_count", amount, "次", "有主力净额的板块数", "count", cash),
        (
            "net_amount",
            amount,
            "元" if key == "dc" else "万元",
            "平均主力净额",
            "mean",
            cash,
        ),
        (
            "net_ratio",
            "net_amount_rate" if key == "dc" else "bm_ratio",
            "%",
            "平均主力净占比",
            "mean",
            cash,
        ),
    ):
        g.add(
            stem + suffix,
            col,
            unit,
            title + "板块" + desc,
            f"slice_{scope}_{op}",
            source=src,
            caution=_sector_net_note(col) if op == "mean" else "",
        )


def _baskets(group):
    for market, title in (("sh", "沪市"), ("sz", "深市")):
        src = "basket_" + market
        main = "etf_bs_" + market + "_detail"
        flags = "pcf_flags_" + market
        g = group(
            src,
            title + " ETF 申赎篮子",
            " ".join((src, main, flags)),
            process="basket",
            timing="当日申赎清单，按收盘后使用。净值与开关按披露日匹配，未披露不补",
            caution="按基金一篮子等权统计，不是基金实际持仓。仅覆盖已获取的历史清单，现金替代口径可能变化",
        )
        prefix = "basket_" + market + "_"
        g.add(
            prefix + "nav_delay",
            "ann_date trade_date",
            "天",
            "清单披露日距净值归属日的平均自然日数",
            "pcf_delay",
            source=main,
        )
        for k, col, label in [
            ("can_create", "creation_redemption", "允许申购"),
            ("can_redeem", "creation_redemption", "允许赎回"),
            ("iopv", "publish_iopv", "要求公布盘中参考净值"),
        ]:
            g.add(prefix + k, col, "比例", label + "的篮子占比", k, source=flags)
        if market == "sh":
            g.add(
                prefix + "single_market",
                "etf_class",
                "比例",
                "沪市单市场股票 ETF 占比",
                "single_market",
                source=flags,
            )
        g.fields(
            prefix,
            [
                ("funds", "ts_code", "家", "纳入该股票的 ETF 数", "basket_count"),
                ("qty", "qty", "股", "每篮子股票数量均值", "mean"),
                ("qty_max", "qty", "股", "单篮子最多股数", "max"),
                ("cash", "sub_flag", "比例", "标注必须现金替代的篮子比例", "mandatory"),
                ("cpr", "cpr", "%", "平均申购现金替代溢价或保证金率", "mean"),
                ("rdr", "rdr", "%", "平均赎回现金替代折价或保证金率", "mean"),
            ],
        )
        if market == "sh":
            g.add(prefix + "sca", "sca", "元", "平均替代金额", "mean")
        else:
            g.add(prefix + "sub_cc", "sub_cc", "元", "平均申购替代金额", "mean")
            g.add(prefix + "red_cc", "red_cc", "元", "平均赎回替代金额", "mean")
        for col, unit, title in (
            ("pre_cash_component", "元", "本次披露的前期现金差额"),
            ("navpercu", "元", "本次披露的前期最小申赎单位净值"),
            ("nav", "元/份", "本次披露的前期基金净值"),
            ("estimated_cash_component", "元", "预估现金差额"),
            ("max_cash_ratio", "%", "现金替代上限"),
            ("creation_limit", "原刻度", "申购上限"),
            ("redemption_limit", "原刻度", "赎回上限"),
            ("creation_redemption_unit", "份", "最小申赎份额"),
        ):
            g.add(
                prefix + col,
                col,
                unit,
                "成员 ETF 平均" + title,
                "mean",
                source=main,
                caution="单位按基金源值" if unit == "原刻度" else "",
            )
        _etf_market(group, market, main)


def _etf_market(group, market, details):
    """按当日成分计算所关联基金的口径。份额及规模不和篮子日前的净值混用。"""
    src = "basket_" + market
    label = "沪市" if market == "sh" else "深市"
    g = group(
        "etf_market_" + market,
        label + "篮子关联 ETF",
        f"{src} {details} pcf_size pcf_share pcf_quote pcf_adjust pcf_limit pcf_auction",
        process="basket",
        lag=1,
        timing="清单与基金数据同日匹配，次交易日使用",
        caution="时点代理，部分净值延后公布。只汇总有值的关联基金，金额和份额均非个股实际成交或持仓",
    )
    prefix = "etf_" + market + "_"
    for source, rows in [
        (
            "pcf_size",
            [
                ("funds", "total_share", "只", "份额有值的基金数", "fund_count"),
                ("shares", "total_share", "万份", "基金总份额合计", "fund_sum"),
                ("aum", "total_size", "万元", "净资产规模合计", "fund_sum"),
                ("aum_max", "total_size", "万元", "最大单只净资产", "max"),
                ("nav", "nav", "元/份", "平均单位净值", "fund_mean"),
                ("nav_close", "close", "元/份", "规模表平均收盘价", "fund_mean"),
                ("premium", "close nav", "比例", "平均收盘折溢价率", "fund_premium"),
                (
                    "size_gap",
                    "nav total_share total_size",
                    "比例",
                    "规模与份额乘净值的平均绝对相对差",
                    "fund_size_gap",
                ),
                (
                    "share_gap",
                    "total_share",
                    "比例",
                    "与基金份额表的平均绝对相对差",
                    "fund_share_gap",
                ),
                ("delta", "total_share", "万份", "连续两日份额变化合计", "fund_delta"),
                (
                    "growth",
                    "total_share",
                    "比例",
                    "连续两日份额增幅均值",
                    "fund_growth",
                ),
                (
                    "net_amount",
                    "total_share nav",
                    "万元",
                    "份额变化乘当日净值合计",
                    "fund_net",
                ),
                ("rising", "total_share", "比例", "份额增加的基金占比", "fund_rising"),
                ("matched", "total_share", "只", "可比连续份额的基金数", "fund_pairs"),
            ],
        ),
        (
            "pcf_share",
            [("reported", "fd_share", "万份", "基金份额表份额合计", "fund_sum")],
        ),
        (
            "pcf_quote",
            [
                ("prev", "pre_close", "元/份", "平均昨收价", "fund_mean"),
                ("open", "open", "元/份", "平均开盘价", "fund_mean"),
                ("high", "high", "元/份", "平均最高价", "fund_mean"),
                ("low", "low", "元/份", "平均最低价", "fund_mean"),
                ("close", "close", "元/份", "平均收盘价", "fund_mean"),
                ("change", "change", "元/份", "平均涨跌额", "fund_mean"),
                ("ret", "pct_chg", "%", "平均涨跌幅", "fund_mean"),
                ("volume", "vol", "手(基金)", "成交份额合计", "fund_sum"),
                ("amount", "amount", "千元", "成交金额合计", "fund_sum"),
            ],
        ),
        (
            "pcf_adjust",
            [
                ("adj", "adj_factor", "倍", "复权因子均值", "fund_mean"),
                (
                    "adj_changed",
                    "adj_factor",
                    "比例",
                    "前后交易日复权因子有变的比例",
                    "fund_adjusted",
                ),
            ],
        ),
        (
            "pcf_limit",
            [
                ("limit_base", "pre_close", "元/份", "涨跌停基准均价", "fund_mean"),
                ("up_limit", "up_limit", "元/份", "平均涨停价", "fund_mean"),
                ("down_limit", "down_limit", "元/份", "平均跌停价", "fund_mean"),
            ],
        ),
        (
            "pcf_auction",
            [
                ("auction_volume", "vol", "份", "开盘竞价成交份额合计", "fund_sum"),
                (
                    "auction_price",
                    "price",
                    "元/份",
                    "开盘竞价成交均价的均值",
                    "fund_mean",
                ),
                ("auction_amount", "amount", "元", "开盘竞价成交金额合计", "fund_sum"),
                ("auction_prev", "pre_close", "元/份", "开盘竞价昨收均价", "fund_mean"),
                (
                    "auction_ratio",
                    "volume_ratio",
                    "倍",
                    "开盘竞价量比均值",
                    "fund_mean",
                ),
            ],
        ),
        (
            src,
            [
                (
                    "exposure",
                    "qty sub_flag",
                    "股",
                    "按基金份额折算的一篮子等效股数合计",
                    "fund_exposure",
                ),
                (
                    "flow",
                    "qty sub_flag",
                    "股",
                    "按基金份额变化折算的一篮子等效股数变化合计",
                    "fund_flow",
                ),
            ],
        ),
    ]:
        for suffix, col, unit, title, op in rows:
            notes = []
            if op in (
                "fund_delta",
                "fund_growth",
                "fund_net",
                "fund_rising",
                "fund_pairs",
                "fund_flow",
            ):
                notes.append(
                    "仅相邻交易日均有份额且复权因子未变，份额拆合等仍可能影响结果"
                )
            if op in ("fund_flow", "fund_exposure"):
                notes.append(
                    "按当日数量除以最小申赎份额换算，剔除必须现金替代和未知标识。不是实物申赎实绩"
                )
            if source == "pcf_auction":
                notes.append("部分日期或交易所无竞价记录")
            g.add(
                prefix + suffix,
                col,
                unit,
                title,
                op,
                source=source,
                caution="。".join(notes),
            )


def _bonds(group):
    base = "issuer_cb_map"
    g = group(
        "issuer_cb_daily",
        "关联转债行情",
        "issuer_cb_daily " + base,
        process="issuer",
        caution="仅覆盖有转债交易的正股，价格与比例跨债等权，成交量额跨债合计，正股代码映射可能修订",
    )
    g.add("cb_traded_count", "ts_code", "次", "有行情的转债数", "bond_count")
    g.fields(
        "cb_",
        [
            ("open", "open", "元/张", "开盘价", "mean"),
            ("high", "high", "元/张", "最高价", "mean"),
            ("low", "low", "元/张", "最低价", "mean"),
            ("prev_close", "pre_close", "元/张", "昨收", "mean"),
            ("close", "close", "元/张", "收盘价", "mean"),
            ("return", "pct_chg", "%", "涨跌幅", "mean"),
            ("change", "change", "元/张", "涨跌额", "mean"),
            ("volume", "vol", "手(债券)", "总成交量", "sum"),
            ("amount", "amount", "万元", "总成交额", "sum"),
            ("bond_value", "bond_value", "元/张", "纯债价值", "mean"),
            ("bond_premium", "bond_over_rate", "%", "纯债溢价率", "mean"),
            ("conversion_value", "cb_value", "元/张", "转股价值", "mean"),
            ("conversion_premium", "cb_over_rate", "%", "转股溢价率", "mean"),
            ("lowest_premium", "cb_over_rate", "%", "最低转股溢价率", "min"),
        ],
    )
    for k, col, unit, title in [
        ("term", "maturity", "年", "发行期限"),
        ("par", "par", "元/张", "面值"),
        ("issue_price", "issue_price", "元/张", "发行价"),
        ("size", "issue_size", "元", "发行规模"),
        ("init_price", "first_conv_price", "元/股", "初始转股价"),
    ]:
        g.add("cb_" + k, col, unit, "平均" + title, "mean", source=base)
    g.add(
        "cb_listed_days", "list_date", "天", "平均已上市天数", "bond_days", source=base
    )

    def note(key, label, caution=""):
        return group(
            key,
            label,
            key + " " + base,
            process="issuer",
            lag=1,
            event=True,
            caution="按正股映射，同期多只转债取统计值"
            + ("；" + caution if caution else ""),
        )

    g = note(
        "issuer_cb_rate",
        "转债分年票息",
        "按本期起息日与上市日较晚者后一个交易日揭示，按条款代理，不据此判断债券是否仍存续",
    )
    g.fields(
        "cb_coupon_",
        [
            ("count", "ts_code", "次", "开始计息的债券数", "bond_count"),
            ("annual", "coupon_rate", "%", "本期票面利率均值", "mean"),
            ("frequency", "rate_freq", "次", "年付息次数均值", "mean"),
            (
                "period",
                "rate_end_date rate_start_date",
                "天",
                "条款规定的计息区间跨度",
                "days",
            ),
        ],
    )
    g = note("issuer_cb_price_chg", "转债转股价调整")
    g.fields(
        "cb_reprice_",
        [
            ("count", "publish_date", "次", "转股价调整记录数", "count"),
            ("initial", "convert_price_initial", "元/股", "初始转股价", "mean"),
            ("before", "convertprice_bef", "元/股", "调整前转股价", "mean"),
            ("after", "convertprice_aft", "元/股", "调整后转股价", "mean"),
            ("lead", "change_date publish_date", "天", "公告至生效天数", "days"),
        ],
    )
    g = note("issuer_cb_share", "转债转股公告")
    for col, unit, label, op in (
        ("issue_size", "元", "发行总额", "sum"),
        ("convert_price_initial", "元/股", "初始转股价", "mean"),
        ("convert_price", "元/股", "本次转股价", "mean"),
        ("convert_val", "元", "本次转股金额", "sum"),
        ("convert_vol", "股", "本次转股股数", "sum"),
        ("convert_ratio", "%", "本次转股比例", "mean"),
        ("acc_convert_val", "元", "累计转股金额", "sum"),
        ("acc_convert_vol", "股", "累计转股股数", "sum"),
        ("acc_convert_ratio", "%", "累计转股比例", "mean"),
        ("remain_size", "元", "债券剩余面值", "sum"),
        ("total_shares", "股", "转股后总股本", "max"),
    ):
        g.add(
            "cb_report_" + col,
            col,
            unit,
            label,
            op,
            caution="百分数及分母待核" if unit == "%" else "",
        )
    g = note(
        "issuer_cb_terms",
        "转债上市条款",
        "上市日后首个交易日。条款来自发行资料，源历史可能修订",
    )
    g.fields(
        "cb_initial_",
        [
            ("count", "ts_code", "次", "当日上市债券数", "bond_count"),
            ("exchangeable", "cb_type", "比例", "可交换债占比", "exchangeable"),
            ("coupon", "coupon_rate", "%", "平均票面利率", "mean", "分年票息口径待核"),
            ("additional_rate", "add_rate", "%", "平均补偿利率", "mean"),
            ("payments", "pay_per_year", "次", "年均付息次数", "mean"),
            (
                "redemption_price",
                "maturity_call_price",
                "元/张",
                "含税到期赎回价格均值",
                "mean",
            ),
            (
                "issue_rating",
                "issue_rating",
                "级",
                "最优发行评级，AAA 为 1",
                "min_rating",
            ),
            ("guarantee", "guarantee_type", "标记", "担保方式中含保证", "guarantee"),
            (
                "collateral",
                "guarantee_type",
                "标记",
                "担保方式中含质押或抵押",
                "collateral",
            ),
            ("rate_forms", "rate_type", "次", "利率类型种类数", "nunique"),
        ],
    )
    for col, title in [
        ("rate_clause", "利率"),
        ("put_clause", "回售"),
        ("reset_clause", "向下修正"),
        ("call_clause", "赎回"),
        ("conv_clause", "转股"),
    ]:
        g.add(
            "cb_initial_" + col + "_chars",
            col,
            "次",
            title + "条款平均字符数",
            "avg_len",
        )
    g = note("issuer_cb_call", "转债赎回公告", "赎回结果仅在赎回和付款日已过时列示")
    g.fields(
        "cb_call_",
        [
            ("count", "ann_date", "次", "赎回相关记录数", "count"),
            ("forced", "call_type", "标记", "涉及强赎", "forced"),
            ("types", "is_call", "次", "披露进度种类数", "nunique"),
            ("price", "call_price", "元/张", "含税赎回价", "mean"),
            ("net_price", "call_price_tax", "元/张", "扣税赎回价", "mean"),
            ("volume", "call_vol", "张", "赎回张数", "sum"),
            ("amount", "call_amount", "万元", "赎回面值合计，非含息实付额", "sum"),
        ],
    )
    g = note("issuer_cb_rating", "转债评级")
    g.fields(
        "cb_rating_",
        [
            ("records", "ann_date", "次", "评级发布数", "count"),
            ("initial", "rating_way", "次", "首次评级数", "rating_initial"),
            ("follow", "rating_way", "次", "跟踪评级数", "rating_follow"),
            ("long", "rating_type", "次", "长期评级数", "rating_long"),
            ("delay", "ann_date rating_date", "天", "评级至公告的平均间隔", "days"),
            ("firms", "rating_com_name", "家", "评级机构数", "nunique"),
            ("highest", "rating", "级", "最优评级，AAA 为 1，AA+ 为 2", "min_rating"),
            ("lowest", "rating", "级", "最弱评级，AAA 为 1，AA+ 为 2", "max_rating"),
            ("negative", "rating_outlook", "标记", "包含负面展望", "negative_rating"),
            ("positive", "rating_outlook", "标记", "包含正面展望", "positive_rating"),
        ],
    )
    g = note(
        "issuer_top10_cb_holders",
        "前十大转债持有人",
        "无公告日，使用期末满 125 日后的保守代理",
    )
    g.fields(
        "cb_top10_",
        [
            ("count", "holder_name", "家", "不同持有人数", "nunique"),
            ("held", "hold_amount", "万张", "持有张数", "sum"),
            ("ratio", "hold_ratio", "%", "合计持有比例", "sum"),
            ("largest", "hold_ratio", "%", "最大持有比例", "max"),
            ("last_rank", "holder_rank", "名次", "披露的最末排名", "max"),
        ],
    )
    g = note("issuer_cb_issue", "转债发行结果", "仅取发行结果公告及其后的可见数值")
    g.fields(
        "cb_issued_",
        [
            ("priority", "issue_type", "标记", "含优先配售", "cb_priority"),
            ("online", "issue_type", "标记", "含网上定价", "cb_online"),
            ("offline", "issue_type", "标记", "含网下配售", "cb_offline"),
            (
                "result_days",
                "res_ann_date onl_date",
                "天",
                "网上发行到结果公告的平均天数",
                "days",
            ),
            (
                "payment_days",
                "shd_ration_pay_date shd_ration_record_date",
                "天",
                "配售登记至缴款的平均天数",
                "days",
            ),
            (
                "priority_days",
                "shd_ration_date shd_ration_record_date",
                "天",
                "登记至原股东配售的平均天数",
                "days",
            ),
        ],
    )
    for col, unit, label in [
        ("plan_issue_size", "元", "计划发行总额"),
        ("issue_size", "元或亿元", "实际发行总额"),
        ("issue_price", "元/张", "发行价格"),
        ("issue_cost", "元", "发行费用"),
        ("onl_size", "张", "网上发行数"),
        ("onl_pch_vol", "张", "网上申购数"),
        ("onl_pch_num", "户", "网上申购户数"),
        ("onl_pch_excess", "倍", "网上超额认购倍数"),
        ("onl_winning_rate", "%", "网上中签率"),
        ("shd_ration_price", "元/张", "原股东配售价"),
        ("shd_ration_ratio", "原刻度", "原股东配售比例"),
        ("shd_ration_size", "张", "原股东配售数"),
        ("shd_ration_vol", "张", "原股东有效申购数"),
        ("shd_ration_num", "户", "原股东有效申购户数"),
        ("shd_ration_excess", "倍", "原股东超额申购倍数"),
        ("offl_size", "张", "网下发行数"),
        ("offl_deposit", "%", "网下定金比例"),
        ("offl_pch_vol", "张", "网下申购数"),
        ("offl_pch_num", "户", "网下申购户数"),
        ("offl_pch_excess", "倍", "网下超额申购倍数"),
        ("offl_winning_rate", "%", "网下中签率"),
        ("lead_underwriter_vol", "张", "主承销商包销张数"),
    ]:
        g.add(
            "cb_issued_" + col,
            col,
            unit,
            label + "均值",
            "mean",
            out_unit="元" if col == "issue_size" else None,
            caution="原值混合元与亿元，按同券 cb_basic 发行额逐条核验换算，不匹配留空"
            if col == "issue_size"
            else "原单位待核"
            if unit == "原刻度"
            else "",
        )


def _snapshot(group):
    g = group(
        "dc_flow_lead",
        "东方财富板块主力净流入最大股",
        "dc_flow_lead bak_profile",
        lag=1,
        process="leader",
        caution="按同日唯一股票简称匹配。板块范围和分类历年变化，板块资金流不能作为该股票的资金流",
    )
    g.add(
        "dc_lead_boards",
        "ts_code buy_sm_amount_stock",
        "次",
        "被列为主力净流入最大股的板块数",
        "leader_count",
    )
    for key, kind in (("industry", "行业"), ("area", "地域"), ("concept", "概念")):
        g.add(
            "dc_lead_" + key,
            "content_type",
            "次",
            "其中" + kind + "板块数",
            "leader_" + key,
        )
    for col, key, unit, title in (
        ("net_amount", "amount", "元", "板块主力净流入"),
        ("net_amount_rate", "ratio", "%", "板块主力净流入占比"),
        ("rank", "rank", "名次", "板块资金流排名"),
    ):
        for op, label in (("mean", "均值"), ("min", "最小值"), ("max", "最大值")):
            g.add("dc_lead_" + key + "_" + op, col, unit, title + label, op)
    g = group(
        "bak_profile",
        "历史分类同组统计",
        "bak_profile daily",
        process="profile",
        caution="同日备用列表的分类可能修订。按历史快照中有交易的证券统计，包含自身，不等于指数收益",
    )
    for label, k in [("地域", "area"), ("行业", "industry")]:
        for suffix, col, unit, desc, op in [
            ("count", "ts_code", "家", "有成交的股票家数", "peer_count"),
            ("return", "pct_chg", "%", "等权涨跌幅", "peer_return"),
            ("up_fraction", "pct_chg", "比例", "上涨家数占比", "peer_up"),
            ("dispersion", "pct_chg", "%", "涨跌幅总体标准差", "peer_std"),
            ("amount", "amount", "千元", "成交金额合计", "peer_amount"),
            ("volume", "vol", "手", "成交股数合计", "peer_vol"),
        ]:
            g.add(f"bak_{k}_{suffix}", col, unit, label + desc, op, source="daily")
    for tag, label, key, points in [
        ("sector", "行业", "moneyflow_ind_ths", "close"),
        ("theme", "概念", "moneyflow_cnt_ths", "industry_index"),
    ]:
        g = group(
            "ths_lead_" + tag,
            "同花顺" + label + "领涨",
            key + " bak_profile daily ths_daily limit_cpt_list",
            process="leader",
            lag=1,
            event=True,
            timing="归属日后首个交易日，仅有领涨记录的股票",
            caution="只映射同日唯一简称匹配的领涨股。按板块等权统计，不代表全量成员。简称及板块分类可能修订",
        )
        prefix = "lead_" + tag + "_"
        for suffix, col, unit, desc, op in [
            ("boards", "ts_code", "家", "领涨板块数", "leader_count"),
            ("index", points, "点", "领涨板块点位均值", "mean"),
            ("return", "pct_change", "%", "板块涨跌幅均值", "mean"),
            ("stocks", "company_num", "家", "成分股数均值", "mean"),
            ("stock_return", "pct_change_stock", "%", "领涨股票涨跌幅均值", "mean"),
            ("price", "close_price", "元/股", "领涨股票最新价均值", "mean"),
            (
                "matched",
                "close_price",
                "比例",
                "领涨价与同日收盘相差不超过一分钱的比例",
                "leader_matched",
            ),
            ("buy", "net_buy_amount", "亿元", "资金流入均值", "mean"),
            ("sell", "net_sell_amount", "亿元", "资金流出均值", "mean"),
            ("net", "net_amount", "亿元", "净流入均值", "mean"),
            ("max_net", "net_amount", "亿元", "最高净流入", "max"),
            ("min_net", "net_amount", "亿元", "最低净流入", "min"),
        ]:
            g.add(prefix + suffix, col, unit, desc, op)
        for col, unit, desc in [
            ("close", "点", "收盘"),
            ("open", "点", "开盘"),
            ("high", "点", "最高"),
            ("low", "点", "最低"),
            ("pre_close", "点", "昨收"),
            ("change", "点", "涨跌点数"),
            ("avg_price", "元/股", "平均价"),
            ("pct_change", "%", "涨跌幅"),
            ("vol", "手", "成交股数"),
            ("turnover_rate", "%", "换手率"),
            ("total_mv", "元", "总市值"),
            ("float_mv", "元", "流通市值"),
        ]:
            g.add(
                prefix + "index_" + col,
                col,
                unit,
                "领涨板块日行情" + desc + "均值",
                "mean",
                source="ths_daily",
            )
        for suffix, col, unit, desc, op in [
            ("hot", "rank", "家", "同时上最强板块榜的板块数", "rank_count"),
            ("rank", "rank", "名次", "上榜最优名次", "min"),
            ("days", "days", "天", "最长上榜天数", "max"),
            ("consecutive", "cons_nums", "家", "最多连板家数", "max"),
            ("up", "up_nums", "家", "最多涨停家数", "max"),
            ("hot_return", "pct_chg", "%", "上榜板块平均涨跌幅", "mean"),
            ("window", "up_stat", "天", "最高连板统计的最长观察天数", "stat_days"),
            ("height", "up_stat", "次", "最高连板统计中最大板数", "stat_count"),
        ]:
            g.add(prefix + suffix, col, unit, desc, op, source="limit_cpt_list")
