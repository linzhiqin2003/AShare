"""事件日字段的来源、计量和合成口径。缺事件不补零，禁止未公告状态倒灌。"""


def install(group):
    _revisions(group)
    _supplementary(group)

    def event(key, title, sources=None, *, timing="", caution="", process="event"):
        return group(
            key,
            title,
            sources,
            lag=1,
            event=True,
            process=process,
            timing=timing,
            caution=caution,
        )

    g = event(
        "forecast_notice",
        "业绩预告公告",
        "forecast_wide",
        caution="同日优先最新报告期。首次公告日只用于判断是否有变更，不把本次内容提前至首次公告",
    )
    for tag, category in FORECAST_TYPES.items():
        g.add("guidance_" + tag, "type", "标记", "类别为" + category, "guidance_" + tag)
    g.fields(
        "guidance_",
        [
            (
                "lead",
                "end_date ann_date",
                "天",
                "公告至预告期末天数，期后披露为负",
                "days",
            ),
            ("delay", "ann_date first_ann_date", "天", "距本期首次公告天数", "days"),
            (
                "reissued",
                "ann_date first_ann_date",
                "标记",
                "本次晚于首次公告",
                "later",
            ),
            (
                "profit_width",
                "net_profit_max net_profit_min",
                "万元",
                "预告归母利润上限减下限",
                "range_width",
            ),
            (
                "profit_mid",
                "net_profit_max net_profit_min",
                "万元",
                "预告归母净利上下限中点",
                "range_mid",
            ),
            (
                "growth_width",
                "p_change_max p_change_min",
                "百分点",
                "净利润变动上下限之差",
                "range_width",
            ),
            (
                "growth_mid",
                "p_change_max p_change_min",
                "%",
                "净利润变动区间中点",
                "range_mid",
            ),
        ],
    )
    for table, head, title in [
        ("income", "inc", "利润表"),
        ("balancesheet", "bs", "资产负债表"),
        ("cashflow", "cf", "现金流量表"),
    ]:
        g = event(
            table + "_notice",
            title + "披露",
            table + "_wide",
            caution="仅以本次合并表公告评估时滞，同日多期取最新一期",
        )
        g.fields(
            "filing_" + head + "_",
            [
                (
                    "lag",
                    "end_date",
                    "天",
                    "期末至正式公告与实际公告较晚者天数",
                    "notice_age",
                ),
                (
                    "gap",
                    "f_ann_date ann_date",
                    "天",
                    "实际公告日晚于公告日的天数，可为负",
                    "days",
                ),
                (
                    "comp_type",
                    "comp_type",
                    "级",
                    "报表企业类型代码，仅用于分组",
                    "direct",
                ),
            ],
        )
    g = event(
        "stk_holdernumber", "股东户数", caution="同日多期取最新截止日，不沿用陈旧户数"
    )
    g.fields(
        "holders_",
        [
            ("count", "holder_num", "户", "截止日股东户数"),
            ("age", "ann_date end_date", "天", "公告距统计截止日", "age"),
        ],
    )
    for k, label, prefix in (
        ("top10_holders", "前十大股东", "top10_"),
        ("top10_floatholders", "前十大流通股东", "float10_"),
    ):
        g = event(
            k,
            label,
            caution="按公告批次，部分企业不足十名。持股比例可能同时覆盖不同股类",
        )
        g.fields(
            prefix,
            [
                ("owners", "holder_name", "家", "不同股东名数", "nunique"),
                ("rows", "hold_amount", "次", "持股明细条数", "count"),
                ("shares", "hold_amount", "股", "合计持股数", "sum"),
                ("largest_shares", "hold_amount", "股", "最大单一持股数", "max"),
                ("ratio", "hold_ratio", "%", "占总股本比例合计", "sum"),
                ("largest_ratio", "hold_ratio", "%", "单一最大总股本占比", "max"),
                ("float_ratio", "hold_float_ratio", "%", "占流通股本比例合计", "sum"),
                (
                    "largest_float_ratio",
                    "hold_float_ratio",
                    "%",
                    "最大单一流通股本占比",
                    "max",
                ),
                (
                    "hhi",
                    "hold_ratio",
                    "比例",
                    "总股本持股比例的平方和，仅含上榜股东",
                    "pct_hhi",
                ),
                (
                    "float_hhi",
                    "hold_float_ratio",
                    "比例",
                    "流通股本持股比例的平方和，仅含上榜股东",
                    "pct_hhi",
                ),
                (
                    "change",
                    "hold_change",
                    "股",
                    "在榜者持股变动合计，不含退出者",
                    "sum",
                ),
                ("positive", "hold_change", "次", "增持记录数", "positive"),
                ("negative", "hold_change", "次", "减持记录数", "negative"),
                ("individuals", "holder_type", "次", "自然人股东记录数", "person"),
                (
                    "individual_ratio",
                    "hold_ratio holder_type",
                    "%",
                    "自然人占总股本",
                    "person_ratio",
                ),
                (
                    "fund_ratio",
                    "hold_ratio holder_type",
                    "%",
                    "基金类股东占总股本",
                    "fund_ratio",
                ),
                (
                    "north_ratio",
                    "hold_ratio holder_name",
                    "%",
                    "香港中央结算名下占总股本",
                    "north_ratio",
                ),
                ("types", "holder_type", "次", "股东类型数", "nunique"),
                ("age", "ann_date end_date", "天", "披露时滞", "age"),
            ],
        )
    g = event(
        "fund_period",
        "公募持仓定期截面",
        "fund_portfolio",
        process="fund_period",
        timing="季末后第 1 个月末、半年末或年末后第 3 个月末截取，次交易日可见，不续填",
        caution="每个基金取截至月末最后一次披露。季报只见部分持仓，长期未披露和多份额代码会影响总量，不与单日公告相加",
    )
    for months, prefix in ((1, "季末后第 1 个月末"), (3, "半年末或年末后第 3 个月末")):
        for suffix, cols, unit, label in (
            ("funds", "ts_code", "只", "持仓基金代码数"),
            ("value", "mkv", "元", "持股市值合计"),
            ("shares", "amount", "股", "持股数量合计"),
            ("float_ratio", "stk_float_ratio", "%", "占流通股本比重合计，供应商舍入"),
            ("mean_weight", "stk_mkv_ratio", "%", "股票投资中平均持仓权重"),
            ("max_weight", "stk_mkv_ratio", "%", "股票投资中最大持仓权重"),
            ("largest", "mkv", "元", "单基金最大持仓市值"),
            ("top_share", "mkv", "比例", "持股市值最大者占本股披露市值的比例"),
            ("hhi", "mkv", "比例", "本股在各持仓基金之间的市值份额平方和"),
            ("age", "ann_date end_date", "天", "已披露基金平均公告时滞"),
            (
                "conflicts",
                "mkv amount stk_mkv_ratio stk_float_ratio",
                "只",
                "同批同股数值冲突的基金代码数",
            ),
        ):
            g.add(
                f"fund_month{months}_{suffix}",
                cols,
                unit,
                prefix + label,
                f"cut{months}_" + suffix,
            )
    g = event(
        "fund_holdings",
        "公募持仓公告",
        process="fund",
        caution="同日披露批次，基金代码可能对应不同份额。季报和半年报或年报有重叠，不可跨公告直接累加",
    )
    g.fields(
        "fund_filing_",
        [
            ("count", "ts_code", "家", "公告基金代码数", "fund_count"),
            ("value", "mkv", "元", "批次持股市值合计", "sum"),
            ("largest", "mkv", "元", "单基金最大持股市值", "max"),
            ("shares", "amount", "股", "合计持股数", "sum"),
            (
                "float_ratio",
                "stk_float_ratio",
                "%",
                "披露批次占流通股本比例之和",
                "sum",
                "供应商舍入及份额重复风险",
            ),
            (
                "weight",
                "stk_mkv_ratio",
                "%",
                "股票持仓市值中的平均权重",
                "mean",
                "半年报和年报末次披露合计中位数约 100%，季报通常只列部分持仓。不可按上市公司总市值解读",
            ),
            (
                "max_weight",
                "stk_mkv_ratio",
                "%",
                "股票持仓市值中的最大权重",
                "max",
                "按单基金股票持仓估计，受披露范围、舍入和份额重复影响",
            ),
            ("age", "ann_date end_date", "天", "披露时滞的均值", "age"),
        ],
    )
    g = event(
        "fina_audit",
        "财务审计",
        caution="非标状态依赖审计意见文本分类，保留未能分类的空值",
    )
    g.fields(
        "audit_",
        [
            ("fees", "audit_fees", "元", "审计费用", "max"),
            ("clean", "audit_result", "标记", "标准无保留意见", "clean"),
            ("modified", "audit_result", "标记", "非标准意见", "modified"),
            ("qualified", "audit_result", "标记", "保留意见", "qualified"),
            (
                "disclaimer",
                "audit_result",
                "标记",
                "无法表示或拒绝表示意见",
                "disclaimer",
            ),
            ("adverse", "audit_result", "标记", "否定意见", "adverse"),
            ("emphasis", "audit_result", "标记", "审计报告带强调事项段", "emphasis"),
            (
                "going_concern",
                "audit_result",
                "标记",
                "意见文字载有持续经营重大不确定性",
                "going_concern",
                "仅核对意见摘要字样，未出现不表示无相关风险",
            ),
            (
                "explanation",
                "audit_result",
                "标记",
                "意见文字载有解释性说明",
                "audit_explanation",
                "仅核对意见摘要字样，未出现不表示无相关风险",
            ),
            ("agencies", "audit_agency", "家", "审计机构名称数", "nunique"),
            (
                "signatories",
                "audit_sign",
                "人",
                "按常见分隔符拆分的签名人数",
                "persons",
                "签名格式可能变化",
            ),
            ("age", "ann_date end_date", "天", "审计披露时滞", "age"),
        ],
    )
    g = event(
        "stk_rewards",
        "管理层薪酬持股",
        caution="按报告明细行统计，兼任职务或重复披露可能重复计数",
    )
    g.fields(
        "officer_",
        [
            ("rows", "title", "次", "薪酬及持股明细行数", "count"),
            ("roles", "title", "次", "职务种类数", "nunique"),
            ("pay_total", "reward", "元", "报酬合计", "sum"),
            ("pay_avg", "reward", "元", "平均报酬", "mean"),
            ("pay_max", "reward", "元", "最高报酬", "max"),
            ("pay_median", "reward", "元", "报酬中位数", "median"),
            ("hold_total", "hold_vol", "股", "披露持股合计", "sum"),
            ("hold_max", "hold_vol", "股", "最大持股数", "max"),
            ("hold_avg", "hold_vol", "股", "平均持股数", "mean"),
            ("holding_rows", "hold_vol", "次", "正持股记录数", "positive"),
            ("age", "ann_date end_date", "天", "薪酬披露时滞", "age"),
        ],
    )
    g = event(
        "stk_managers", "管理层任职公告", caution="按披露行计数，不用事后离任日及履历"
    )
    g.fields(
        "manager_",
        [
            ("records", "lev", "次", "任职信息记录数", "count"),
            ("roles", "title", "次", "职务类别数", "nunique"),
            ("board", "lev", "次", "董事会成员记录数", "board"),
            ("executive", "lev", "次", "高管记录数", "executive"),
            ("supervisor", "lev", "次", "监事记录数", "supervisor"),
            ("independent", "title", "次", "独立董事记录数", "independent"),
            ("tech", "lev", "次", "核心技术人员记录数", "tech"),
            (
                "tenure",
                "begin_date ann_date",
                "天",
                "已到任记录自任职起至公告的平均天数",
                "tenure",
            ),
        ],
    )
    g = event(
        "manager_education",
        "管理层任职公告学历",
        caution="按任职记录统计，多职务可能重复。披露缺失与未识别类别不进入学历占比分母，可能存在事后更新",
    )
    g.fields(
        "manager_edu_",
        [
            ("known", "edu", "次", "学历可识别记录数", "edu_records"),
            ("coverage", "edu", "比例", "学历可识别记录比例", "edu_coverage"),
            ("bachelor", "edu", "比例", "本科及以上占已知比例", "edu_bachelor"),
            ("graduate", "edu", "比例", "硕士及以上占已知比例", "edu_graduate"),
            ("phd", "edu", "比例", "博士占已知比例", "edu_phd"),
        ],
    )
    g = event(
        "disclosure_date",
        "财报披露安排",
        timing="实际披露及安排公告二者较晚日后的首个交易日",
        caution="仅在财报已披露后衡量延期，不把最后修订的预约日倒填到事前",
    )
    g.fields(
        "filing_",
        [
            ("delay", "actual_date pre_date", "天", "实际披露日减预披露日", "days"),
            ("age", "actual_date end_date", "天", "实际披露距期末天数", "days"),
            ("scheduled_age", "pre_date end_date", "天", "预约日距期末天数", "days"),
            (
                "revision",
                "modify_date actual_date",
                "标记",
                "披露时已有修订记录",
                "revised",
            ),
            ("lead", "actual_date ann_date", "天", "实际披露距初次安排天数", "days"),
        ],
    )
    for code, kind in SEGMENT_TYPES.items():
        k = "business_" + code
        g = event(
            k,
            "主营分部按" + kind,
            k + " income_wide",
            process="business",
            timing="同证券同报告期合并利润表首次披露的公告与实际公告较晚日后首个交易日",
            caution=(
                "披露日代理。仅人民币。同名汇总与有父项的子项不再相加。调整和抵销按源符号计入合计，"
                "不计入业务集中度。分部可能不完整，需看同日核对标记"
                + (
                    "。S 是实测补充类型，销售模式按名称判断，口径待核"
                    if code == "s"
                    else ""
                )
            ),
        )
        _business_terms(g, code)

    _capital(event)
    _coverage(event)
    _expectations(event)
    _issuance(event)


SEGMENT_TYPES = {"p": "产品", "i": "行业", "d": "地区", "s": "销售渠道"}
SEGMENT_NAMES = {
    "d": {
        "domestic": (
            "境内",
            r"^(?:境内|国内|内销|中国大陆|中国境内)(?:地区|销售|市场|收入|业务|销售收入)?$",
        ),
        "overseas": (
            "境外",
            r"^(?:境外|国外|外销|海外|中国境外|出口)(?:地区|销售|市场|收入|业务|销售收入)?$",
        ),
    },
    "s": {
        "direct": ("直销", r"^直销(?:模式)?$"),
        "dealer": ("经销", r"^(?:传统)?经销(?:商|模式)?$"),
    },
}


def _business_terms(g, code):
    """每种分类只用相应明细。只对实测存在层级的类型另拆汇总和调整。"""
    prefix = "segment_" + code + "_"

    def add(suffix, columns, unit, label, op=None, caution=""):
        g.add(
            prefix + suffix,
            columns,
            unit,
            label,
            "segment_" + (op or suffix),
            caution=caution,
        )

    amounts = {"sales": "收入", "profit": "利润", "cost": "成本"}
    add("items", "bz_item", "次", "不同业务明细名称数")
    for key, label in amounts.items():
        add(key, "bz_" + key, "元", "一级项目" + label + "合计（含调整及抵销）", "net")
    add("largest_sales", "bz_sales", "元", "最大业务明细收入", "max")
    add("largest_profit", "bz_profit", "元", "最大业务明细利润", "max")
    add("largest_ratio", "bz_sales", "比例", "最大正收入业务占正收入之和")
    add(
        "second_ratio", "bz_sales", "比例", "第二大正收入业务占正收入之和，不足两项留空"
    )
    add(
        "top3_ratio", "bz_sales", "比例", "前三大正收入业务占正收入之和，不足三项取全部"
    )
    add("hhi", "bz_sales", "比例", "正收入业务集中度")
    add("profit_hhi", "bz_profit", "比例", "正利润业务集中度", "hhi")
    add("loss_items", "bz_profit", "次", "亏损业务明细条目数")
    add("loss_amount", "bz_profit", "元", "亏损业务明细利润合计，按负值列示")
    add(
        "loss_exposure",
        "bz_sales bz_profit",
        "比例",
        "已给出利润的正收入业务中亏损业务收入占比",
    )
    add("margin", "bz_profit bz_sales", "比例", "利润与收入均披露的业务明细汇总利润率")
    add("margin_coverage", "bz_sales bz_profit", "比例", "已给出利润的业务占正收入之和")
    add("sales_gap", "bz_sales", "比例", "一级项目收入合计除以同报告期营业收入减一")
    add(
        "reconciled",
        "bz_sales",
        "标记",
        "一级项目收入合计与同报告期营业收入相差不超过 5%",
    )
    if code != "s":
        add("nested_items", "bz_item", "次", "已匹配父项而排除的嵌套子项数")
        add("adjustment_items", "bz_item", "次", "一级调整和抵销条目数")
        for part, title in (
            ("header", "源表同名汇总"),
            ("adjustment", "一级调整和抵销合计"),
            ("detail", "一级业务明细合计"),
        ):
            for key, label in amounts.items():
                add(part + "_" + key, "bz_" + key, "元", title + label, part)
    for group, (label, _) in SEGMENT_NAMES.get(code, {}).items():
        risk = "仅按明确的项目名称匹配，未标注项不归类，缺项不能当零"
        for key, title in amounts.items():
            add(
                group + "_" + key,
                "bz_" + key,
                "元",
                label + "明示业务" + title + "合计",
                group + "_sum",
                risk,
            )
        add(
            group + "_ratio",
            "bz_sales",
            "比例",
            label + "明示业务正收入占全部业务正收入",
            group + "_share",
            risk,
        )
        add(
            group + "_margin",
            "bz_profit bz_sales",
            "比例",
            label + "明示业务利润率（仅双披露）",
            group + "_margin",
            risk,
        )


def _dividends(event):
    amounts = [
        ("shares", "stk_div", "比例", "每股送转合计", "div_sum"),
        ("stock", "stk_bo_rate", "比例", "每股送股", "div_sum"),
        ("capitalization", "stk_co_rate", "比例", "每股转增", "div_sum"),
        (
            "cash_after",
            "cash_div",
            "元/股",
            "每股税后现金",
            "div_sum",
            "供应商税后列，个人实际税额因持有期等条件而异",
        ),
        ("cash_before", "cash_div_tax", "元/股", "每股税前现金", "div_sum"),
        (
            "unusual",
            "stk_div stk_bo_rate stk_co_rate cash_div cash_div_tax",
            "标记",
            "任一期每股送转超过3股、现金超过30元、数值为负或税后超过税前",
            "div_unusual",
            "量级提示，仅作复核，不改写原值",
        ),
        (
            "split_ok",
            "stk_div stk_bo_rate stk_co_rate",
            "标记",
            "送转合计与送股及转增之和相差不超过每股万分之一股",
            "div_split_check",
            "至少一项分量有值才核对，另一项空时仅为该检查计零。多期取可比项最小值",
        ),
    ]
    for key, prefix, title, date_key in [
        ("dividend_preview", "div_preview_", "分红预披露", "ann_date"),
        ("dividend_draft", "div_draft_", "分红预案", "ann_date"),
        ("dividend_full", "div_notice_", "分红实施公告", "imp_ann_date"),
        ("dividend_basis", "div_basis_", "分红股本基准", "base_date"),
    ]:
        basis, final = key == "dividend_basis", key == "dividend_full"
        if basis:
            timing = "基准日、实施公告日及原公告日的较晚日后首个交易日"
            note = "只取有基准日和实施公告日的记录。不同基准日可分次出现"
            columns = "base_share base_date imp_ann_date"
        else:
            timing = (
                "实施公告与原公告的较晚日" if final else "该阶段公告日"
            ) + "后首个交易日"
            note = (
                "仅取实施及特别分红实施"
                if final
                else "仅取该阶段原始记录，进度可能回写，不采用后续表决结果"
            )
            columns = "stk_div stk_bo_rate stk_co_rate cash_div cash_div_tax"
            if final:
                columns += " record_date ex_date pay_date div_listdate imp_ann_date"
        g = event(
            key,
            title,
            "dividend_full",
            timing=timing,
            caution=note
            + "。同一可见日每期取最后一批，同列冲突留空。每股数仅在各期齐全时加总",
        )
        g.fields(
            prefix,
            [
                (
                    "rows",
                    "end_date " + date_key,
                    "次",
                    "合并前采纳的原始记录数",
                    "div_rows",
                ),
                (
                    "periods",
                    "end_date " + date_key,
                    "次",
                    "不同报告期数",
                    "div_periods",
                ),
                (
                    "conflicts",
                    columns,
                    "次",
                    "同批金额、比例或相关日期冲突的报告期数",
                    "div_conflicts",
                ),
            ],
        )
        if not basis:
            g.fields(prefix, amounts)
        if final:
            g.fields(
                prefix,
                [
                    (
                        "special",
                        "div_proc",
                        "标记",
                        "含特别分红实施记录",
                        "div_special",
                    ),
                    (
                        "approval_days",
                        "imp_ann_date ann_date",
                        "天",
                        "末次预案或决案公告至实施公告平均天数",
                        "days",
                    ),
                    (
                        "record_days",
                        "record_date imp_ann_date",
                        "天",
                        "实施公告至登记日平均天数",
                        "days",
                    ),
                    (
                        "ex_days",
                        "ex_date imp_ann_date",
                        "天",
                        "实施公告至计划除权日平均天数",
                        "days",
                    ),
                    (
                        "pay_days",
                        "pay_date imp_ann_date",
                        "天",
                        "实施公告至计划派息日平均天数",
                        "days",
                    ),
                    (
                        "stock_days",
                        "div_listdate imp_ann_date",
                        "天",
                        "实施公告至红股上市平均天数",
                        "days",
                    ),
                ],
            )
        elif basis:
            g.add(
                "div_notice_base",
                "base_share",
                "万股",
                "方案基准股本，多期取最大值",
                "max",
            )
            g.fields(
                prefix,
                [
                    (
                        "days",
                        "base_date imp_ann_date",
                        "天",
                        "实施公告至基准日平均天数，基准日在前为负",
                        "days",
                    ),
                    (
                        "deferred",
                        "base_date imp_ann_date",
                        "标记",
                        "存在晚于实施公告的基准日",
                        "div_deferred",
                    ),
                ],
            )
        else:
            g.add(
                prefix + "age",
                "ann_date end_date",
                "天",
                "期末至公告平均天数，提前公告为负",
                "days",
            )


def _capital(event):
    _dividends(event)
    g = event(
        "dividend_plan",
        "分红预案或决案",
        "dividend_full",
        caution="预案和决案同列，仅计公告数量，不回写最终分红",
    )
    g.add(
        "div_plan_count",
        "ann_date end_date",
        "次",
        "不同分红期的公告数",
        "periods",
        source="dividend_full",
    )
    g = event(
        "pledge_stat",
        "股权质押统计",
        timing="统计日满 7 个自然日后的首个交易日",
        caution="披露日代理，源无公告日，禁止当作已核实的历史时点",
    )
    g.fields(
        "pledged_",
        [
            ("count", "pledge_count", "次", "质押次数"),
            ("unrestricted", "unrest_pledge", "万股", "无限售股质押数量"),
            ("restricted", "rest_pledge", "万股", "限售股质押数量"),
            ("shares", "total_share", "万股", "当期总股本"),
            ("ratio", "pledge_ratio", "%", "总质押占比"),
        ],
    )
    g = event(
        "pledge_detail",
        "股权质押公告",
        timing="公告与开始日较晚者后首个交易日",
        caution="逐笔公告口径，存量可能重复；不使用日后解押状态",
    )
    g.fields(
        "pledge_event_",
        [
            ("records", "pledge_amount", "次", "质押明细数", "count"),
            ("shares", "pledge_amount", "万股", "本次质押数量合计", "sum"),
            ("holder_shares", "holding_amount", "万股", "单条最大持股数", "max"),
            ("outstanding", "pledged_amount", "万股", "单条最大已质押数量", "max"),
            ("ratio", "p_total_ratio", "%", "本次质押占总股本比例合计", "sum"),
            ("holder_ratio", "h_total_ratio", "%", "单条最大持股比例", "max"),
            ("buyback", "is_buyback", "标记", "包含回购式质押", "max"),
            ("age", "ann_date start_date", "天", "公告日减开始日", "days"),
        ],
    )
    g = event(
        "pledge_release",
        "解押记录",
        "pledge_detail",
        timing="解押日和原公告较晚者满 7 日后首个交易日",
        caution="解押披露日代理，金额为关联原质押额，不是确认解押股数",
    )
    g.fields(
        "pledge_release_",
        [
            ("count", "release_date", "次", "解押记录数", "count"),
            ("linked", "pledge_amount", "万股", "关联原质押股数", "sum"),
            ("duration", "release_date start_date", "天", "原质押平均持续天数", "days"),
        ],
    )
    g = event(
        "repurchase",
        "回购公告",
        caution="同一计划可多次更新，股数与金额按进展披露值，不作当日成交增量",
    )
    g.fields(
        "repurchase_",
        [
            ("records", "proc", "次", "公告数", "count"),
            ("proposed", "proc", "标记", "出现回购预案", "proposal"),
            ("active", "proc", "标记", "处于实施阶段", "active"),
            ("completed", "proc", "标记", "已有完成公告", "completed"),
            ("shares", "vol proc", "股", "披露实施或完成的最大数量", "executed"),
            ("amount", "amount proc", "元", "披露实施或完成的最大金额", "executed"),
            ("high", "high_limit", "元/股", "最高回购价", "max"),
            ("low", "low_limit", "元/股", "最低回购价", "min"),
            ("expires", "exp_date ann_date", "天", "距方案到期日天数", "days"),
        ],
    )
    for k, title, prefix in (
        ("unlock_stock", "限售股解禁公告", "unlock_plan_"),
        ("unlock_effective", "限售股实际到期", "unlock_due_"),
    ):
        g = event(
            k,
            title,
            "unlock_stock",
            timing="公告后首个交易日"
            if k == "unlock_stock"
            else "解禁与公告较晚日后首个交易日",
            caution="解禁规模为源计划，不能视作实际减持。逐户比例受舍入影响",
        )
        g.fields(
            prefix,
            [
                ("shares", "float_share", "股", "解禁数量合计", "sum"),
                ("ratio", "float_ratio", "%", "解禁比例合计", "sum"),
                ("largest", "float_share", "股", "单条最大解禁股数", "max"),
                ("holders", "holder_name", "家", "涉及股东名称数", "nunique"),
                ("types", "share_type", "次", "解禁类型数", "nunique"),
                ("dates", "float_date", "次", "涉及解禁日数", "nunique"),
                (
                    "lead",
                    "float_date ann_date",
                    "天",
                    "计划解禁日与公告日平均间隔",
                    "days",
                ),
            ],
        )
    g = event(
        "stk_holdertrade",
        "股东增减持",
        caution="预案与实施分栏，实施量非逐日成交量，同一计划可能多次公告",
    )
    g.fields(
        "holding_event_",
        [
            ("rows", "in_de", "次", "公告记录数", "count"),
            ("plans", "cur_stage", "次", "计划记录数", "plan_count"),
            ("plan_buy", "change_vol in_de cur_stage", "股", "拟增持数量", "plan_in"),
            ("plan_sell", "change_vol in_de cur_stage", "股", "拟减持数量", "plan_out"),
            ("buy", "change_vol in_de cur_stage", "股", "实施增持数量", "increase"),
            ("sell", "change_vol in_de cur_stage", "股", "实施减持数量", "decrease"),
            ("net", "change_vol in_de cur_stage", "股", "实施净增持股数", "signed"),
            (
                "net_ratio",
                "change_ratio in_de cur_stage",
                "%",
                "实施净增持占流通比例",
                "signed",
            ),
            (
                "after_shares",
                "after_share cur_stage",
                "股",
                "实施后最大单条持股数",
                "actual_max",
            ),
            (
                "after_ratio",
                "after_ratio cur_stage",
                "%",
                "实施后最大单条持股比例",
                "actual_max",
            ),
            (
                "avg_price",
                "avg_price change_vol cur_stage",
                "元/股",
                "已实施记录按股数加权均价",
                "actual_avg",
            ),
            (
                "total_shares",
                "total_share cur_stage",
                "股",
                "已实施记录最大持股总数",
                "actual_max",
            ),
            (
                "officer_net",
                "change_vol holder_type in_de cur_stage",
                "股",
                "高管实施净增持",
                "officer_net",
            ),
            (
                "company_net",
                "change_vol holder_type in_de cur_stage",
                "股",
                "公司股东实施净增持",
                "company_net",
            ),
            (
                "individual_net",
                "change_vol holder_type in_de cur_stage",
                "股",
                "个人股东实施净增持",
                "individual_net",
            ),
            (
                "duration",
                "close_date begin_date cur_stage",
                "天",
                "实施记录平均变动跨度",
                "actual_span",
            ),
        ],
    )
    g = event(
        "new_share",
        "新股发行",
        timing="网上发行日与上市日较晚者的次交易日",
        caution="上市后事件，不可用于新股申购",
    )
    g.fields(
        "ipo_",
        [
            ("shares", "amount", "万股", "发行总量"),
            ("online", "market_amount", "万股", "网上发行股数"),
            ("price", "price", "元/股", "发行价格"),
            ("pe", "pe", "倍", "发行市盈率"),
            ("limit", "limit_amount", "万股", "个人申购上限"),
            ("funds", "funds", "亿元", "募集资金"),
            ("allocation", "ballot", "%", "网上中签率"),
            ("days", "issue_date ipo_date", "天", "网上发行至上市天数", "days"),
        ],
    )


ST_TRANSITIONS = {
    "special": ("ST", "实施其他风险警示"),
    "star": ("*ST", "实施退市风险警示"),
    "to_star": ("从ST变为*ST", "从 ST 转为 *ST"),
    "to_special": ("撤消*ST并实行ST", "从 *ST 转为 ST"),
    "remove_special": ("撤销ST", "撤销 ST"),
    "remove_star": ("撤销*ST", "撤销 *ST"),
    "stack_special": ("叠加ST", "叠加 ST"),
    "stack_star": ("叠加*ST", "叠加 *ST"),
    "unstack_special": ("撤销叠加ST", "撤销叠加 ST"),
    "unstack_star": ("撤销叠加*ST", "撤销叠加 *ST"),
    "delisting": ("退市整理期", "退市整理期"),
    "pt": ("PT", "历史特别转让"),
    "high_risk": ("高风险警示", "高风险警示"),
    "remove_high": ("撤销高风险警示", "撤销高风险警示"),
}

ST_REASONS = {
    "profit": ("净利润|利润总额|亏损", "净利润、利润总额或亏损"),
    "revenue": ("营业收入|主营业务收入", "营业或主营收入"),
    "equity": ("股东权益|净资产", "股东权益或净资产"),
    "opinion": ("无法表示|否定意见|保留意见", "审计意见类别"),
    "control": ("内部控制|内控", "内部控制"),
    "insolvency": ("重整|破产|清算|和解", "重整、破产、清算或和解"),
    "sanction": ("行政处罚|刑事|立案|违法|违规", "处罚、立案或违法违规"),
    "occupancy": ("资金占用|占用资金|违规担保", "资金占用或违规担保"),
    "removed": ("已消除|已经消除|已解除|已撤销|已改正", "风险消除、解除或改正"),
}


def _coverage(event):
    for k, name in [("stk_shock", "个股异动"), ("stk_high_shock", "严重异动")]:
        g = event(
            k,
            name,
            caution="不提前使用尚未结束的观察期。通用涨跌幅字样与正负两侧阈值不表示方向，方向不明时涨跌两列留空",
        )
        g.fields(
            k + "_",
            [
                ("count", "reason", "次", "异动记录数", "count"),
                ("reasons", "reason", "次", "异动原因种类", "nunique"),
                ("up", "reason", "标记", "原因明确为正向异动", "shock_up"),
                ("down", "reason", "标记", "原因明确为负向异动", "shock_down"),
                (
                    "directed",
                    "reason",
                    "标记",
                    "原因中有明确方向的记录",
                    "shock_directed",
                ),
                (
                    "lookback_days",
                    "reason",
                    "天",
                    "原因中最长回看交易日数",
                    "shock_lookback",
                ),
                (
                    "deviation_ref",
                    "reason",
                    "%",
                    "原因载明的最大绝对偏离幅度",
                    "shock_deviation",
                    "原文可能是触发条件，不能解释为实际区间收益",
                ),
            ],
        )
        if k == "stk_shock":
            g.add(k + "_turnover", "reason", "标记", "原因涉及换手率", "shock_turnover")
        else:
            g.add(
                k + "_repetitions",
                "reason",
                "次",
                "原因列明的同向异动最多次数",
                "shock_repetitions",
            )
        end = event(
            k + "_end",
            name + "观察期结束",
            k,
            timing="记录日与观察结束日较晚者后首个交易日",
            caution="观察期可能在初次公告后结束。按结束事件单列，同日取最长跨度",
        )
        end.add(
            k + "_period_days",
            "period trade_date",
            "天",
            "已结束的观察跨度",
            "shock_span",
        )
    end = event(
        "stk_alert_end",
        "交易所提示结束",
        "stk_alert",
        timing="有效提示结束日后首个交易日",
        caution="使用结束日期代理，仅在结束后可见",
    )
    end.add(
        "alert_duration", "end_date start_date", "天", "已结束提示的平均跨度", "days"
    )
    end.add("alert_ended", "end_date", "次", "结束的提示数", "count")
    g = event(
        "stk_alert",
        "交易所提示",
        timing="提示起始日后首个交易日",
        caution="无独立公告时间，提示结束日不得回填",
    )
    g.fields(
        "alert_",
        [
            ("types", "type", "次", "不同提示类型", "nunique"),
            ("up", "type", "标记", "明确涉及上涨，方向不明留空", "shock_up"),
            ("down", "type", "标记", "明确涉及下跌，方向不明留空", "shock_down"),
            ("directed", "type", "标记", "有明确方向的提示", "shock_directed"),
            ("priority", "type", "标记", "交易所重点提示", "alert_priority"),
            ("severe", "type", "标记", "涉及严重异常波动", "severe"),
        ],
    )
    g = event("st", "风险警示公告")
    for suffix, (_, label) in ST_TRANSITIONS.items():
        g.add(
            "st_notice_" + suffix,
            "st_type",
            "标记",
            label,
            "transition_" + suffix,
            caution="按公告类别逐项精确匹配，转换、撤销与叠加并非同一事件",
        )
    for suffix, (_, label) in ST_REASONS.items():
        g.add(
            "st_reason_" + suffix,
            "st_reason",
            "标记",
            "公告事由提及" + label,
            "reason_" + suffix,
            caution="文字提及也可能出现在撤销或解除公告中，需与状态变动方向合用",
        )
    g.fields(
        "st_notice_",
        [
            ("rows", "st_type", "次", "风险警示公告数", "count"),
            ("types", "st_type", "次", "处理类别数", "nunique"),
            ("lead", "imp_date pub_date", "天", "实施日与公告日之差", "days"),
            ("reasons", "st_reason", "次", "涉及的风险事由种类数", "nunique"),
            (
                "explanation_length",
                "st_explain",
                "次",
                "风险警示说明平均字符数",
                "avg_len",
            ),
            (
                "audit",
                "st_explain",
                "标记",
                "说明涉及审计意见或内部控制",
                "mentions_audit",
            ),
            (
                "finance",
                "st_explain",
                "标记",
                "说明涉及亏损、收入或净资产",
                "mentions_finance",
            ),
            (
                "illegal",
                "st_explain",
                "标记",
                "说明涉及违法违规、立案或处罚",
                "mentions_illegal",
            ),
        ],
    )
    g = event("namechange", "证券更名", timing="公告与更名生效较晚日后的首个交易日")
    g.fields(
        "rename_",
        [
            ("count", "change_reason", "次", "名称变动记录数", "count"),
            ("risk", "change_reason", "标记", "因风险警示变更", "st_added"),
            ("removed", "change_reason", "标记", "撤销风险警示", "st_removed"),
            ("lead", "start_date ann_date", "天", "生效距公告天数", "days"),
        ],
    )
    g = event(
        "stk_surv",
        "机构调研",
        timing="调研日满 7 个自然日后的首个交易日",
        caution="调研日为活动日期，实际公开时间未知，披露日代理",
    )
    g.fields(
        "survey_",
        [
            ("rows", "surv_date", "次", "调研记录数", "count"),
            ("orgs", "rece_org", "家", "不同接待对象名称数", "nunique"),
            ("org_types", "org_type", "次", "机构类型数", "nunique"),
            ("modes", "rece_mode", "次", "接待方式种类", "nunique"),
            ("funds", "org_type", "次", "基金类参与记录数", "fund_mentions"),
            ("brokers", "org_type", "次", "证券机构参与记录数", "broker_mentions"),
            ("site", "rece_mode", "标记", "包含现场调研", "visit"),
            ("call", "rece_mode", "标记", "包含电话会议", "phone"),
            ("text_size", "content", "次", "不同内容不去重前的最大字符数", "longest"),
        ],
    )
    g = event(
        "broker_recommend",
        "月度金股",
        timing="推荐月份结束后首个交易日",
        caution="源仅有月份，用月末作为保守披露代理",
    )
    g.add("broker_picks", "broker", "家", "不同推荐券商数", "nunique")
    g = event(
        "anns_d",
        "上市公司公告",
        timing="公告与发布时间的较晚日期后首个交易日",
        caution="按去重标题计，关键词仅表示标题涉及主题",
    )
    g.fields(
        "ann_",
        [
            ("titles", "title", "次", "不同公告标题数", "nunique"),
            ("longest", "title", "次", "最长公告标题字符数", "longest"),
            ("dated", "rec_time", "次", "有非午夜发布时间的记录数", "clock_count"),
        ],
    )
    for key, title in [
        ("forecast", "业绩预告或快报"),
        ("filing", "定期报告"),
        ("dividend", "分红或权益分派"),
        ("buyback", "回购"),
        ("cut", "减持"),
        ("add", "增持"),
        ("pledge", "质押"),
        ("unlock", "解禁或解除限售"),
        ("investigation", "立案或处罚"),
        ("inquiry", "问询或监管函"),
        ("risk", "风险提示"),
        ("litigation", "诉讼或仲裁"),
        ("contract", "合同或中标"),
        ("restructuring", "重组或并购"),
        ("correction", "更正或修订"),
        ("guarantee", "担保"),
        ("financing", "发行或配股"),
        ("meeting", "股东大会"),
        ("changes", "辞职或聘任"),
        ("incentive", "股权激励或持股计划"),
    ]:
        g.add(
            "ann_" + key, "title", "次", "涉及" + title + "的公告数", "keyword_" + key
        )
    for src, exchange in (("irm_qa_sh", "上证 e 互动"), ("irm_qa_sz", "深证互动易")):
        prefix = "qa_" + src[-2:] + "_"
        g = event(
            src,
            exchange,
            timing="提问归属日与实际回复发布时间较晚者的次交易日",
            caution="只计已回复问答，关键词按文本匹配，不推断情绪",
        )
        g.fields(
            prefix,
            [
                ("replies", "a", "次", "不同问答的回复数", "count"),
                ("questions", "q", "次", "不同问题数", "nunique"),
                ("answer_len", "a", "次", "平均回复字符数", "avg_len"),
                ("question_len", "q", "次", "平均提问字符数", "avg_len"),
                (
                    "lag",
                    "pub_time trade_date",
                    "天",
                    "回复相对归属日平均时滞",
                    "qa_delay",
                ),
                ("latest", "pub_time", "分钟", "最晚回复时刻，距零时", "last_clock"),
                ("orders", "q", "次", "问及订单或产能的记录数", "keyword_orders"),
                (
                    "dividend",
                    "q",
                    "次",
                    "问及分红或权益分派的记录数",
                    "keyword_dividend",
                ),
                ("buyback", "q", "次", "问及回购的记录数", "keyword_buyback"),
                (
                    "restructuring",
                    "q",
                    "次",
                    "问及重组或并购的记录数",
                    "keyword_restructuring",
                ),
                ("risk", "q", "次", "问及风险的记录数", "keyword_risk"),
                (
                    "research",
                    "q",
                    "次",
                    "问及研发、专利或技术的记录数",
                    "keyword_research",
                ),
            ],
        )
    g = event(
        "research_report",
        "券商个股研报",
        caution="研报日期不含发布时分，按日后首个交易日使用",
    )
    g.fields(
        "research_",
        [
            ("reports", "title", "次", "不同研报标题数", "nunique"),
            ("brokers", "inst_csname", "家", "不同发布机构数", "nunique"),
            ("revisions", "title", "次", "标题涉及盈利预测调整", "keyword_revisions"),
            ("first", "title", "次", "标题涉及首次覆盖", "keyword_first"),
            ("filings", "title", "次", "标题涉及定期报告", "keyword_filing"),
        ],
    )


def _expectations(event):
    g = event(
        "report_rc",
        "卖方预测",
        process="forecast",
        timing="研报日与数据创建日较晚者后首个交易日",
        caution="按研报年度定义预测期，按同一可见日先做机构内平均，再等权汇总。不是全市场滚动一致预期",
    )
    g.fields(
        "analyst_",
        [
            ("orgs", "org_name", "家", "不同机构数", "nunique"),
            ("periods", "quarter", "次", "不同预测报告期数", "nunique"),
            ("types", "report_type", "次", "研报类型数", "nunique"),
            ("classifications", "classify", "次", "报告分类数", "nunique"),
            ("ratings", "rating", "次", "不同评级标签数", "nunique"),
            (
                "positive_orgs",
                "rating org_name",
                "家",
                "含积极评级的机构数",
                "positive_ratings",
            ),
            (
                "negative_orgs",
                "rating org_name",
                "家",
                "含谨慎评级的机构数",
                "negative_ratings",
            ),
            ("attention", "imp_dg org_name", "家", "高关注度机构数", "attention"),
            (
                "delay",
                "report_date create_time",
                "天",
                "创建日距报告日均值",
                "creation_delay",
            ),
        ],
    )
    for h in range(3):
        prefix = f"analyst_fy{h}_"
        period = ("报告年", "报告次年", "报告后第二年")[h]
        g.add(
            prefix + "orgs",
            "org_name quarter",
            "家",
            period + "年末预测机构数",
            "org_" + str(h),
        )
        for k, col, unit, label in (
            ("sales", "op_rt", "万元", "营业收入"),
            ("op", "op_pr", "万元", "营业利润"),
            ("profit", "tp", "万元", "利润总额"),
            ("net", "np", "万元", "净利润"),
            ("eps", "eps", "元/股", "每股收益"),
            ("pe", "pe", "倍", "市盈率"),
            ("yield", "rd", "%", "股息率"),
            ("roe", "roe", "%", "净资产收益率"),
            ("ev_ebitda", "ev_ebitda", "倍", "企业价值倍数"),
            ("target_high", "max_price", "元/股", "最高目标价"),
            ("target_low", "min_price", "元/股", "最低目标价"),
        ):
            for kind, desc in (
                ("mean", "均值"),
                ("std", "横截面标准差"),
                ("median", "中位数"),
            ):
                if kind != "mean" and k not in (
                    "net",
                    "sales",
                    "eps",
                    "pe",
                    "roe",
                    "target_high",
                    "target_low",
                ):
                    continue
                key = prefix + k + ("_" + kind if kind != "mean" else "")
                g.add(
                    key,
                    col + " quarter org_name",
                    unit,
                    period + "年末" + label + desc,
                    f"fy_{h}_{kind}",
                    caution="单位按百分数处理，部分研报可能混用"
                    if col in ("rd", "roe")
                    else "",
                )
    # 非年末季报不混入全年估计，按来源报告年度逐季观察。
    for quarter in (1, 2, 3):
        for col, unit, label in (
            ("op_rt", "万元", "营业收入"),
            ("op_pr", "万元", "营业利润"),
            ("tp", "万元", "利润总额"),
            ("np", "万元", "净利润"),
            ("eps", "元/股", "每股收益"),
        ):
            g.add(
                f"analyst_q{quarter}_{col}",
                col + " quarter org_name",
                unit,
                f"研报当年第 {quarter} 季末" + label + "均值",
                f"q_{quarter}_mean",
                caution="季报口径不与单季差分值混用",
            )


def _issuance(event):
    g = event(
        "stk_seasoned",
        "增发公告",
        timing="源公告与记录所含审批、方案变更、发行或上市日期较晚者后首个交易日",
        caution="项目快照可能追溯修订，按保守代理时点列示，不用于预测项目成败",
    )
    g.fields(
        "issue_",
        [
            ("records", "fo_type", "次", "增发项目记录数", "count"),
            ("private", "fo_type", "标记", "含非公开发行", "private"),
            ("types", "fo_stock_type", "次", "股票类型数", "nunique"),
            ("stages", "cur_stage", "次", "进程种类数", "nunique"),
            ("price_methods", "pricing_method", "次", "定价方法数", "nunique"),
            ("sub_methods", "sub_method", "次", "认购方式种类数", "nunique"),
            ("objects", "issue_obj_type", "次", "发行对象种类数", "nunique"),
            ("underwriting", "uw_mode", "次", "承销方式种类数", "nunique"),
            ("duration", "ann_date first_ann_date", "天", "距首次公告天数", "days"),
            ("valid_days", "valid_end_dt valid_st_dt", "天", "方案有效期", "days"),
            ("terminated", "plan_chg_type", "标记", "记录标注终止", "issue_terminated"),
            ("adjusted", "plan_chg_type", "标记", "记录标注方案调整", "issue_adjusted"),
            (
                "asset",
                "proj_info_source",
                "标记",
                "信息来源标题提及购买资产",
                "issue_asset",
            ),
            (
                "related",
                "proj_info_source",
                "标记",
                "信息来源标题提及关联交易",
                "issue_related",
            ),
            ("basis_chars", "price_basis", "次", "定价依据平均字符数", "avg_len"),
        ],
    )
    for key, label in (
        ("board_approval_dt", "董事会批准"),
        ("sh_approval_dt", "股东大会批准"),
        ("sasac_approval_dt", "国资委批准"),
        ("csrc_approval_dt", "监管批准"),
        ("plan_chg_ann_dt", "方案调整公告"),
        ("pricing_base_dt", "定价基准日"),
        ("prospectus_pub_dt", "募集说明书公告"),
        ("offer_intent_pub_dt", "发行意向公告"),
        ("apply_date", "申购日"),
        ("old_sh_pre_plac_dt", "原股东优先配售日"),
        ("onl_issue_date", "网上发行日"),
        ("uw_start_dt", "承销开始"),
        ("uw_end_dt", "承销结束"),
        ("new_share_list_dt", "新增股份上市"),
        ("right_reg_dt", "股权登记日"),
        ("ex_right_dt", "除权日"),
    ):
        g.add(
            "issue_days_to_" + key.removesuffix("_dt").removesuffix("_date"),
            key + " first_ann_date",
            "天",
            "首次公告至" + label + "的天数，可为负",
            "days",
        )
    for raw, unit, label in [
        ("fo_vol_high", "股", "预计发行量上限"),
        ("fo_vol_low", "股", "预计发行量下限"),
        ("fo_price_high", "元/股", "预计发行价格上限"),
        ("fo_price_low", "元/股", "预计发行价格下限"),
        ("fo_price_ratio", "%", "相对基准定价比例"),
        ("fo_raise_total", "元", "预计募集金额"),
        ("fo_price_act", "元/股", "实际发行价"),
        ("fo_vol_act", "股", "实际发行数量"),
        ("fo_raise_total_act", "元", "实际募资额"),
        ("fo_raise_net_act", "元", "实募净额"),
        ("fo_exp_total", "元", "发行费用总额"),
        ("uw_fee", "元", "承销保荐费"),
        ("fo_exp_audit", "元", "审计费"),
        ("fo_exp_legal", "元", "律师费"),
        ("fo_exp_inst", "元", "中介费"),
        ("fo_exp_pub", "元", "网上发行费"),
        ("fo_exp_reg", "元", "登记费"),
        ("fo_exp_other", "元", "其他费用"),
        ("fo_exp_per_share", "元/股", "每股发行费用"),
        ("pe_issue", "倍", "发行市盈率"),
        ("pub_plac_qty", "股", "网上发行数量"),
        ("onl_pch_vol", "股", "网上有效申购数量"),
        ("onl_pch_num", "户", "网上有效申购户数"),
        ("onl_pch_excess", "倍", "网上超额认购倍数"),
        ("onl_winning_rate", "%", "网上中签率"),
        ("inst_plac_qty", "股", "机构配售数量"),
        ("inst_sub_eff_total", "股", "机构有效申购数量"),
        ("inst_sub_eff_cnt", "户", "机构有效申购户数"),
        ("inst_oversub_times", "倍", "机构超额申购倍数"),
        ("a_inv_plac_qty", "股", "A 类投资者配售"),
        ("b_inv_plac_qty", "股", "B 类投资者配售"),
        ("old_sh_pre_plac_qty", "股", "原股东优先配售"),
        ("old_sh_pre_plac_ratio", "%", "原股东优先配售占比"),
        ("clw_between_inst_pub", "股", "网上网下回拨量"),
        ("list_circ_qty", "股", "上市流通量"),
    ]:
        g.add(
            "issue_" + raw.removeprefix("fo_"), raw, unit, label + "，同日取最大", "max"
        )


FORECAST_TYPES = {
    "increase": "预增",
    "slight_increase": "略增",
    "decline": "预减",
    "slight_decline": "略减",
    "turnaround": "扭亏",
    "first_loss": "首亏",
    "continued_loss": "续亏",
    "continued_profit": "续盈",
    "narrow_loss": "减亏",
    "wider_loss": "增亏",
    "uncertain": "不确定",
    "other": "其他",
}


def _revisions(group):
    from .equity_sources import REPORT_STREAMS
    from .wide_terms import KEYS, WARNINGS

    for stream, (source, kinds) in REPORT_STREAMS.items():
        if "_restated" not in kinds.values():
            continue
        prefix, groups = KEYS[source]
        quarterly = stream.endswith("_quarter")
        parent = "_parent" in stream
        key = ("parent_" if parent else "") + prefix + ("_q" if quarterly else "")
        title = (
            ("母公司" if parent else "合并")
            + ("单季" if quarterly else "")
            + {
                "income": "利润表",
                "cashflow": "现金流量表",
                "balancesheet": "资产负债表",
            }[source]
        )
        g = group(
            "restated_" + key,
            title + "重列",
            " ".join(stream + s for s in kinds.values()),
            process="restatement",
            event=True,
            lag=1,
            timing="重列公告与实际公告较晚者的次交易日，仅事件日",
            caution="历史同期重列也可无变化。差额只对比本口径同一期此前披露的数值。同日多期取最新一期，历史更正可能不全",
        )
        revised = stream + "_restated"
        for basis, unit, items in groups:
            for col, label in items:
                if basis == "流量" and not quarterly:
                    label = "本年累计" + label
                for p, desc, op in (
                    ("restate", "重列值", "revised_value"),
                    ("revdelta", "重列值减前次披露", "revision_change"),
                ):
                    g.add(
                        f"{p}_{key}_{col}",
                        col,
                        unit,
                        label + desc,
                        op,
                        source=revised,
                        caution=WARNINGS.get((source, col), ""),
                    )
        for suffix, col, unit, desc, op in [
            ("periods", "end_date", "次", "当日重列报告期数", "rev_periods"),
            ("period_age", "end_date", "天", "距报告期末天数", "rev_age"),
            ("gap", "ann_date", "天", "距该期上次同口径披露天数", "rev_gap"),
            ("compared", "report_type", "次", "可比科目数", "rev_compared"),
            (
                "changed",
                "report_type",
                "次",
                "与上次披露值不同的可比科目数",
                "rev_changed",
            ),
        ]:
            g.add(f"revinfo_{key}_{suffix}", col, unit, desc, op, source=revised)


# 只说明是否出现过相关字样，不作方向、情绪或因果判断。
MENTIONS = {
    "audit": ("审计或内控", "审计|内控|内部控制"),
    "finance": ("亏损、收入或净资产", "亏损|营业收入|净资产"),
    "illegal": ("违法违规、立案或处罚", "违法|违规|立案|处罚"),
    "impairment": ("减值或坏账", "减值|坏账|坏帐|跌价准备"),
    "subsidy": ("补助、补贴或补偿", "补助|补贴|补偿款"),
    "oneoff": ("非经常性或一次性", "非经常性|一次性|投资收益|处置收益"),
    "volume": ("产量、销量或交付", "产量|销量|销售量|交付"),
    "price": ("价格或提价", "价格|提价|降价|调价"),
    "cost": ("原料或成本", "原料|成本|运费"),
    "currency": ("汇率或汇兑", "汇率|汇兑|结售汇"),
    "order": ("订单、中标或合同", "订单|中标|合同|签约"),
    "overseas": ("海外或出口", "海外|出海|出口|海外市场"),
    "estimates_up": ("上调预期", "上调|调高|超预期|超出预期"),
    "estimates_down": ("下调预期", "下调|调低|低于预期|不及预期"),
    "initiated": ("首次覆盖", "首次覆盖|首度覆盖|首次评级"),
    "repurchase": ("回购或增持", "回购|股东增持|高管增持"),
    "merger": ("收购、并购或重组", "收购|并购|重组|注入"),
    "capacity": ("扩产、产能或投产", "扩产|产能|生产线|投产"),
    "liquidity": ("补充流动资金", "流动资金|补流"),
    "debt": ("偿债或贷款", "偿还|债务|还贷|贷款"),
    "research": ("研发或技术改造", "研发|技术改造|技改"),
    "earnings": ("业绩预告或定期报告", "业绩|预增|扭亏|季报|半年报|年报|快报"),
    "policy": ("政策、规划或意见", "政策|规划|指导意见|行动方案"),
    "approval": ("获批、注册或认证", "获批|认证|注册证|取得批文"),
}


TOPICS = {
    "ai": (
        "人工智能或大模型",
        r"人工智能|大模型|智能体|(?:^|[^A-Za-z])(?:AI|AIGC)(?:[^A-Za-z]|$)",
    ),
    "compute": ("算力、数据中心或服务器", r"算力|服务器|数据中心|液冷|光模块"),
    "chip": ("芯片或半导体", r"芯片|半导体|集成电路|光刻|存储器|先进封装"),
    "robot": ("机器人或工业自动化", r"机器人|工业自动化|减速器|机器视觉"),
    "mobility": ("汽车或智能驾驶", r"汽车|新能源车|智能驾驶|自动驾驶|无人驾驶|车联网"),
    "energy": ("新能源及储能", r"锂电|光伏|风电|储能|氢能|固态电池|钠离子电池"),
    "power": ("电网或发电", r"电网|电力|核电|火电|水电|特高压|发电"),
    "health": ("医药与医疗", r"医药|医疗|创新药|疫苗|制药|中药|生物科技"),
    "aerospace": ("航空、航天或卫星", r"航空|航天|卫星|低空|无人机|商业火箭"),
    "metal": ("有色与贵金属", r"有色|稀土|黄金|白银|贵金属|小金属|铜矿|铝业|锂矿"),
    "housing": ("地产、建筑与建材", r"地产|房产|房地产|建筑|建材|水泥|城中村|装修"),
    "consumer": ("消费与零售", r"消费|零售|百货|食品|饮料|白酒|餐饮|家电|旅游"),
    "finance": ("银行、券商或保险", r"银行|券商|证券|保险|多元金融"),
    "reform": ("国企改革或国资", r"国企改革|国资|央企|国有企业"),
    "restructuring": ("并购或重组", r"收购|重组|并购|控制权|借壳"),
    "earnings": ("业绩与定期报告", MENTIONS["earnings"][1]),
    "orders": ("订单、中标或合同", MENTIONS["order"][1]),
    "overseas": ("出口、海外或出海", MENTIONS["overseas"][1]),
}


def _topics(g, prefix, col):
    """只对返回标签或原因的类别编码。匹配规则固定，无文本时全部留空。"""
    g.add(prefix + "_count", col, "次", "拆分去重后的不同标签数", "token_count")
    for k, (title, pattern) in TOPICS.items():
        g.add(
            prefix + "_" + k,
            col,
            "标记",
            "标签提及" + title,
            "topic_" + k,
            caution="只反映当时榜单的文字关联，非公司行业或实际业务。匹配规则 "
            + pattern,
        )


def _supplementary(group):
    def notice(key, title, extra=""):
        return group(
            key,
            title,
            event=True,
            lag=1,
            caution="只提供统计，文本含关键词不代表事实方向。空白不作没有提及处理"
            + extra,
        )

    def keywords(g, col, prefix, keys):
        for k in keys.split():
            g.add(
                prefix + "_" + k,
                col,
                "标记",
                "文字涉及" + MENTIONS[k][0],
                "mentions_" + k,
            )

    g = notice("guidance_text", "业绩预告原因", "，同日多期使用最后一期")
    g.add("guidance_chars", "summary", "次", "预告摘要平均字符数", "avg_len")
    g.add(
        "guidance_reason_chars", "change_reason", "次", "预告原因平均字符数", "avg_len"
    )
    keywords(
        g,
        "change_reason",
        "guidance_reason",
        "impairment subsidy oneoff volume price cost currency order overseas merger capacity",
    )
    g = notice("flash_text", "业绩快报说明", "，同日多期使用最后一期")
    g.add("flash_chars", "perf_summary", "次", "快报说明平均字符数", "avg_len")
    g.add("flash_remark_chars", "remark", "次", "备注平均字符数", "avg_len")
    keywords(
        g, "perf_summary", "flash", "impairment oneoff subsidy cost volume overseas"
    )
    g = notice(
        "analyst_text",
        "分析师预测报告",
        "，按研报日和创建日较晚者的下一交易日，剔除同篇多预测期重复",
    )
    g.fields(
        "analyst_",
        [
            ("authors", "author_name", "人", "按常见分隔符拆分的不同署名数", "persons"),
            ("teams", "author_name", "次", "不重复的署名组合数", "nunique"),
            ("titles", "report_title", "次", "不同研报标题数", "nunique"),
            ("title_chars", "report_title", "次", "平均标题字符数", "avg_len"),
        ],
    )
    keywords(
        g,
        "report_title",
        "analyst_title",
        "estimates_up estimates_down initiated order capacity overseas",
    )
    g = notice("research_text", "个股研报摘要")
    g.add("note_authors", "author", "人", "按常见分隔符拆分的不同署名数", "persons")
    g.add("note_summary_chars", "abstr", "次", "平均摘要字符数", "avg_len")
    keywords(
        g,
        "abstr",
        "note_summary",
        "estimates_up estimates_down initiated impairment order capacity overseas research price cost",
    )
    g = notice("pledge_parties", "质押公告参与方", "，同一主体可能有多笔记录")
    g.fields(
        "pledge_party_",
        [
            ("holders", "holder_name", "家", "不同股东数", "nunique"),
            ("counterparties", "pledgor", "家", "不同质押参与方名称数", "nunique"),
            (
                "largest",
                "pledge_amount",
                "比例",
                "最大单笔占当日质押总额比",
                "party_share",
            ),
            ("hhi", "pledge_amount", "比例", "各笔质押额份额平方和", "party_hhi"),
        ],
    )
    g = notice("trading_parties", "增减持公告主体", "，实施公告不代表当日成交")
    g.add(
        "holding_event_people", "holder_name", "家", "所有不同的变动主体数", "nunique"
    )
    g.add(
        "holding_event_buyers",
        "holder_name in_de cur_stage",
        "家",
        "非预案不同增持主体数",
        "buyers",
    )
    g.add(
        "holding_event_sellers",
        "holder_name in_de cur_stage",
        "家",
        "非预案不同减持主体数",
        "sellers",
    )
    g = notice(
        "offering_use", "增发募集用途", "，公告与可验证进度日期取较晚，项目快照时点代理"
    )
    g.add("issue_use_chars", "fo_purpose", "次", "募集用途平均字符数", "avg_len")
    g.add(
        "issue_target_chars", "fo_investor", "次", "发行对象说明平均字符数", "avg_len"
    )
    keywords(g, "fo_purpose", "issue_use", "liquidity capacity merger debt research")
    g = notice("visit_parties", "调研接待", "，活动日加 7 个自然日为披露时点代理")
    g.fields(
        "visit_",
        [
            ("visitor_groups", "fund_visitors", "次", "不同来访名单数", "nunique"),
            ("reception_groups", "comp_rece", "次", "不同接待名单数", "nunique"),
            ("visitor_chars", "fund_visitors", "次", "平均来访名单字符数", "avg_len"),
            ("locations", "rece_place", "次", "不同调研地点数", "nunique"),
        ],
    )
    for key, title, prefix in (
        ("hot_text", "同花顺夜间热榜文字", "hot"),
        ("hot_history_text", "同花顺分时热榜文字", "hot_history"),
    ):
        g = notice(key, title, "，仅限当日采样。相同概念跨快照去重，关键词按日取并集")
        g.add(
            prefix + "_concept_chars",
            "concept",
            "次",
            "解码后概念文字平均长度（含分隔符）",
            "avg_len",
        )
        g.add(
            prefix + "_concept_valid",
            "concept",
            "标记",
            "非空概念数组均能解析",
            "concept_valid",
        )
        g.add(
            prefix + "_reason_chars",
            "rank_reason",
            "次",
            "上榜解读平均字符数",
            "avg_len",
        )
        _topics(g, prefix + "_concept", "concept")
        keywords(
            g,
            "rank_reason",
            prefix + "_reason",
            "earnings order merger policy repurchase approval",
        )
        if key == "hot_history_text":
            g.add(
                "hot_history_explanations", "rank_reason", "次", "不同解读数", "nunique"
            )
            g.add("hot_history_tag_sets", "concept", "次", "不同概念组合数", "nunique")
    for key, title, prefix in (
        ("limit_text", "同花顺涨停原因", "ths_cause"),
        ("pool_text", "开盘啦涨停原因", "kpl_cause"),
    ):
        g = notice(key, title, "，事后归因，不是盘中可用的标签")
        g.add(prefix + "_chars", "lu_desc", "次", "平均原因字符数", "avg_len")
        keywords(
            g,
            "lu_desc",
            prefix,
            "earnings order merger policy repurchase approval capacity overseas",
        )
        if key == "pool_text":
            g.add(
                "kpl_cause_theme",
                "theme",
                "次",
                "不同主题组合数，单行内不拆分",
                "nunique",
            )
            g.add("kpl_cause_tags", "tag", "次", "不同榜单类别数", "nunique")
            _topics(g, "kpl_list_theme", "theme")
        else:
            _topics(g, "ths_limit_theme", "lu_desc")
            g.add(
                prefix + "_days",
                "tag",
                "天",
                "连板标签统计窗口，首板按一天",
                "tag_days",
            )
            g.add(
                prefix + "_height",
                "tag",
                "次",
                "连板标签板数，首板按一次",
                "tag_height",
            )
            g.add(prefix + "_first", "tag", "标记", "标签明确为首板", "tag_first")
    for pool, title in (
        ("break", "炸板"),
        ("down", "跌停"),
        ("natural", "自然涨停"),
        ("auction", "竞价"),
    ):
        g = notice(
            "pool_" + pool + "_text",
            "开盘啦" + title + "题材",
            "，按榜单分别统计，标签可能事后补录",
        )
        prefix = "kpl_" + pool
        _topics(g, prefix + "_theme", "theme")
        g.add(prefix + "_cause_chars", "lu_desc", "次", "平均原因字符数", "avg_len")
        if pool == "natural":
            keywords(
                g,
                "lu_desc",
                prefix + "_cause",
                "earnings order merger policy repurchase approval capacity overseas",
            )
    for pool, title in (("break", "炸板"), ("lower", "跌停")):
        g = notice(
            "limit_" + pool + "_text",
            "同花顺" + title + "说明",
            "，该榜单的原因可能整段未给值",
        )
        g.add(
            "ths_" + pool + "_cause_chars", "lu_desc", "次", "平均原因字符数", "avg_len"
        )
