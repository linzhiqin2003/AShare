"""研究字段质量表和可用性判定。统计基于投影后的在市股票日，事件日不做填充。"""

from collections import Counter
from datetime import date

import polars as pl

from .catalog import DATASETS, FIELDS
from .equity_fields import EQUITY_FIELDS, GROUPS
from .equity_minutes import CHECKS as MINUTE_CHECKS
from .field_disclosures import LABELS as DISCLOSURE_COLUMNS
from .field_disclosures import disclosures
from .field_labels import LABELS
from .field_lineage import BASE_ORIGINS
from .field_scales import add_scales
from .field_sources import reference
from .field_stats import Summary
from .field_support import SUPPORT_COLUMNS, append_support, reference_for
from .financial_terms import TERMS
from .moneyflow import FLOW_HELP
from .pit_fields import ALL_PIT, ALL_SPECS, MODES
from .wide_terms import WARNINGS

TRADE_ONLY = frozenset(("can_buy_open", "can_sell_open"))
CONTROL = frozenset(
    (
        "has_quote",
        "is_listed",
        "is_st",
        "is_suspended",
        "delist",
        "split",
        "cash_dividend",
        "industry",
        "mf_reconciled",
        "chip_dist_valid",
        "chip_dist_mass",
        "m5_count",
        "m5_bad_price",
        "m5_bad_flow",
        "m5_auction",
        "m5_post_count",
        "m5_extra",
        "m5_post_bad_price",
        "m5_post_bad_flow",
        "m1_count",
        "m1_bad_price",
        "m1_bad_flow",
        "m1_auction",
        "m1_post_count",
        "m1_extra",
        "m1_post_bad_price",
        "m1_post_bad_flow",
        *MINUTE_CHECKS,
        "limit_ref_price",
        "action_source",
        "industry_source",
        "tradable",
    )
)
TAGS = {
    "provider": "供应商因子",
    "restatement": "财报重列",
    "issuer": "转债映射",
    "industry": "行业关系",
    "member": "成员统计",
    "sector": "板块统计",
    "basket": "ETF 申赎",
    "leader": "领涨事件",
    "profile": "分组统计",
    "business": "分部披露",
    "fund": "基金持仓",
    "fund_period": "基金持仓定期截面",
    "forecast": "研报预期",
    "event": "公告事件",
    "roster": "交易名单",
    "chips": "筹码分布",
    "intraday": "日内分时",
    "seats": "龙虎榜席位",
}

# 越界只是复核线索。保留负值、异常枚举、特殊报价及小分母形成的尾部。
MAGNITUDES = {
    "比例": 1e4,
    "倍": 1e5,
    "天": 36525,
    "年": 100,
    "次": 1e5,
    "元": 1e14,
    "股": 1e12,
    "元/股": 1e4,
    "元/份": 1e4,
    "元/张": 1e4,
}
NEGATIVE_ALERT = {
    "margin_financing_repay",
    "margin_short_repay",
    "cb_report_convert_vol",
    "cb_report_convert_val",
    "cb_report_convert_ratio",
    "cb_report_acc_convert_vol",
    "cb_report_acc_convert_val",
    "cb_report_acc_convert_ratio",
    "fi_turn_days",
    "fi_arturn_days",
    "fi_invturn_days",
    "fi_ar_turn",
    "fi_assets_turn",
    "fi_ca_turn",
    "fi_fa_turn",
    "fi_inv_turn",
    "fi_total_fa_trun",
}
BOUNDED = {
    "seat_buy_hhi",
    "seat_sell_hhi",
    "seat_buy_top_share",
    "seat_sell_top_share",
    "seat_cumulative_share",
    "chip_winner",
    "collateral_ratio",
    "chip_dist_mass",
    "etf_sh_rising",
    "etf_sz_rising",
    "basket_sh_cash",
    "basket_sz_cash",
    "basket_sh_can_create",
    "basket_sh_can_redeem",
    "basket_sz_can_create",
    "basket_sz_can_redeem",
    "basket_sh_iopv",
    "basket_sz_iopv",
    "basket_sh_single_market",
    "manager_edu_bachelor",
    "manager_edu_coverage",
    "manager_edu_graduate",
    "manager_edu_phd",
    "kpl_reason_share",
}
RANGE_FLAGS = {"非预期负值", "标记越界", "占比越界", "量级偏大", "疑似占位价格"}
CAUTIONS = {
    "express_is_audit": "文档只说明 1 和 0，实测另有 2，保留原编码，不能直接转为布尔值",
    "premarket_limit_up": "个别记录接近一百万元，可能代表不设涨跌停的占位值，勿按可成交价解释",
    "premarket_limit_down": "含零值，可能是无下限的占位值",
    "close_auction_high": "个别最高价远超正常成交区间，需与当日行情复核",
    "margin_financing_repay": "实测存在负偿还额，可能有调整或冲销",
    "margin_short_repay": "实测存在负偿还量，可能有调整或冲销",
}


def _div(x, y):
    return round(x / y, 10) if y else None


def _meta(data, name):
    info = data.field(name)
    field = FIELDS.get(name)
    eq = EQUITY_FIELDS.get(name)
    note = info.get("caution", "")
    unit = info["unit"]
    mode = info.get("mode")
    basis = info.get("period_basis")
    archive = info.get("archive") or info.get("table")
    ref = info.get("reference")
    raw = info.get("column") or " / ".join(info.get("dependencies", ()))
    raw_unit = info.get("source_unit")
    scale = info.get("scale")
    layer = info.get("scope") or ""
    group = info.get("group", "")
    title = info.get("description")
    label = info.get("table") or "派生"
    if field:
        category = "基础行情"
        label = archive = field.dataset
        raw = field.raw
        if raw:
            scale = field.scale
            raw_unit = DATASETS[label].units.get(raw)
            if scale == 0.01:
                raw_unit = "%"
            elif scale == 1:
                raw_unit = unit
        ref = reference(archive)
        if not raw:
            sources = tuple(dict.fromkeys(src for src, _ in BASE_ORIGINS[name]))
            raw = " / ".join(f"{s}.{c}" for s, c in BASE_ORIGINS[name])
            if not raw:
                raise ValueError(f"{name} 基础字段未登记来源")
            archive = " / ".join(sources)
            ref = " / ".join(reference(src) for src in sources)
        title = LABELS[name]
        group = "base"
        basis = "交易日"
        mode = "原值" if field.raw else "基础面板计算"
        if name in TRADE_ONLY:
            note = "交易时点约束，不得作为盘前预测特征"
        elif name == "delist":
            note = "退市事件通常在在市分母之外生效，见基础面板"
        elif name in ("industry", "industry_source"):
            note = "历史行业来源 3 为回填或重述，严格研究只使用来源 1、2，未分类为 0"
    elif eq:
        g = GROUPS[eq.group]
        category = TAGS.get(g.process, "日频数值")
        if eq.group in ("weekly", "monthly"):
            category = "期末行情"
            basis = "周末交易日" if eq.group == "weekly" else "月末交易日"
        if eq.group in ("stk_factor", "stk_factor_pro", "tech_raw"):
            category = "技术指标"
        if eq.group in ("moneyflow_dc", "moneyflow_ths"):
            category = "资金流"
        if eq.source_unit == "元或亿元":
            scale = None
        if (
            g.process == "intraday"
            and eq.op == "bar"
            and eq.columns[0] in {"open", "high", "low", "close"}
        ):
            prefix, _, tick = name.split("_")
            note += f"。对照同一时点 {prefix}_vol_{tick}，零量柱的价格不代表当时成交"
        layer = g.title
    elif name in FLOW_HELP:
        category = "资金流"
        group = "moneyflow"
        basis = "交易日"
        archive = archive or "moneyflow"
        note = "沪深有行情股票日。历史有缺市或两侧金额偏差，配合 mf_reconciled 过滤"
        ref = reference("moneyflow")
    elif name in ALL_PIT:
        spec = ALL_SPECS.get(name)
        group = "pit_" + (spec.stream[0] if spec else "ratios")
        category = "财报时点"
        if spec:
            archive = spec.stream[0]
            mode = MODES[spec.mode]
            if spec.mode not in ("value", "ytd"):
                basis = mode
            if not layer:
                layer = (
                    "一般工商业合并表"
                    if spec.company_type
                    or spec.source in ("income", "balancesheet", "cashflow")
                    else "全市场"
                )
            note = note or WARNINGS.get((spec.source, spec.column), "")
        else:
            layer = "同报告期多项合成"
            mode = "派生比值"
            streams = tuple(
                dict.fromkeys(ALL_SPECS[n].stream[0] for n in info["dependencies"])
            )
            archive = " / ".join(streams)
            ref = " / ".join(reference(s) for s in streams)
    else:
        raise KeyError(name)
    if not title:
        raise ValueError(f"{name} 缺少中文口径")
    if name in CAUTIONS:
        note = "。".join(filter(None, (note, CAUTIONS[name])))
    return {
        "字段": name,
        "类别": category,
        "分组": group,
        "含义": title,
        "单位": unit,
        "源表": label,
        "归档": archive or "",
        "源列或依赖": raw,
        "源单位": raw_unit,
        "源值乘数": scale,
        "范围": layer,
        "时间范围": basis,
        "观察口径": mode,
        "可用时点": info["known_at"],
        "数据类型": info["dtype"],
        "口径参考": ref,
        "原115项": "是" if name in TERMS else "否",
        "注意事项": note,
        "依赖归档": " / ".join(info.get("inputs", ())) or archive or "",
    }


def _risk(meta):
    name = meta["字段"]
    note = meta["注意事项"]
    eq = EQUITY_FIELDS.get(name)
    group = GROUPS[eq.group] if eq else None
    if name in TRADE_ONLY:
        yield "仅交易约束"
    if (
        name in CONTROL
        or name.startswith(("member_", "weight_"))
        or meta["单位"] in ("行业编码", "级")
        or name.endswith(("_matched", "_valid", "_reconciled"))
    ):
        yield "状态或核查"
    if group and group.event:
        yield "事件日"
    if group and group.process == "restatement":
        yield "历史重列"
    if group and group.process == "sector":
        yield "板块成员重叠"
        if eq.op.startswith(("slice_", "return_")):
            yield "依赖当日分类"
        if eq.op in (
            "class_pairs",
            "class_only_daily",
            "ref_pairs",
            "class_coverage",
            "price_coverage",
            "classified",
        ):
            yield "状态或核查"
        if "实测按" in note:
            yield "按实测单位换算"
        if (
            group.key == "tdx_themes"
            and eq.columns[0]
            in (
                "float_mv",
                "total_share",
                "float_share",
            )
            and eq.op == "mean"
        ):
            yield "同名列有差异"
    if group and group.key in ("weekly", "monthly"):
        yield "期末序列"
    if group and group.process == "provider":
        yield "成品因子"
        yield "历史可能重写"
    if group and group.key == "basic_extra":
        yield "宜核对涨跌停价"
    if group and group.process == "intraday":
        yield "分时切片" if eq.op == "bar" else "分时统计"
        yield "宜核对分钟量额"
        if eq.op == "bar" and eq.columns[0] in {"open", "high", "low", "close"}:
            yield "切片价格需配成交量"
        if name.startswith(("m5_post_", "m1_post_")) or (
            name[-4:].isdigit() and name[-4:] > "1500"
        ):
            yield "15时后标签"
    if group and group.key == "dividend_basis":
        yield "按公告及基准日期延后"
    if group and group.key in ("dividend_preview", "dividend_draft", "dividend_plan"):
        yield "分红进度可能回写"
    if group and group.key in (
        "cyq_chips",
        "cyq_perf",
        "bak_daily",
        "bak_basic",
        "bak_profile",
        "stk_factor",
        "stk_factor_pro",
        "tech_raw",
        "issuer_cb_factor",
    ):
        yield "历史可能重写"
    if any(k in note for k in ("代理", "无公告日", "公开时间未知", "项目快照")):
        yield "时点代理"
    if any(k in note for k in ("待核", "未核", "歧义", "不完全一致", "存在差异")):
        yield "口径待核"
    if meta["单位"] == "原刻度":
        yield "原刻度"
    if name in FLOW_HELP:
        yield "宜核对资金流"
    if name in ALL_PIT:
        spec = ALL_SPECS.get(name)
        if spec and spec.family.startswith("parent"):
            yield "母公司"
        if spec and spec.family.endswith("quarter"):
            yield "原报单季"
    if group and group.key in ("hk_hold", "slb_sec_detail", "slb_sec", "slb_len_mm"):
        yield "披露规则变化"
    if group and group.key in ("stk_auction_o", "stk_auction_c"):
        yield "早期口径待核"
    if group and group.key == "moneyflow_ths":
        yield "早期零星样本"
    if group and group.key in ("manager_education", "kpl_reasons", "dc_flow_lead"):
        yield "历史可能重写"


def _range_flags(meta, s):
    if not s.count:
        return
    name, unit = meta["字段"], meta["单位"]
    if name in NEGATIVE_ALERT and s.low < 0:
        yield "非预期负值"
    if unit == "标记" and (s.low < 0 or s.high > 1):
        yield "标记越界"
    if name in BOUNDED and (s.low < 0 or s.high > 1.000001):
        yield "占比越界"
    if (
        name in ("premarket_limit_up", "upper_limit")
        and s.high > 999000
        or name in ("premarket_limit_down", "lower_limit")
        and s.low <= 0
    ):
        yield "疑似占位价格"
    if unit in MAGNITUDES and max(abs(s.low), abs(s.high)) > MAGNITUDES[unit]:
        yield "量级偏大"


def _flags(meta, s, annual, overall, train, recent, last, domain):
    flags = []
    if not s.count:
        flags.append("全空")
    else:
        if s.high == s.low:
            flags.append("仅零" if s.high == 0 else "常数")
        elif s.zeros >= 0.98 * s.count:
            flags.append("零值集中")
        if s.extreme:
            flags.append("极端值")
        flags.extend(_range_flags(meta, s))
        if s.widest < 20:
            flags.append("单日不足20只")
        elif s.ge20 < 60:
            flags.append("足20只的日期不足60日")
        if s.low != s.high and not s.varying_days:
            flags.append("无可区分截面")
        elif s.varying_days and s.varying20 < 60:
            flags.append("有效截面不足60日")
        elif s.varying20 >= 60 and s.recent20 < 60:
            flags.append("近期有效截面不足60日")
        if overall < 0.05:
            flags.append("极稀疏")
        if overall < 0.5:
            flags.append("全期低覆盖")
        if recent is not None and recent < 0.5:
            flags.append("近期低覆盖")
        if train is None or not train:
            flags.append("训练期无样本")
        elif train < 0.5:
            flags.append("训练期低覆盖")
        if (date.fromisoformat(s.last) - date.fromisoformat(s.first)).days < 365:
            flags.append("不足一年")
        if (date.fromisoformat(last) - date.fromisoformat(s.last)).days > 365:
            flags.append("超过一年未更新")
        if not s.recent:
            flags.append("近期无值")
        if any(
            s.first[:4] < y < s.last[:4] and domain[y]["count"] and not row.count
            for y, row in annual.items()
        ):
            flags.append("中间整年断档")
    flags.extend(_risk(meta))
    return flags


def _tier(name, flags, variable, train, recent):
    # 非空不保证有研究价值。研究筛选还要求同版本分母充分，不按收益或回测表现筛字段。
    if name in TRADE_ONLY:
        return "仅交易约束"
    if not variable:
        return "全空或常数"
    if (
        RANGE_FLAGS
        | {"时点代理", "口径待核", "极端值", "原刻度", "成品因子", "中间整年断档"}
    ) & set(flags):
        return "需复核"
    if "状态或核查" in flags:
        return "状态或核查"
    if set(flags) & {
        "组核对偏差集中",
        "原科目同批冲突集中",
        "核对后覆盖不足",
        "同刻正量覆盖不足",
        "训练期核对后无同刻正量",
        "近期核对后无同刻正量",
    }:
        return "需复核"
    if "事件日" in flags or "期末序列" in flags:
        return "事件或期末"
    if min(train or 0, recent or 0) >= 0.8 and not {
        "零值集中",
        "历史可能重写",
        "不足一年",
        "无可区分截面",
        "有效截面不足60日",
        "近期有效截面不足60日",
    } & set(flags):
        return "高覆盖候选"
    return "按样本使用"


def quality(meta, sample, by_year):
    name = meta["字段"]
    s = Summary()
    total = 0
    train_total = train_valid = recent_total = 0
    annual = []
    for y, v in sorted(by_year.items()):
        domain = sample.domains[y]
        if not (
            0 <= v.top <= min(domain["top"], v.count)
            and 0 <= v.recent <= min(domain["recent"], v.count)
            and 0 <= v.zeros <= v.count <= domain["count"]
            and 0 <= v.extreme <= v.count
            and 0 <= v.ge100 <= v.ge20 <= v.days <= len(sample.windows[y].dates)
            and 0 <= v.varying100 <= v.varying20 <= v.varying_days <= v.days
            and v.varying20 <= v.ge20
            and v.varying100 <= v.ge100
            and 0 <= v.recent20 <= min(v.varying20, v.recent // 20)
            and 0 <= v.widest <= len(sample.w.symbols)
            and bool(v.days) == bool(v.count)
        ):
            raise ValueError(f"{name}/{y} 超出在市分母")
        if v.count and not (
            v.first
            and v.last
            and v.first[:4] == v.last[:4] == y
            and v.first <= v.last
            and v.low <= v.high
        ):
            raise ValueError(f"{name}/{y} 日期或数值上下界无效")
        total += domain["count"]
        recent_total += domain["recent"]
        if "2016" <= y <= "2024":
            train_total += domain["top"]
            train_valid += v.top
        s.merge(v)
        annual.append(
            {
                "字段": name,
                "年份": y,
                "在市格数": domain["count"],
                "有值格数": v.count,
                "有值日数": v.days,
                "至少20只日数": v.ge20,
                "至少100只日数": v.ge100,
                "截面有差异日数": v.varying_days,
                "足20只有差异日数": v.varying20,
                "足100只有差异日数": v.varying100,
                "近252日足20只有差异日数": v.recent20,
                "单日最多只数": v.widest,
                "覆盖率": _div(v.count, domain["count"]),
                "TOP1800格数": domain["top"],
                "TOP1800有值": v.top,
                "TOP1800覆盖率": _div(v.top, domain["top"]),
                "零值格数": v.zeros,
                "极端格数": v.extreme,
                "数值标记": "、".join(_range_flags(meta, v)),
                "首日": v.first,
                "末日": v.last,
                "最小值": v.low,
                "最大值": v.high,
            }
        )
    coverage = _div(s.count, total)
    train = _div(train_valid, train_total)
    recent = _div(s.recent, recent_total)
    flags = _flags(
        meta, s, by_year, coverage, train, recent, sample.w.end, sample.domains
    )
    variable = bool(s.count and s.low != s.high)
    tier = _tier(name, flags, variable, train, recent)
    row = {
        "字段": name,
        "类别": meta["类别"],
        "分组": meta["分组"],
        "筛选层": tier,
        "质量标记": "、".join(flags) or "未触发阈值",
        "有值": int(s.count > 0),
        "非恒定": int(variable),
        "表达式可用": int(name not in TRADE_ONLY),
        "首日": s.first,
        "末日": s.last,
        "有值年份": sum(bool(r.count) for r in by_year.values()),
        "非空格数": s.count,
        "有值日数": s.days,
        "至少20只日数": s.ge20,
        "至少100只日数": s.ge100,
        "截面有差异日数": s.varying_days,
        "足20只有差异日数": s.varying20,
        "足100只有差异日数": s.varying100,
        "近252日足20只有差异日数": s.recent20,
        "单日最多只数": s.widest,
        "有值日平均只数": _div(s.count, s.days),
        "在市格数": total,
        "全期覆盖率": coverage,
        "近252日有值": s.recent,
        "近252日格数": recent_total,
        "近252日覆盖率": recent,
        "训练期TOP1800有值": train_valid,
        "训练期TOP1800格数": train_total,
        "训练期TOP1800覆盖率": train,
        "零值占比": _div(s.zeros, s.count),
        "最小值": s.low,
        "最大值": s.high,
        "极端格数": s.extreme,
        "数值异常年份": " ".join(r["年份"] for r in annual if r["数值标记"]),
        "注意事项": meta["注意事项"],
    }
    return row, annual


def _group_checks(score, items, records):
    """组层面的可比样本与通过率，不能解释成某一列逐格的可用率。"""
    name = score["字段"]
    ref = reference_for(score["分组"], name)
    total = passed = 0
    issues = []

    def metrics(n, ok):
        return {
            "核对参照": ref,
            "组可核对格数": n if ref else None,
            "组通过格数": ok if ref else None,
            "组通过率": _div(ok, n),
        }

    for r in items:
        year = r["年份"]
        n = ok = 0
        if ref:
            stats = records[ref][year]
            n = stats.count
            ok = n - stats.zeros
            if n and (
                stats.low not in (0, 1) or stats.high not in (0, 1) or not 0 <= ok <= n
            ):
                raise ValueError(f"{ref}/{year} 组核对标记取值异常")
        total += n
        passed += ok
        r.update(metrics(n, ok))
        issue = n >= 100 and (n - ok) * 20 > n
        r["组核对标记"] = (
            "组核对偏差集中" if issue else "不足百例" if ref and n < 100 else ""
        )
        if issue:
            issues.append(year)
    score.update(metrics(total, passed))
    score["组核对异常年份"] = " ".join(issues)
    if issues:
        flags = [v for v in score["质量标记"].split("、") if v != "未触发阈值"]
        flags.append("组核对偏差集中")
        score["质量标记"] = "、".join(flags)
        score["筛选层"] = _tier(
            name,
            flags,
            score["非恒定"],
            score["训练期TOP1800覆盖率"],
            score["近252日覆盖率"],
        )


def _disclosure_checks(score, details):
    score.update(details or dict.fromkeys(DISCLOSURE_COLUMNS))
    if not details or not details["原科目同批冲突组"]:
        return
    flags = [v for v in score["质量标记"].split("、") if v != "未触发阈值"]
    flags.append("原科目同批冲突")
    if details["其中北交所双码冲突组"]:
        flags.append("北交所双码冲突")
    total = details["原科目有值组"]
    if total >= 100 and details["原科目同批冲突组"] * 20 > total:
        flags.append("原科目同批冲突集中")
        score["筛选层"] = _tier(
            score["字段"],
            flags,
            score["非恒定"],
            score["训练期TOP1800覆盖率"],
            score["近252日覆盖率"],
        )
    score["质量标记"] = "、".join(flags)


def _gap_notes(meta, score, gaps):
    """只提示已确认缺失的依赖，不把缺失当作数值零，也不按末日状态筛级。"""
    names = sorted(set(meta["依赖归档"].split(" / ")).intersection(gaps))
    score["复核无数据来源"] = " / ".join(f"{k}={gaps[k]}" for k in names)
    if not names:
        return
    flags = score["质量标记"].split("、")
    score["质量标记"] = "、".join(
        [v for v in flags if v != "未触发阈值"] + ["来源含复核无数据分区"]
    )
    notice = f"按源复核无数据的分区数为 {score['复核无数据来源']}，检查历史样本偏差，缺失勿填零"
    meta["注意事项"] = "。".join(filter(None, (meta["注意事项"], notice)))
    score["注意事项"] = meta["注意事项"]


def _frequency_notes(meta, score, items, alerts):
    """按两种分时的共有样本报出异常年份。单列的筛选层仍按本列覆盖与参照判定。"""
    intraday = meta["类别"] == "日内分时"
    for i, tag in enumerate(("量额", "两法价格")):
        years = []
        for item in items:
            y = item["年份"]
            value = alerts[y][i] if intraday and y in alerts else None
            item[f"双频{tag}偏差集中市场日数"] = value
            if value:
                years.append(y)
        score[f"双频{tag}偏差集中年份"] = "、".join(years)
        if years:
            score["质量标记"] += "、分时组双频" + tag + "偏差集中"
    if intraday and alerts:
        note = "日线核对通过仍可能有双频偏差。按日和市场查 frequency_days.csv，按证券和区间查 audit/frequency"
        meta["注意事项"] = "。".join(filter(None, (meta["注意事项"], note)))
        score["注意事项"] = meta["注意事项"]


def catalogue(
    data,
    sample,
    records,
    *,
    provider_scales,
    aliases=None,
    populations,
    sources=(),
    frequency_alerts=None,
):
    names = data.fields(include_research=True)
    aliases = aliases or {}
    gaps = {s["分区源"]: s["复核无数据"] for s in sources if s["复核无数据"]}
    if set(records) != set(names):
        raise ValueError("汇总统计与登记簿字段不符")
    inputs = disclosures(data._research, sample.w.symbols, str(sample.w.dates[-1]))
    rows = []
    quality_rows = []
    annual = []
    for name in names:
        if set(records[name]) != sample.windows.keys():
            raise ValueError(f"{name} 存在未处理年度")
        meta = _meta(data, name)
        score, items = quality(meta, sample, records[name])
        _group_checks(score, items, records)
        _disclosure_checks(score, inputs.get(name))
        _gap_notes(meta, score, gaps)
        _frequency_notes(meta, score, items, frequency_alerts or {})
        add_scales(meta, score, items, provider_scales)
        populations.append(score, items)
        support_flags = append_support(score, items, populations.support.get(name))
        if support_flags:
            flags = [
                k for k in score["质量标记"].split("、") if k != "未触发阈值"
            ] + support_flags
            score["质量标记"] = "、".join(flags)
            score["筛选层"] = _tier(
                name,
                flags,
                score["非恒定"],
                score["训练期TOP1800覆盖率"],
                score["近252日覆盖率"],
            )
        score["同值参照"] = aliases.get(name)
        if name in aliases:
            labels = score["质量标记"]
            score["质量标记"] = (
                "全期同值" if labels == "未触发阈值" else labels + "、全期同值"
            )
        rows.append(
            meta
            | {
                k: score[k]
                for k in (
                    "筛选层",
                    "质量标记",
                    "复核无数据来源",
                    "同值参照",
                    "核对参照",
                    "组可核对格数",
                    "组通过格数",
                    "组通过率",
                    "组核对异常年份",
                    "双频量额偏差集中年份",
                    "双频两法价格偏差集中年份",
                    *SUPPORT_COLUMNS,
                    *DISCLOSURE_COLUMNS,
                    "非空格数",
                    "首日",
                    "末日",
                    "全期覆盖率",
                    "近252日覆盖率",
                    "训练期TOP1800覆盖率",
                    "足20只有差异日数",
                    "近252日足20只有差异日数",
                )
            }
        )
        quality_rows.append(score)
        annual.extend(items)
    counts = {
        "registered": len(rows),
        "nonempty": sum(r["有值"] for r in quality_rows),
        "varying": sum(r["非恒定"] for r in quality_rows),
        "expression": sum(r["表达式可用"] for r in quality_rows),
        "varying_expression": sum(r["非恒定"] * r["表达式可用"] for r in quality_rows),
        "cross_section": sum(
            r["表达式可用"] for r in quality_rows if r["足20只有差异日数"] >= 60
        ),
        "recent_cross_section": sum(
            r["表达式可用"] for r in quality_rows if r["近252日足20只有差异日数"] >= 60
        ),
        "tiers": dict(Counter(r["筛选层"] for r in quality_rows)),
    }
    return counts, {
        f: pl.DataFrame(values, infer_schema_length=None).write_csv(include_bom=True)
        for f, values in (
            ("fields.csv", rows),
            ("quality.csv", quality_rows),
            ("annual.csv", annual),
        )
    }
