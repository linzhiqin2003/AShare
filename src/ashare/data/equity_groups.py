"""行业、板块、申赎篮子与转债按历史对应关系投影。"""

from dataclasses import replace

import numpy as np
import polars as pl

from .equity_events import _after, _event_calc, elapsed, plus
from .equity_ops import aggregate, common, ratio, scaled, text, value
from .equity_read import (
    KEYS,
    day,
    effective,
    raw,
    read_many,
    revisions,
    valid_revisions,
)
from .equity_sources import FEEDS

GROUP_KEY = ["trade_date", "_group"]


def _code(k):
    return (
        text(k)
        .str.extract(r"^(?:CI)?(\d+)(?:\.[A-Z]+)?$", 1)
        .cast(pl.Float64, strict=False)
    )


def _intervals(archive, w, sources):
    """历史行业成员，纳入日、剔除日皆包含。同层重叠且冲突时该层留空。"""
    cols = ["ts_code", "in_date", "out_date", "l1_code", "l2_code", "l3_code"]
    frames = [raw(archive, k, w, cols) for k in sources]
    frames = [f for f in frames if f is not None]
    if not frames:
        return None
    f = pl.concat(frames, how="vertical_relaxed")
    f = f.filter(
        day("in_date").is_not_null()
        & (text("out_date").is_null() | day("out_date").is_not_null())
    )
    f = f.with_columns(
        day("in_date").alias("in_date"),
        day("out_date").fill_null("99991231").alias("out_date"),
        pl.col("ts_code").replace(w.codes),
    )
    f = f.filter(
        pl.col("ts_code").is_in(w.symbols.tolist())
        & (pl.col("in_date") <= w.end)
        & (pl.col("out_date") >= w.start)
    )
    if not f.height:
        return None
    lo = w.dates.searchsorted(np.asarray(f["in_date"].to_list(), dtype="U8"))
    hi = w.dates.searchsorted(
        np.asarray(f["out_date"].to_list(), dtype="U8"), side="right"
    )
    f = f.with_columns(
        pl.int_ranges(pl.Series(lo), pl.Series(hi), dtype=pl.Int32).alias("_r")
    ).explode("_r", empty_as_null=False)
    f = f.join(
        pl.DataFrame(
            {"_r": np.arange(len(w.dates), dtype=np.int32), "trade_date": w.dates}
        ),
        on="_r",
    )
    f = f.filter(valid_revisions(0))
    f = f.group_by(KEYS).agg(
        pl.col("in_date").max(), *[common(text(c)).alias(c) for c in cols[3:]]
    )
    return f.with_columns(
        elapsed(pl.col("trade_date"), pl.col("in_date")).alias("_age")
    )


def _board(archive, w, key, cols):
    f = raw(archive, key, w, [*KEYS, *cols], lo=w.start)
    if f is None:
        return None
    f = effective(f, w, day("trade_date"), 0, map_codes=False).rename(
        {"ts_code": "_group"}
    )
    f = f.select(*GROUP_KEY, *cols)
    if not f.height:
        return None
    if f.select(pl.struct(GROUP_KEY).is_duplicated().any()).item():
        f = f.group_by(GROUP_KEY).agg(common(pl.col(k)).alias(k) for k in cols)
    return f


def _industry(archive, w, g, specs):
    tab = g.sources[-1]
    f = _intervals(archive, w, g.sources[:-1])
    if f is None:
        return None
    out = f.select(KEYS)
    if any(s.op == "industry_age" for s in specs):
        s = next(s for s in specs if s.op == "industry_age")
        out = out.with_columns(f["_age"].alias(s.name))
    cols = sorted({s.columns[0] for s in specs if s.source == tab})
    market = _board(archive, w, tab, cols) if cols else None
    for i in (1, 2, 3):
        level = [s for s in specs if s.op.startswith(f"industry_{i}_")]
        if not level:
            continue
        ref = f.select(*KEYS, pl.col(f"l{i}_code").alias("_group"))
        if any(s.source == tab for s in level):
            if market is None:
                ref = ref.with_columns(
                    pl.lit(None, dtype=pl.Float64).alias(c) for c in cols
                )
            else:
                ref = ref.join(market, on=GROUP_KEY, how="left")
        computed = [
            scaled(value(s.columns[0]) if s.source == tab else _code("_group"), s)
            for s in level
        ]
        out = out.join(ref.select(*KEYS, *computed), on=KEYS, how="left")
    return out


def _members(archive, w, g):
    key = g.sources[0]
    f = raw(archive, key, w, FEEDS[key].columns.split(","), lo=w.source_start(g.lag))
    if f is None:
        return None
    f = f.with_columns(pl.col("ts_code").alias("_group"))
    f = effective(
        f, w, day("trade_date"), g.lag, ticker="con_code", identity=("_group",)
    )
    if not f.height:
        return None
    fields = [k for k in ("hot_num", "weight", "index_type", "desc") if k in f.columns]
    if fields:
        return f.group_by([*KEYS, "_group"]).agg(
            common(pl.col(k)).alias(k) for k in fields
        )
    return f.select([*KEYS, "_group"]).unique()


def _direct_member(archive, w, g, specs):
    f = _members(archive, w, g)
    if f is None:
        return None
    exprs = []
    for s in specs:
        if s.op == "theme_count":
            result = pl.col("_group").n_unique()
        elif s.op == "theme_described":
            result = text("desc").count()
        elif s.op == "theme_documented":
            result = text("desc").is_not_null().mean()
        elif s.op == "theme_length":
            result = text("desc").str.len_chars().mean()
        elif s.op == "longest" or s.op.startswith("mentions_"):
            result = _event_calc(s)
        elif s.op.startswith("member_"):
            _, level, mode = s.op.split("_")
            condition = text("index_type").str.to_lowercase() == "l" + level
            valid = pl.col("_group").filter(condition).n_unique() == 1
            v = value("weight") if mode == "weight" else _code("_group")
            result = pl.when(valid).then(v.filter(condition).max())
        else:
            result = aggregate(s)
        exprs.append(scaled(result, s))
    return f.group_by(KEYS).agg(exprs)


_BOARD_ALIASES = {
    "dc_index": {"pct_change", "turnover_rate"},
    "tdx_index": {"float_mv", "total_share", "float_share"},
}


def _board_name(source, column):
    if column in _BOARD_ALIASES.get(source, ()):
        return "_index_" + column
    return column


def _slice_metric(s, mask):
    metric = s.op.split("_")[-1]
    x = value(s.columns[0])
    if metric == "count":
        return pl.when(mask.count() > 0).then(x.filter(mask).count())
    if metric == "positive":
        return (x.filter(mask) > 0).mean()
    if metric == "breadth":
        return ratio(x, x + value("down_num")).filter(mask).mean()
    if metric == "max":
        return x.filter(mask).max()
    if metric == "min":
        return x.filter(mask).min()
    if metric == "mean":
        return x.filter(mask).mean()
    raise ValueError(f"未知板块统计 {s.op}")


def _sector(archive, w, g, specs):
    # 一个交易日超过十万条成分关系。先在小窗口聚合，避免把所有行情列跨月展开。
    if len(w.dates) > 6:
        frames = [_sector(archive, sub, g, specs) for sub in w.split(6)]
        parts = [f for f in frames if f is not None]
        return pl.concat(parts, how="vertical_relaxed") if parts else None
    f = _members(archive, w, g)
    if f is None:
        return None
    needed = {key: set() for key in g.sources[1:]}
    # 单日可能有十万个成员关系。先给窄表确定板块顺序，再连接各份行情，
    # 按同一顺序汇总正负资金流。不能让去重和连接时的哈希顺序影响相抵结果。
    f = f.sort([*KEYS, "_group"])
    for s in specs:
        if s.source in needed:
            needed[s.source].update(s.columns)
        if s.op.startswith(("return_", "slice_", "class_")):
            needed[g.sources[1]].add("idx_type")
        if s.op.startswith("ref_"):
            needed[g.sources[1]].update(s.columns)
    for key, columns in needed.items():
        if not columns:
            continue
        table = _board(archive, w, key, sorted(columns))
        # 概览、日线同名列必须始终按来源定位，不能依赖连接先后顺序。
        renamed = {
            k: _board_name(key, k) for k in columns if k in _BOARD_ALIASES.get(key, ())
        }
        if table is None:
            f = f.with_columns(
                pl.lit(
                    None,
                    dtype=pl.String
                    if k in ("leading_code", "idx_type", "level", "category")
                    else pl.Float64,
                ).alias(renamed.get(k, k))
                for k in columns
            )
        else:
            f = f.join(
                table.rename(renamed), on=GROUP_KEY, how="left", maintain_order="left"
            )
    kinds = {
        "industry": "行业",
        "concept": "概念",
        "area": "地区|地域",
        "style": "风格",
    }
    exprs = []
    for s in specs:
        op = s.op
        if op == "sector_count":
            v = pl.len()
        elif op == "sector_priced":
            v = value("close").count()
        elif op == "classified":
            v = text("idx_type").count()
        elif op == "class_coverage":
            v = text("idx_type").is_not_null().mean()
        elif op == "price_coverage":
            v = value("close").is_not_null().mean()
        elif op == "flow_count":
            v = value(s.columns[0]).count()
        elif op == "class_only_daily":
            v = (text("category").is_not_null() & text("idx_type").is_null()).sum()
        elif op in ("class_pairs", "class_matched", "ref_pairs", "ref_matched"):
            if op.startswith("class_"):
                pair = text("category") == text("idx_type")
            else:
                col = s.columns[0]
                pair = value(col) == value(_board_name(g.sources[1], col))
            if op.endswith("_pairs"):
                v = pair.count()
            else:
                v = pl.when(pair.count() > 0).then(pair.min())
        elif op.startswith("slice_"):
            mask = text("idx_type").str.contains(kinds[op.split("_")[1]])
            v = _slice_metric(s, mask)
        elif op.startswith(("level_", "levelret_", "levelturn_")):
            n = int(op[-1])
            lvl = text("level")
            mask = lvl == ("东财" + "一二三"[n - 1] + "级行业")
            if op.startswith("level_"):
                v = pl.when(lvl.count() > 0).then(mask.sum())
            else:
                v = value(_board_name(s.source, s.columns[0])).filter(mask).mean()
        elif op.startswith(("sector_", "return_")):
            mask = text("idx_type").str.contains(kinds[op.split("_")[1]])
            if op.startswith("return_"):
                v = value("pct_change").filter(mask).mean()
            else:
                v = pl.when(mask.count() > 0).then(mask.sum())
        elif op == "share_up":
            v = (value("pct_change") > 0).mean()
        elif op == "breadth":
            up = value("up_num")
            v = ratio(up, up + value("down_num")).mean()
        elif op == "leader":
            leader = text("leading_code").replace(w.codes)
            v = pl.when(leader.count() > 0).then((leader == pl.col("ts_code")).sum())
        else:
            v = aggregate(
                replace(s, columns=tuple(_board_name(s.source, c) for c in s.columns))
            )
        exprs.append(scaled(v, s))
    return f.group_by(KEYS).agg(exprs)


RATING_ORDER = {
    v: i + 1
    for i, v in enumerate(
        "AAA AA+ AA AA- A+ A A- BBB+ BBB BBB- BB+ BB BB- B+ B B- CCC CC C D".split()
    )
}


def _issuer(archive, w, g, specs):
    key = g.sources[0]
    ref = raw(archive, g.sources[1], w, FEEDS[g.sources[1]].columns.split(","))
    if ref is None:
        return None
    ref = ref.rename({"_from": "_ref_first", "_until": "_ref_last", "ts_code": "_bond"})
    cols = FEEDS[key].columns.split(",")
    f = raw(archive, key, w, cols, lo=w.start if not g.event else None, restrict=False)
    if f is None:
        return None
    f = f.rename({"ts_code": "_bond"}).join(ref, on="_bond", how="inner")
    if key in ("issuer_cb_daily", "issuer_cb_factor"):
        origin = day("trade_date")
        f = f.filter(text("list_date").is_null() | (day("list_date") <= origin))
    elif key == "issuer_cb_rate":
        f = f.filter(
            day("list_date").is_not_null() & day("rate_start_date").is_not_null()
        )
        origin = _after("rate_start_date", "list_date")
    elif key == "issuer_cb_terms":
        f = f.filter(
            (pl.col("stk_code") == pl.col("stk_code_right"))
            & (day("list_date") == day("list_date_right"))
        )
        origin = day("list_date")
    elif key == "issuer_cb_price_chg":
        origin = day("publish_date")
    elif key == "issuer_cb_share":
        origin = pl.when(day("publish_date") >= day("end_date")).then(
            day("publish_date")
        )
    elif key == "issuer_cb_call":
        origin = _after("ann_date", "call_date", "payment_date", "call_reg_date")
        paid = day("call_date").is_not_null() & day("payment_date").is_not_null()
        f = f.with_columns(
            pl.when(paid).then(value(k)).alias(k) for k in ("call_vol", "call_amount")
        )
    elif key == "issuer_cb_issue":
        origin = _after(
            "res_ann_date",
            "ann_date",
            "shd_ration_pay_date",
            "onl_date",
            "shd_ration_record_date",
            "shd_ration_date",
        )
        # cb_issue 同一列存在两种量纲。逐券和 cb_basic 核对，避免固定乘一亿。
        x, nominal = value("issue_size"), value("issue_size_right")
        f = f.with_columns(
            pl.when((nominal > 0) & ((x - nominal).abs() <= 0.5))
            .then(x)
            .when((nominal > 0) & ((x * 1e8 - nominal).abs() <= 0.5))
            .then(x * 1e8)
            .alias("issue_size")
        )
    elif key == "issuer_cb_rating":
        origin = _after("ann_date", "rating_date")
    elif key == "issuer_top10_cb_holders":
        origin = plus(day("end_date"), 125)
    else:
        raise ValueError(key)
    f = effective(f, w, origin, g.lag, ticker="stk_code", identity=("_bond",))
    f = f.filter(
        (
            pl.col("_ref_first").is_null()
            | (pl.col("_ref_first") <= pl.col("trade_date"))
        )
        & (pl.col("_ref_last").is_null() | (pl.col("_ref_last") > pl.col("trade_date")))
    )
    if not f.height:
        return None
    exprs = []
    for s in specs:
        if s.op == "bond_count":
            v = pl.col("_bond").n_unique()
        elif s.op == "bond_days":
            v = elapsed(pl.col("trade_date"), day("list_date")).mean()
        elif s.op == "forced":
            v = text("call_type").str.contains("强赎").max()
        elif s.op in ("rating_initial", "rating_follow", "rating_long"):
            x = text(s.columns[0])
            label = {
                "rating_initial": "首次评级",
                "rating_follow": "跟踪评级",
                "rating_long": "长期",
            }[s.op]
            v = pl.when(x.count() > 0).then((x == label).sum())
        elif s.op in ("cb_priority", "cb_online", "cb_offline"):
            pattern = {
                "cb_priority": "优先配售",
                "cb_online": "网上|上网",
                "cb_offline": "网下",
            }[s.op]
            v = text(s.columns[0]).str.contains(pattern).max()
        elif s.op in ("exchangeable", "guarantee", "collateral"):
            flag = text(s.columns[0])
            if s.op == "exchangeable":
                v = pl.when(flag.is_in(["CB", "EB"])).then(flag == "EB").mean()
            else:
                v = flag.str.contains(
                    "保证" if s.op == "guarantee" else "质押|抵押"
                ).max()
        elif s.op in ("min_rating", "max_rating"):
            score = (
                text(s.columns[0])
                .str.to_uppercase()
                .replace_strict(RATING_ORDER, default=None, return_dtype=pl.Float64)
            )
            v = score.min() if s.op == "min_rating" else score.max()
        elif s.op in ("negative_rating", "positive_rating"):
            v = (
                text("rating_outlook")
                .str.contains("负面|负向" if s.op == "negative_rating" else "正面|正向")
                .max()
            )
        else:
            v = _event_calc(s)
        exprs.append(scaled(v, s))
    return f.group_by(KEYS).agg(exprs)


def contextual(archive, w, g, specs):
    if g.process == "profile":
        return _profile(archive, w, specs)
    if g.process == "leader":
        return _leaders(archive, w, g, specs)
    if g.process == "industry":
        return _industry(archive, w, g, specs)
    if g.process == "issuer":
        return _issuer(archive, w, g, specs)
    if g.process == "member":
        return _direct_member(archive, w, g, specs)
    if g.process == "sector":
        values = []
        for sub in w.split(8):
            f = _sector(archive, sub, g, specs)
            if f is not None and len(f):
                values.append(f)
        return pl.concat(values, how="vertical_relaxed") if values else None
    raise ValueError(g.process)


def _pcf_on_disclosure(archive, w, name, columns, lag):
    """trade_date 对应净值，只有 ann_date 可与该日篮子匹配。回看跨年披露。"""
    from datetime import date, timedelta

    lower = date.fromisoformat(w.source_start(lag)) - timedelta(days=31)
    f = raw(
        archive, name, w, [*KEYS, "ann_date", *columns], lo=lower.strftime("%Y%m%d")
    )
    if f is None:
        return None
    f = f.with_columns(elapsed(day("ann_date"), day("trade_date")).alias("_delay"))
    f = f.filter(
        pl.col("_delay").is_between(0, 31) & day("ann_date").is_in(w.calendar.tolist())
    )
    return effective(f, w, day("ann_date"), lag, map_codes=False).rename(
        {"ts_code": "_fund"}
    )


def _basket_metadata(archive, w, name, specs, flags):
    wanted = sorted(
        {
            "_delay" if s.op == "pcf_delay" else s.columns[0]
            for s in specs
            if s.source == name
        }
    )
    if not wanted:
        return None
    t = _pcf_on_disclosure(
        archive, w, name, [col for col in wanted if col != "_delay"], 0
    )
    if t is None:
        return None
    return t.group_by("trade_date", "_fund").agg(
        common(text(k) if flags else value(k)).alias(k) for k in wanted
    )


def _basket_value(spec, available):
    col = "_delay" if spec.op == "pcf_delay" else spec.columns[0]
    if col not in available:
        # 保持与成分行数一致，才能在聚合时把缺少的清单状态和明确的“否”区分开。
        return pl.repeat(None, pl.len(), dtype=pl.Float64)
    x = text(col)
    if spec.op == "mandatory":
        return x.str.contains("必须|必需|强制").cast(pl.Float64)
    if spec.op in ("can_create", "can_redeem"):
        side = "申购" if spec.op == "can_create" else "赎回"
        allowed = x.is_in(["申购和赎回皆允许", "允许申购和赎回", "仅允许" + side])
        known = allowed | x.is_in(
            [
                "仅允许申购",
                "仅允许赎回",
                "申购和赎回皆不允许",
                "不允许申购和赎回",
                "不允许申购/赎回",
            ]
        )
        return pl.when(known).then(allowed.cast(pl.Float64))
    if spec.op == "iopv":
        return pl.when(x.is_in(["是", "否"])).then((x == "是").cast(pl.Float64))
    if spec.op == "single_market":
        return pl.when(x.str.contains(r"^\d{2}$")).then((x == "01").cast(pl.Float64))
    return value(col)


def _basket_batches(records):
    pending = []
    size = 0
    for rev in records:
        pending.append(rev)
        size += rev[0].rows
        if size >= 640000 or len(pending) >= 24:
            yield pending
            pending = []
            size = 0
    if pending:
        yield pending


FUND_PAIRS = frozenset(
    ("fund_delta", "fund_growth", "fund_rising", "fund_net", "fund_pairs", "fund_flow")
)
FUND_TOTALS = frozenset(
    (
        "fund_count",
        "fund_pairs",
        "fund_sum",
        "fund_delta",
        "fund_net",
        "fund_exposure",
        "fund_flow",
    )
)


def _fund_sources(archive, w, g, specs):
    """只读请求列。规模和复权因子多取一期，严格使用前一个交易日，跨年度不拼接断日。"""
    cols = {}

    def want(key, *names):
        cols.setdefault(key, set()).update(names)

    for s in specs:
        if s.source != g.sources[0]:
            want(s.source, *s.columns)
        if s.op in FUND_PAIRS:
            want("pcf_size", "total_share")
            want("pcf_adjust", "adj_factor")
        if s.op in ("fund_exposure", "fund_flow"):
            want(g.sources[1], "creation_redemption_unit")
            want("pcf_size", "total_share")
        if s.op == "fund_share_gap":
            want("pcf_share", "fd_share")
    pairs = any(s.op in FUND_PAIRS or s.op == "fund_adjusted" for s in specs)
    pos = w.calendar.searchsorted(w.start)
    prev = w.calendar[max(0, pos - 1) : w.calendar.searchsorted(w.end, side="right")]
    info = []
    for name, columns in cols.items():
        prev_col = (
            {"pcf_size": "total_share", "pcf_adjust": "adj_factor"}.get(name)
            if pairs
            else None
        )
        if prev_col not in columns:
            prev_col = None
        win = replace(w, dates=prev) if prev_col else w
        chosen = sorted(columns)
        if name == g.sources[1]:
            f = _pcf_on_disclosure(archive, win, name, chosen, 1)
        else:
            f = raw(archive, name, win, [*KEYS, *chosen], lo=win.before)
            if f is not None:
                f = effective(f, win, day("trade_date"), 1, map_codes=False).rename(
                    {"ts_code": "_fund"}
                )
        if f is None:
            continue
        # 保留接口前缀，规模、日线、竞价和清单中的同名列不可相互替代。
        f = f.group_by("trade_date", "_fund").agg(
            common(value(k)).alias(name + "_" + k) for k in chosen
        )
        if prev_col:
            key = name + "_" + prev_col
            lookup = pl.DataFrame({"_before": prev[:-1], "trade_date": prev[1:]})
            shifted = (
                f.select(
                    "_fund",
                    pl.col("trade_date").alias("_before"),
                    pl.col(key).alias(key + "_prev"),
                )
                .join(lookup, on="_before")
                .drop("_before")
            )
            f = f.join(shifted, on=["trade_date", "_fund"], how="left")
        info.append(f)
    return info


def _fund_value(s, available, detail):
    def get(k):
        return (
            value(k) if k in available else pl.repeat(None, pl.len(), dtype=pl.Float64)
        )

    def positive(k):
        x = get(k)
        return pl.when(x > 0).then(x)

    op = s.op
    x = get(s.source + "_" + s.columns[0])
    shares = positive("pcf_size_total_share")
    nav = positive("pcf_size_nav")
    adj = positive("pcf_adjust_adj_factor")
    old_adj = positive("pcf_adjust_adj_factor_prev")
    prior = positive("pcf_size_total_share_prev")
    delta = pl.when(adj == old_adj).then(shares - prior)
    if op == "fund_count":
        return pl.when(x.is_not_null()).then(1.0)
    if op == "fund_pairs":
        return pl.when(delta.is_not_null()).then(1.0)
    if op == "fund_adjusted":
        return (adj != old_adj).cast(pl.Float64)
    if op == "fund_premium":
        return ratio(positive("pcf_size_close"), nav) - 1
    if op == "fund_size_gap":
        return (ratio(nav * shares, positive("pcf_size_total_size")) - 1).abs()
    if op == "fund_share_gap":
        return (ratio(shares, positive("pcf_share_fd_share")) - 1).abs()
    if op == "fund_delta":
        return delta
    if op == "fund_growth":
        return ratio(delta, prior)
    if op == "fund_net":
        return delta * nav
    if op == "fund_rising":
        return (delta > 0).cast(pl.Float64)
    if op in ("fund_exposure", "fund_flow"):
        # 必须现金替代的成分不等于直接实物申赎，不能换算成真实交易。
        qty = pl.when(
            text("sub_flag").is_in(
                ["允许", "禁止", "不允许", "禁止现金替代", "允许现金替代"]
            )
            & (value("qty") >= 0)
        ).then(value("qty"))
        size = positive(detail + "_creation_redemption_unit")
        return ratio(qty * 1e4 * (shares if op == "fund_exposure" else delta), size)
    if op not in ("fund_sum", "fund_mean", "max"):
        raise ValueError(f"未知的关联基金口径 {op}")
    return x


def _accumulate_basket(f, w, g, specs, details, totals):
    """同一股票日按基金代码逐个累加。批边界改变、负现金抵销也不引入随机求和顺序。"""
    from .equity_read import coordinates

    f, r, c = coordinates(f, w)
    if not f.height:
        return
    flat = r.astype(np.intp) * len(w.symbols) + c
    order = (
        f.with_columns(pl.Series("_pos", flat))
        .select(pl.arg_sort_by("_pos", "_fund"))
        .to_series()
        .to_numpy()
    )
    flat = flat[order]

    def array(key, fill=0.0):
        if key not in totals:
            totals[key] = np.full(w.listed.shape, fill, dtype=np.float64)
        return totals[key].reshape(-1)

    np.add.at(array("_n"), flat, 1.0)
    wanted = [s for s in specs if s.op != "basket_count"]
    for i in range(0, len(wanted), 8):
        block = wanted[i : i + 8]
        expressions = []
        for s in block:
            val = (
                _fund_value(s, f.columns, details)
                if g.lag
                else _basket_value(s, f.columns)
            )
            expressions.append(val.cast(pl.Float64).alias(s.name))
        values = f.select(expressions)
        for s in block:
            v = values[s.name].to_numpy()[order]
            if s.op == "max":
                np.fmax.at(array(s.name, np.nan), flat, v)
            else:
                valid = np.isfinite(v)
                np.add.at(array(s.name), flat, np.where(valid, v, 0.0))
                np.add.at(array(s.name + "_n"), flat, valid)


def basket(archive, w, g, specs):
    """清单先按基金去重，逐个归并分子分母。每个股票日只持有一份累加器。"""
    key, details = g.sources[:2]
    if g.lag:
        info = _fund_sources(archive, w, g, specs)
    else:
        info = [
            _basket_metadata(archive, w, k, specs, k == g.sources[2])
            for k in g.sources[1:]
        ]
    cols = FEEDS[key].columns.split(",")
    lower = w.source_start(g.lag)
    records = revisions(archive, key, w, lo=lower, restrict=False)
    totals = {}
    for batch in _basket_batches(records):
        f = read_many(batch, cols)
        f = f.filter(pl.col("trade_date").is_between(pl.lit(lower), pl.lit(w.end)))
        if not f.height:
            continue
        f = f.with_columns(text("ts_code").alias("_fund"))
        f = effective(
            f, w, day("trade_date"), g.lag, ticker="con_code", identity=("_fund",)
        )
        if not f.height:
            continue
        raw_keys = [
            k
            for k in cols
            if k not in ("trade_date", "ts_code", "con_code", "exchange")
        ]
        f = f.group_by([*KEYS, "_fund"]).agg(
            common(pl.col(k)).alias(k) for k in raw_keys
        )
        for aux in info:
            if aux is not None:
                f = f.join(aux, on=["trade_date", "_fund"], how="left")
        _accumulate_basket(f, w, g, specs, details, totals)
    if not totals:
        return None
    r, c = np.nonzero(totals["_n"])
    out = pl.DataFrame(
        {
            "trade_date": w.dates[r],
            "ts_code": w.symbols[c],
            **{k: v[r, c] for k, v in totals.items()},
        }
    )
    exprs = []
    for s in specs:
        if s.op == "basket_count":
            v = pl.col("_n")
        elif s.op == "max":
            v = pl.col(s.name)
        elif s.op in FUND_TOTALS:
            v = pl.when(pl.col(s.name + "_n") > 0).then(pl.col(s.name))
        else:
            v = ratio(pl.col(s.name), pl.col(s.name + "_n"))
        exprs.append(scaled(v, s))
    return out.select(*KEYS, *exprs)


def _snapshot_rows(archive, w, name, columns, lag):
    f = raw(archive, name, w, [*KEYS, *columns], lo=w.source_start(lag))
    if f is None:
        return None
    f = effective(f, w, day("trade_date"), lag, map_codes=False)
    if not f.height:
        return None
    return f.select(*KEYS, "_origin", *columns)


def _profile(archive, w, specs):
    from .equity_read import aliases

    labels = _snapshot_rows(archive, w, "bak_profile", ["industry", "area"], 0)
    quotes = _snapshot_rows(archive, w, "daily", ["pct_chg", "amount", "vol"], 0)
    if labels is None or quotes is None:
        return None
    # 先在当日完整快照中计算，再投影证券。按用户请求的代码做分组会改变同组均值。
    f = aliases(labels, bse=w.bse).join(aliases(quotes, bse=w.bse), on=KEYS, how="left")
    f = f.with_columns(text("industry").alias("industry"), text("area").alias("area"))
    out = f.select(*KEYS, "industry", "area")
    for key in ("industry", "area"):
        items = [s for s in specs if s.name.startswith(f"bak_{key}_")]
        if not items:
            continue
        ret = value("pct_chg")
        vals = {
            "peer_count": pl.col("ts_code").n_unique(),
            "peer_return": ret.mean(),
            "peer_up": (ret > 0).mean(),
            "peer_std": ret.std(ddof=0),
            "peer_amount": value("amount").sum(),
            "peer_vol": value("vol").sum(),
        }
        grouped = (
            f.filter(pl.col(key).is_not_null() & (value("vol") > 0))
            .group_by("trade_date", key)
            .agg(scaled(vals[s.op], s) for s in items)
        )
        out = out.join(grouped, on=["trade_date", key], how="left")
    return out


def _leaders(archive, w, g, specs):
    from .equity_read import aliases

    key = g.sources[0]
    data = _snapshot_rows(archive, w, key, FEEDS[key].columns.split(",")[2:], 1)
    labels = _snapshot_rows(archive, w, "bak_profile", ["name"], 1)
    if data is None or labels is None:
        return None
    # 同名、跨市场重名和无法匹配的记录都不分配。禁止用今天的名称查找历史代码。
    date_key = ["trade_date", "_origin"]
    match = [*date_key, "_name"]
    labels = (
        aliases(labels, by="_origin", bse=w.bse)
        .with_columns(text("name").alias("_name"))
        .filter(pl.col("_name").is_not_null())
    )
    labels = (
        labels.group_by(match)
        .agg(common(pl.col("ts_code")).alias("ts_code"))
        .drop_nulls()
    )
    name = "buy_sm_amount_stock" if key == "dc_flow_lead" else "lead_stock"
    levels = {
        "leader_industry": "行业",
        "leader_concept": "概念",
        "leader_area": "地域",
    }
    if key == "dc_flow_lead":
        # 早期只有行业板块，未覆盖的分类不能给零。
        data = data.with_columns(
            (text("content_type") == label).any().over(date_key).alias(op)
            for op, label in levels.items()
        )
    f = (
        data.rename({"ts_code": "_board"})
        .with_columns(text(name).alias("_name"))
        .join(labels, on=match)
    )
    if not f.height:
        return None
    board_keys = [*date_key, "_board"]
    if f.select(pl.struct(board_keys).is_duplicated().any()).item():
        f = f.unique()
        f = f.filter(pl.len().over(board_keys) == 1)
    if any(s.op == "leader_matched" for s in specs):
        prices = _snapshot_rows(archive, w, "daily", ["close"], 1)
        if prices is None:
            f = f.with_columns(pl.lit(None, dtype=pl.Float64).alias("_price"))
        else:
            f = f.join(
                aliases(prices, by="_origin", bse=w.bse).rename({"close": "_price"}),
                on=[*KEYS, "_origin"],
                how="left",
            )
    for feed in ("ths_daily", "limit_cpt_list"):
        cols = sorted({s.columns[0] for s in specs if s.source == feed})
        if not cols:
            continue
        q = _snapshot_rows(archive, w, feed, cols, 1)
        if q is not None:
            q = (
                q.rename({"ts_code": "_board"})
                .group_by(board_keys)
                .agg(common(pl.col(c)).alias(feed + "_" + c) for c in cols)
            )
            f = f.join(q, on=board_keys, how="left")
        else:
            f = f.with_columns(
                pl.lit(None, dtype=pl.Float64).alias(feed + "_" + c) for c in cols
            )
    exprs = []
    for s in specs:
        col = s.columns[0] if s.source == key else s.source + "_" + s.columns[0]
        x = value(col)
        if s.op == "leader_count":
            expr = pl.col("_board").n_unique()
        elif s.op in levels:
            kind = text(col)
            expr = pl.when(pl.col(s.op).all() & (kind.count() > 0)).then(
                (kind == levels[s.op]).sum()
            )
        elif s.op == "leader_matched":
            expr = ((x - value("_price")).abs() <= 0.010001).mean()
        elif s.op == "rank_count":
            expr = x.count()
        elif s.op in ("stat_days", "stat_count"):
            pattern = r"(\d+)天" if s.op == "stat_days" else r"(\d+)板"
            expr = (
                text(col).str.extract(pattern, 1).cast(pl.Float64, strict=False).max()
            )
        else:
            expr = {"mean": x.mean(), "min": x.min(), "max": x.max()}[s.op]
        exprs.append(scaled(expr, s))
    return f.group_by(KEYS).agg(exprs)
