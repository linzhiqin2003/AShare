"""逐日数值化和汇总。处理一条记录、多原因榜单、席位交叉与空值。"""

import polars as pl

from .equity_read import KEYS, day, effective, raw, timestamp_day
from .equity_sources import FEEDS

MULTIDAY = "连续|[二三四五十2345]个?交易日|累计|多日"


def value(key):
    val = pl.col(key).cast(pl.Float64, strict=False)
    return pl.when(val.is_finite()).then(val)


def text(key):
    s = pl.col(key).cast(pl.String).str.strip_chars()
    return pl.when(s.ne("")).then(s)


def ratio(num, den):
    return pl.when(den.is_not_null() & den.is_finite() & (den != 0)).then(num / den)


def total(x):
    return pl.when(x.count() > 0).then(x.sum())


def common(x):
    """冲突留空，不能把文件中碰巧排在末尾的行当作真值。"""
    return pl.when(x.min() == x.max()).then(x.min())


def weighted(x, weight):
    valid = (weight > 0) & x.is_not_null()
    return ratio((x * weight).filter(valid).sum(), weight.filter(valid).sum())


def clock_minutes(key):
    """兼容 HHMMSS、HMMSS、HH:MM:SS 和完整时间戳，非法时间留空。"""
    raw = text(key).str.extract(r"(?:^|[ T])(\d{1,2}:?\d{2}:?\d{2})(?:\.\d+)?$", 1)
    s = raw.str.replace_all(":", "").str.zfill(6)
    h, m, u = (s.str.slice(i, 2).cast(pl.Float64, strict=False) for i in (0, 2, 4))
    return pl.when((h < 24) & (m < 60) & (u < 60) & (h > 0)).then(h * 60 + m + u / 60)


def _code_flag(col, string):
    key = text(col)
    return pl.when(key.is_not_null()).then((key == string).cast(pl.Float64))


def _matched(price, volume, amount):
    return pl.when((volume > 0) & (amount > 0) & (price > 0)).then(
        ((price * volume / amount - 1).abs() <= 0.01).cast(pl.Float64)
    )


def _nine(spec):
    """原始触发列的空值与有计数但未满九次分开。"""

    def trigger():
        up, down = value("nine_up_turn"), value("nine_down_turn")
        return (
            pl.when((up == 9) & text("nine_down_turn").is_null())
            .then(9.0)
            .when((down == -9) & text("nine_up_turn").is_null())
            .then(-9.0)
        )

    if spec.op == "nine_trigger":
        return trigger()
    up, down = value("up_count"), value("down_count")
    ok = (
        (up >= 0)
        & (down >= 0)
        & (up.floor() == up)
        & (down.floor() == down)
        & ((up == 0) | (down == 0))
    )
    diff = up - down
    current = pl.when(diff.abs() >= 9).then(diff.sign()).otherwise(0.0)
    if spec.op == "nine_direction":
        result = diff
    elif spec.op == "nine_first":
        result = pl.when(diff.abs() == 9).then(diff.sign()).otherwise(0.0)
    elif spec.op == "nine_regime":
        result = current
    elif spec.op == "nine_check":
        both_empty = text("nine_up_turn").is_null() & text("nine_down_turn").is_null()
        result = (
            pl.when(both_empty)
            .then(current == 0)
            .otherwise((trigger() == current * 9).fill_null(False))
        )
    else:
        raise ValueError(f"未知九转口径 {spec.op}")
    return pl.when(ok).then(result)


def scalar_expr(spec):
    """不分组的一行计算，末尾统一做单位换算。"""
    op = spec.op
    col = spec.columns[0]
    x = value(col)
    if op == "direct":
        return x
    if op.startswith("nine_"):
        return _nine(spec)
    if op in ("risk_star", "risk_exit", "risk_plain"):
        code = text(col).str.replace_all(" ", "").str.to_uppercase()
        if op == "risk_star":
            return code.str.contains(r"\*ST")
        if op == "risk_exit":
            return code.str.contains("退")
        return code.str.contains("ST") & ~code.str.contains(r"\*ST")
    if op in ("diff", "ratio", "width"):
        y = value(spec.columns[1])
        return (
            x - y
            if op == "diff"
            else ratio(x, y)
            if op == "ratio"
            else ratio(x - y, x + y)
        )
    if op in ("is_up", "is_down", "is_broken"):
        return _code_flag(col, {"is_up": "U", "is_down": "D", "is_broken": "Z"}[op])
    if op in ("limit_down", "limit_up", "one_up", "one_down"):
        codes = {
            "limit_up": [2.0, 3.0],
            "limit_down": [5.0, 6.0],
            "one_up": [3.0],
            "one_down": [6.0],
        }[op]
        # value 返回浮点。未知或带小数的编码保持空，不能截断成合法状态。
        return pl.when(x.is_in([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0])).then(
            x.is_in(codes).cast(pl.Float64)
        )
    if op in ("fraction_left", "fraction_right"):
        return (
            text(col)
            .str.extract(r"^(\d+)\s*/\s*(\d+)$", 1 if op == "fraction_left" else 2)
            .cast(pl.Float64, strict=False)
        )
    if op in ("ah_check", "trade_check"):
        p, q, a = (value(c) for c in spec.columns)
        return _matched(p, q * 100, a * 1000) if op == "ah_check" else _matched(p, q, a)
    if op == "balance_check":
        return ((x + value(spec.columns[1]) - value(spec.columns[2])).abs() <= 1).cast(
            pl.Float64
        )
    if op == "flow_check":
        combined = pl.sum_horizontal(
            [value(k) for k in spec.columns[1:]], ignore_nulls=False
        )
        return (
            (x - combined).abs() <= pl.max_horizontal(pl.lit(0.03), x.abs() * 0.001)
        ).cast(pl.Float64)
    return None


def aggregate(spec):
    """除 count 类外，无有效观测时一律为空。"""
    key = spec.columns[0]
    op = spec.op
    x = value(key)
    s = text(key)
    if op == "sum":
        return total(x)
    if op == "mean":
        return x.mean()
    if op == "min":
        return x.min()
    if op == "max":
        return x.max()
    if op == "median":
        return x.median()
    if op == "std":
        return x.std(ddof=0)
    if op == "nunique":
        return pl.when(s.count() > 0).then(s.drop_nulls().n_unique())
    if op == "present":
        return pl.len() > 0
    if op == "count":
        return pl.len()
    if op == "weighted":
        return weighted(x, value(spec.columns[1]))
    if op in ("first_clock", "last_clock"):
        val = clock_minutes(key)
        return val.min() if op == "first_clock" else val.max()
    if op == "seal_check":
        p, q = (value(k) for k in spec.columns[1:])
        checked = _matched(p, q, x)
        return pl.when(checked.count() == pl.len()).then(checked.min())
    if op in ("board_main", "board_gem", "board_star"):
        codes = {"board_main": "HS", "board_gem": "GEM", "board_star": "STAR"}
        return pl.when(s.is_in(list(codes.values()))).then(s == codes[op]).max()
    if op in ("streak", "board_span", "board_height", "board_gap"):
        consecutive = (
            pl.when(s == "首板")
            .then(1.0)
            .otherwise(s.str.extract(r"^(\d+)连板$", 1).cast(pl.Float64, strict=False))
        )
        pattern = r"^(\d+)天(\d+)板$"
        span, height = (
            pl.coalesce(
                consecutive, s.str.extract(pattern, i).cast(pl.Float64, strict=False)
            )
            for i in [1, 2]
        )
        valid = (span >= height) & (height > 0)
        score = {
            "streak": pl.when(span == height).then(height),
            "board_span": span,
            "board_height": height,
            "board_gap": span > height,
        }[op]
        return pl.when(valid).then(score).max()
    if op == "same_seat":
        return total((s == text(spec.columns[1])).cast(pl.Float64))
    if op == "intraday_halt":
        return s.is_not_null().any()
    if op == "halts":
        return (s == "S").sum()
    if op == "resumes":
        return (s == "R").sum()
    if op == "top10":
        return total((x <= 10).cast(pl.Float64))
    if op in ("institution", "connect_count"):
        phrase = "机构专用" if op == "institution" else "股通专用"
        return pl.when(s.count() > 0).then(s.str.contains(phrase).sum())
    if op in ("inst_sum", "connect_sum", "residual_sum"):
        participant = text(spec.columns[1])
        keep = {
            "inst_sum": participant.str.contains("机构专用"),
            "connect_sum": participant.str.contains("股通专用"),
            "residual_sum": ~participant.str.contains("机构专用|股通专用"),
        }[op]
        return total(x.filter(keep))
    if op in ("seat_hhi", "seat_max_share"):
        # 分母只含该原因上榜的席位。金额缺失、负数及零分母不产生集中度。
        denom = x.sum()
        stat = (
            x.max() / denom if op == "seat_max_share" else x.pow(2).sum() / denom.pow(2)
        )
        return pl.when((x.count() == pl.len()) & (x.min() >= 0) & (denom > 0)).then(
            stat
        )
    if op in ("seat_positive", "seat_negative"):
        positive = x > 0 if op == "seat_positive" else x < 0
        return pl.when(x.count() > 0).then(positive.sum())
    if op in ("lhb_cumulative", "lhb_other"):
        multiple = text(spec.columns[1]).str.contains(MULTIDAY)
        return x.filter(multiple if op == "lhb_cumulative" else ~multiple).mean()
    if op in ("lhb_up", "lhb_down"):
        # “有价格涨跌幅限制”与上榜方向无关，先去掉中性短语。
        words = s.str.replace_all("涨跌幅|涨跌|升跌", "")
        return words.str.contains(
            "涨幅|上涨|向上|正向" if op == "lhb_up" else "跌幅|下跌|向下|负向"
        ).max()
    pattern = {
        "multiday": MULTIDAY,
        "lhb_turnover": "换手率",
        "lhb_amplitude": "振幅",
        "lhb_unlimited": "(?:无|不设|没有|不实行)(?:价格|日)?涨跌幅限制",
        "lhb_deviation": "偏离值",
        "one_price": "一字",
        "t_shape": "[tT]字",
        "turnover_board": "^换手板$",
        "board_new": "^新上市未开板$",
    }
    if op in pattern:
        return s.str.contains(pattern[op]).max()
    return None


def scaled(expr, spec):
    if expr is None:
        raise ValueError(f"未实现字段 {spec.name} 的 {spec.op}")
    x = expr.cast(pl.Float64)
    if spec.scale != 1:
        x = x * spec.scale
    return x.alias(spec.name)


def daily_values(f, specs, *, unique=False):
    if f is None or f.is_empty():
        return None
    scalar = [scalar_expr(s) for s in specs]
    if all(x is not None for x in scalar):
        result = f.select(
            *KEYS, *[scaled(x, s) for x, s in zip(scalar, specs, strict=True)]
        )
        if unique or not result.select(pl.struct(KEYS).is_duplicated().any()).item():
            return result
        return result.group_by(KEYS).agg(
            common(pl.col(s.name)).alias(s.name) for s in specs
        )
    values = []
    for x, s in zip(scalar, specs, strict=True):
        values.append(scaled(common(x) if x is not None else aggregate(s), s))
    return f.group_by(KEYS).agg(values)


def seats(f, specs):
    """同名机构专用可能有多个席位，按两侧相同金额组合的最大重数保留。"""
    keys = [*KEYS, "reason", "exalter", "buy", "sell", "net_buy"]
    f = f.with_columns(
        pl.col("ts_code").cum_count().over([*keys, "side"]).alias("_rank")
    )
    # 不对同一原因的两侧重复席位累计。两侧比率有冲突时按该指标置空。
    f = f.group_by([*keys, "_rank"]).agg(
        pl.col("side").min(),
        common(value("buy_rate")).alias("buy_rate"),
        common(value("sell_rate")).alias("sell_rate"),
    )
    by_reason = f.group_by([*KEYS, "reason"]).agg(
        scaled(aggregate(s), s) for s in specs
    )
    return by_reason.group_by(KEYS).agg(pl.col(s.name).mean() for s in specs)


def roster(w, f, spec):
    names = f.select(KEYS).unique()
    if names.is_empty():
        return None
    # 仅为同交易所且该日确有名单的列定义 0。部分列投影也必须使用全市场名单判定。
    names = names.with_columns(pl.col("ts_code").str.slice(-2).alias("_ex"))
    codes = pl.DataFrame({"ts_code": w.symbols}).with_columns(
        pl.col("ts_code").str.slice(-2).alias("_ex")
    )
    grid = names.select("trade_date", "_ex").unique().join(codes, on="_ex").drop("_ex")
    return grid.join(
        names.select(KEYS).with_columns(pl.lit(1.0).alias(spec.name)),
        on=KEYS,
        how="left",
    ).with_columns(pl.col(spec.name).fill_null(0.0))


def daily(archive, w, group, specs):
    key = group.sources[0]
    keys = ["ts_code", "trade_date"]
    origin = day("trade_date")
    if key == "stk_nineturn":
        origin = timestamp_day("trade_date")
    if group.process == "seats":
        keys += FEEDS[key].columns.split(",")
    else:
        keys += [c for s in specs for c in s.columns]
    if key in ("ths_hot", "dc_hot", "dc_popular", "dc_rising") or key.endswith(
        "_history"
    ):
        # 末次快照有时带另一自然日的时间戳，不能提前到榜单日期。
        keys.append("rank_time")
    f = raw(archive, key, w, keys, lo=w.source_start(group.lag))
    if f is None:
        return None
    if "rank_time" in f.columns:
        stamp = timestamp_day("rank_time")
        f = f.filter(
            (stamp == day("trade_date"))
            | text("rank_time").str.contains(r"^\d{1,2}:\d{2}:\d{2}$")
        )
    is_roster = group.process == "roster"
    f = effective(f, w, origin, group.lag, map_codes=not is_roster)
    if f.is_empty():
        return None
    if is_roster:
        from .equity_read import aliases

        return roster(w, aliases(f, by="_origin", bse=w.bse), specs[0])
    if group.process == "seats":
        return seats(f, specs)
    unique = (
        FEEDS[key].unique
        if key in FEEDS
        else key in ("daily", "daily_basic", "cyq_perf")
    )
    return daily_values(f, specs, unique=unique)
