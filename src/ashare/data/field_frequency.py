"""核对同一证券日的分钟频率。证据按五分钟区间标记，不能当作额外的选股因子。"""

import logging

import numpy as np
import polars as pl

LOG = logging.getLogger(__name__)
KEY = ("ts_code", "trade_date")
PRICES = ("open", "high", "low", "close")
BARS = PRICES + ("vol", "amount")
SECTIONS = {
    "am": range(570, 691),
    "pm": range(781, 901),
    "post": range(901, 931),
}
MASKS = (
    "comparable",
    "traded",
    "price_diff",
    "active_comparable",
    "active_price_diff",
    "volume_diff",
    "amount_diff",
)


def _labels(segment, step):
    return tuple(
        f"{m // 60:02d}{m % 60:02d}" for m in SECTIONS[segment] if m % step == 0
    )


CLOCKS = tuple(t for segment in SECTIONS for t in _labels(segment, 5))


def _bits(valid, offset):
    """低位为早盘，单独记录 09:30。使用无符号整数避免 53 位以上的精度损失。"""
    powers = np.uint64(1) << np.arange(offset, offset + valid.shape[1], dtype=np.uint64)
    return valid.astype(np.uint64) @ powers


def _prices(values, active, key):
    """直接合并以及只计正成交量分钟两种价格，不用后一种覆盖前一种。"""
    if key == "open":
        direct = values[:, :, 0]
        pos = active.argmax(axis=2)
    elif key == "close":
        direct = values[:, :, -1]
        pos = 4 - active[:, :, ::-1].argmax(axis=2)
    elif key == "high":
        return values.max(axis=2), np.where(active, values, -np.inf).max(axis=2)
    else:
        return values.min(axis=2), np.where(active, values, np.inf).min(axis=2)
    return direct, np.take_along_axis(values, pos[:, :, None], axis=2)[:, :, 0]


def _compare(one, five, segment):
    """所有六项均可比且至少一侧有成交量时才记录偏差，缺分钟不能视为没有偏差。"""
    times = _labels(segment, 5)
    slots = _labels(segment, 1)
    shape = (len(one), len(times))
    joint = np.ones(shape, dtype=bool)
    price_diff = np.zeros_like(joint)
    trade_diff = np.zeros_like(joint)
    morning = segment == "am"

    def pair(k):
        src = one.select([f"m1_{k}_{t}" for t in slots]).to_numpy()
        target = five.select([f"m5_{k}_{t}" for t in times]).to_numpy()
        # 09:30 单列不并入 09:35，复制仅用于统一向量形状。量额按原单列计。
        if morning:
            src = np.pad(src, ((0, 0), (4, 0)), mode="edge")
        values = src.reshape((*shape, 5))
        joint[:] &= np.isfinite(target) & np.isfinite(values).all(axis=2)
        return values, target

    def flow(k, absolute):
        values, target = pair(k)
        total = values.sum(axis=2)
        if morning:
            total[:, 0] = values[:, 0, 0]
        tol = np.maximum(absolute, np.abs(target) * 0.001)
        return values, (total > 0) | (target > 0), np.abs(total - target) > tol

    volume, traded, volume_diff = flow("vol", 1)
    active = volume > 0
    if morning:
        active[:, 0] = True
    _, _, amount_diff = flow("amount", 10)
    for k in PRICES:
        values, target = pair(k)
        direct, positive = _prices(values, active, k)
        price_diff |= np.abs(target - direct) > 1e-7
        trade_diff |= np.abs(target - positive) > 1e-7
    eligible = joint & traded
    solid = eligible & active.any(axis=2)
    offset = CLOCKS.index(times[0])
    return {
        "comparable": _bits(joint, offset),
        "traded": _bits(eligible, offset),
        "price_diff": _bits(eligible & price_diff, offset),
        "active_comparable": _bits(solid, offset),
        "active_price_diff": _bits(solid & trade_diff, offset),
        "volume_diff": _bits(eligible & volume_diff, offset),
        "amount_diff": _bits(eligible & amount_diff, offset),
    }


def _slice(src, axis, segment, step):
    symbols = axis["ts_code"]
    frame = (
        src.filter(
            pl.col("ts_code").is_between(pl.lit(symbols[0]), pl.lit(symbols[-1]))
        )
        .select(
            [*KEY, *(f"m{step}_{k}_{t}" for t in _labels(segment, step) for k in BARS)]
        )
        .collect(engine="streaming")
    )
    return axis.join(frame, on=KEY, how="left", validate="1:1", maintain_order="left")


def _valid(source, step):
    k = f"m{step}_valid"
    return source.select(*KEY, pl.col(k).eq(1).fill_null(False).alias(k)).collect(
        engine="streaming"
    )


def compare_year(paths, *, block=16384):
    """两份统计文件的共同键为分母。分段缺行或单边缺列值均不与另一时间段拼接。"""
    if block < 1:
        raise ValueError("分时核查批量必须为正")
    src = {k: pl.scan_parquet(p) for k, p in paths.items()}
    one = _valid(src["minute_1"], 1)
    five = _valid(src["minute_5"], 5)
    frame = one.join(five, on=KEY, how="inner", validate="1:1").sort(KEY)
    arrays = {k: np.zeros(len(frame), dtype=np.uint64) for k in MASKS}
    for i in range(0, len(frame), block):
        axis = frame.slice(i, block).select(KEY)
        for segment in SECTIONS:
            a = _slice(src["minute_1_" + segment], axis, segment, 1)
            b = _slice(src["minute_5"], axis, segment, 5)
            for k, bits in _compare(a, b, segment).items():
                arrays[k][i : i + block] |= bits
            del a, b
    return frame.with_columns(pl.Series(k, v) for k, v in arrays.items())


def _count(expr):
    return expr.bitwise_count_ones()


def view(frame, end_time=None):
    """未指定时刻时输出各类区间数，指定四位五分钟截止标签时输出对应布尔值。"""
    if end_time is not None and end_time not in CLOCKS:
        raise ValueError(
            "应指定 0930、0935 至 1130 或 1305 至 1530 的四位五分钟截止标签"
        )
    if any(frame.schema[k] != pl.UInt64 for k in MASKS):
        raise ValueError("双频标记须以原始无符号整数读取")
    c = pl.col
    checks = {k: c(k) for k in MASKS}
    checks.update(
        flow_diff=c("volume_diff") | c("amount_diff"),
        both_price_diff=c("price_diff") & c("active_price_diff"),
    )

    def decode(x):
        if end_time is None:
            return _count(x)
        bit = pl.lit(1 << CLOCKS.index(end_time), dtype=pl.UInt64)
        return (x & bit) != 0

    return frame.select(
        *KEY,
        "m1_valid",
        "m5_valid",
        (c("m1_valid") & c("m5_valid")).alias("both_valid"),
        *(decode(v).alias(k) for k, v in checks.items()),
    )


def _daily(frame):
    data = view(frame)
    c = pl.col
    joint = c("both_valid")
    flow = c("flow_diff") > 0
    price = c("both_price_diff") > 0
    one, five = c("m1_valid"), c("m5_valid")
    return (
        data.group_by("trade_date", c("ts_code").str.slice(-2).alias("交易所"))
        .agg(
            pl.len().alias("共有股票日"),
            one.sum().alias("一分钟通过"),
            five.sum().alias("五分钟通过"),
            joint.sum().alias("双通过"),
            flow.sum().alias("量额偏差股票日"),
            (joint & flow).sum().alias("双通过仍量额偏差"),
            (one & ~five & flow).sum().alias("仅一分钟通过且量额偏差"),
            (five & ~one & flow).sum().alias("仅五分钟通过且量额偏差"),
            (~one & ~five & flow).sum().alias("均未通过且量额偏差"),
            price.sum().alias("两法价差股票日"),
            (joint & price).sum().alias("双通过仍两法价差"),
            c("comparable").sum().alias("可比区间"),
            c("traded").sum().alias("可比有成交区间"),
            c("active_comparable").sum().alias("正量法可比区间"),
            c("volume_diff").sum().alias("量差区间"),
            c("amount_diff").sum().alias("额差区间"),
            c("price_diff").sum().alias("直接价差区间"),
            c("active_price_diff").sum().alias("正量价差区间"),
            c("both_price_diff").sum().alias("两法价差区间"),
            c("flow_diff").sum().alias("量额偏差区间"),
            c("flow_diff").filter(joint).sum().alias("双通过仍量额偏差区间"),
            c("both_price_diff").filter(joint).sum().alias("双通过仍两法价差区间"),
        )
        .rename({"trade_date": "日期"})
        .sort("日期", "交易所")
    )


def daily(frame):
    """按当天交易所分别判断。通过表示 15:00 口径的日线量额与结构核对通过。"""
    c = pl.col
    pairs = (
        ("量额偏差股票日", "共有股票日", "量额偏差"),
        ("两法价差股票日", "共有股票日", "两法价差"),
        ("双通过仍量额偏差", "双通过", "双通过仍量额偏差"),
        ("双通过仍两法价差", "双通过", "双通过仍两法价差"),
    )
    flags = [
        pl.when((c(d) >= 100) & (c(n) * 20 >= c(d))).then(pl.lit(label + "集中"))
        for n, d, label in pairs
    ]
    return _daily(frame).with_columns(
        *(
            pl.when(c(d) > 0).then((c(n) / c(d)).round(10)).alias(label + "股票日占比")
            for n, d, label in pairs
        ),
        pl.concat_str(flags, separator="、", ignore_nulls=True).alias("偏差提示"),
    )


def export_frequency(folder, years):
    """输出最小双频核查证据，历史单频年份保留空表，不把无从核对报作通过。"""
    target = folder / "audit" / "frequency"
    target.mkdir(parents=True, exist_ok=True)
    table = []
    groups = ("minute_1", "minute_5", *("minute_1_" + k for k in SECTIONS))
    for year in years:
        LOG.info("核对一分钟与五分钟 %s", year)
        frame = compare_year(
            {k: folder / "equity" / k / f"{year}.parquet" for k in groups}
        )
        frame.write_parquet(
            target / f"{year}.parquet", compression="zstd", compression_level=5
        )
        table.append(daily(frame))
    return pl.concat(table).sort("日期", "交易所")


def group_alerts(summary):
    """汇总每年偏差集中日，组级提醒不能作为逐个字段的错误结论。"""
    alerts = {}
    for r in summary.select("日期", "偏差提示").iter_rows(named=True):
        y = r["日期"][:4]
        counts = alerts.setdefault(y, [0, 0])
        for i, kind in enumerate(("量额偏差", "两法价差")):
            if kind + "集中" in r["偏差提示"]:
                counts[i] += 1
    return alerts


def read_checks(resolve, year, end_time=None):
    """只读取核查附表。路径还须由已固定版本的清单检查。"""
    text = str(year)
    if len(text) != 4 or not text.isascii() or not text.isdigit():
        raise ValueError("双频核查需要四位交易年")
    table = pl.read_parquet(resolve(f"audit/frequency/{text}.parquet"))
    return view(table, end_time)
