"""按实际可知时刻对齐外部观测。来源只读，结果保留永续的小时日历。"""

from dataclasses import dataclass, field

import numpy as np
import polars as pl

from ashare.data.crypto import metrics
from ashare.data.crypto.signals import BAD_PRICE
from ashare.data.crypto.storage import digest, encoded
from ashare.data.crypto.timeutil import HOUR

SPOT = ("close", "quote_volume", "taker_buy_quote_volume")
MARKET = (
    "breadth",
    "market_return",
    "market_funding",
    "funding_breadth",
    "funding_dispersion",
)
EXTERNAL = frozenset(
    (
        *("spot_" + k for k in SPOT),
        *metrics.FIELDS.values(),
        *MARKET,
        "bn_funding_1d",
        "hl_funding_1d",
        "basis_q",
    )
)


def _times(frame):
    if (
        frame.schema.get("available_at") != pl.Int64
        or frame["available_at"].null_count()
    ):
        raise ValueError("available_at 必须是非空 UTC 毫秒 Int64 列")
    return frame["available_at"].to_numpy()


def _numeric(frame, name):
    if name not in frame or not frame.schema[name].is_numeric():
        raise ValueError(f"需要数值列 {name}")
    x = frame[name].cast(pl.Float64).fill_nan(None)
    if x.is_infinite().any():
        raise ValueError(f"{name} 不能有无穷值")
    return x


def market_state(rows, *, min_symbols=2):
    """同一发布时刻有观测的成员等权汇总。两类字段各自计算有效分母。"""
    _times(rows)
    if type(min_symbols) is not int or min_symbols < 1:
        raise ValueError("min_symbols 须为正整数")
    if (
        rows.schema.get("symbol") != pl.String
        or rows["symbol"].null_count()
        or (rows["symbol"] == "").any()
        or rows.select("available_at", "symbol").is_duplicated().any()
    ):
        raise ValueError("市场面板须有非空 symbol 且每时点每标的唯一")
    rows = rows.select(
        "available_at", _numeric(rows, "return_1d"), _numeric(rows, "funding_1d")
    )
    ret, rate = pl.col("return_1d"), pl.col("funding_1d")
    exprs = [
        (ret, (ret > 0).mean()),
        (ret, ret.mean()),
        (rate, rate.mean()),
        (rate, (rate > 0).mean()),
        (rate, rate.std(ddof=1)),
    ]
    return (
        rows.group_by("available_at")
        .agg(
            pl.when(col.count() >= min_symbols).then(expr).alias(name)
            for name, (col, expr) in zip(MARKET, exprs, strict=True)
        )
        .sort("available_at")
    )


@dataclass(frozen=True, init=False)
class Observations:
    """一张同频发布表。用不可变的列字节固定快照，列顺序不影响身份。"""

    max_age_ms: int
    version: str
    _time: bytes = field(repr=False)
    _columns: tuple = field(repr=False)

    def __init__(self, frame, *, max_age_ms=0):
        if type(max_age_ms) is not int or not 0 <= max_age_ms < 2**63:
            raise ValueError("最大观测年龄必须为非负整数毫秒")
        t = _times(frame)
        if not len(t) or (t < 0).any() or (t[1:] <= t[:-1]).any():
            raise ValueError("观测时间须非空、非负且严格递增")
        names = sorted(set(frame.columns) - {"available_at"})
        if not names or set(names) - EXTERNAL:
            raise ValueError(f"未知或缺少外部字段 {sorted(set(names) - EXTERNAL)}")
        time = t.astype("<i8", copy=False).tobytes()
        columns = tuple(
            (k, _numeric(frame, k).to_numpy().astype("<f8", copy=False).tobytes())
            for k in names
        )
        version = digest(
            encoded([max_age_ms, digest(time), [(k, digest(b)) for k, b in columns]])
        )
        object.__setattr__(self, "max_age_ms", max_age_ms)
        object.__setattr__(self, "_time", time)
        object.__setattr__(self, "_columns", columns)
        object.__setattr__(self, "version", version)

    @property
    def fields(self):
        return tuple(name for name, _ in self._columns)

    def align(self, at):
        """右边界可见。恰好到期仍可用，新发布的空值会覆盖旧值。"""
        t = np.frombuffer(self._time, dtype="<i8")
        loc = np.searchsorted(t, at, side="right") - 1
        valid = (loc >= 0) & (at - t[loc] <= self.max_age_ms)
        return [
            pl.Series(
                name, np.where(valid, np.frombuffer(buf, dtype="<f8")[loc], np.nan)
            )
            for name, buf in self._columns
        ]


def good_rows(frame):
    return frame["tradable"].fill_null(False).to_numpy().astype(bool, copy=False) & (
        (frame["quality"].fill_null(BAD_PRICE).to_numpy().astype(np.int64) & BAD_PRICE)
        == 0
    )


@dataclass(frozen=True)
class Features:
    """可选现货、同刻合约指标、独立发布的其他市场观测。"""

    sources: tuple[Observations, ...] = ()
    spot: bool = False
    use_metrics: bool = False

    def __post_init__(self):
        object.__setattr__(self, "sources", tuple(self.sources))
        if (
            any(type(x) is not Observations for x in self.sources)
            or type(self.spot) is not bool
            or type(self.use_metrics) is not bool
        ):
            raise ValueError("外部来源或开关非法")
        names = [k for source in self.sources for k in source.fields]
        if self.spot:
            names.extend("spot_" + k for k in SPOT)
        if self.use_metrics:
            names.extend(metrics.FIELDS.values())
        if len(set(names)) != len(names):
            raise ValueError("重复的外部字段来源")

    @property
    def version(self):
        return digest(
            encoded(
                [
                    "btc-asof-v1",
                    self.spot,
                    self.use_metrics,
                    sorted(s.version for s in self.sources),
                ]
            )
        )

    def attach(self, frame, dataset, symbol, end, metrics_source):
        at = frame["time"].to_numpy() + HOUR
        out = frame.with_columns(
            col for source in self.sources for col in source.align(at)
        )
        if self.spot:
            spot = dataset.read(end=end, instruments=["spot:" + symbol])
            ok = good_rows(spot)
            other = spot.select(
                "time",
                *(
                    pl.Series("spot_" + k, np.where(ok, spot[k].to_numpy(), np.nan))
                    for k in SPOT
                ),
            )
            out = out.join(
                other, on="time", how="left", validate="1:1", maintain_order="left"
            )
        if self.use_metrics:
            if not len(at) or metrics_source is None:
                raise ValueError("需要小时轴与 metrics 数据版本")
            root, version = metrics_source
            m = metrics.read(symbol, int(at[0]) - HOUR, end, root=root, version=version)
            # 整点只接受刚结束的五分钟桶。量比核对失败时，其他持仓字段仍可用。
            m = (
                m.filter(pl.col("available_at") < end)
                .with_columns(
                    pl.when((pl.col("quality") & metrics.TAKER_MISMATCH) == 0)
                    .then(pl.col("taker_buy_sell_ratio"))
                    .alias("taker_buy_sell_ratio")
                )
                .select(
                    (pl.col("available_at") - HOUR).alias("time"),
                    *metrics.FIELDS.values(),
                )
            )
            out = out.join(
                m, on="time", how="left", validate="1:1", maintain_order="left"
            )
        return out
