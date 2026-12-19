"""可转债条款观察与欧式转股权近似。均为研究因子，不据此生成真实行权事件。"""

import math
from dataclasses import dataclass
from datetime import date

import numpy as np
import panelops
from scipy.special import ndtr


@dataclass(frozen=True)
class Clause:
    """逐券价格条件。日期含首尾，announced 当日不使用。新条款从生效时重开观察窗口。"""

    symbol: str
    kind: str
    announced: str
    start: str
    end: str
    window: int
    required: int
    ratio: float

    def __post_init__(self):
        if (
            not isinstance(self.symbol, str)
            or not self.symbol.strip()
            or not isinstance(self.kind, str)
            or self.kind not in SCENARIOS
        ):
            raise ValueError("须指定券码和 call、reset 或 put 条款")
        for key in ("announced", "start", "end"):
            s = getattr(self, key)
            if not isinstance(s, str) or len(s) not in (8, 10) or "W" in s:
                raise ValueError("条款日期应为 YYYYMMDD 或 YYYY-MM-DD")
            value = date.fromisoformat(s).strftime("%Y%m%d")
            object.__setattr__(self, key, value)
        if self.end < self.start or self.end <= self.announced:
            raise ValueError("条款结束日须晚于公告日且不早于生效日")
        if (
            type(self.window) is not int
            or type(self.required) is not int
            or not 1 <= self.required <= self.window <= 2520
            or type(self.ratio) not in (float, int)
            or not math.isfinite(self.ratio)
            or self.ratio <= 0
        ):
            raise ValueError("条款窗口、满足天数或价格比例无效")


# 仅用于比较情景，不声称所有债券采用相同条款。实际区间由逐券记录指定。
SCENARIOS = {"call": (30, 15, 1.30), "reset": (30, 15, 0.85), "put": (30, 30, 0.70)}


def _progress(parity, kind, window, required, ratio):
    hit = parity >= 100 * ratio if kind == "call" else parity < 100 * ratio
    values = np.where(np.isfinite(parity) & (parity > 0), hit.astype(float), np.nan)
    return np.minimum(
        panelops.ts_sum(np.ascontiguousarray(values), window) / required, 1.0
    )


def clause_progress(panel, kind, converting, clauses=()):
    """完整观察窗口的达标比例，缺价留空。显式条款模式不向没有记录的券回填通用假设。"""
    parity = panel["conversion_value"]
    active = panel["is_listed"].copy()
    if kind == "call":
        active &= converting & ~panel["call_announced"]
    if not clauses:
        if kind == "put":
            active &= panel["days_to_maturity"] <= 730
        return _progress(np.where(active, parity, np.nan), kind, *SCENARIOS[kind])
    out = np.full(parity.shape, np.nan)
    columns = {s: j for j, s in enumerate(panel.symbols)}
    last = {}
    for term in sorted(clauses, key=lambda r: (r.announced, r.start)):
        if term.kind != kind or term.symbol not in columns:
            continue
        j = columns[term.symbol]
        left = max(
            int(np.searchsorted(panel.dates, term.announced, side="right")),
            int(np.searchsorted(panel.dates, term.start)),
        )
        right = int(np.searchsorted(panel.dates, term.end, side="right"))
        if left >= right:
            continue
        if left < last.get(j, 0):
            raise ValueError(f"{term.symbol} 的 {kind} 条款区间重叠")
        last[j] = right
        # 公告晚于开始日时，只从可见日开始统计，不能把公告前的触发进度补回历史。
        section = np.where(active[left:right, j], parity[left:right, j], np.nan)
        out[left:right, j] = _progress(
            section[:, None], kind, term.window, term.required, term.ratio
        )[:, 0]
    return out


def european_call(spot, strike, years, volatility, *, rate=0.02, dividend=0.0):
    """连续复利下的欧式看涨期权价值和相对标的 Delta，支持广播、到期和零波动极限。"""
    if not math.isfinite(rate) or not math.isfinite(dividend):
        raise ValueError("利率和股息率必须有限")
    s, k, t, v = np.broadcast_arrays(
        *map(lambda x: np.asarray(x, dtype=float), (spot, strike, years, volatility))
    )
    valid = (
        (s > 0)
        & (k > 0)
        & (t >= 0)
        & (v >= 0)
        & np.isfinite(s)
        & np.isfinite(k)
        & np.isfinite(t)
        & np.isfinite(v)
    )
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        disc = np.exp(-dividend * t)
        asset = s * disc
        exercise = k * np.exp(-rate * t)
        sigma = v * np.sqrt(t)
        d1 = (np.log(s / k) + (rate - dividend + 0.5 * v * v) * t) / sigma
        weight = np.where(
            sigma > 0, ndtr(d1), np.where(asset == exercise, 0.5, asset > exercise)
        )
        value = np.where(
            sigma > 0, asset * weight - exercise * ndtr(d1 - sigma), asset - exercise
        )
    return np.where(valid, np.maximum(value, 0), np.nan), np.where(
        valid, disc * weight, np.nan
    )
