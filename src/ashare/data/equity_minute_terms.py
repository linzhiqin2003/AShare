"""一分钟和五分钟线按日投影。开盘成交、常规时段和盘后成交分开，所有字段收盘后使用。"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

from .equity_sources import MINUTE_FEEDS


@dataclass(frozen=True)
class MinuteClock:
    """每种频率的标签、切片和校验截点。全都以 09:30 为第 0 根。"""

    name: str
    step: int

    @property
    def prefix(self):
        return f"m{self.step}_"

    @property
    def n(self):
        return 240 // self.step

    @cached_property
    def clock(self):
        # 午休不造柱。下午首个时间是 13:01 或 13:05。
        return tuple(
            f"{t // 60:02d}{t % 60:02d}"
            for t in (
                *range(570, 691, self.step),
                *range(780 + self.step, 931, self.step),
            )
        )

    @cached_property
    def periods(self):
        n, width = self.n, 30 // self.step
        result = {
            self.clock[i]: (i - width + 1, i + 1) for i in range(width, n + 1, width)
        }
        result.update(am=(1, n // 2 + 1), pm=(n // 2 + 1, n + 1))
        return result

    @cached_property
    def checkpoints(self):
        return {
            "" if t == "1500" else "_" + t: self.clock.index(t) + 1
            for t in ("1500", "1501", "1505", "1530")
            if t in self.clock
        }


GRIDS = {name: MinuteClock(name, step) for name, step in MINUTE_FEEDS.items()}
CLOCK = GRIDS["minute_5"].clock
VALUES = {
    "open": ("元/股", "开盘价"),
    "high": ("元/股", "最高价"),
    "low": ("元/股", "最低价"),
    "close": ("元/股", "收盘价"),
    "vol": ("股", "成交量"),
    "amount": ("元", "成交额"),
}
PERIOD_VALUES = {
    "high": ("high", "元/股", "最高价"),
    "low": ("low", "元/股", "最低价"),
    "vol": ("vol", "股", "成交量"),
    "amount": ("amount", "元", "成交额"),
    "vwap": ("vol amount", "元/股", "成交量加权均价"),
    "ret": ("open close", "比例", "段内首开至末收简单收益"),
    "vol_share": ("vol", "比例", "占常规时段成交量比例"),
    "rv": ("close", "比例", "段内各柱收盘相对前柱收盘的对数收益平方和开方"),
}
METRICS = {
    "count": ("trade_time", "次", "{n} 个常规时点实际到位数"),
    "traded": ("vol", "次", "常规时段成交量为正的区间数"),
    "zero_vol": ("vol", "次", "常规时段明确零成交的区间数"),
    "bad_price": (
        "open high low close",
        "次",
        "常规时段价格缺失、非正或高低关系异常的区间数",
    ),
    "bad_flow": ("amount vol", "次", "常规时段量额缺失、负数或零量非零额的区间数"),
    "extra": ("trade_time", "次", "09:30、常规及 15:{step:02d} 至 15:30 以外的记录数"),
    "auction": ("trade_time", "标记", "09:30 单列记录存在"),
    "auction_share": ("vol", "比例", "09:30 成交量占含开盘成交的全天比重"),
    "auction_amount_share": ("amount", "比例", "09:30 成交额占含开盘成交的全天比重"),
    "post_count": ("trade_time", "次", "15:{step:02d} 至 15:30 的记录数"),
    "post_bad_price": (
        "open high low close",
        "次",
        "15:{step:02d} 至 15:30 价格缺失、非正或高低关系异常的区间数",
    ),
    "post_bad_flow": (
        "vol amount",
        "次",
        "15:{step:02d} 至 15:30 量额缺失、负数或零量非零额的区间数",
    ),
    "post_vol": ("vol", "股", "15:{step:02d} 至 15:30 的实际记录量合计"),
    "post_amount": ("amount", "元", "15:{step:02d} 至 15:30 的实际记录额合计"),
    "post_price": ("amount vol", "元/股", "15:{step:02d} 至 15:30 实际记录成交均价"),
    "session_vol": ("vol", "股", "常规时段成交量，不含开盘单列成交"),
    "session_amount": ("amount", "元", "常规时段成交额，不含开盘单列成交"),
    "session_vwap": ("vol amount", "元/股", "常规时段成交量加权均价"),
    "vol_gap": ("vol", "比例", "含开盘成交量除以独立日线量减一"),
    "amount_gap": ("amount", "比例", "含开盘成交额除以独立日线额减一"),
    "close_gap": (
        "close",
        "比例",
        "15:00 末价相对独立日收盘价偏离，旧沪市收盘机制可能有差异",
    ),
    "volume_ok": (
        "vol amount",
        "标记",
        "含开盘量相差不超过 1 股或 0.1%，金额相差不超过 10 元或 0.1%",
    ),
    "valid": (
        "open high low close vol amount",
        "标记",
        "开盘及常规 {n} 段完整、价量可用，无网格外时点且通过日线量额核对",
    ),
    "rv": ("close", "比例", "{n} 个连续收盘对数收益平方和开方，首段与 09:30 比"),
    "rv_up": ("close", "比例", "正对数收益平方和开方"),
    "rv_down": ("close", "比例", "负对数收益平方和开方"),
    "rv_peak": ("close", "比例", "最大单段平方对数收益占比"),
    "bipower": ("close", "原刻度", "相邻绝对对数收益乘积和乘以 π/2，不年化"),
    "skew": ("close", "倍", "日内已实现偏度，三阶原点矩除以二阶原点矩的 1.5 次方"),
    "kurt": ("close", "倍", "日内已实现峰度，四阶原点矩除以二阶原点矩平方"),
    "abs_ret": ("close", "比例", "各段绝对对数收益合计"),
    "ret_max": ("close", "比例", "最大单段对数收益"),
    "ret_min": ("close", "比例", "最小单段对数收益"),
    "ret_auto": ("close", "比例", "相邻区间对数收益的相关系数"),
    "up_count": ("close", "次", "较前一收盘上涨的段数"),
    "flat_count": ("close", "次", "较前一收盘未变的段数"),
    "reversals": ("close", "次", "相邻两段收益异号的次数，平段不跨越"),
    "efficiency": ("close", "比例", "净对数收益除以各段绝对对数收益合计"),
    "max_drawdown": ("close", "比例", "09:30 至 15:00 按收盘价计算最大回撤的绝对值"),
    "max_rebound": ("close", "比例", "09:30 至 15:00 按收盘价计算最大自低点涨幅"),
    "high_slot": ("high", "名次", "常规时段首次最高价的顺位，1 至 {n}"),
    "low_slot": ("low", "名次", "常规时段首次最低价的顺位，1 至 {n}"),
    "peak_slot": ("vol", "名次", "常规时段最大成交量首次出现的顺位，1 至 {n}"),
    "vol_hhi": ("vol", "比例", "常规时段各段量占比平方和"),
    "vol_top": ("vol", "比例", "常规时段最大单段量占比"),
    "vol_top3": ("vol", "比例", "常规时段量最大三段合计占比"),
    "vol_time": ("vol", "名次", "成交量加权的平均段位，1 至 {n}"),
    "amount_hhi": ("amount", "比例", "常规时段各段金额占比平方和"),
    "up_vol_share": ("vol close", "比例", "上涨区间累计量占常规成交量比例"),
    "down_vol_share": ("vol close", "比例", "下跌区间累计量占常规成交量比例"),
    "ret_vol_corr": ("vol close", "比例", "各段对数收益与成交量的相关系数"),
    "abs_vol_corr": ("vol close", "比例", "各段绝对对数收益与成交量的相关系数"),
    "price_vol_corr": ("vol close", "比例", "各段收盘价与成交量的相关系数"),
    "vwap_gap": ("vol amount close", "比例", "15:00 末价相对常规成交均价偏离"),
    "lunch_gap": (
        "open close",
        "比例",
        "13:{step:02d} 区间开盘价相对 11:30 收盘价跳变",
    ),
    "tail5": ("close", "比例", "最后 5 分钟简单收益"),
    "tail15": ("close", "比例", "最后 15 分钟简单收益"),
    "tail15_vol": ("vol", "比例", "最后 15 分钟成交量占常规时段之比"),
    "first15": ("close", "比例", "09:30 至 09:45 简单收益"),
    "first15_vol": ("vol", "比例", "首 15 分钟成交量占常规时段之比，不含 09:30"),
}


def _install(group, grid):
    one = grid.step == 1
    prefix = grid.prefix
    caution = (
        "按北京时间标签拆列，均为盘后可用，价格不复权。常规统计不含 09:30 和 15:00 后记录，另有说明除外。"
        + (
            "先看 m1_valid，北交所另查 m1_valid_1501 和 m1_valid_1505。"
            if one
            else "先看 m5_valid，北交所另查 m5_valid_1505。"
        )
        + "后续标签不代表成交类型。停牌日可能仍返回零量柱"
    )

    def register(suffix, title, check):
        return group(
            grid.name + suffix,
            ("一分钟" if one else "五分钟") + title,
            grid.name + (" daily" if check else ""),
            process="intraday",
            caution=caution,
        )

    g = register("", "日内统计" if one else "分时", True)
    if one:
        am = register("_am", "上午", False)
        pm = register("_pm", "下午", False)
        post = register("_post", "盘后标签", False)
    else:
        am = pm = post = g
    for i, tick in enumerate(grid.clock):
        target = am if tick <= "1130" else pm if tick <= "1500" else post
        for col, (unit, label) in VALUES.items():
            title = (
                f"{tick[:2]}:{tick[2:]} 标签的 {grid.step} 分钟{label}"
                if i
                else "09:30 开盘单列" + label
            )
            target.add(f"{prefix}{col}_{tick}", col, unit, title, "bar")
    for suffix in grid.checkpoints:
        if not suffix:
            continue
        tick = suffix[1:]
        label = f"含 09:30 至 {tick[:2]}:{tick[2:]} 的全部标签，"
        for term, cols, unit, detail in (
            ("vol_gap", "vol", "比例", "累计量除以日线量减一"),
            ("amount_gap", "amount", "比例", "累计额除以日线额减一"),
            ("close_gap", "close", "比例", "末价除以日收盘价减一"),
            (
                "volume_ok",
                "vol amount",
                "标记",
                "量额与日线差异各不超过 0.1% 或 1 股、10 元",
            ),
            (
                "valid",
                "open high low close vol amount",
                "标记",
                "所有时点完整、价量可用、常规成交量为正、无网格外时点且通过日线量额核对",
            ),
        ):
            g.add(f"{prefix}{term}_{tick}", cols, unit, label + detail, "intraday")
    for key in grid.periods:
        period = {"am": "上午", "pm": "下午"}.get(
            key, f"{key[:2]}:{key[2:]} 截至的半小时"
        )
        for kind, (cols, unit, title) in PERIOD_VALUES.items():
            g.add(f"{prefix}{key}_{kind}", cols, unit, period + title, "window")
    for name, (cols, unit, title) in METRICS.items():
        g.add(
            prefix + name,
            cols,
            unit,
            title.format(n=grid.n, step=grid.step),
            "intraday",
        )


def install(group):
    for grid in GRIDS.values():
        _install(group, grid)
