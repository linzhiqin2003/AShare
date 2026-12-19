"""可交易券池、转债专用字段与截面风险暴露。"""

import math
from dataclasses import dataclass
from datetime import date
from functools import cached_property

import numpy as np
import panelops

from ashare.backtest.cb import in_conversion_period
from ashare.factor.windows import IS

from .model import Clause, clause_progress, european_call

BASE = {
    "close": "转债收盘价（元）",
    "open": "转债开盘价（元）",
    "high": "最高价",
    "low": "最低价",
    "volume": "成交张数",
    "amount": "成交额（元）",
    "previous_close": "前收盘价",
    "conversion_price": "当时可知的转股价",
    "conversion_value": "转股价值（元）",
    "conversion_premium": "转股溢价率",
    "double_low": "双低值",
    "remaining_size": "剩余面值（元）",
    "days_to_maturity": "剩余自然日",
    "coupon_rate": "年票面利率",
    "stock_close": "正股未复权收盘价",
}
FIELDS = BASE | {
    "stock_return": "正股复权日收益率",
    "stock_volatility": "正股年化历史波动率",
    "stock_amount": "正股成交额（元）",
    "stock_cap": "正股总市值（元）",
    "bond_floor": "数据源纯债估值（参考）",
    "bond_premium": "相对纯债估值的溢价率",
    "credit_spread": "按当前票息和纯债估值近似的信用利差",
    "option_value": "欧式转股权估值",
    "option_delta": "欧式转股权对转股价值的敏感度",
    "model_value": "纯债估值加欧式转股权",
    "model_gap": "模型价值相对收盘价的偏离",
    "call_progress": "强赎价格条件进度",
    "reset_progress": "下修价格条件进度",
    "put_progress": "回售价格条件进度",
    "convertible": "是否处于转股期",
}
EXPOSURES = {
    "equity": "股性（转股价值对数）",
    "debt": "债性（纯债价值 / 价格）",
    "size": "剩余规模对数",
    "term": "剩余期限",
    "credit": "信用利差代理",
}
STOCK = {"stock_amount": "amount", "stock_cap": "total_market_cap"}
OPTION = {"option_value", "option_delta", "model_value", "model_gap"}


@dataclass(frozen=True)
class CBConfig:
    """仅用于样本内探索。金额为元，费率和收益均用小数。"""

    start: str = "20200102"
    end: str = "20241231"
    horizons: tuple[int, ...] = (1, 5, 10, 20)
    groups: int = 5
    rebalance: str = "week"
    neutralize: tuple[str, ...] = ()
    min_amount: float = 1e6
    min_size: float = 1e8
    min_days: int = 30
    conversion_only: bool = False
    include_eb: bool = False
    max_carry: int = 5
    capital: float = 1e7
    commission: float = 1e-4
    slippage: float = 5e-4
    tax: float = 0.2
    rate: float = 0.02
    dividend: float = 0.0
    vol_window: int = 20
    volatility: float | None = None
    clauses: tuple[Clause, ...] = ()

    def __post_init__(self):
        for name in ("start", "end"):
            s = getattr(self, name)
            if not isinstance(s, str) or len(s) not in (8, 10) or "W" in s:
                raise ValueError("日期应为 YYYYMMDD 或 YYYY-MM-DD")
            object.__setattr__(self, name, date.fromisoformat(s).strftime("%Y%m%d"))
        if not IS[0] <= self.start <= self.end < IS[1]:
            raise ValueError("转债探索限样本内 2016–2024 年，起始日期不能晚于结束日期")
        if self.rebalance not in ("day", "week", "month"):
            raise ValueError("调仓周期须为 day、week 或 month")
        for name, low, high in (
            ("groups", 2, 10),
            ("max_carry", 0, 60),
            ("min_days", 0, 3650),
            ("vol_window", 2, 252),
        ):
            x = getattr(self, name)
            if type(x) is not int or not low <= x <= high:
                raise ValueError(f"{name} 应为 {low}–{high} 的整数")
        for key in ("horizons", "neutralize", "clauses"):
            items = getattr(self, key)
            if not isinstance(items, (tuple, list)):
                raise ValueError(f"{key} 须为数组")
            object.__setattr__(self, key, tuple(items))
        if not 1 <= len(self.horizons) <= 8 or any(
            type(x) is not int or not 1 <= x <= 252 for x in self.horizons
        ):
            raise ValueError("请给出 1–8 个持有期，每个为 1–252 个交易日")
        if any(not isinstance(k, str) or k not in EXPOSURES for k in self.neutralize):
            raise ValueError("中性化仅支持 " + ", ".join(EXPOSURES))
        if any(not isinstance(c, Clause) for c in self.clauses):
            raise ValueError("逐券条款须为 Clause")
        for key in ("horizons", "neutralize", "clauses"):
            items = getattr(self, key)
            if len(set(items)) != len(items):
                raise ValueError(f"{key} 须为不重复的序列")
        if type(self.include_eb) is not bool or type(self.conversion_only) is not bool:
            raise ValueError("券池开关须为布尔值")
        for name in (
            "capital",
            "commission",
            "slippage",
            "tax",
            "min_amount",
            "min_size",
            "rate",
            "dividend",
            "volatility",
        ):
            x = getattr(self, name)
            if x is None and name == "volatility":
                continue
            if (
                type(x) not in (float, int)
                or not math.isfinite(x)
                or (x < 0 and name != "rate")
            ):
                raise ValueError(f"{name} 数值无效")
        if (
            not self.capital
            or max(self.commission, self.slippage) >= 1
            or self.tax > 1
            or abs(self.rate) > 1
            or self.dividend > 1
        ):
            raise ValueError("本金须为正，费率和利率用小数表示")


def align_stock(panel, bond_stocks, stock_panel, values):
    """按日期和正股代码投影，支持一股多债。缺交易日或代码时不前填。"""
    if len(bond_stocks) != len(panel.symbols) or np.shape(values) != stock_panel.shape:
        raise ValueError("正股信号、代码与面板形状不匹配")
    result = np.full(panel.shape, np.nan)
    _, dst, src = np.intersect1d(panel.dates, stock_panel.dates, return_indices=True)
    ix = {s: i for i, s in enumerate(stock_panel.symbols)}
    cols = [j for j, s in enumerate(bond_stocks) if s in ix]
    result[np.ix_(dst, cols)] = values[np.ix_(src, [ix[bond_stocks[j]] for j in cols])]
    return result


class CBInputs:
    """字段按需派生。只有需要正股收益、规模或成交额时才依赖股票面板。"""

    def __init__(self, funds, config, stocks=None):
        self.config = config
        self.stocks = stocks
        self.funds = funds
        self.p = funds.panel(
            "cb",
            [*BASE, "is_listed", "has_quote", "call_announced", "source_bond_value"],
            start=config.start,
            end=config.end,
        )
        self.dates, self.symbols, self.version = (
            self.p.dates,
            self.p.symbols,
            self.p.version,
        )
        if len(self.dates) < 3:
            raise ValueError("样本区间至少需要三个交易日")
        info = {
            s["symbol"]: s
            for s in funds.securities("cb").collect().iter_rows(named=True)
        }
        self.underlyings = [info.get(s, {}).get("stock_symbol") for s in self.symbols]
        p = self.p
        self.pool = (
            p["is_listed"]
            & p["has_quote"]
            & ~p["call_announced"]
            & (p["close"] > 0)
            & np.isfinite(p["close"])
            & (p["amount"] >= config.min_amount)
            & np.isfinite(p["amount"])
            & (p["remaining_size"] >= config.min_size)
            & np.isfinite(p["remaining_size"])
            & (p["days_to_maturity"] > config.min_days)
            & (p["conversion_value"] > 0)
            & np.isfinite(p["conversion_premium"])
        )
        if not config.include_eb:
            self.pool &= np.array(
                [info.get(s, {}).get("kind") == "CB" for s in self.symbols]
            )[None, :]
        if config.conversion_only:
            self.pool &= self.converting
        self.pool = np.ascontiguousarray(self.pool)
        self.derived = {}

    @cached_property
    def converting(self):
        return in_conversion_period(
            self.funds, self.dates, self.symbols, is_listed=self.p["is_listed"]
        )

    def __getitem__(self, key):
        if key in BASE:
            return self.p[key]
        if key not in self.derived:
            with np.errstate(divide="ignore", invalid="ignore"):
                self.derived[key] = self._derive(key)
        return self.derived[key]

    def _stock(self, key):
        if self.stocks is None:
            raise ValueError(f"{key} 需要正股面板")
        fields = [STOCK[key]] if key in STOCK else ["close", "adj_factor"]
        p = self.stocks.panel(fields, start=str(self.dates[0]), end=str(self.dates[-1]))

        def mapped(name):
            return align_stock(self.p, self.underlyings, p, p[name])

        if key in STOCK:
            return mapped(STOCK[key])
        price = mapped("close") * mapped("adj_factor")
        ret = np.full(price.shape, np.nan)
        ret[1:] = np.where(
            (price[1:] > 0) & (price[:-1] > 0), price[1:] / price[:-1] - 1, np.nan
        )
        return ret

    def _derive(self, key):
        c = self.config
        if key == "convertible":
            return self.converting
        if key in STOCK or key == "stock_return":
            return self._stock(key)
        if key == "stock_volatility":
            return panelops.ts_std(
                np.log1p(self["stock_return"]), c.vol_window
            ) * np.sqrt(252)
        if key == "bond_floor":
            raw = self.p["source_bond_value"]
            return np.where((raw > 0) & np.isfinite(raw), raw, np.nan)
        if key == "bond_premium":
            return self["close"] / self["bond_floor"] - 1
        if key == "credit_spread":
            floor = self["bond_floor"]
            t = self["days_to_maturity"] / 365
            return np.where(
                t > 0,
                (100 * self["coupon_rate"] + (100 - floor) / t) / ((100 + floor) / 2)
                - c.rate,
                np.nan,
            )
        if key in ("option_value", "option_delta"):
            vol = c.volatility if c.volatility is not None else self["stock_volatility"]
            price, delta = european_call(
                self["conversion_value"],
                100,
                self["days_to_maturity"] / 365,
                vol,
                rate=c.rate,
                dividend=c.dividend,
            )
            self.derived.update(option_value=price, option_delta=delta)
            return self.derived[key]
        if key == "model_value":
            return self["option_value"] + self["bond_floor"]
        if key == "model_gap":
            return self["model_value"] / self["close"] - 1
        if key in ("call_progress", "reset_progress", "put_progress"):
            return clause_progress(
                self.p, key.split("_")[0], self.converting, c.clauses
            )
        raise KeyError(key)

    def exposures(self):
        with np.errstate(invalid="ignore", divide="ignore"):
            choices = {
                "equity": lambda: np.log(self["conversion_value"] / 100),
                "debt": lambda: self["bond_floor"] / self["close"],
                "size": lambda: np.log(self["remaining_size"]),
                "term": lambda: self["days_to_maturity"] / 365,
                "credit": lambda: self["credit_spread"],
            }
            return [
                np.ascontiguousarray(choices[k](), dtype=float)
                for k in self.config.neutralize
            ]
