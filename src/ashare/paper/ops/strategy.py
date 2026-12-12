"""策略定义文件与「信号 → 目标持仓」。

账户目录里的 ``strategy.json``（版本 1）::

    {
      "version": 1,
      "name": "低波动 30",                 # 展示名，可含中文和空格
      "source": "rank(-ts_std(ret, 20))",   # 平台表达式，只允许一个候选
      "settings": {...},                    # 回测页设置，经 backtest.settings.normalize 规范化
      "initial_cash": 10000000.0,           # 元；缺省为 settings.capital × 1 万
      "enabled": true,
      "created_at": "2026-11-14T10:00:00+08:00",
      "origin": {"kind": "expression"}      # 或 {"kind": "backtest", "id": "…", "data_version": "…"}
    }

选股与回测页逐位同一套函数：信号用 ``ashare.factor.Evaluator`` 在整张面板上求值（与回测页
``evaluate_signal`` 相同的因果算子，只是不在验证期末截断——模拟盘本来就是向前跑的），股票池
用回测页的 ``universe_mask``，``ashare.portfolio.top_equal`` 取前 N 只等权，再经
``ashare.portfolio.to_targets`` 规整（回测页 ``build_targets`` 的同一条路径）。

自定义策略经 module:func 调用，参数为面板、信号日和参数字典。
信号日收盘后得到的目标在下一个开市日成交（回测的
``execution_targets(lag=1)``；最后一个信号日在面板里没有下一行，用交易日历的下一开市日）。
"""

from __future__ import annotations

import importlib
import inspect
import json
import math
import re
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path

import numpy as np

from ashare.platform.backtest import settings as contract

PLUGIN_FIELDS = ("broker", "broker_options", "feed", "feed_options", "hooks", "risk")


def _options(options):
    if isinstance(options, list):
        for value in options:
            _options(value)
    elif isinstance(options, dict):
        for key, value in options.items():
            if not isinstance(key, str) or re.search(
                r"token|password|passwd|secret|api[_-]?key|private[_-]?key|authorization",
                key,
                re.I,
            ):
                raise ValueError("插件选项须用字符串键，凭据只能从环境变量读取")
            _options(value)


NAME = re.compile(r"\w[\w.-]{0,63}")
VERSION = 1
UNTIL = "14:56:50"
# 回测的「开盘成交」对应参加开盘集合竞价（运行器在 9:15–9:25 用昨收参考价下单，9:25 撮合，
# 没成交的部分连续竞价里继续对齐）；「收盘成交」对应 14:50 起在连续竞价末段对齐。运行器不在
# 收盘集合竞价里下单。
AT = {"open": "09:15:00", "close": "14:50:00"}


@dataclass(frozen=True)
class Strategy:
    name: str
    source: str
    settings: dict
    initial_cash: float
    enabled: bool
    created_at: str
    origin: dict

    callable: str | None = None
    params: dict = field(default_factory=dict)
    fields: list[str] = field(default_factory=list)
    allow_empty: bool = False

    broker: str | None = None
    broker_options: dict = field(default_factory=dict)
    feed: str | None = None
    feed_options: dict = field(default_factory=dict)
    hooks: list[str] = field(default_factory=list)
    risk: dict = field(default_factory=dict)

    def __post_init__(self):
        from ashare.broker.plugins import valid_name
        from ashare.broker.risk import RiskConfig

        if any(v is not None and not valid_name(v) for v in (self.broker, self.feed)):
            raise ValueError("券商和行情插件名须为标识符")
        if (
            not isinstance(self.hooks, list)
            or not all(map(valid_name, self.hooks))
            or len(set(self.hooks)) != len(self.hooks)
        ):
            raise ValueError("hooks 须为无重复的插件名列表")
        for options in (self.broker_options, self.feed_options, self.risk):
            if not isinstance(options, dict):
                raise ValueError("插件选项与风控配置须为对象")
            _options(options)
            try:
                json.dumps(options, allow_nan=False)
            except (ValueError, TypeError):
                raise ValueError("插件配置须可序列化为 JSON") from None
        try:
            RiskConfig(**self.risk)
        except TypeError:
            raise ValueError("风控配置项无效") from None
        if self.callable is None:
            if (
                self.origin.get("kind") == "callable"
                or self.params
                or self.fields
                or self.allow_empty
            ):
                raise ValueError("自定义策略缺少 callable")
            return
        if self.origin.get("kind") != "callable":
            raise ValueError("自定义策略来源须为 callable")
        if (
            not isinstance(self.params, dict)
            or not isinstance(self.fields, list)
            or not all(isinstance(f, str) and f.isidentifier() for f in self.fields)
            or type(self.allow_empty) is not bool
        ):
            raise ValueError("自定义策略参数、字段或空仓设置格式错误")

    def to_dict(self) -> dict:
        return dict(
            version=VERSION,
            name=self.name,
            source=self.source,
            settings=self.settings,
            initial_cash=self.initial_cash,
            enabled=self.enabled,
            created_at=self.created_at,
            origin=self.origin,
            **{key: getattr(self, key) for key in PLUGIN_FIELDS if getattr(self, key)},
            **(
                dict(
                    callable=self.callable,
                    params=self.params,
                    fields=self.fields,
                    allow_empty=self.allow_empty,
                )
                if self.callable is not None
                else {}
            ),
        )

    @classmethod
    def from_dict(cls, raw: dict) -> Strategy:
        if not isinstance(raw, dict) or raw.get("version") != VERSION:
            raise ValueError("策略定义版本不受支持")
        known = {
            *PLUGIN_FIELDS,
            "version",
            "name",
            "source",
            "settings",
            "initial_cash",
            "enabled",
            "created_at",
            "origin",
            "callable",
            "params",
            "fields",
            "allow_empty",
        }
        if set(raw) - known:
            raise ValueError("策略定义含不认识的项目")
        cash = raw["initial_cash"]
        if isinstance(cash, bool) or not isinstance(cash, (int, float)) or cash <= 0:
            raise ValueError("初始资金须为正数")
        if not isinstance(raw.get("enabled"), bool):
            raise ValueError("启用标记须为布尔值")
        return cls(
            name=str(raw["name"]),
            source=str(raw.get("source", "") if "callable" in raw else raw["source"]),
            callable=raw.get("callable"),
            params=raw.get("params", {}),
            fields=raw.get("fields", []),
            allow_empty=raw.get("allow_empty", False),
            settings=contract.normalize(raw["settings"]),
            initial_cash=float(cash),
            enabled=raw["enabled"],
            created_at=str(raw["created_at"]),
            origin=dict(raw["origin"]),
            **{key: raw[key] for key in PLUGIN_FIELDS if key in raw},
        )

    def expression(self):
        variants = parse_source(self.source)
        return variants[0].expression

    @property
    def execution(self) -> dict:
        return dict(
            at=AT[self.settings["trade_at"]],
            until=UNTIL,
            rebalance_seconds=30,
            protection_ticks=2,
        )


def resolve_callable(spec):
    """只解析已安装模块的顶层函数，不求值表达式或文件路径。"""
    if not isinstance(spec, str) or not re.fullmatch(
        r"(?:[A-Za-z_]\w*\.)*[A-Za-z_]\w*:[A-Za-z_]\w*", spec
    ):
        raise ValueError("callable 须为 module.path:func_name")
    module, name = spec.split(":")
    try:
        fn = getattr(importlib.import_module(module), name)
        if not callable(fn):
            raise TypeError
        inspect.signature(fn).bind(None, None, {})
    except (ImportError, AttributeError, TypeError, ValueError) as error:
        raise ValueError(f"策略函数无法导入或不接受三个参数：{spec}") from error
    return fn


def callable_weights(strategy, panel, day, fn):
    panel.ensure(strategy.fields)
    weights = fn(panel, day, strategy.params)
    if not isinstance(weights, dict) or (
        not strategy.allow_empty and not any(weights.values())
    ):
        raise ValueError("自定义策略须返回非空目标权重")
    if weights.keys() - set(panel.symbols):
        raise ValueError("目标含面板外证券")
    if any(
        isinstance(w, bool)
        or not isinstance(w, (float, int, np.integer, np.floating))
        or not math.isfinite(w)
        or w < 0
        for w in weights.values()
    ):
        raise ValueError("目标权重须为非负有限数")
    total = math.fsum(weights.values())
    if total > 1 + 1e-9:
        raise ValueError("目标权重合计超过 1")
    out = {s: float(w) for s, w in weights.items()}
    decimal_total = sum((Decimal(str(v)) for v in out.values()), Decimal(0))
    if decimal_total > 1:
        # 合约允许 1e-9 的误差。一次扣除超额，runner_safe 仅需处理末位舍入。
        largest = max(out, key=out.__getitem__)
        out[largest] = float(Decimal(str(out[largest])) - (decimal_total - 1))
    return out


def parse_source(source: str):
    """平台表达式语言（与研究台、回测页同一个解释器）；只接受一个候选。"""
    from ashare.platform.language import parse

    if not isinstance(source, str) or not source.strip() or len(source) > 16000:
        raise ValueError("表达式不能为空或过长")
    variants = parse(source)
    if len(variants) != 1:
        raise ValueError("模拟账户只跑一个表达式，请去掉候选列表")
    return variants


def load(directory: Path) -> Strategy:
    return Strategy.from_dict(json.loads((directory / "strategy.json").read_bytes()))


class LivePanel:
    """整张最新面板（不截断）的只读字段缓存；字段处理与平台 ``PanelCache`` 相同。"""

    def __init__(self, root):
        import ashare.data

        self.data = ashare.data.open(root)
        meta = self.data.panel([])
        self.dates = np.asarray(meta.dates)
        self.symbols = meta.symbols
        self.version = str(meta.version)
        self.arrays: dict[str, np.ndarray] = {}

    @property
    def shape(self):
        return len(self.dates), len(self.symbols)

    def ensure(self, fields) -> None:
        wanted = set(fields) - self.arrays.keys()
        raw = wanted - {"industry_l1", "benchmark_open", "benchmark_close"}
        if "industry_l1" in wanted:
            raw.add("industry")
        if raw:
            panel = self.data.panel(sorted(raw))
            self.arrays.update({name: panel[name] for name in raw})
        if "industry_l1" in wanted:
            a = self.arrays["industry"].astype(np.int64)
            self.arrays["industry_l1"] = np.where(a > 0, a, -1)
        benchmark = wanted & {"benchmark_open", "benchmark_close"}
        if benchmark:
            import polars as pl

            frame = self.data.table("index_daily", symbols=["000300.SH"]).collect()
            for name in benchmark:
                lookup = dict(
                    frame.select("date", pl.col(name.removeprefix("benchmark_"))).rows()
                )
                self.arrays[name] = np.array(
                    [lookup.get(d, np.nan) for d in self.dates]
                )
        for value in self.arrays.values():
            value.flags.writeable = False

    def __getitem__(self, name):
        return self.arrays[name]


class _Row:
    """面板的一行（保持二维），给只按行计算的股票池函数用。"""

    def __init__(self, panel, row):
        self.panel, self.row = panel, row
        self.dates = np.asarray(panel.dates)[row : row + 1]
        self.symbols = panel.symbols

    def __getitem__(self, name):
        return np.asarray(self.panel[name])[self.row : self.row + 1]


def pool_fields(universe: str) -> set[str]:
    from ashare.factor.groupbt.api import UNIVERSES
    from ashare.platform.backtest.engine import INDEX_POOLS

    if universe in INDEX_POOLS:
        return {"is_listed", INDEX_POOLS[universe]}
    return {"is_listed", *UNIVERSES[universe]}


def pool_row(panel, universe: str, row: int) -> np.ndarray:
    """回测页 ``universe_mask`` 在第 ``row`` 行的结果（它只按行计算，传一行即可）。"""
    from ashare.platform.backtest.engine import universe_mask

    return np.asarray(universe_mask(_Row(panel, row), universe))[0]


def signal_alpha(panel, expression) -> np.ndarray:
    from ashare.factor import Evaluator

    panel.ensure(set(expression.fields))
    return Evaluator().evaluate(expression, panel)


def target_weights(alpha_row, pool, top_n: int, symbols) -> dict[str, float]:
    """前 N 只等权 → ``to_targets`` 规整后的权重（证券 → 权重，按面板列序）。"""
    from ashare.portfolio import to_targets, top_equal

    w = top_equal(np.asarray(alpha_row), top_n, eligible=pool)
    columns = np.flatnonzero(w).astype(np.int64)
    sparse = to_targets(np.array([0], dtype=np.int64), w[columns][None, :], columns)
    cols = np.asarray(sparse.cols)
    weights = np.asarray(sparse.weights, dtype=np.float64)
    return {str(symbols[int(c)]): float(x) for c, x in zip(cols, weights, strict=True)}


def runner_safe(weights: dict[str, float]) -> tuple[dict[str, float], int]:
    """运行器按十进制（``Decimal(str(w))``）检查权重和不超过 1。1/N 的最短十进制表示偶尔
    合计多出末位（如 N=11），这时把最大的权重向下挪一个浮点末位，直到合计不超过 1。返回挪动次数。"""
    out = dict(weights)
    moved = 0
    while sum((Decimal(str(v)) for v in out.values()), Decimal(0)) > 1:
        key = max(out, key=lambda k: (out[k], k))
        out[key] = float(np.nextafter(out[key], 0.0))
        moved += 1
        if moved > 64:
            raise ValueError("目标权重无法规整到合计不超过 1")
    return out, moved
