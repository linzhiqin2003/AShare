"""独立的 BTC 字段域、公式展开和正式择时定义。"""

import ast
from dataclasses import dataclass
from functools import cache, cached_property

import numpy as np

from ashare.data.crypto.timeutil import HOUR
from ashare.factor import Evaluator, Expr, call, field
from ashare.factor.engine import _schedule
from ashare.factor.timing import Factor
from ashare.platform.language import ExpressionError, parse

from .catalog import TEMPLATES, WINDOWS
from .sources import EXTERNAL, good_rows

NATIVE = frozenset(
    (
        "open",
        "high",
        "low",
        "close",
        "volume",
        "quote_volume",
        "taker_buy_quote_volume",
        "mark_close",
        "index_close",
        "last_funding_rate",
        "funding_rate",
    )
)
FIELDS = {k: field(k) for k in sorted(NATIVE | EXTERNAL)}
FIELDS.update(
    returns=field("close") / call("ts_delay", field("close"), periods=1) - 1,
    flow=2 * field("taker_buy_quote_volume") / field("quote_volume") - 1,
    spot_flow=2 * field("spot_taker_buy_quote_volume") / field("spot_quote_volume") - 1,
    mark_premium=field("mark_close") / field("index_close") - 1,
    funding_spread=field("bn_funding_1d") - field("hl_funding_1d"),
)
VERSION = "btc-hourly-v1"


class HourlyPanel:
    """传给通用 Evaluator 的单列小时面板。异常行情不参与滚动计算。"""

    version = VERSION

    def __init__(self, view):
        self.frame = frame = view.hourly()
        self.symbols = (view.symbol,)
        self.dates = frame["available_at"].to_numpy()
        if (
            not len(self.dates)
            or np.any(self.dates % HOUR)
            or np.any(np.diff(self.dates) != HOUR)
        ):
            raise ValueError("需要连续整点小时轴，缺口须保留占位")
        self.good = good_rows(frame)

    def __getitem__(self, name):
        if name not in NATIVE | EXTERNAL or name not in self.frame:
            raise ValueError(f"缺少 BTC 字段 {name}")
        x = self.frame[name].to_numpy()
        return np.where(self.good, x, np.nan)[:, None]


def _execute(view, program, version):
    return view.btc_expression(program, version)


def evaluate_program(view, program, version):
    if version != VERSION:
        raise ValueError("BTC 表达式版本不匹配")
    nodes = []
    for op, inputs, params in program:
        nodes.append(
            Expr(op, tuple(nodes[i] for i in inputs), tuple(map(tuple, params)))
        )
    panel = HourlyPanel(view)
    x = Evaluator().evaluate(nodes[-1], panel)
    return panel.dates, x[:, 0]


@dataclass(frozen=True)
class Candidate:
    name: str
    family: str
    source: str
    expression: Expr

    @cached_property
    def factor(self):
        # 由执行图冻结定义，临时变量、空白、模板名不进入计数。共享子树只编码一次。
        order, _ = _schedule([self.expression])
        refs = {node.digest: i for i, node in enumerate(order)}
        program = [
            (node.op, [refs[a.digest] for a in node.args], node.params)
            for node in order
        ]
        return Factor(
            _execute,
            params={"program": program, "version": VERSION},
            family=self.family,
        )

    def describe(self):
        return dict(
            name=self.name,
            family=self.family,
            source=self.source,
            fields=sorted(self.expression.fields),
            lookback=self.expression.lookback,
            digest=self.expression.digest,
        )


def _check(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and node.func.id in ("rank", "scale", "adv"):
            raise ExpressionError("BTC 单币表达式不支持截面或股票专用算子", node)
    return tree


def expand(source):
    """只展开当前模板。时间窗口以小时为单位。"""
    variants = parse(source, factors={}, field_nodes=FIELDS, rewrite=_check)
    out = []
    for item in variants:
        if not item.expression.fields or item.expression.fields - (NATIVE | EXTERNAL):
            raise ValueError("表达式须依赖 BTC 时序字段")
        out.append(
            Candidate(
                "expr_" + item.expression.digest[:16],
                "custom",
                item.source,
                item.expression,
            )
        )
    return tuple(out)


@cache
def catalog():
    """只登记通用计算公式，不附任何经验权重或预期方向。"""
    rows = []
    for family, group in TEMPLATES.items():
        for key, template in group.items():
            for w in WINDOWS:
                source = template.format(w=w)
                (node,) = expand(source)
                rows.append(Candidate(f"{key}_{w}h", family, source, node.expression))
    return tuple(rows)


def select(*, names=(), families=(), expressions=()):
    """按名称、族或自定义模板取并集，按规范图去重，保留首次出现的描述。"""
    by_name = {row.name: row for row in catalog()}
    unknown = (set(names) - by_name.keys()) | (set(families) - TEMPLATES.keys())
    if unknown:
        raise ValueError(f"未知 BTC 因子或因子族 {sorted(unknown)}")
    rows = [by_name[key] for key in names]
    rows.extend(row for row in by_name.values() if row.family in families)
    rows.extend(item for src in expressions for item in expand(src))
    return unique(rows)


def unique(rows):
    seen = {}
    for row in rows:
        seen.setdefault(row.expression.digest, row)
    if not seen:
        raise ValueError("请至少选择一个 BTC 因子")
    return tuple(seen.values())
