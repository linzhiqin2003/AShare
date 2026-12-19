"""扩展个股字段的静态登记簿。字段在无原始库时也可用于检索、表达式解析和下载。"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .catalog import DATASETS, FIELDS
from .equity_sources import FEEDS, LOCAL_DOCS

# 原库与扩展源共用同一套血缘表达方式。源单位和最终单位必须同时保留。
CONVERSION = {
    "万份": ("份", 1e4),
    "手(基金)": ("份", 100.0),
    "万张": ("张", 1e4),
    "手(债券)": ("张", 10.0),
    "%": ("比例", 0.01),
    "百分点": ("比例", 0.01),
    "千元": ("元", 1000.0),
    "万元": ("元", 1e4),
    "亿元": ("元", 1e8),
    "手": ("股", 100.0),
    "万股": ("股", 1e4),
    "亿股": ("股", 1e8),
    "手(A股)": ("股", 100.0),
    "万元/股": ("元/股", 1e4),
}
UNITS = frozenset(
    "元 股 元/股 比例 倍 次 天 标记 家 户 人 名次 分钟 点 原刻度 行业编码 港元/股 年 级 张 元/张 万张 份 元/份 只".split()
)


@dataclass(frozen=True)
class Feature:
    name: str
    group: str
    source: str
    columns: tuple[str, ...]
    op: str
    source_unit: str
    unit: str
    scale: float
    label: str
    caution: str = ""
    vendor: str = ""


@dataclass
class Section:
    key: str
    title: str
    sources: tuple[str, ...]
    process: str = "direct"
    lag: int = 0
    event: bool = False
    timing: str = ""
    caution: str = ""
    items: dict[str, Feature] = field(default_factory=dict)

    def add(
        self,
        name,
        columns,
        unit,
        label,
        op="direct",
        *,
        source=None,
        caution="",
        vendor="",
        out_unit=None,
        scale=None,
    ):
        source = source or self.sources[0]
        if (
            source not in self.sources
            or name in self.items
            or not re.fullmatch("[a-z][a-z0-9_]*", name)
        ):
            raise ValueError(f"无效字段或来源 {name} {source}")
        cols = tuple(columns.split())
        if not cols:
            raise ValueError("扩展字段必须指明来源")
        declared = (
            FEEDS[source].columns if source in FEEDS else DATASETS[source].columns
        )
        missing = set(cols) - set(declared.split(","))
        if missing:
            raise ValueError(f"{source} 不含 {missing}")
        converted, multiplier = CONVERSION.get(unit, (unit, 1.0))
        final = out_unit or converted
        if final not in UNITS:
            raise ValueError(f"{name} 单位未登记 {final}")
        self.items[name] = Feature(
            name,
            self.key,
            source,
            cols,
            op,
            unit,
            final,
            multiplier if scale is None else scale,
            self.title + " · " + label,
            caution,
            vendor,
        )

    def fields(self, prefix, rows, **options):
        """元组依次为字段后缀、原列、源单位、含义、转换名及可选警示。"""
        for suffix, col, unit, label, *extra in rows:
            self.add(
                prefix + suffix,
                col,
                unit,
                label,
                *(extra[:1]),
                caution=extra[1] if len(extra) > 1 else "",
                **options,
            )

    @property
    def known_at(self):
        if self.timing:
            return self.timing
        if self.event:
            return "披露后首个交易日，仅事件日"
        return "归属日后首个交易日，不续填" if self.lag else "交易日盘后，不续填"


def _directory():
    from .equity_day_terms import install as day
    from .equity_event_terms import install as event
    from .equity_factor_terms import install as vendor
    from .equity_group_terms import install as industry
    from .equity_minute_terms import install as intraday
    from .moneyflow import FLOW_HELP
    from .pit_fields import ALL_PIT

    groups = {}

    def group(
        key,
        title,
        sources=None,
        *,
        process=None,
        lag=0,
        event=False,
        timing="",
        caution="",
    ):
        if key in groups or not re.fullmatch("[a-z][a-z0-9_]*", key):
            raise ValueError(f"扩展组重名或非法 {key}")
        sources = tuple((sources or key).split())
        if set(sources) - FEEDS.keys() - LOCAL_DOCS.keys():
            raise ValueError(f"未声明来源 {sources}")
        if process is None:
            process = "event" if event else "direct"
        if event and (not lag or process == "direct"):
            raise ValueError("披露事件必须走事件日期规则并隔日使用")
        spec = Section(key, title, sources, process, lag, event, timing, caution)
        groups[key] = spec
        return spec

    for register in (day, event, industry, vendor, intraday):
        register(group)
    fields = {}
    for s in groups.values():
        prior = (
            fields.keys() | FIELDS.keys() | ALL_PIT.keys() | FLOW_HELP.keys()
        ) & s.items.keys()
        if prior or not s.items:
            raise ValueError(f"重复字段或空组 {s.key} {prior}")
        fields.update(s.items)
    return groups, fields


GROUPS, EQUITY_FIELDS = _directory()
EQUITY_HELP = {k: (v.unit, v.label) for k, v in EQUITY_FIELDS.items()}


def describe(name):
    """维护来源与合成路径。覆盖率另由相同发布版本的质量表提供。"""
    f = EQUITY_FIELDS[name]
    g = GROUPS[f.group]
    base = FEEDS.get(f.source)
    doc = base.doc if base else LOCAL_DOCS[f.source]
    return dict(
        name=name,
        unit=f.unit,
        dtype="float64",
        description=f.label,
        known_at=g.known_at,
        policy="disclosed",
        policies=("disclosed", "observed"),
        source="Tushare Pro",
        historical_revisions=True,
        coverage=None,
        table=base.api if base else f.source,
        archive=f.source,
        column=f.vendor or " + ".join(f.columns),
        scale=None if f.source_unit == "元或亿元" else f.scale,
        source_unit=f.source_unit,
        period_basis="事件日" if g.event else "交易日",
        mode=f.op,
        group=f.group,
        inputs=g.sources,
        lag_sessions=g.lag,
        caution="；".join(filter(None, (g.caution, f.caution))),
        reference=f"https://tushare.pro/document/2?doc_id={doc}",
    )
