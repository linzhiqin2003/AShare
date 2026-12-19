"""按可见时间回放财务报表。外部查询走 Data.pit 和 Data.pit_events。"""

import math
from collections import defaultdict
from datetime import date
from functools import lru_cache
from itertools import groupby

import numpy as np
import polars as pl

from ..catalog import FINANCIAL, REPORT_TYPES, STATEMENTS, SYMBOL_ALIASES
from ..equity_sources import FEEDS, REPORT_STREAMS
from ..pit_fields import ALL_SPECS, GROWTH, RATIOS, PITField
from ..research_archive import check_policy

NAN = float("nan")
QUARTER = {331: 0, 630: 1, 930: 2, 1231: 3}
ALIASES = {s["old"]: s["new"] for s in SYMBOL_ALIASES}


@lru_cache(maxsize=20000)
def _ordinal(day):
    return date.fromisoformat(str(day)).toordinal()


def _clean_day(name):
    value = pl.col(name).cast(pl.String)
    parsed = value.str.strptime(pl.Date, "%Y%m%d", strict=False).dt.strftime("%Y%m%d")
    return pl.when(value == parsed).then(parsed).alias(name)


def pit_columns(archive, source, *, wide=False, family="consolidated"):
    """只检查已固定的 Parquet 物理类型；分区含数值列不代表该期实际填报。"""
    if source not in FINANCIAL:
        raise ValueError(f"未知财务表 {source!r}，可用表 {sorted(FINANCIAL)}")
    stream = PITField(source, "field", wide=wide, family=family).stream[0]
    _, kinds = _report_kinds(stream)
    periods = defaultdict(set)
    incompatible = set()
    registered = defaultdict(list)
    for name, field in ALL_SPECS.items():
        if field.stream[0] == stream:
            registered[field.column].append(name)
    for suffix in kinds.values():
        key = stream + suffix
        for period, revisions in archive.versions(key).items():
            for rev in revisions:
                if not rev.rows:
                    continue
                for col, dtype in pl.read_parquet_schema(rev.path).items():
                    if dtype.is_numeric() or (
                        wide and dtype == pl.Null and col in registered
                    ):
                        periods[col].add(period)
                    elif dtype != pl.Null:
                        incompatible.add(col)
    rows = []
    for col in sorted(periods.keys() - incompatible):
        try:
            PITField(source, col)
        except ValueError:
            continue
        parts = periods[col]
        rows.append((col, len(parts), min(parts), max(parts), sorted(registered[col])))
    return pl.DataFrame(
        rows,
        schema=dict(
            column=pl.String,
            periods=pl.Int32,
            first_period=pl.String,
            last_period=pl.String,
            registered=pl.List(pl.String),
        ),
        orient="row",
    )


def _report_kinds(key):
    if key in REPORT_STREAMS:
        return REPORT_STREAMS[key]
    source = key.removesuffix("_wide")
    return source, REPORT_TYPES if source in STATEMENTS else {"1": ""}


def _observation_rows(archive, stream, cols, policy, end, symbols, *, earliest=None):
    """按分区合并规范化的快照。不按 update_flag 丢弃历史版本。"""
    check_policy(policy)
    key, company_type = stream
    source, kinds = _report_kinds(key)
    universal = company_type == "all"
    frames = []
    present = False
    for kind, suffix in kinds.items():
        for part, versions in archive.versions(key + suffix).items():
            present = True
            if source != "forecast" and (part > end or earliest and part < earliest):
                continue
            for ix, rev in enumerate(versions):
                # 只允许分区最早的历史快照按披露回填。后补的旧值不能重写已经回放过的历史。
                observed = policy == "observed" or ix > 0
                if not rev.rows or observed and (not rev.day or rev.day >= end):
                    continue
                frame = pl.scan_parquet(rev.path)
                schema = frame.collect_schema()
                required = {"ts_code", "end_date", "ann_date"}
                if source in STATEMENTS:
                    required.update(("comp_type", "report_type"))
                if not required.issubset(schema):
                    raise ValueError(f"{source}/{part} 缺少报表标识")
                if source in STATEMENTS:
                    frame = frame.filter(pl.col("report_type").cast(pl.String) == kind)
                fields = []
                for col in cols:
                    if col in schema:
                        if not schema[col].is_numeric() and schema[col] != pl.Null:
                            raise ValueError(f"财务字段 {source}.{col} 必须为数值列")
                        fields.append(pl.col(col).cast(pl.Float64).fill_nan(None))
                frames.append(
                    frame.select(
                        pl.col("ts_code").cast(pl.String).alias("symbol"),
                        pl.col("end_date").cast(pl.String).alias("period_end"),
                        pl.col("ann_date").cast(pl.String).alias("ann"),
                        (
                            pl.col("f_ann_date").cast(pl.String)
                            if "f_ann_date" in schema
                            else pl.lit(None, dtype=pl.String)
                        ).alias("actual"),
                        (
                            pl.col("comp_type").cast(pl.String)
                            if source in STATEMENTS
                            else pl.lit(None, dtype=pl.String)
                        ).alias("company_type"),
                        pl.lit(kind).alias("kind"),
                        pl.lit(ix).alias("revision"),
                        pl.lit(
                            rev.seen.isoformat() if rev.seen else None, dtype=pl.String
                        ).alias("observed_at"),
                        pl.lit(rev.day if observed else None, dtype=pl.String).alias(
                            "barrier"
                        ),
                        *fields,
                    )
                )
    if not present:
        command = "sync-research" if key == source else "sync-equity"
        raise FileNotFoundError(
            f"缺少 {key}，请先运行 ashare data {command} --datasets {key}"
        )
    if not frames:
        return None
    raw = pl.concat(frames, how="diagonal_relaxed")
    missing = set(cols) - set(raw.collect_schema())
    if missing:
        # 历史模式会更名、增删科目。只查询其他分区的物理类型，不读取区间外的数值。
        if key in FEEDS:
            unknown = missing - set(FEEDS[key].columns.split(","))
        else:
            unknown = missing - set(pit_columns(archive, source)["column"])
        if unknown:
            raise KeyError(f"财报 {source} 缺少列 {sorted(unknown)}")
        raw = raw.with_columns(
            pl.lit(None, dtype=pl.Float64).alias(col) for col in sorted(missing)
        )
    raw = raw.with_columns(
        pl.col("symbol").alias("_source_symbol"),
        pl.col("symbol").replace(ALIASES | getattr(archive, "bse_aliases", {})),
    )
    if symbols is not None:
        raw = raw.filter(pl.col("symbol").is_in(list(symbols)))
    # 空白是缺失，非法非空日期有提前可见风险，整行排除。
    raw = (
        raw.with_columns(
            _clean_day("ann").alias("ann_date"),
            _clean_day("actual").alias("f_ann_date"),
            _clean_day("period_end"),
            (
                pl.col("company_type").str.contains(r"^[1-9][0-9]*$").fill_null(False)
                if universal
                else (pl.col("company_type") == company_type).fill_null(False)
                if company_type is not None
                else pl.lit(True)
            ).alias("applicable"),
        )
        .filter(
            (
                pl.col("ann").fill_null("").str.strip_chars().eq("")
                | pl.col("ann_date").is_not_null()
            )
            & (
                pl.col("actual").fill_null("").str.strip_chars().eq("")
                | pl.col("f_ann_date").is_not_null()
            )
        )
        .with_columns(pl.max_horizontal("ann_date", "f_ann_date").alias("disclosed_on"))
    )
    raw = raw.with_columns(
        pl.max_horizontal("disclosed_on", "barrier").alias("visible_after")
    ).filter(
        pl.col("symbol").is_not_null()
        & pl.col("period_end").str.slice(4).is_in(["0331", "0630", "0930", "1231"])
        & pl.col("disclosed_on").is_not_null()
        & (pl.col("visible_after") < end)
    )
    if source != "forecast":
        raw = raw.filter(pl.col("disclosed_on") >= pl.col("period_end"))
    return raw


OBSERVATION_KEYS = (
    "symbol",
    "visible_after",
    "period_end",
    "disclosed_on",
    "kind",
    "revision",
    "observed_at",
)


def _applicable(stream):
    applicable = pl.col("applicable").all()
    if stream[1] == "all":
        applicable = applicable & (
            pl.col("company_type").min() == pl.col("company_type").max()
        )
    return applicable


def _observations(
    archive, stream, cols, policy, end, symbols, *, audit=False, earliest=None
):
    raw = _observation_rows(
        archive, stream, cols, policy, end, symbols, earliest=earliest
    )
    if raw is None:
        return None
    # 不适用新报表仍产生空值事件，阻止沿用改制前旧报表。相同披露日逐科目判冲突。
    keys = OBSERVATION_KEYS
    universal = stream[1] == "all"
    applicable = _applicable(stream)
    values = [
        applicable.alias("applicable"),
        (
            pl.col("company_type").min() if universal else pl.lit(None, dtype=pl.String)
        ).alias("entity"),
    ]
    details = []
    if audit:
        for col in ("ann_date", "f_ann_date", "company_type"):
            v = pl.col(col).drop_nulls()
            details.append(pl.when(v.min() == v.max()).then(v.min()).alias(col))
    for col in cols:
        v = pl.when(pl.col("applicable") & pl.col(col).is_finite()).then(pl.col(col))
        values.append(
            pl.when(applicable & (v.min() == v.max())).then(v.min()).alias(col)
        )
        if audit:
            details.append((v.min() != v.max()).fill_null(False).alias("conflict"))
    return (
        raw.group_by(keys)
        .agg(*values, *details)
        .select(
            *keys,
            "applicable",
            "entity",
            *(expr.meta.output_name() for expr in details),
            pl.concat_list([pl.col(c).fill_null(NAN) for c in cols]).alias("values"),
        )
        .sort(keys)
        .collect()
    )


def pit_events(archive, spec, dates, symbols, policy):
    """逐版本的源科目，金额已换算。展示可见性的输入，未做单季或 TTM 计算。"""
    schema = dict(
        symbol=pl.String,
        period_end=pl.String,
        ann_date=pl.String,
        f_ann_date=pl.String,
        disclosed_on=pl.String,
        observed_at=pl.String,
        visible_after=pl.String,
        available_on=pl.String,
        kind=pl.String,
        revision=pl.Int32,
        company_type=pl.String,
        applicable=pl.Boolean,
        conflict=pl.Boolean,
        value=pl.Float64,
    )
    if not len(dates):
        return pl.DataFrame(schema=schema)
    f = _observations(
        archive, spec.stream, [spec.column], policy, str(dates[-1]), symbols, audit=True
    )
    if f is None or not f.height:
        return pl.DataFrame(schema=schema)
    ix = np.searchsorted(dates, f["visible_after"].to_numpy(), side="right")
    return (
        f.with_columns(
            pl.Series("available_on", dates[ix]),
            (pl.col("values").list.first() * spec.scale).fill_nan(None).alias("value"),
        )
        .select(*schema)
        .cast(schema)
    )


def _quarter(period):
    return period // 10000 * 4 + QUARTER[period % 10000]


def _ratio(a, b):
    return a / b if math.isfinite(a) and math.isfinite(b) and b > 0 else NAN


def _compute(history, period, index, spec, entities=None):
    """数量均按财季编号索引，不以相邻两行假定连续季。"""

    def value(q):
        if entities is not None and entities.get(q) != entities.get(period):
            return NAN
        row = history.get(q)
        return NAN if row is None else row[index]

    def transform(q):
        current = value(q)
        if spec.mode in ("quarter", "quarter_yoy"):
            return current if q % 4 == 0 else current - value(q - 1)
        if spec.mode in ("ttm", "ttm_yoy"):
            return (
                current if q % 4 == 3 else current + value(q - q % 4 - 1) - value(q - 4)
            )
        return current

    q = period - spec.lag
    if spec.mode in GROWTH:
        return _ratio(transform(q), transform(q - 4)) - 1
    return transform(q) * spec.scale


class _Statement:
    """某只股票在一张源表上的进度。先按披露日，随后在同一披露日内比较版本。"""

    def __init__(self):
        self.latest = -1
        self.seen = {}
        self.kinds = {}
        self.values = {}
        self.applicable = {}
        self.entities = {}
        self.period_end = 0

    def apply(self, period, disclosed, kind, applicable, values, entity=None):
        q = _quarter(period)
        if q > self.latest:
            self.latest = q
            self.period_end = period
        # 迟到的历史版本不覆盖同一期已经可见的更晚公告。
        if q in self.seen and disclosed < self.seen[q]:
            return
        if self.seen.get(q) != disclosed:
            self.seen[q] = disclosed
            self.kinds[q] = {}
        self.kinds[q][kind] = (applicable, values, entity)
        self.applicable[q] = all(
            v[0] and v[2] == entity for v in self.kinds[q].values()
        )
        self.entities[q] = entity if self.applicable[q] else None
        if len(self.kinds[q]) == 1:
            self.values[q] = values
        else:
            # 不同报表种类同日冲突，不用种类编号或响应顺序猜测谁更晚。
            self.values[q] = [
                x[0] if all(v == x[0] for v in x[1:]) else NAN
                for x in zip(*(v[1] for v in self.kinds[q].values()), strict=True)
            ]

    def anchor(self, name):
        if self.latest < 0:
            return 0
        # 预告可能发生在期末前，从披露之日计龄。
        return _ordinal(
            self.seen[self.latest]
            if name.removesuffix("_wide") == "forecast"
            else self.period_end
        )


def _evaluate(specs, ratios, state):
    result = {}
    for name, (s, idx) in specs.items():
        active = state[s.stream]
        result[name] = (
            _compute(
                active.values,
                active.latest,
                idx,
                s,
                active.entities if s.company_type == "all" else None,
            )
            if active.applicable.get(active.latest)
            else NAN
        )
    for name, keys in ratios.items():
        pos, neg, divisor = keys
        periods = {state[specs[k][0].stream].latest for k in keys if k}
        result[name] = (
            _ratio(result[pos] - (result[neg] if neg else 0.0), result[divisor])
            if len(periods) == 1
            else NAN
        )
    return result


class PITMatrix:
    """每格只存指向稀疏行的整数。按需展开单列，调用方可自行决定缓存哪些列。"""

    def __init__(
        self, archive, base, names, policy, max_age_days, custom, *, full_width
    ):
        self.max_age_days = max_age_days
        self.days = np.array([_ordinal(int(d)) for d in base.dates], np.int32)
        self.index = np.zeros(base.shape, dtype=np.int32)
        self.keys = {k: i for i, k in enumerate(names)}
        ratios = {k: RATIOS[k][:3] for k in names if k in RATIOS}
        dependencies = set(names).difference(ratios)
        dependencies.update(x for group in ratios.values() for x in group if x)
        specs = {}
        cols = {}
        for name in sorted(dependencies):
            spec = custom[name] if name in custom else ALL_SPECS[name]
            keys = cols.setdefault(spec.stream, [])
            if spec.column not in keys:
                keys.append(spec.column)
            specs[name] = (spec, keys.index(spec.column))
        self.ages = {
            name: tuple(cols).index(
                specs[ratios[name][0] if name in ratios else name][0].stream
            )
            for name in names
        }
        self.values = np.full((1, len(names)), np.nan)
        self.anchors = np.zeros((1, len(cols)), np.int32)
        if not len(base.dates) or not len(base.symbols):
            return
        frames = []
        streams = list(cols)
        for stream_id, (src, keys) in enumerate(cols.items()):
            # 单季最长 92 日。TTL 限制最新报告期，再向前完整保留滞后、同比等依赖期。
            # 预告按披露日计龄，不受此报告期下界约束。
            earliest = None
            if max_age_days is not None and src[0].removesuffix("_wide") != "forecast":
                lookback = max(
                    spec.lag
                    + {
                        "quarter": 1,
                        "ttm": 4,
                        "yoy": 4,
                        "quarter_yoy": 5,
                        "ttm_yoy": 8,
                    }.get(spec.mode, 0)
                    for spec, _ in specs.values()
                    if spec.stream == src
                )
                first = int(self.days[0]) - max_age_days - 92 * lookback
                if first > 0:
                    earliest = date.fromordinal(first).strftime("%Y%m%d")
            table = _observations(
                archive,
                src,
                keys,
                policy,
                str(base.dates[-1]),
                None if full_width else base.symbols,
                earliest=earliest,
            )
            if table is not None and table.height:
                frames.append(
                    table.select(
                        "symbol",
                        "visible_after",
                        pl.col("period_end").cast(pl.Int32),
                        pl.col("disclosed_on").cast(pl.Int32),
                        "kind",
                        "revision",
                        pl.lit(stream_id).alias("src"),
                        "applicable",
                        "values",
                        "entity",
                    )
                )
        if not frames:
            return
        events = pl.concat(frames).sort(
            "symbol", "visible_after", "disclosed_on", "revision", "kind"
        )
        # 先保持自然日排序，再合并落到同一交易日的事件。预热期只物化起点的最终状态。
        clocks = events["visible_after"].unique().to_list()
        available = np.searchsorted(base.dates, clocks, side="right")
        events = events.with_columns(
            pl.col("visible_after").replace_strict(
                clocks, available, return_dtype=pl.Int32
            )
        )
        count = (
            events.select(pl.struct("symbol", "visible_after").n_unique()).item() + 1
        )
        self.values = np.full((count, len(names)), np.nan)
        self.anchors = np.zeros((count, len(cols)), np.int32)
        ids = {code: i for i, code in enumerate(base.symbols)}
        row = 0
        for sym, ticker in groupby(events.iter_rows(), key=lambda r: r[0]):
            if sym not in ids:
                continue
            state = {src: _Statement() for src in cols}
            for day, filings in groupby(ticker, key=lambda r: r[1]):
                for (
                    _,
                    _,
                    period,
                    disclosed,
                    kind,
                    _,
                    src,
                    valid,
                    values,
                    entity,
                ) in filings:
                    state[streams[src]].apply(
                        period, disclosed, kind, valid, values, entity
                    )
                row += 1
                result = _evaluate(specs, ratios, state)
                self.values[row] = [result[k] for k in names]
                self.anchors[row] = [s.anchor(k[0]) for k, s in state.items()]
                self.index[day, ids[sym]] = row
        # 编号在每个证券列内单调增加，周末或请求起点前的多次更新以最终可见版本为准。
        np.maximum.accumulate(self.index, axis=0, out=self.index)
        self.index[~base["is_listed"]] = 0
        self.index.flags.writeable = False

    def __getitem__(self, name):
        out = np.empty(self.index.shape, np.float64)
        values = self.values[:, self.keys[name]]
        anchors = self.anchors[:, self.ages[name]]
        for start in range(0, len(out), 128):
            block = slice(start, start + 128)
            index = self.index[block]
            out[block] = values[index]
            if self.max_age_days is not None:
                age = self.days[block, None] - anchors[index]
                out[block][(age < 0) | (age > self.max_age_days)] = NAN
        out.flags.writeable = False
        return out
