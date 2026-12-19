"""市场无关的公开读取接口：统一字段、单位和只读数组。"""

import json
import re
import tempfile
from dataclasses import asdict
from functools import cached_property
from pathlib import Path

import numpy as np
import polars as pl

from .aliases import CanonicalStore
from .catalog import (
    BENCHMARKS,
    DATASETS,
    FIELDS,
    PUBLIC_FLOAT_COLUMNS,
    PUBLIC_TABLES,
    SYMBOL_ALIASES,
    TABLE_DATES,
)
from .equity_fields import EQUITY_HELP, describe
from .equity_read import EquityMatrix
from .financial_terms import TERMS, source_reference
from .moneyflow import (
    FLOW_DIFF,
    FLOW_HELP,
    FLOW_RAW,
    MAIN,
    TOTALS,
    flow_arrays,
    flow_table,
)
from .pit import PITMatrix, pit_columns, pit_events
from .pit_fields import (
    ALL_PIT,
    ALL_SPECS,
    PIT_HELP,
    RATIOS,
    WIDE_HELP,
    WIDE_META,
    PITField,
)
from .research_archive import ResearchArchive, check_policy
from .stock_fields import SOURCE_ERROR, Published, PublishedMatrix
from .store import Store
from .sync import compact


def _project_columns(rows, indices):
    """按请求顺序复制面板列，保持只读入口原有的 C 连续布局。"""
    n, width = len(rows), len(indices)
    if (
        n < 128
        or width < 128
        or n * width < 512 * 1024
        or rows.ndim != 2
        or not rows.flags.c_contiguous
    ):
        return np.ascontiguousarray(rows[:, indices])
    # NumPy 对列做高级索引先生成列优先结果。逐块转成行优先，
    # 避免大面板同时分配两张完整结果表，也缩短跨行取数的跨度。
    source = np.asarray(rows)
    result = np.empty((n, width), dtype=source.dtype)
    for start in range(0, n, 32):
        result[start : start + 32] = source[start : start + 32, indices]
    return result


class Panel:
    def __init__(
        self, dates, symbols, arrays, version, temporary=None, *, action_slice=None
    ):
        self._temporary = temporary
        self.dates, self.symbols = dates, symbols
        self.dates.flags.writeable = False
        self.symbols.flags.writeable = False
        self._arrays, self.version = arrays, version
        self._action_slice = action_slice
        self._pit = None
        self._equity = None

    @cached_property
    def _actions(self):
        if self._action_slice is None:
            return None
        columns, rows, indices, n = self._action_slice
        days, cols, split, cash_div = columns
        lo, hi = np.searchsorted(days, (rows.start, rows.stop))
        days, cols = days[lo:hi], cols[lo:hi]
        split, cash_div = split[lo:hi], cash_div[lo:hi]
        if rows.start:
            days = days - rows.start
        if indices is not None:
            remap = np.full(n, -1, dtype=np.int64)
            remap[indices] = np.arange(len(indices))
            local = remap[cols]
            take = np.flatnonzero(local >= 0)
            take = take[np.lexsort((local[take], days[take]))]
            days, cols, split, cash_div = (
                days[take],
                local[take],
                split[take],
                cash_div[take],
            )
        for column in (days, cols, split, cash_div):
            column.flags.writeable = False
        return days, cols, split, cash_div

    def corporate_actions(self):
        """此面板坐标系的稀疏公司行为；没有随附事件文件的旧版返回 None。"""
        return self._actions

    def __getitem__(self, name):
        if self._pit is not None and name in self._pit.keys:
            return self._pit[name]
        if self._equity is not None and name in self._equity.keys:
            return self._equity[name]
        return self._arrays[name]

    @property
    def shape(self):
        return len(self.dates), len(self.symbols)


def research_field(name):
    """静态口径与依赖，不访问行情或清单，也不猜测本机的实际覆盖。"""
    if name in EQUITY_HELP:
        return describe(name)
    financial = name in ALL_PIT
    unit, detail = (ALL_PIT if financial else FLOW_HELP)[name]
    if name in ALL_SPECS:
        spec = ALL_SPECS[name]
        lineage = dict(
            table=spec.source,
            column=spec.column,
            mode=spec.mode,
            lag=spec.lag,
            scale=spec.scale,
            company_type=spec.stream[1],
        )
        if spec.wide:
            lineage.update(
                WIDE_META[name],
                reference=source_reference(spec.source),
                archive=spec.stream[0],
                family=spec.family,
            )
        elif name in TERMS:
            term = TERMS[name]
            lineage.update(
                source_unit=term.source_unit,
                period_basis=term.basis,
                reference=term.reference,
            )
        else:
            # 同比等派生值取 spec.unit 才是底层金额的单位。最终返回单位见 help。
            lineage.update(
                source_unit={1.0: spec.unit, 0.01: "%", 10000.0: "万元"}[spec.scale],
                reference=source_reference(spec.source),
            )
    elif name in RATIOS:
        lineage = dict(
            dependencies=tuple(dict.fromkeys(k for k in RATIOS[name][:3] if k))
        )
    elif name in FLOW_RAW:
        col, scale = FLOW_RAW[name]
        lineage = dict(
            table="moneyflow",
            column=col,
            scale=scale,
            source_unit=DATASETS["moneyflow"].units[col],
            period_basis="交易日",
            reference=source_reference("moneyflow"),
        )
    else:
        dependencies = FLOW_DIFF | {
            "mf_net_main_amount": MAIN,
            "mf_reconciled": ("amount", *TOTALS["buy"], *TOTALS["sell"]),
        }
        lineage = dict(dependencies=dependencies[name])
    return dict(
        name=name,
        unit=unit,
        dtype="float64",
        description=detail,
        known_at=(
            "公告与实际公告取较晚日，次交易日起" if financial else "沪深交易日盘后"
        ),
        policy="disclosed",
        policies=("disclosed", "observed"),
        source="Tushare Pro",
        historical_revisions=True,
        coverage=None,
        **lineage,
    )


class Data:
    def __init__(self, root=None, market="cn", *, stock_fields="auto"):
        if market in ("hk", "us"):
            # 港股、美股的面板由 OverseasData 读取（ashare.data.open(root, market="hk") 会自动分派）。
            raise ValueError(
                f"Data 只读 A 股；{market} 请用 ashare.data.open(root, market={market!r})"
            )
        self._store = Store.open_reader(root, market)
        current = self._store.root / "panel/current.json"
        self._path = None
        self._meta = None
        if current.exists():
            self._path = current.parent / json.loads(current.read_text())["version"]
            self._meta = json.loads((self._path / "metadata.json").read_text())
        self._store = CanonicalStore(
            self._store, self._meta.get("aliases", []) if self._meta else []
        )
        self._research = ResearchArchive(
            self._store, self._meta["symbols"] if self._meta else ()
        )
        if stock_fields not in ("auto", "raw", "published"):
            raise ValueError("stock_fields 必须为 auto、raw 或 published")
        public = self._store.root / "stock_fields"
        use_public = stock_fields == "published" or (
            stock_fields == "auto"
            and (public / "current.json").exists()
            and not self._research.has_local_sources
        )
        self._published = Published(public, self._meta) if use_public else None

    def _require(self):
        if self._meta is None:
            raise FileNotFoundError(
                "面板尚未构建；请运行 python -m ashare.data build-panel"
            )

        if not (self._path / "metadata.json").exists():
            raise RuntimeError(
                "面板已更新且旧代已清理；请重新调用 ashare.data.open() 获取新句柄。已经取得的数组仍可读取。"
            )

    @property
    def version(self):
        return self._meta["version"] if self._meta else self._store.version

    def fields(self, *, include_research=False):
        """默认列出已构建行情字段，可选附加按需展开的研究字段目录。"""
        if not include_research:
            return tuple(FIELDS)
        base = (*FIELDS, *PIT_HELP, *FLOW_HELP)
        if self._published is not None:
            self._published.require()
            if self._published.meta["format"] == "ashare.stock_fields/1":
                return base
        return (*base, *WIDE_HELP, *EQUITY_HELP)

    @property
    def research_version(self):
        """含扩展源历史的默认版本。带自定义策略时以实际返回的 panel.version 为准。"""
        if self._published is not None:
            return self._published.research_version(self.version)
        return self._research.version(self.version, "disclosed", 270, {})

    def fields_status(self):
        """只读返回当前扩展字段（下载版或本地源）的紧凑覆盖状态。"""
        if self._published is not None:
            return self._published.status_info()
        if self._research.has_local_sources:
            return {
                "available": True,
                "source": "raw",
                "exact_panel_match": True,
                "is_subset": False,
            }
        return {"available": False}

    def has_corporate_actions(self):
        return (
            self._path is not None and (self._path / "corporate_actions.npz").is_file()
        )

    @cached_property
    def _action_columns(self):
        # 按代只读一次，已取得的面板在旧代清理后仍可用。
        with np.load(
            self._path / "corporate_actions.npz", allow_pickle=False
        ) as source:
            if tuple(source["shape"]) != tuple(self._meta["shape"]):
                raise ValueError("公司行为文件的形状与面板不一致")
            return tuple(source[k] for k in ("days", "cols", "split", "cash_div"))

    def field(self, name):
        if name in ALL_PIT or name in FLOW_HELP or name in EQUITY_HELP:
            return research_field(name)
        if name not in FIELDS:
            raise KeyError(
                f"字段 {name!r} 不存在；可用字段：{', '.join(self.fields())}；采集后请运行 build-panel"
            )
        spec = FIELDS[name]
        return {
            "name": name,
            "unit": spec.unit,
            "dtype": spec.dtype,
            "known_at": self._meta["fields"]
            .get(name, {})
            .get("known_at", spec.known_at)
            if self._meta
            else spec.known_at,
            "source": "Tushare Pro",
            "historical_revisions": True,
            "coverage": self._meta["fields"].get(name, {}).get("coverage")
            if self._meta
            else None,
        }

    def field_quality(self, name):
        """下载版本内的实际覆盖和风险。原始库没有被封版的统计，不借用其他版本数字。"""
        if name not in self.fields(include_research=True):
            raise KeyError(name)
        return self._published.quality(name) if self._published is not None else None

    def context_table(self, name):
        """取独立市场序列或现况核对表。市场序列须先按 available_on 截取版本。"""
        from .field_context import table

        self._require()
        return table(self, name)

    def audit_reports(self, source, kind, columns=None):
        """仅用于核查的 11、12 类旧报表，原披露日不能用作标签可见日。"""
        from .field_audit import audit_reports

        self._require()
        return audit_reports(self, source, kind, columns)

    def audit_prices(self, source, year, columns=None):
        """单独读取前复权和周月线核查列。不是历史时点可得的表达式字段。"""
        from .field_price_audit import prices

        self._require()
        return prices(self, source, year, columns)

    def pit_columns(self, source, *, wide=False, family="consolidated"):
        """查可用于自定义财务科目的数值列、出现报告期和现有字段。"""
        if self._published is not None:
            raise ValueError(SOURCE_ERROR)
        return pit_columns(self._research, source, wide=wide, family=family)

    def pit(
        self,
        fields,
        start=None,
        end=None,
        symbols=None,
        *,
        policy="disclosed",
        max_age_days=270,
    ):
        """按时点取数。fields 可为登记名列表，或 {自定义名称: PITField(...)}。"""
        custom = fields if isinstance(fields, dict) else None
        return self.panel(
            fields,
            start,
            end,
            symbols,
            policy=policy,
            max_age_days=max_age_days,
            custom=custom,
        )

    def pit_events(self, name, *, symbols=None, policy="disclosed"):
        """追溯一个直接科目的各个版本。value 为换算后的源值，尚未做 TTM 等变换。"""
        self._require()
        if self._published is not None:
            raise ValueError(SOURCE_ERROR)
        spec = name if isinstance(name, PITField) else ALL_SPECS[name]
        return pit_events(
            self._research,
            spec,
            np.asarray(self._meta["dates"], dtype="U8"),
            symbols,
            policy,
        )

    def panel(
        self,
        fields,
        start=None,
        end=None,
        symbols=None,
        *,
        policy="disclosed",
        max_age_days=270,
        custom=None,
        include_actions=True,
    ):
        """按字段和日期读取。仅做分组研究时可关闭整代公司行为档案的加载。"""
        self._require()
        check_policy(policy)
        if max_age_days is not None and (
            type(max_age_days) is not int or max_age_days < 0
        ):
            raise ValueError("max_age_days 必须是非负整数或 None")
        custom = dict(custom or {})
        for k, item in custom.items():
            if (
                not isinstance(item, PITField)
                or not re.fullmatch(r"[a-z][a-z0-9_]*", k)
                or k in self.fields(include_research=True)
            ):
                raise ValueError(f"自定义财务字段 {k!r} 需要唯一名称和 PITField 定义")
        if isinstance(fields, str):
            fields = [fields]
        fields = list(dict.fromkeys(fields))
        fiscal = [k for k in fields if k in ALL_PIT or k in custom]
        flows = [k for k in fields if k in FLOW_HELP]
        extra = [k for k in fields if k in EQUITY_HELP]
        research = set(fiscal + flows + extra)
        core = [k for k in fields if k not in research]
        hidden = []
        for k in (
            ("is_listed", "has_quote", "amount")
            if flows
            else ("is_listed",)
            if fiscal or extra
            else ()
        ):
            if k not in core:
                hidden.append(k)
        for name in (*core, *hidden):
            self.field(name)
            if name not in self._meta["fields"]:
                raise FileNotFoundError(
                    f"当前面板未构建字段 {name}；请运行 python -m ashare.data build-panel"
                )
        dates = np.array(self._meta["dates"], dtype="U8")
        codes = np.array(self._meta["symbols"])
        first, last = (
            compact(start) if start else dates[0],
            compact(end) if end else dates[-1],
        )
        if first < dates[0] or last > dates[-1]:
            raise ValueError(
                f"请求 {first}..{last} 超出面板 {dates[0]}..{dates[-1]}；请运行 sync --start {first} --end {last}，然后 build-panel"
            )
        if first > last:
            raise ValueError("start 必须不晚于 end")
        row_slice = slice(
            np.searchsorted(dates, first), np.searchsorted(dates, last, side="right")
        )
        requested = list(symbols) if symbols is not None else list(codes)
        unknown = set(requested) - set(codes)
        if unknown:
            raise KeyError(
                f"缺少证券 {sorted(unknown)}；请运行 sync --datasets stock_basic 并 build-panel"
            )
        full_width = np.array_equal(requested, codes)
        indices = np.searchsorted(codes, requested)
        if len(indices) != len(set(indices)):
            raise ValueError("symbols 不允许重复")
        arrays = {}
        temporary = None
        for name in (*core, *hidden):
            full = np.load(self._path / f"{name}.npy", mmap_mode="r")
            if full_width:
                arrays[name] = full[row_slice]
            else:
                # 任意列投影需要复制；只复制所请求日期，缓存位于系统临时目录。
                if temporary is None:
                    temporary = tempfile.TemporaryDirectory(prefix="ashare-projection-")
                path = Path(temporary.name) / f"{name}.npy"
                np.save(path, _project_columns(full[row_slice], indices))
                arrays[name] = np.load(path, mmap_mode="r")

        action_slice = None
        if include_actions and self.has_corporate_actions():
            action_slice = (
                self._action_columns,
                row_slice,
                None if full_width else indices,
                len(codes),
            )
        panel = Panel(
            dates[row_slice],
            np.array(requested, dtype=codes.dtype),
            arrays,
            self.version,
            temporary,
            action_slice=action_slice,
        )
        if extra:
            panel._equity = EquityMatrix(
                self._research, self._published, panel, dates, extra, policy
            )
        if research:
            if self._published is not None:
                if policy != "disclosed" or max_age_days != 270 or custom:
                    raise ValueError(SOURCE_ERROR)
                panel.version = self.research_version
                unavailable = set(fields) - set(self.fields(include_research=True))
                if unavailable:
                    raise ValueError(
                        f"当前下载版不含 {sorted(unavailable)}，请同步新版 cn-fields"
                    )
                if fiscal:
                    panel._pit = PublishedMatrix(self._published, panel, fiscal)
                if flows:
                    arrays.update(self._published.flows(panel, flows))
                for k in hidden:
                    del arrays[k]
                return panel
            panel.version = self._research.version(
                self.version,
                policy,
                max_age_days,
                {k: asdict(v) for k, v in custom.items()},
            )
            if fiscal:
                panel._pit = PITMatrix(
                    self._research,
                    panel,
                    fiscal,
                    policy,
                    max_age_days,
                    custom,
                    full_width=full_width,
                )
            if flows:
                for k, v in flow_arrays(self._research, panel, flows, policy).items():
                    v.flags.writeable = False
                    arrays[k] = v
            for k in hidden:
                del arrays[k]
        return panel

    def futures(self):
        """境内期货（全部交易所）的读取入口，见 ``FuturesData``；不依赖股票面板。"""
        from .futures_reader import FuturesData

        return FuturesData(self._store.root)

    def funds(self):
        """场内基金（ETF、LOF）与可转债的读取入口，见 ``FundData``；不依赖股票面板。"""
        from .fund_reader import FundData

        return FundData(self._store.root)

    def calendar(self):
        self._require()
        return (
            pl.scan_parquet(self._path / "calendar.parquet")
            .select(
                pl.col("cal_date").alias("date"),
                pl.col("is_open").cast(pl.Boolean).alias("is_open"),
            )
            .sort("date")
        )

    def securities(self):
        self._require()
        return pl.scan_parquet(self._path / "securities.parquet").select(
            pl.col("ts_code").alias("symbol"),
            "name",
            pl.col("market").alias("board"),
            "exchange",
            pl.col("list_date").alias("listing_date"),
            pl.col("delist_date").alias("delisting_date"),
        )

    def indexes(self, query=None):
        """可选基准：``catalog.BENCHMARKS`` 里本地有日线的指数，默认见 ``DEFAULT_BENCHMARK``。

        返回 DataFrame：symbol、name（中文简称）、first_date、last_date（本地日线首末日期），
        按代码排序；query 按代码或简称做不区分大小写的子串匹配。某个指数的日线用
        ``table("index_daily", symbols=[代码])``。
        """
        names = pl.DataFrame(
            {"symbol": list(BENCHMARKS), "name": list(BENCHMARKS.values())}
        )
        if query:
            needle = str(query).strip().lower()
            names = names.filter(
                pl.col("symbol").str.to_lowercase().str.contains(needle, literal=True)
                | pl.col("name").str.to_lowercase().str.contains(needle, literal=True)
            )
        # 首末日期只读每个指数最早、最晚的非空月份分区（清单里按分区名定位），不扫全表。
        wanted = set(names["symbol"].to_list())
        months = {}
        for entry in self._store.entries("index_daily").values():
            code, _, month = entry["partition"].rpartition("_")
            if code in wanted and entry["status"] == "complete" and entry["rows"]:
                months.setdefault(code, []).append((month, entry["file"]))
        rows = []
        for code, found in months.items():
            found.sort()
            dates = (
                pl.scan_parquet(
                    [self._store.root / f for _, f in {found[0], found[-1]}]
                )
                .filter(pl.col("ts_code") == code)
                .select(pl.col("trade_date").cast(pl.String))
                .collect()["trade_date"]
            )
            if len(dates):
                rows.append((code, dates.min(), dates.max()))
        spans = pl.DataFrame(
            rows,
            schema={
                "symbol": pl.String,
                "first_date": pl.String,
                "last_date": pl.String,
            },
            orient="row",
        )
        return names.join(spans, on="symbol", how="inner").sort("symbol")

    def table(self, name, start=None, end=None, symbols=None, *, policy="disclosed"):
        if name == "moneyflow":
            if self._published is not None:
                raise ValueError(SOURCE_ERROR)
            return flow_table(
                self._research,
                compact(start) if start else None,
                compact(end) if end else None,
                symbols,
                policy=policy,
            )
        if policy != "disclosed":
            raise ValueError("财报时点回放请使用 pit 或 pit_events")
        if name == "symbol_aliases":
            return pl.DataFrame(SYMBOL_ALIASES).lazy()
        if name not in PUBLIC_TABLES:
            raise KeyError(f"长表 {name!r} 不存在；可用：{list(PUBLIC_TABLES)}")
        if name == "index_daily":
            # 逐指数逐月分区：只打开所请求代码、所请求月份的分区。
            frame = self._store.scan(
                name,
                compact(start) if start else None,
                compact(end) if end else None,
                codes=None if symbols is None else set(symbols),
            )
        else:
            frame = self._store.scan(name)
        schema = frame.collect_schema()
        columns = []
        for raw, (public, scale) in PUBLIC_TABLES[name].items():
            if raw in schema:
                expr = pl.col(raw)
                if schema[raw] == pl.Null:
                    # 窗口里只有空分区时原始列是 Null 类型；定成目标类型，有值的列不动。
                    expr = expr.cast(
                        pl.Float64 if public in PUBLIC_FLOAT_COLUMNS else pl.String
                    )
                expr = expr * scale if scale != 1 else expr
                columns.append(expr.alias(public))
        frame = frame.select(columns)
        day = TABLE_DATES.get(name, "date")
        if (start or end) and day is None:
            raise ValueError(f"{name} 是静态分类表，不支持日期过滤")
        if start:
            frame = frame.filter(pl.col(day) >= compact(start))
        if end:
            frame = frame.filter(pl.col(day) <= compact(end))
        if symbols is not None:
            frame = frame.filter(pl.col("symbol").is_in(symbols))
        return frame
