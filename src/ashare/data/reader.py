"""市场无关的公开读取接口：统一字段、单位和只读数组。"""

import json
import tempfile
from functools import cached_property
from pathlib import Path

import numpy as np
import polars as pl

from .aliases import CanonicalStore
from .catalog import (
    BENCHMARKS,
    FIELDS,
    PUBLIC_FLOAT_COLUMNS,
    PUBLIC_TABLES,
    SYMBOL_ALIASES,
    TABLE_DATES,
)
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
        return self._arrays[name]

    @property
    def shape(self):
        return len(self.dates), len(self.symbols)


class Data:
    def __init__(self, root=None, market="cn"):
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

    def fields(self):
        return tuple(FIELDS)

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

    def panel(
        self, fields, start=None, end=None, symbols=None, *, include_actions=True
    ):
        """按字段和日期读取。仅做分组研究时可关闭整代公司行为档案的加载。"""
        self._require()
        if isinstance(fields, str):
            fields = [fields]
        for name in fields:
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
        for name in fields:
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
        return Panel(
            dates[row_slice],
            np.array(requested),
            arrays,
            self.version,
            temporary,
            action_slice=action_slice,
        )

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

    def table(self, name, start=None, end=None, symbols=None):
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
