"""按指定日终信息集取数。日期采用上海本地自然日。"""

from datetime import datetime
from functools import cached_property

import polars as pl

from .archive import CLOCKS, release, resolve
from .sources import ITEMS

C = pl.col
KEY = ["symbol", "period"]
FLOWS = ITEMS["income"] + ITEMS["cashflow"]
BALANCES = ITEMS["balancesheet"]


def _day(day):
    if (
        not isinstance(day, str)
        or len(day) != 8
        or datetime.strptime(day, "%Y%m%d").strftime("%Y%m%d") != day
    ):
        raise ValueError("日期需为 YYYYMMDD")
    return day


def _growth(a, b):
    # 先算变化量，避免接近 1 的比值再减 1 损失低位。
    return _ratio(a - b, b)


def _ratio(a, b):
    return pl.when(b > 0).then(a / b)


class FinancialDB:
    """固定到一个已发布版本。默认只返回当日确实观测到的记录。"""

    def __init__(
        self, root, *, version=None, clock="observed", kinds=("1", "5"), verify=False
    ):
        if clock not in CLOCKS:
            raise ValueError("clock 只能为 observed 或 disclosed")
        self.clock = clock
        self.kinds = tuple(sorted(set(kinds)))
        if self.kinds not in (("1", "5"), ("1",), ("5",)):
            raise ValueError("报表类型只能取 1 和 5")
        self.path, self.manifest = release(root, version, verify=verify)
        self.version = self.path.name

    def history(self, table, *, symbol=None, period=None):
        """未裁剪的观测档案，包含回填、无效日期和重复取得的凭证。"""
        if table not in ITEMS:
            raise KeyError(table)
        rows = pl.scan_parquet(self.path / (table + ".parquet")).filter(
            C("report_type").is_in(self.kinds)
        )
        if symbol is not None:
            rows = rows.filter(C("symbol") == symbol)
        if period is not None:
            rows = rows.filter(C("period") == _day(period))
        return rows

    @cached_property
    def _tables(self):
        tables = {}
        for name in ITEMS:
            if self.kinds == ("1", "5"):
                f = pl.read_parquet(self.path / f"{name}-{self.clock}.parquet")
            else:
                f = resolve(self.history(name).collect(), name, self.clock)
            tables[name] = f
        return tables

    @cached_property
    def _latest(self):
        events = pl.concat(
            [t.select("symbol", "available", "period") for t in self._tables.values()]
        )
        return (
            events.group_by("symbol", "available")
            .agg(C("period").max())
            .sort("symbol", "available")
            .with_columns(
                C("period").cum_max().over("symbol"), C("available").cast(pl.Int32)
            )
        )

    def lookup(self, requests, *, max_age=270):
        """批量左查询 symbol、asof 和可选的 period。保留缺失行、顺序及额外列。"""
        if max_age is not None and (not isinstance(max_age, int) or max_age < 0):
            raise ValueError("max_age 需为非负天数或 None")
        keys = ["symbol", "asof"] + (["period"] if "period" in requests.columns else [])
        if any(
            requests.schema[k] != pl.String or requests[k].null_count() for k in keys
        ):
            raise ValueError("证券代码及日期须为非空字符串")
        for date in keys[1:]:
            for d in requests[date].unique():
                _day(d)
        if (
            "period" in keys
            and not requests["period"]
            .str.slice(4)
            .is_in(["0331", "0630", "0930", "1231"])
            .all()
        ):
            raise ValueError("period 必须是季末")
        frame = (
            requests.select(keys)
            .with_row_index("_seq")
            .with_columns(C("asof").cast(pl.Int32).alias("_asof"))
            .sort(["symbol", "_asof"])
        )
        if "period" not in keys:
            frame = frame.join_asof(
                self._latest,
                left_on="_asof",
                right_on="available",
                by="symbol",
                check_sortedness=False,
            ).drop("available")
        frame = frame.with_columns(
            (C("asof").str.to_date("%Y%m%d") - C("period").str.to_date("%Y%m%d"))
            .dt.total_days()
            .alias("age_days"),
            (C("period").cast(pl.Int32) - 10000).cast(pl.String).alias("y"),
            (C("period").cast(pl.Int32) - 20000).cast(pl.String).alias("yy"),
            (
                (C("period").str.slice(0, 4).cast(pl.Int32) - 2).cast(pl.String)
                + pl.lit("1231")
            ).alias("aa"),
            (
                (C("period").str.slice(0, 4).cast(pl.Int32) - 1).cast(pl.String)
                + pl.lit("1231")
            ).alias("a"),
            (
                C("period").str.slice(0, 4)
                + C("period")
                .str.slice(4)
                .replace(
                    {"0331": "0331", "0630": "0331", "0930": "0630", "1231": "0930"}
                )
            ).alias("q"),
        )
        # 键上仅分组内日期有序。跨表都取同一报告期，不做跨期前向填充。
        for name, table in self._tables.items():
            for period, prefix in (
                ("period", ""),
                ("y", "y_"),
                ("a", "a_"),
                ("q", "q_"),
            ):
                if name == "balancesheet" and period in ("a", "q"):
                    continue
                right = table.select(
                    "symbol",
                    C("period").alias(period),
                    C("available").cast(pl.Int32).alias("_day"),
                    *(
                        pl.when(C("industrial")).then(C(k)).alias(prefix + k)
                        for k in ITEMS[name]
                    ),
                    *(
                        [
                            C("available").alias(name + "_date"),
                            C("industrial").alias(name + "_industrial"),
                            C("conflict").alias(name + "_conflict"),
                        ]
                        if not prefix
                        else []
                    ),
                )
                frame = frame.join_asof(
                    right,
                    left_on="_asof",
                    right_on="_day",
                    by=["symbol", period],
                    check_sortedness=False,
                ).drop("_day")
        for period in ("yy", "aa"):
            extra = self._tables["income"].select(
                "symbol",
                C("period").alias(period),
                C("available").cast(pl.Int32).alias("_day"),
                pl.when(C("industrial")).then(C("revenue")).alias(period + "_revenue"),
            )
            frame = frame.join_asof(
                extra,
                left_on="_asof",
                right_on="_day",
                by=["symbol", period],
                check_sortedness=False,
            ).drop("_day")
        valid = (C("age_days") >= 0) & pl.all_horizontal(
            [C(n + "_industrial") for n in ITEMS]
        )
        if max_age is not None:
            valid &= C("age_days") <= max_age
        frame = frame.with_columns(valid.fill_null(False).alias("usable"))
        quarter = C("period").str.slice(4)

        def current(k):
            return pl.when(C("usable")).then(C(k))

        def ttm(k):
            return (
                pl.when(quarter == "1231")
                .then(current(k))
                .otherwise(current(k) + C("a_" + k) - C("y_" + k))
            )

        def single(k):
            return (
                pl.when(quarter == "0331")
                .then(current(k))
                .otherwise(current(k) - C("q_" + k))
            )

        prev_rev = (
            pl.when(quarter == "1231")
            .then(C("y_revenue"))
            .otherwise(C("y_revenue") + C("aa_revenue") - C("yy_revenue"))
        )
        out = (
            frame.select(
                "_seq",
                "period",
                "age_days",
                "usable",
                pl.lit(self.clock).alias("clock"),
                *[C(n + suffix) for n in ITEMS for suffix in ("_date", "_conflict")],
                *[
                    e
                    for k in BALANCES
                    for e in (
                        current(k).alias(k),
                        _growth(current(k), C("y_" + k)).alias(k + "_yoy"),
                    )
                ],
                *[
                    e
                    for k in FLOWS
                    for e in (
                        current(k).alias(k + "_ytd"),
                        single(k).alias(k + "_q"),
                        ttm(k).alias(k + "_ttm"),
                        _growth(current(k), C("y_" + k)).alias(k + "_yoy"),
                    )
                ],
                _ratio(ttm("n_income"), current("total_assets")).alias("profit_assets"),
                _growth(ttm("revenue"), prev_rev).alias("revenue_ttm_yoy"),
                _ratio(ttm("n_cashflow_act"), current("total_assets")).alias(
                    "cashflow_assets"
                ),
                _ratio(
                    ttm("n_income") - ttm("n_cashflow_act"), current("total_assets")
                ).alias("accruals_assets"),
                _ratio(ttm("revenue") - ttm("oper_cost"), ttm("revenue")).alias(
                    "gross_margin"
                ),
                _ratio(
                    ttm("n_income_attr_p"), current("total_hldr_eqy_exc_min_int")
                ).alias("roe_end"),
                _ratio(current("total_liab"), current("total_assets")).alias(
                    "liabilities_assets"
                ),
                (ttm("n_cashflow_act") - ttm("c_pay_acq_const_fiolta")).alias(
                    "cash_after_capex"
                ),
            )
            .sort("_seq")
            .drop("_seq")
        )
        return requests.drop("period", strict=False).hstack(out)

    def asof(self, day, symbols=None, *, period=None, max_age=270):
        """指定日期查询当时已知三张报表，默认返回当时已有档案的证券。"""
        day = _day(day)
        if symbols is None:
            symbols = (
                self._latest.filter(C("available") <= int(day))["symbol"]
                .unique()
                .sort()
                .to_list()
            )
        if isinstance(symbols, str):
            symbols = [symbols]
        frame = pl.DataFrame(
            {"symbol": list(symbols)}, schema={"symbol": pl.String}
        ).with_columns(pl.lit(day).alias("asof"))
        if period is not None:
            frame = frame.with_columns(pl.lit(_day(period)).alias("period"))
        return self.lookup(frame, max_age=max_age)

    def trace(self, symbol, day, *, period=None):
        """列出各分量涉及的可见档案，selected 标明入选公告组。"""
        p = self.asof(day, symbol, period=period, max_age=None)["period"].item()
        if p is None:
            return {}
        prev = {"0331": "0331", "0630": "0331", "0930": "0630", "1231": "0930"}
        result = {}
        for table in ITEMS:
            periods = {p, str(int(p) - 10000)}
            if table == "income":
                periods.update([str(int(p) - 20000), str(int(p[:4]) - 2) + "1231"])
            if table != "balancesheet":
                periods.update([str(int(p[:4]) - 1) + "1231", p[:4] + prev[p[4:]]])
            f = self.history(table, symbol=symbol).filter(
                C("period").is_in(sorted(periods)), C("disclosed") <= day
            )
            if self.clock == "observed":
                f = f.filter(
                    C("observed_at")
                    .dt.convert_time_zone("Asia/Shanghai")
                    .dt.strftime("%Y%m%d")
                    <= day
                )
            result[table] = f.with_columns(
                (C("disclosed") == C("disclosed").max().over("period")).alias(
                    "selected"
                )
            ).collect()
        return result
