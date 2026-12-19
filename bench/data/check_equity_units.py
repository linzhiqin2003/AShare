"""扩展市场数据量纲交叉核对。只读已固定的档案，不输出证券记录。"""

import argparse
import json
from collections import defaultdict
from datetime import date

import numpy as np
import polars as pl

import ashare.data as ad
from ashare.data.equity_ops import value
from ashare.data.equity_read import aliases

DAY_SOURCES = (
    "moneyflow_dc",
    "moneyflow_ths",
    "stk_auction",
    "stk_auction_o",
    "stk_auction_c",
    "margin_detail",
    "stk_premarket",
    "bak_daily",
    "bak_basic",
    "margin_coll",
    "after_hours",
    "cyq_perf",
    "stk_factor_pro",
    "tech_raw",
    "tech_forward",
    "tech_classic",
    "stk_ah_comparison",
    "basic_extra",
    "slb_sec",
    "slb_len_mm",
    "ths_upper",
    "ths_lower",
    "ths_break",
    "ths_streak",
    "ths_sprint",
    "kpl_list",
)


class Ratios:
    """比较同义项的比值。分位数只取有限非零分母，零值留在发布质量表中。"""

    def __init__(self):
        self.items = defaultdict(list)

    def add(self, key, x, reference):
        a, b = np.asarray(x, dtype=float), np.asarray(reference, dtype=float)
        valid = (
            np.isfinite(a) & np.isfinite(b) & (np.abs(b) > 1e-6) & (np.abs(a) > 1e-6)
        )
        if np.any(valid):
            self.items[key].append(a[valid] / b[valid])

    def summary(self):
        rows = {}
        for k, parts in sorted(self.items.items()):
            x = np.concatenate(parts)
            p5, median, p95 = np.quantile(x, [0.05, 0.5, 0.95])
            rows[k] = dict(
                n=len(x),
                batches=len(parts),
                p05=float(p5),
                median=float(median),
                p95=float(p95),
                within_2pct=float(np.mean(np.abs(x - 1) <= 0.02)),
            )
        return rows


def _files(data, name):
    records = {
        k: v[-1].path for k, v in data._research.versions(name).items() if v[-1].rows
    }
    data._research._sources.pop(name, None)
    return records


def _load(path, mapping):
    f = pl.read_parquet(path)
    return aliases(f, bse=mapping) if "ts_code" in f and "trade_date" in f else f


def _evaluate(s, f, check):
    def v(name):
        return f[name].cast(pl.Float64, strict=False).to_numpy()

    def c(name):
        return v("base_" + name)

    if s in ["moneyflow_dc", "moneyflow_ths"]:
        for col in (
            "net_amount",
            "buy_elg_amount",
            "buy_lg_amount",
            "buy_md_amount",
            "buy_sm_amount",
        ):
            if col + "_rate" in f:
                check(col, v(col) * 10000, c("amount") * 1000 * v(col + "_rate") * 0.01)
        check(
            "net_sum",
            v("net_amount"),
            v("buy_lg_amount")
            + (
                v("buy_md_amount") + v("buy_sm_amount")
                if s == "moneyflow_ths"
                else v("buy_elg_amount")
            ),
        )
        check("latest", v("latest" if s == "moneyflow_ths" else "close"), c("close"))
    elif s.startswith("stk_auction"):
        check(
            "turnover",
            v("amount"),
            v("vol") * v("price" if s == "stk_auction" else "vwap"),
        )
        if s == "stk_auction":
            check("ratio", v("turnover_rate") * 0.01 * v("float_share") * 1e4, v("vol"))
            check("float", v("float_share"), c("float_share"))
            check("price", v("price"), c("open"))
        else:
            check("price", v("close"), c("open" if s.endswith("_o") else "close"))
    elif s == "margin_detail":
        check("total", v("rqye") + v("rzye"), v("rzrqye"))
        check("qty", v("rqyl") * c("close"), v("rqye"))
    elif s in ("bak_basic", "bak_daily"):
        check("share", v("total_share") * 1e8, c("total_share") * 1e4)
        if s == "bak_daily":
            for a, b, m in [
                ("total_mv", "total_mv", 1e4),
                ("float_mv", "circ_mv", 1e4),
                ("turn_over", "turnover_rate", 1),
                ("amount", "amount", 10),
                ("vol", "vol", 1),
                ("pct_change", "pct_chg", 1),
                ("change", "change", 1),
            ]:
                check(a, v(a) * m, c(b))
            check("orders", v("selling") + v("buying"), c("vol"))
        else:
            check("reserved", v("reserved"), v("reserved_pershare") * v("total_share"))
            check("undp", v("undp"), v("per_undp") * v("total_share"))
    elif s == "margin_coll":
        check("balance", v("qty"), v("pre_qty") + v("change_qty"))
        check("mv", v("total_mcap") * 1e8, c("total_mv") * 1e4)
        check("ratio", v("guar_ratio") * 0.01 * v("total_mcap"), v("guar_mcap"))
    elif s == "after_hours":
        check("turnover", v("ah_vol") * 100 * c("close"), v("ah_amount") * 1000)
    elif s == "stk_premarket":
        for a in ["total_share", "float_share", "pre_close"]:
            check(a, v(a), c(a))
    elif s == "cyq_perf":
        check("avg", v("cost_50pct"), v("weight_avg"))
        check("close", v("weight_avg"), c("close"))
        check("winner", v("winner_rate"), np.ones(len(f)))
    elif s == "stk_factor_pro":
        for k in ["open", "close", "high", "low"]:
            check(k, v(k + "_hfq"), v("adj_factor") * c(k))
        check("turnover", v("turnover_rate_f"), c("turnover_rate_f"))
    elif s == "basic_extra":
        for k in ["turnover_rate_f", "volume_ratio"]:
            check(k, v(k), c(k))
    elif s == "stk_ah_comparison":
        check("premium", v("ah_comparison"), v("ah_premium") * 0.01 + 1)
    elif s == "tech_raw":
        check("sma", v("ma_bfq_5"), c("close"))
    elif s in ("tech_forward", "tech_classic"):
        if s == "tech_classic":
            check("pct_change", v("pct_change"), c("pct_chg"))
            for key in ("open", "close", "high", "low"):
                check(key + "_hfq", v(key + "_hfq"), v("adj_factor") * c(key))
        for col in f.columns:
            if (
                col.startswith("base_")
                and col[5:] in f
                and col[5:] not in ("trade_date", "ts_code")
            ):
                check(col[5:], v(col[5:]), v(col))
    elif s in ("slb_sec", "slb_len_mm"):
        check("balance", v("end_bal"), v("cls_inv") * c("close"))
    elif s in ("ths_upper", "ths_lower", "ths_break", "ths_streak", "ths_sprint"):
        check("sealed", v("limit_amount"), v("price") * v("limit_order"))
        check("close", v("price"), c("close"))
        check("return", v("pct_chg"), c("pct_chg"))
        check("float", v("free_float"), c("circ_mv") * 1e4)
        check("free", v("free_float"), c("free_share") * c("close") * 1e4)
        check("total", v("sum_float"), c("total_mv") * 1e4)
        check("value", v("turnover"), c("amount") * 1000)
    elif s == "kpl_list":
        check("float", v("free_float"), c("circ_mv") * 1e4)
        check("free", v("free_float"), c("free_share") * c("close") * 1e4)
        check("value", v("amount"), c("amount") * 1000)


def _day(data, name, daily, basic, samples):
    mapped = data._research.bse_aliases
    paths = _files(data, name)
    common = sorted(set(paths) & daily.keys() & basic.keys())
    if not common:
        return {}
    series = Ratios()
    for i in np.linspace(0, len(common) - 1, min(samples, len(common)), dtype=int):
        d = common[i]

        def main(source, day):
            return _load(source[day], mapped).select(
                "ts_code",
                pl.exclude("ts_code", "trade_date", "_fetched_at").name.prefix("base_"),
            )

        q = main(daily, d)
        b = main(basic, d).drop("base_close", strict=False)
        f = _load(paths[d], mapped).join(q, on="ts_code").join(b, on="ts_code")
        _evaluate(name, f, series.add)
    return series.summary()


def _period(data, key, daily, samples):
    def period(d):
        return d[:6] if "month" in key else date.fromisoformat(d).isocalendar()[:2]

    by_period = defaultdict(list)
    for d in sorted(daily):
        by_period[period(d)].append(d)
    paths = _files(data, key)
    days = sorted(paths)
    ratios = Ratios()
    positions = np.linspace(0, len(days) - 1, min(samples, len(days)), dtype=int)
    for i in positions:
        d = days[i]
        frame = pl.concat(
            [
                pl.read_parquet(
                    daily[dd],
                    columns=[
                        "ts_code",
                        "trade_date",
                        "vol",
                        "amount",
                        "open",
                        "high",
                        "low",
                        "close",
                    ],
                )
                for dd in by_period[period(d)]
                if dd <= d
            ],
            how="vertical_relaxed",
        )
        frame = aliases(frame, bse=data._research.bse_aliases)
        agg = frame.group_by("ts_code").agg(
            pl.col("vol").sum().alias("daily_vol"),
            pl.col("amount").sum().alias("daily_amount"),
            pl.col("open").first().alias("daily_open"),
            pl.col("high").max().alias("daily_high"),
            pl.col("low").min().alias("daily_low"),
            pl.col("close").last().alias("daily_close"),
        )
        x = _load(paths[d], data._research.bse_aliases).join(agg, on="ts_code")
        refreshed = key.startswith("check_")
        # 每日更新版的 end_date 多为事后重算时点。只事后检查交易标签对应的数据尺度，
        # 不用它们构造历史因子，早于标签的截断行不参与本次比较。
        if refreshed:
            x = x.filter(pl.col("end_date") >= pl.col("trade_date"))
        for col in ("open", "high", "low", "close"):
            ratios.add(col, x[col], x["daily_" + col])
        ratios.add("vol", x["vol"], x["daily_vol"] * (1 if refreshed else 100))
        ratios.add(
            "amount", x["amount"], x["daily_amount"] * (1 if refreshed else 1000)
        )
        ratios.add(
            "pct_chg",
            x["pct_chg"],
            x["change"] / x["pre_close"] * (100 if refreshed else 1),
        )
    return ratios.summary()


def _funds(data, samples):
    """用申赎单位、规模、净值、日线和集合竞价相互核对。旧交易日与公告日不混用。"""
    series = Ratios()
    daily = _files(data, "pcf_quote")
    size = _files(data, "pcf_size")
    for name in (
        "pcf_size",
        "pcf_share",
        "pcf_auction",
        "pcf_quote",
        "etf_bs_sh_detail",
        "etf_bs_sz_detail",
    ):
        paths = _files(data, name)
        days = sorted(set(paths) & daily.keys() & size.keys())
        for i in np.linspace(0, len(days) - 1, min(samples, len(days)), dtype=int):
            d = days[i]

            def raw(key, day=d):
                return pl.read_parquet(key[day]).drop("_fetched_at", strict=False)

            t = raw(paths)
            if name == "pcf_quote":
                series.add(
                    "close_turnover", t["amount"] * 1000, t["vol"] * 100 * t["close"]
                )
                series.add("pct_chg", t["pct_chg"], t["change"] / t["pre_close"] * 100)
            elif name == "pcf_auction":
                series.add("auction_turnover", t["vol"] * t["price"], t["amount"])
                q = t.join(raw(daily), on=["ts_code", "trade_date"])
                series.add("auction_open", q["price"], q["open"])
            elif name == "pcf_size":
                series.add("nav_size", t["nav"] * t["total_share"], t["total_size"])
                q = t.join(raw(daily), on=["ts_code", "trade_date"])
                series.add("price", q["close"], q["close_right"])
            elif name == "pcf_share":
                q = t.join(raw(size), on=["ts_code", "trade_date"])
                series.add("share", q["fd_share"], q["total_share"])
            else:
                series.add(
                    name + "_unit",
                    t["nav"] * t["creation_redemption_unit"],
                    t["navpercu"],
                )
                q = t.join(raw(size), on=["ts_code", "trade_date"])
                series.add(name + "_nav", q["nav"], q["nav_right"])
    return series.summary()


def _context(data):
    """日度两融与交易所合计、月报余额、全 A 成交额核验。先在有值日聚合，避免缺失作零。"""

    def source(name):
        f = data.context_table(name)
        return f.filter(pl.col("snapshot") == 0)

    m = source("margin_mkt_d").sort("source_date")
    per_exchange = (
        source("margin")
        .group_by("source_date")
        .agg(pl.col("rzrqye").sum().alias("agg"))
    )
    m = m.join(per_exchange, on="source_date")
    p = data.panel(
        ["amount", "is_listed", "volume", "total_market_cap"], include_actions=False
    )

    def sums(label, members=slice(None)):
        chunks = []
        for i in range(0, len(p.dates), 120):
            view = np.s_[i : i + 120, members]
            chunks.append(
                np.nansum(
                    np.where(p["is_listed"][view], p[label][view], np.nan), axis=1
                )
            )
        return np.concatenate(chunks)

    total = sums("amount")
    m = m.join(pl.DataFrame({"source_date": p.dates, "total": total}), on="source_date")
    rows = Ratios()
    rows.add("reported_to_exchanges", m["total_balance"], m["agg"])
    rows.add("sum", m["fin_balance"] + m["sec_balance"], m["total_balance"])
    rows.add("trade_parts", m["fin_buy_amt"] + m["sec_sell_amt"], m["total_trade_amt"])
    for y, f in m.group_by(pl.col("source_date").str.head(4).alias("year")):
        rows.add(
            "ratio_to_turnover_" + y[0],
            f["trade_amt_ratio"],
            f["total_trade_amt"] / f["total"],
        )
    end = (
        m.sort("source_date")
        .group_by(pl.col("source_date").str.head(6).alias("month"))
        .agg(pl.col("total_balance", "maintenance_ratio").last())
    )
    monthly = (
        source("margin_mkt_m")
        .with_columns(pl.col("source_date").str.head(6).alias("month"))
        .join(end, on="month")
    )
    rows.add("monthly_balance", monthly["rzrqye"], monthly["total_balance"])
    rows.add(
        "ratio_to_monthly_maintenance",
        monthly["maintenance_ratio"],
        monthly["avg_maint_ratio"],
    )
    f = source("moneyflow_mkt_dc").join(
        pl.DataFrame({"source_date": p.dates, "daily_amount": total}), on="source_date"
    )
    rows.add(
        "market_dc_parts", f["buy_elg_amount"] + f["buy_lg_amount"], f["net_amount"]
    )
    rows.add(
        "market_dc_rate", f["net_amount"], f["net_amount_rate"] * f["daily_amount"]
    )
    h = source("moneyflow_hsgt")
    rows.add("north_sum", h["hgt"] + h["sgt"], h["north_money"])
    rows.add("south_sum", h["ggt_ss"] + h["ggt_sz"], h["south_money"])
    sz = source("sz_daily_info").filter(pl.col("ts_code") == "股票")
    aggregate = source("daily_info").filter(pl.col("ts_code") == "SZ_MARKET")
    same = sz.join(aggregate, on="source_date")
    for col in ("amount", "vol", "total_share", "float_share", "total_mv", "float_mv"):
        rows.add("shenzhen_" + col, same[col], same[col + "_right"])
    # 按日期分段求和，避免重复分配整个二十年面板的中间数组。
    for exchange, code in [("SZ", "SZ_MARKET"), ("SH", "SH_A")]:
        info = source("daily_info").filter(pl.col("ts_code") == code)
        members = np.char.endswith(p.symbols.astype(str), "." + exchange)
        for key, label in (
            ("amount", "amount"),
            ("vol", "volume"),
            ("total_mv", "total_market_cap"),
        ):
            totals = sums(label, members)
            check = info.join(
                pl.DataFrame({"source_date": p.dates, "daily": totals}),
                on="source_date",
            )
            rows.add(exchange.lower() + "_reported_" + key, check[key], check["daily"])
    return rows.summary()


def _filings(data):
    """预告上年归母、业绩快报及财报原值的同主体、同期尺度。"""

    def load(name, cols):
        pieces = []
        for path in _files(data, name).values():
            frame = pl.read_parquet(path, columns=["ts_code", "end_date", *cols])
            frame = frame.with_columns(
                pl.col("ts_code").replace(data._research.bse_aliases),
                *(value(c).alias(c) for c in cols),
            )
            pieces.append(frame)
        if not pieces:
            return None
        return pl.concat(pieces, how="vertical_relaxed").unique(
            ["ts_code", "end_date"], keep="none"
        )

    income = load("income_wide", ["n_income_attr_p", "revenue", "operate_profit"])
    forecast = load(
        "forecast_wide", ["last_parent_net", "net_profit_min", "net_profit_max"]
    )
    express = load(
        "express_wide", ["n_income", "revenue", "operate_profit", "yoy_net_profit"]
    )
    result = Ratios()
    if income is None or forecast is None or express is None:
        return {}
    prior = income.select(
        "ts_code",
        (pl.col("end_date").cast(pl.Int32) + 10000).cast(pl.String).alias("end_date"),
        pl.col("n_income_attr_p").alias("prior_parent"),
    )
    f = forecast.join(prior, on=["ts_code", "end_date"])
    result.add("forecast_prior_parent", f["last_parent_net"] * 1e4, f["prior_parent"])
    e = express.join(income, on=["ts_code", "end_date"]).join(
        prior, on=["ts_code", "end_date"]
    )
    result.add("express_prior_parent", e["yoy_net_profit"], e["prior_parent"])
    result.add("express_net", e["n_income"], e["n_income_attr_p"])
    for key in ("revenue", "operate_profit"):
        result.add("express_" + key, e[key], e[key + "_right"])
    return result.summary()


def check(data, samples=65):
    if samples < 1:
        raise ValueError("抽样天数需为正")
    daily, basic = _files(data, "daily"), _files(data, "daily_basic")
    result = {k: _day(data, k, daily, basic, samples) for k in DAY_SOURCES}
    periods = (
        "weekly",
        "monthly",
        "check_week_basis",
        "check_week_adjusted",
        "check_month_basis",
        "check_month_adjusted",
    )
    result.update({k: _period(data, k, daily, samples) for k in periods})
    result["funds"] = _funds(data, samples)
    result["context"] = _context(data)
    result["filings"] = _filings(data)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root")
    p.add_argument("--samples", type=int, default=65)
    args = p.parse_args()
    result = check(ad.open(args.root, stock_fields="raw"), args.samples)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
