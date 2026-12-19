"""用基础行情独立核对收盘状态与资金流。保留供方编码，按市场、年份给出差异。"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl

import ashare.data as ad
from ashare.data.stock_fields import Published
from ashare.paths import dataset_dir


def _rows(p, f):
    di = {v: i for i, v in enumerate(p.dates)}
    ci = {v: i for i, v in enumerate(p.symbols)}
    d = np.array([di[t] for t in f["trade_date"]], dtype=np.int32)
    c = np.array([ci[s] for s in f["ts_code"]], dtype=np.int32)
    if len(np.unique(d * len(ci) + c)) != len(d) or not p["is_listed"][d, c].all():
        raise ValueError("未上市或重复的证券日")
    return d, c


def _count(symbols, cols, checks):
    out = {}
    for market in ("SH", "SZ", "BJ"):
        mask = np.char.endswith(symbols, "." + market)[cols]
        out[market] = Counter(
            {k: int(np.count_nonzero(mask & v)) for k, v in checks.items()}
        )
    return out


def _close(p, f):
    d, c = _rows(p, f)
    status = f["close_limit_status"].to_numpy()
    valid = np.isin(status, np.arange(7))
    flag = {
        "up_limit": (2, 3),
        "down_limit": (5, 6),
        "one_price_up": (3,),
        "one_price_down": (6,),
    }
    for name, numbers in flag.items():
        expected = np.where(valid, np.isin(status, numbers), np.nan)
        if not np.array_equal(f["close_" + name].to_numpy(), expected, equal_nan=True):
            raise ValueError(f"{name} 编码拆分不符")
    price, previous, high, low, up, down = (
        p[k][d, c].astype(float)
        for k in (
            "close",
            "previous_close",
            "high",
            "low",
            "upper_limit",
            "lower_limit",
        )
    )
    active = p["has_quote"][d, c] & (price > 0)
    signed = active & (previous > 0) & valid
    # 价格均以元计，半分以内按相同报价处理。没有可比价格的股票日单独计数。
    direction = np.select(
        [price - previous > 0.00499, previous - price > 0.00499], [1, -1], default=0
    )
    label = np.select(
        [np.isin(status, [1, 2, 3]), np.isin(status, [4, 5, 6])], [1, -1], default=0
    )
    checks = {
        "observed": np.isfinite(status),
        "unknown": np.isfinite(status) & ~valid,
        "signed": signed,
        "direction_mismatch": signed & (label != direction),
        "without_quote": ~active,
    }
    for key, cap, a, b in [("up", up, 2, 3), ("down", down, 5, 6)]:
        compare = active & valid & (cap > 0) & (cap < 999000)
        reached = np.abs(price - cap) < 0.005
        declared = np.isin(status, [a, b])
        one = (high > 0) & (low > 0) & (np.abs(high - low) < 0.005)
        checks.update(
            {
                key + "_compared": compare,
                key + "_declared": compare & declared,
                key + "_reached": compare & reached,
                key + "_declared_only": compare & declared & ~reached,
                key + "_price_only": compare & ~declared & reached,
                key + "_one_declared": compare & (status == b),
                key + "_one_range_diff": compare
                & (status == b)
                & (low > 0)
                & (high > 0)
                & ~one,
            }
        )
    return _count(p.symbols, c, checks)


def _flow(p, f):
    d, c = _rows(p, f)
    amount = p["amount"][d, c].astype(float)
    if np.any(np.char.endswith(p.symbols, ".BJ")[c]) or not p["has_quote"][d, c].all():
        raise ValueError("标准资金流存在范围外证券日")
    sides = []
    for side in ("buy", "sell"):
        columns = [
            f["mf_" + side + "_" + x + "_amount"].to_numpy()
            for x in ("small", "medium", "large", "xlarge")
        ]
        sides.append(np.sum(np.vstack(columns), axis=0))
    comparable = (
        (amount > 0)
        & np.isfinite(amount)
        & np.isfinite(sides[0])
        & np.isfinite(sides[1])
    )
    buy, sell = (np.abs(x - amount) <= amount * 0.01 for x in sides)
    expected = np.where(comparable, buy & sell, np.nan)
    if not np.array_equal(f["mf_reconciled"].to_numpy(), expected, equal_nan=True):
        raise ValueError("资金流两侧金额对账标记不符")
    for size in ("small", "medium", "large", "xlarge"):
        name = size + "_amount"
        if not np.array_equal(
            (f["mf_buy_" + name] - f["mf_sell_" + name]).to_numpy(),
            f["mf_net_" + name].to_numpy(),
            equal_nan=True,
        ):
            raise ValueError(f"订单档净额不符 {size}")
    if not np.array_equal(
        (f["mf_net_large_amount"] + f["mf_net_xlarge_amount"]).to_numpy(),
        f["mf_net_main_amount"].to_numpy(),
        equal_nan=True,
    ):
        raise ValueError("主力净额不符")
    return _count(
        p.symbols,
        c,
        dict(
            rows=np.ones(len(d), bool),
            comparable=comparable,
            matched=comparable & buy & sell,
            buy_only_mismatch=comparable & ~buy & sell,
            sell_only_mismatch=comparable & buy & ~sell,
            both_mismatch=comparable & ~buy & ~sell,
        ),
    )


def _exceptions(p, frame):
    """只用行情与排除记录重算比值和两个不同的假设，不借用导出端表达式。"""
    f = frame.rename({"source_date": "trade_date"})
    d, c = _rows(p, f)
    bse = np.char.endswith(p.symbols, ".BJ")[c]
    quoted = p["has_quote"][d, c]
    if (
        np.any(~bse & quoted)
        or not np.array_equal(f["is_bse"].to_numpy(), bse)
        or not np.array_equal(f["has_quote"].to_numpy(), quoted)
    ):
        raise ValueError("资金流排除范围不符")
    metrics = dict(
        rows=np.ones(len(d), bool),
        no_quote=~quoted,
        net_zero=f["audit_net_amount"].to_numpy() == 0,
    )
    for k in ("amount", "volume"):
        q = p[k][d, c].astype(float)
        valid = quoted & np.isfinite(q) & (q > 0)
        totals = []
        for side in ("buy", "sell"):
            x = np.vstack(
                [
                    f[f"audit_{side}_{size}_{k}"].to_numpy()
                    for size in ("small", "medium", "large", "xlarge")
                ]
            ).sum(axis=0)
            totals.append(x)
            ratio = np.divide(
                x, q, out=np.full_like(q, np.nan), where=valid & np.isfinite(x)
            )
            if not np.array_equal(
                f[f"{side}_ratio_{k}"].to_numpy(), ratio, equal_nan=True
            ):
                raise ValueError(f"排除记录 {side} {k} 比例不符")
        buy, sell = totals
        ok = valid & np.isfinite(buy) & np.isfinite(sell)
        metrics[k + "_comparable"] = ok
        for mode, err in (
            ("dual", np.maximum(abs(buy - q), abs(sell - q))),
            ("sum", abs(buy + sell - q)),
        ):
            col = f"{mode}_{k}_ok"
            expected = np.where(ok, err <= 0.01 * q, np.nan)
            if not np.array_equal(f[col].to_numpy(), expected, equal_nan=True):
                raise ValueError(f"排除记录 {col} 不符")
            metrics[col] = expected == 1
    metrics["sum_both_ok"] = metrics["sum_amount_ok"] & metrics["sum_volume_ok"]
    return _count(p.symbols, c, metrics)


def _source_flow(data, p, standard, exceptions):
    """从归档直接读原列和修订快照，独立复算单位、去向和缺失。"""
    from ashare.data.aliases import canonical

    codes = {"sm": "small", "md": "medium", "lg": "large", "elg": "xlarge"}
    convert = {}
    for unit, suffix, scale in (("vol", "volume", 100), ("amount", "amount", 10000)):
        convert["net_mf_" + unit] = ("net_" + suffix, scale)
        for code, name in codes.items():
            for side in ("buy", "sell"):
                convert[f"{side}_{code}_{unit}"] = (f"{side}_{name}_{suffix}", scale)
    values = [name for name, _ in convert.values()]
    keys = ["trade_date", "ts_code"]
    parts = []
    observed = {}
    for day, group in data._research.versions("moneyflow").items():
        if not p.dates[0] <= day <= p.dates[-1]:
            continue
        selected = next((v for v in reversed(group) if v.day == day), group[0])
        if not selected.rows:
            continue
        observed[day] = selected.day
        parts.append(
            pl.read_parquet(selected.path, columns=[*keys, *convert]).select(
                *keys,
                *[
                    (pl.col(key).cast(pl.Float64) * scale).alias(name)
                    for key, (name, scale) in convert.items()
                ],
            )
        )
    if not parts:
        if len(standard) or len(exceptions):
            raise ValueError("无来源的资金流记录")
        return Counter()
    f = canonical(pl.concat(parts), "moneyflow", data._research.primary.aliases)
    r, c = np.nonzero(p["is_listed"])
    base = pl.DataFrame(
        {
            "trade_date": p.dates[r],
            "ts_code": p.symbols[c],
            "keep": p["has_quote"][r, c] & ~np.char.endswith(p.symbols, ".BJ")[c],
        }
    )
    joined = f.join(base, on=keys, validate="1:1")
    keep = pl.col("keep")
    active = pl.any_horizontal(pl.col(name).is_finite() for name in values)
    for table, prefix, selected in (
        (standard, "mf_", keep & active),
        (exceptions.rename({"source_date": "trade_date"}), "audit_", ~keep),
    ):
        expected = joined.filter(selected).select(*keys, *values).sort(keys)
        actual = table.select(
            *keys, *[pl.col(prefix + k).alias(k) for k in values]
        ).sort(keys)
        if not expected.equals(actual):
            raise ValueError(f"{p.dates[0]} {prefix} 资金流源列、单位、键或缺失不符")
    if exceptions["observed_on"].to_list() != [
        observed[k] for k in exceptions["source_date"]
    ]:
        raise ValueError("排除记录的观测日期不符")
    return Counter(
        rows=len(f),
        outside=len(f) - len(joined),
        standard=len(standard),
        excluded=len(exceptions),
        blank=len(joined) - len(standard) - len(exceptions),
        checked_values=(len(standard) + len(exceptions)) * len(values),
    )


def verify(data, release, *, with_source=False):
    exceptions = pl.read_parquet(release.file("context/flow_exceptions.parquet"))
    if (
        exceptions["source_date"].null_count()
        or not exceptions["source_date"].is_in(data._meta["dates"]).all()
    ):
        raise ValueError("资金流排除记录日期越界")
    report = {"flow_exceptions": dict(years={}, total=Counter())}
    if with_source:
        report["source_flow"] = dict(years={}, total=Counter())
    for year in release.meta["years"]:
        dates = [d for d in data._meta["dates"] if d.startswith(year)]
        p = data.panel(
            [
                "is_listed",
                "has_quote",
                "amount",
                "volume",
                "close",
                "previous_close",
                "high",
                "low",
                "upper_limit",
                "lower_limit",
            ],
            dates[0],
            dates[-1],
            include_actions=False,
        )
        group = exceptions.filter(pl.col("source_date").str.starts_with(year))
        section = report["flow_exceptions"]
        section["years"][year] = _exceptions(p, group)
        for counts in section["years"][year].values():
            section["total"].update(counts)
        for name, sub, fn in [
            ("close", "equity/basic_extra", _close),
            ("flow", "moneyflow", _flow),
        ]:
            f = pl.read_parquet(release.file(f"{sub}/{year}.parquet"))
            section = report.setdefault(name, dict(years={}, total=Counter()))
            section["years"][year] = items = fn(p, f)
            for v in items.values():
                section["total"].update(v)
            if with_source and name == "flow":
                src = report["source_flow"]
                src["years"][year] = _source_flow(data, p, f, group)
                src["total"].update(src["years"][year])
            del f
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--fields-root", type=Path)
    parser.add_argument(
        "--with-source",
        action="store_true",
        help="按 18 个源列逐值核对标准面板及排除记录，需要原始归档",
    )
    args = parser.parse_args()
    data = ad.open(args.root, stock_fields="raw")
    release = Published(
        dataset_dir("cn", root=args.fields_root or args.root) / "stock_fields",
        data._meta,
    )
    release.require()
    print(
        json.dumps(
            dict(
                version=release.version,
                checks=verify(data, release, with_source=args.with_source),
            ),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
