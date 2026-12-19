"""个股资金流。长表和面板走同一套换码、时间与单位规则。"""

import numpy as np
import polars as pl

from .aliases import canonical
from .catalog import FLOW_COLUMNS, FLOW_SIZES
from .research_archive import check_policy

SIZES = dict(zip(FLOW_SIZES.values(), ("小单", "中单", "大单", "特大单"), strict=True))
FLOW_RAW = {dest: (src, scale) for src, (dest, scale) in FLOW_COLUMNS.items()}
FLOW_DIFF = {
    f"mf_net_{size}_amount": (f"mf_buy_{size}_amount", f"mf_sell_{size}_amount")
    for size in SIZES
}
TOTALS = {
    side: tuple(f"mf_{side}_{size}_amount" for size in SIZES)
    for side in ("buy", "sell")
}
MAIN = ("mf_net_large_amount", "mf_net_xlarge_amount")
FLOW_HELP = {
    f"mf_{side}_{size}_{metric}": (unit, f"{cn}{action}{what}")
    for size, cn in SIZES.items()
    for side, action in (("buy", "买入"), ("sell", "卖出"))
    for metric, what, unit in (("amount", "金额", "元"), ("volume", "数量", "股"))
}
FLOW_HELP.update(
    {
        f"mf_net_{size}_amount": ("元", f"{cn}买入额减卖出额")
        for size, cn in SIZES.items()
    }
)
FLOW_HELP.update(
    mf_net_volume=("股", "源净流入量，不以各档轧差替代"),
    mf_net_amount=("元", "源净流入额，不以各档轧差替代"),
    mf_net_main_amount=("元", "大单和特大单合计净买入额"),
    mf_reconciled=(
        "标记",
        "买卖两侧合计与日成交额各自偏差在 1% 内为 1，超出为 0，无法判断为空",
    ),
)


def files(archive, start, end, policy):
    check_policy(policy)
    groups = archive.versions("moneyflow")
    if not groups:
        raise FileNotFoundError(
            "缺少个股资金流，请运行 python -m ashare.data sync-research --datasets moneyflow"
        )
    for day, versions in groups.items():
        if (start and day < start) or (end and day > end):
            continue
        # 有当日观测则用当日最后一次，回填只在披露代理模式下允许用最初的历史快照。
        snapshots = [v for v in versions if v.day == day]
        if snapshots:
            yield snapshots[-1]
        elif policy == "disclosed" and versions[0].rows:
            yield versions[0]


def flow_table(
    archive, start=None, end=None, symbols=None, *, policy="disclosed", columns=None
):
    columns = list(FLOW_RAW) if columns is None else list(columns)
    paths = [rev.path for rev in files(archive, start, end, policy)]
    if not paths:
        return pl.DataFrame(
            schema={
                "symbol": pl.String,
                "date": pl.String,
                **dict.fromkeys(columns, pl.Float64),
            }
        ).lazy()
    exprs = [
        (pl.col(FLOW_RAW[k][0]).cast(pl.Float64) * FLOW_RAW[k][1]).alias(k)
        for k in columns
    ]
    # 不同日的整数、浮点或全空列类型可能不同，先投影并统一类型。
    raw = pl.concat(
        [
            pl.scan_parquet(path).select("ts_code", "trade_date", *exprs)
            for path in paths
        ]
    )
    mapped = canonical(raw, "moneyflow", archive.primary.aliases).rename(
        {"ts_code": "symbol", "trade_date": "date"}
    )
    if symbols is not None:
        mapped = mapped.filter(pl.col("symbol").is_in(list(symbols)))
    return mapped


def flow_arrays(archive, base, names, policy):
    """避免按股票拼表，每个年度块只进行一次坐标映射。不跨日填充。"""
    wanted = set(names)
    columns = wanted.intersection(FLOW_RAW)
    if "mf_net_main_amount" in wanted:
        wanted.update(MAIN)
    for key in wanted.intersection(FLOW_DIFF):
        columns.update(FLOW_DIFF[key])
    if "mf_reconciled" in wanted:
        columns.update(*TOTALS.values())
    out = {k: np.full(base.shape, np.nan) for k in names}
    if not len(base.dates) or not len(base.symbols):
        return out
    day_index = pl.DataFrame({"date": base.dates, "_r": np.arange(len(base.dates))})
    code_index = pl.DataFrame(
        {"symbol": base.symbols, "_c": np.arange(len(base.symbols))}
    )
    supported = ~np.char.endswith(base.symbols, ".BJ")
    for start in range(0, len(base.dates), 244):
        first = str(base.dates[start])
        last = str(base.dates[min(start + 244, len(base.dates)) - 1])
        f = flow_table(
            archive, first, last, policy=policy, columns=sorted(columns)
        ).collect()
        if not f.height:
            continue
        f = f.join(day_index, on="date").join(code_index, on="symbol")
        if f.select(pl.struct("_r", "_c").is_duplicated().any()).item():
            raise ValueError("资金流换码后同一交易日和证券存在重复记录")
        r, c = f["_r"].to_numpy(), f["_c"].to_numpy()
        # 北交所部分日期有记录，但量额口径不同、净值可能整列为零。长表保留原数供核对。
        ok = base["is_listed"][r, c] & base["has_quote"][r, c] & supported[c]
        r, c = r[ok], c[ok]
        values = {k: f[k].to_numpy()[ok] for k in columns}
        for key in wanted.intersection(FLOW_DIFF):
            buy, sell = FLOW_DIFF[key]
            values[key] = values[buy] - values[sell]
        if "mf_net_main_amount" in wanted:
            values["mf_net_main_amount"] = values[MAIN[0]] + values[MAIN[1]]
        if "mf_reconciled" in wanted:
            amount = base["amount"][r, c].astype(float)
            buy, sell = (sum(values[k] for k in group) for group in TOTALS.values())
            diff = np.maximum(abs(buy - amount), abs(sell - amount))
            values["mf_reconciled"] = np.where(
                np.isfinite(diff) & np.isfinite(amount) & (amount > 0),
                (diff <= 0.01 * amount).astype(float),
                np.nan,
            )
        for k, a in out.items():
            a[r, c] = values[k]
    return out
