"""按指定交易日截取可见市场序列，同时供独立下载器使用。"""

import polars as pl

MARKET_KEYS = {
    "margin": "exchange_id",
    **dict.fromkeys(("index_dailybasic", "daily_info", "sz_daily_info"), "ts_code"),
    **dict.fromkeys(
        (
            "slb_len",
            "margin_mkt_d",
            "margin_mkt_m",
            "moneyflow_mkt_dc",
            "moneyflow_hsgt",
            "stk_account",
        )
    ),
}
DELAY = {"stk_account": 7, "margin_mkt_m": 31}


def visible_history(name, frame, as_of, dates):
    """返回含决策日在内已可见的各归属日最新快照，不做跨期填充。"""
    if name not in MARKET_KEYS:
        raise ValueError("只有历史市场序列支持 as_of，现况和核查表不可回填")
    if not isinstance(as_of, str) or as_of not in dates:
        raise ValueError("as_of 必须为当前面板的交易日，格式为 YYYYMMDD")
    key = MARKET_KEYS[name]
    by = ["source_date", *([key] if key else [])]
    # 先截断版本，后面发生的变更不参与去重和核对。
    f = frame.filter(pl.col("available_on") <= as_of)
    if not len(f):
        return f
    known = pl.col("available_on")
    reported = pl.col("source_date").str.to_date("%Y%m%d", strict=True)
    earliest = reported + pl.duration(days=DELAY.get(name, 0))
    seq = pl.col("snapshot")
    bad = (
        pl.any_horizontal(pl.col(k).is_null() for k in [*by, "snapshot"])
        | (seq < 0)
        | ~known.is_in(list(dates))
        | (known.str.to_date("%Y%m%d", strict=True) <= earliest)
        | (
            (seq > 0)
            & (pl.col("first_seen").is_null() | (known <= pl.col("first_seen")))
        )
    )
    if f.select(bad.any()).item():
        raise ValueError(f"{name} 市场键、修订号或可用时点不合法")
    if f.n_unique([*by, "snapshot"]) != len(f):
        raise ValueError(f"{name} 同一归属日和市场键存在重复修订号")
    return f.sort([*by, "snapshot"]).unique(subset=by, keep="last", maintain_order=True)
