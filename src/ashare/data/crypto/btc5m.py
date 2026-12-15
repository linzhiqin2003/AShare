"""只读接入外部 BTC 高颗粒度数据集（币安 1s/1m 现货与 Polymarket 5 分钟合约及 L2 盘口）。

通过 ``ashare.paths.dataset_dir("crypto_btc5m")``（本地忽略的 ``LOCATION.json`` 指针或显式 ``root``）
零拷贝只读挂载，绝不向来源目录写入任何文件。输出的 1m/5m 现货 K 线可直接传入
``ashare.backtest.crypto.crypto_minute_market``，秒线、合约结算与 L2 盘口供 Polymarket
五分钟合约研究直接使用。
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import polars as pl

from ashare.paths import dataset_dir

from . import minute
from .timeutil import DAY, HOUR, millis

SECOND = 1_000
MINUTE = 60_000
BATCH_SEC = 28_800  # gamma-*.json / price-*.json 每批 8 小时（96 份 5m 合约）

SUBMINUTE_INTERVALS = {
    "1s": 1 * SECOND,
    "5s": 5 * SECOND,
    "10s": 10 * SECOND,
    "15s": 15 * SECOND,
    "30s": 30 * SECOND,
}

_KLINE_COLS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "count",
    "taker_buy_volume",
    "taker_buy_quote_volume",
    "ignore",
]

_TWAP_STREAMS = {
    "btc-usd": 0,
    "btc-usd-twap-30s-streams": 30,
    "btc-usd-twap-60s-streams": 60,
}

_PERIOD_RE = re.compile(r"^([A-Z0-9]+)-(1s|1m)-(\d{4}-\d{2}(?:-\d{2})?)\.zip$")
_HOUR_PARQUET_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})-(\d{2})\.parquet$")
_BATCH_RE = re.compile(r"^(?:gamma|price)-(\d+)\.json$")


def root_dir(root=None) -> Path:
    """解析 ``crypto_btc5m`` 只读数据目录（指针优先，支持测试显式传 ``root``）。"""
    return dataset_dir("crypto_btc5m", path=root)


def _period_bounds_ms(period: str) -> tuple[int, int]:
    if len(period) == 10:
        dt = datetime.strptime(period, "%Y-%m-%d").replace(tzinfo=UTC)
        start = int(dt.timestamp()) * 1000
        return start, start + DAY
    y, m = map(int, period.split("-"))
    start = int(datetime(y, m, 1, tzinfo=UTC).timestamp()) * 1000
    ny, nm = (y + 1, 1) if m == 12 else (y, m + 1)
    end = int(datetime(ny, nm, 1, tzinfo=UTC).timestamp()) * 1000
    return start, end


def _parse_bar_interval(interval: str | int) -> tuple[str, int]:
    """返回 ``(底层归档周期 '1s'|'1m', 目标周期毫秒)``。"""
    if isinstance(interval, str):
        key = interval.strip().lower()
        if key in SUBMINUTE_INTERVALS:
            return "1s", SUBMINUTE_INTERVALS[key]
        return "1m", minute.parse_interval(key)
    ms = int(interval)
    if ms in SUBMINUTE_INTERVALS.values():
        return "1s", ms
    return "1m", minute.parse_interval(ms)


def _read_vision_zip(path: Path, *, verify_checksum: bool = False) -> pl.DataFrame:
    raw = path.read_bytes()
    if verify_checksum:
        chk = path.with_name(path.name + ".CHECKSUM")
        if not chk.exists():
            raise FileNotFoundError(f"缺少校验文件: {chk}")
        expected = chk.read_text(encoding="utf-8").split()[0]
        actual = hashlib.sha256(raw).hexdigest()
        if actual != expected:
            raise ValueError(f"SHA-256 校验失败: {path.name}")
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        members = zf.namelist()
        if len(members) != 1:
            raise ValueError(f"归档成员数异常: {path.name} -> {members}")
        payload = zf.read(members[0])
    if not payload:
        return pl.DataFrame(schema={c: pl.Float64 for c in _KLINE_COLS[:-1]})
    has_header = not chr(payload[0]).isdigit()
    df = pl.read_csv(
        io.BytesIO(payload),
        has_header=has_header,
        new_columns=_KLINE_COLS,
        schema_overrides={
            "open_time": pl.Int64,
            "open": pl.Float64,
            "high": pl.Float64,
            "low": pl.Float64,
            "close": pl.Float64,
            "volume": pl.Float64,
            "close_time": pl.Int64,
            "quote_volume": pl.Float64,
            "count": pl.Int64,
            "taker_buy_volume": pl.Float64,
            "taker_buy_quote_volume": pl.Float64,
            "ignore": pl.String,
        },
    ).drop("ignore")
    # 币安 2025 起把现货 K 线时间戳由毫秒切换为微秒，这里统一归一化到 UTC 毫秒。
    return df.with_columns(
        pl.when(pl.col("open_time") >= 10**14)
        .then(pl.col("open_time") // 1000)
        .otherwise(pl.col("open_time"))
        .alias("open_time"),
        pl.when(pl.col("close_time") >= 10**14)
        .then(pl.col("close_time") // 1000)
        .otherwise(pl.col("close_time"))
        .alias("close_time"),
    )


def _aggregate_subminute(df: pl.DataFrame, bar_ms: int) -> pl.DataFrame:
    expected = bar_ms // SECOND
    if df.is_empty():
        return pl.DataFrame(
            schema={
                "time": pl.Int64,
                "open": pl.Float64,
                "high": pl.Float64,
                "low": pl.Float64,
                "close": pl.Float64,
                "volume": pl.Float64,
                "quote_volume": pl.Float64,
                "count": pl.Int64,
                "taker_buy_volume": pl.Float64,
                "taker_buy_quote_volume": pl.Float64,
                "seconds": pl.UInt32,
                "complete": pl.Boolean,
            }
        )
    ordered = df if df["open_time"].is_sorted() else df.sort("open_time")
    return (
        ordered.with_columns(((pl.col("open_time") // bar_ms) * bar_ms).alias("time"))
        .group_by("time", maintain_order=True)
        .agg(
            pl.col("open").first(),
            pl.col("high").max(),
            pl.col("low").min(),
            pl.col("close").last(),
            pl.col("volume").sum(),
            pl.col("quote_volume").sum(),
            pl.col("count").sum(),
            pl.col("taker_buy_volume").sum(),
            pl.col("taker_buy_quote_volume").sum(),
            pl.len().alias("seconds"),
        )
        .with_columns((pl.col("seconds") == expected).alias("complete"))
    )


def _strict_spot_order(df: pl.DataFrame, bar_ms: int) -> bool:
    """核对实际毫秒列和包间边界。长周期求和对内存布局敏感，沿用完整排序。"""
    # 小批聚合重复运行的浮点和也可能不同，不改变这类输入的排序路径。
    if bar_ms not in (SECOND, MINUTE) and (
        bar_ms not in (5 * SECOND, 5 * MINUTE) or df.height < 4096
    ):
        return False
    times = df["open_time"]
    return (
        times.dtype == pl.Int64
        # 先筛掉乱序的重叠归档，再分配相邻比较的掩码，排除相等的时间戳。
        and times.is_sorted()
        # 有空值时即使可见数值相同，重组后的 IPC 字节也可能不同。
        and not any(df.null_count().row(0))
        and (times[1:] > times[:-1]).all()
        and (bar_ms != 5 * SECOND or (times % SECOND == 0).all())
    )


def load_spot_bars(
    start=None,
    end=None,
    *,
    interval: str | int = "1m",
    symbol: str = "BTCUSDT",
    root=None,
    verify_checksum: bool = False,
) -> pl.DataFrame:
    """只读读取币安现货 ``1s`` / ``1m`` 归档，并按需聚合到目标周期（如 ``5m`` / ``5s``）。

    - 按起止时间先裁剪 ``YYYY-MM`` 与 ``YYYY-MM-DD`` 压缩包，仅解压命中区间的归档；
    - 统一输出 UTC 毫秒时间戳；``interval='1m'|'1s'`` 返回含 ``open_time`` 的原始表，
      其他聚合周期返回含 ``time``、``complete`` 的标准表（``5m``/``15m``/``1h`` 与
      ``minute.aggregate`` 完全同构，可直接传给 ``crypto_minute_market(..., frames=...)``）。
    """
    base_dir = root_dir(root)
    base_interval, bar_ms = _parse_bar_interval(interval)
    start_ms = None if start is None else millis(start)
    end_ms = None if end is None else millis(end)
    if start_ms is not None and end_ms is not None and start_ms >= end_ms:
        raise ValueError("start 须严格早于 end")

    candidates: list[tuple[int, str, Path]] = []
    for path in sorted(base_dir.glob(f"{symbol}-{base_interval}-*.zip")):
        m = _PERIOD_RE.match(path.name)
        if not m or m.group(1) != symbol or m.group(2) != base_interval:
            continue
        period = m.group(3)
        p_start, p_end = _period_bounds_ms(period)
        if start_ms is not None and p_end <= start_ms:
            continue
        if end_ms is not None and p_start >= end_ms:
            continue
        # 月包排前、日包排后，若重叠则去重保留后者（日包更新）。
        is_daily = 1 if len(period) == 10 else 0
        candidates.append((is_daily, period, path))

    if not candidates:
        empty = pl.DataFrame(
            schema={
                "open_time": pl.Int64,
                "open": pl.Float64,
                "high": pl.Float64,
                "low": pl.Float64,
                "close": pl.Float64,
                "volume": pl.Float64,
                "close_time": pl.Int64,
                "quote_volume": pl.Float64,
                "count": pl.Int64,
                "taker_buy_volume": pl.Float64,
                "taker_buy_quote_volume": pl.Float64,
            }
        )
        if base_interval == "1m" and bar_ms > MINUTE:
            return minute.aggregate(empty, interval=bar_ms)
        if base_interval == "1s" and bar_ms > SECOND:
            return _aggregate_subminute(empty, bar_ms)
        return empty

    candidates.sort(key=lambda item: (item[0], item[1]))
    frames = [
        _read_vision_zip(p, verify_checksum=verify_checksum) for _, _, p in candidates
    ]
    df = pl.concat(frames, how="vertical")
    if start_ms is not None:
        df = df.filter(pl.col("open_time") >= start_ms)
    if end_ms is not None:
        df = df.filter(pl.col("open_time") < end_ms)
    # 短切片仍保留普通排序的列标记。
    if df.height >= 1024 and _strict_spot_order(df, bar_ms):
        df = df.rechunk().set_sorted("open_time")
    else:
        df = df.unique(subset=["open_time"], keep="last").sort("open_time")

    if base_interval == "1m" and bar_ms > MINUTE:
        return minute.aggregate(df, interval=bar_ms)
    if base_interval == "1s" and bar_ms > SECOND:
        return _aggregate_subminute(df, bar_ms)
    return df


def load_polymarket_contracts(
    start=None,
    end=None,
    *,
    root=None,
    twap_window_s: int | None = None,
    include_clob_first: bool = False,
) -> pl.DataFrame:
    """只读加载 Polymarket BTC 五分钟已结算合约清单（来源 ``gamma-*.json``）。

    逐条核对二元兑付、起止 300s 网格以及 Chainlink ``priceToBeat/finalPrice`` 与结算结果一致性。
    可选过滤 ``twap_window_s=60``（2026-09 起现行 60 秒 TWAP 规则）或附带开窗后首条 CLOB 历史价。
    """
    base_dir = root_dir(root)
    start_ms = None if start is None else millis(start)
    end_ms = None if end is None else millis(end)
    if start_ms is not None and end_ms is not None and start_ms >= end_ms:
        raise ValueError("start 须严格早于 end")

    rows: list[dict] = []
    for path in sorted(base_dir.glob("gamma-*.json")):
        m = _BATCH_RE.match(path.name)
        if not m:
            continue
        batch_sec = int(m.group(1))
        b_start = batch_sec * 1000
        b_end = (batch_sec + BATCH_SEC) * 1000
        if start_ms is not None and b_end <= start_ms:
            continue
        if end_ms is not None and b_start >= end_ms:
            continue

        events = json.loads(path.read_bytes())
        quotes: dict[str, list] = {}
        if include_clob_first:
            qpath = base_dir / f"price-{batch_sec}.json"
            if qpath.exists():
                quotes = json.loads(qpath.read_bytes())

        for slug, rec in events.items():
            t_sec = int(slug.rsplit("-", 1)[-1])
            t_ms = t_sec * 1000
            if start_ms is not None and t_ms < start_ms:
                continue
            if end_ms is not None and t_ms >= end_ms:
                continue

            ev_start = int(datetime.fromisoformat(rec["eventStartTime"]).timestamp())
            ev_end = int(datetime.fromisoformat(rec["endDate"]).timestamp())
            if ev_start != t_sec or ev_end != t_sec + 300 or t_sec % 300 != 0:
                raise ValueError(f"合约起止时间与 slug 不一致: {slug}")

            outcomes = json.loads(rec["outcomes"])
            prices = [float(v) for v in json.loads(rec["outcomePrices"])]
            if sorted(prices) != [0.0, 1.0]:
                raise ValueError(f"非二元结算结果: {slug} -> {prices}")
            outcome_up = int(prices[outcomes.index("Up")])

            meta = rec.get("meta") or {}
            p_start = meta.get("priceToBeat")
            p_end = meta.get("finalPrice")
            p_start_f = float(p_start) if p_start is not None else None
            p_end_f = float(p_end) if p_end is not None else None
            verified = p_start_f is not None and p_end_f is not None
            if verified and int(p_end_f >= p_start_f) != outcome_up:
                raise ValueError(f"Chainlink 参考价与合约结算不一致: {slug}")

            stream_key = str(rec.get("resolutionSource", "")).rstrip("/").split("/")[-1]
            if stream_key not in _TWAP_STREAMS:
                raise ValueError(f"未知结算源: {slug} -> {stream_key}")
            twap_s = _TWAP_STREAMS[stream_key]
            if twap_window_s is not None and twap_s != int(twap_window_s):
                continue

            fee_sched = rec.get("feeSchedule") or {}
            fee_rate = float(fee_sched.get("rate", 0.0))
            tokens = json.loads(rec["clobTokenIds"])
            up_idx = outcomes.index("Up")
            down_idx = outcomes.index("Down")

            row = dict(
                t_ms=t_ms,
                end_ms=t_ms + 300_000,
                slug=slug,
                condition_id=str(rec["conditionId"]),
                outcome_up=outcome_up,
                price_to_beat=p_start_f,
                final_price=p_end_f,
                verified_oracle=verified,
                twap_window_s=twap_s,
                fee_rate=fee_rate,
                up_token_id=str(tokens[up_idx]),
                down_token_id=str(tokens[down_idx]),
            )
            if include_clob_first:
                hist = quotes.get(str(t_sec), [])
                first_hit = next(
                    (
                        (int(s) * 1000, float(p))
                        for s, p in hist
                        if t_sec <= s < t_sec + 60
                    ),
                    (None, None),
                )
                row["first_clob_ts_ms"] = first_hit[0]
                row["first_clob_up_price"] = first_hit[1]
            rows.append(row)

    schema = {
        "t_ms": pl.Int64,
        "end_ms": pl.Int64,
        "slug": pl.String,
        "condition_id": pl.String,
        "outcome_up": pl.Int8,
        "price_to_beat": pl.Float64,
        "final_price": pl.Float64,
        "verified_oracle": pl.Boolean,
        "twap_window_s": pl.Int32,
        "fee_rate": pl.Float64,
        "up_token_id": pl.String,
        "down_token_id": pl.String,
    }
    if include_clob_first:
        schema["first_clob_ts_ms"] = pl.Int64
        schema["first_clob_up_price"] = pl.Float64

    if not rows:
        return pl.DataFrame(schema=schema)
    return (
        pl.DataFrame(rows, schema=schema)
        .unique(subset=["t_ms"], keep="last")
        .sort("t_ms")
    )


def _select_hour_parquets(
    folder: Path, start_ms: int | None, end_ms: int | None
) -> list[Path]:
    if not folder.is_dir():
        return []
    out: list[Path] = []
    for path in sorted(folder.glob("*.parquet")):
        m = _HOUR_PARQUET_RE.match(path.name)
        if not m:
            continue
        dt = datetime.strptime(f"{m.group(1)} {m.group(2)}", "%Y-%m-%d %H").replace(
            tzinfo=UTC
        )
        h_start = int(dt.timestamp()) * 1000
        h_end = h_start + HOUR
        if start_ms is not None and h_end <= start_ms:
            continue
        if end_ms is not None and h_start >= end_ms:
            continue
        out.append(path)
    return out


def _select_nested_hour_parquets(
    folder: Path, start_ms: int | None, end_ms: int | None
) -> list[Path]:
    if not folder.is_dir():
        return []
    out: list[Path] = []
    for day_dir in sorted(folder.iterdir()):
        if not day_dir.is_dir() or len(day_dir.name) != 10:
            continue
        try:
            d_dt = datetime.strptime(day_dir.name, "%Y-%m-%d").replace(tzinfo=UTC)
        except ValueError:
            continue
        d_start = int(d_dt.timestamp()) * 1000
        if start_ms is not None and d_start + DAY <= start_ms:
            continue
        if end_ms is not None and d_start >= end_ms:
            continue
        for pq in sorted(day_dir.glob("*.parquet")):
            try:
                hh = int(pq.stem)
            except ValueError:
                continue
            h_start = d_start + hh * HOUR
            if start_ms is not None and h_start + HOUR <= start_ms:
                continue
            if end_ms is not None and h_start >= end_ms:
                continue
            out.append(pq)
    return out


def load_polymarket_l2(
    start=None,
    end=None,
    *,
    root=None,
    source: str = "all",
    lazy: bool = False,
) -> pl.DataFrame | pl.LazyFrame:
    """只读加载预计算 Polymarket 5 分钟双边 L2 盘口深度曲线（10/100 份均价与费用）。

    - ``source``：``"all"``（合并两段）、``"recent"``（``l2/curves``，2026-11-28 起）或
      ``"earlier"``（``l2/earlier``，2026-11-16 至 11-22）。
    - 自动将 ``seq`` 统一为 ``Int64``，补充 ``t_ms``（合约起点 UTC 毫秒）与 ``source`` 列。
    - 大范围扫描建议传 ``lazy=True``，结合 Polars 谓词下推按需过滤。
    """
    if source not in ("all", "recent", "earlier"):
        raise ValueError("source 只能是 'all'、'recent' 或 'earlier'")
    base_dir = root_dir(root) / "l2"
    start_ms = None if start is None else millis(start)
    end_ms = None if end is None else millis(end)
    if start_ms is not None and end_ms is not None and start_ms >= end_ms:
        raise ValueError("start 须严格早于 end")

    scans: list[pl.LazyFrame] = []
    pairs = []
    if source in ("all", "earlier"):
        pairs.append(("earlier", base_dir / "earlier"))
    if source in ("all", "recent"):
        pairs.append(("recent", base_dir / "curves"))

    for tag, folder in pairs:
        files = _select_hour_parquets(folder, start_ms, end_ms)
        if not files:
            continue
        lf = pl.scan_parquet(files).with_columns(
            pl.col("seq").cast(pl.Int64),
            (pl.col("t").cast(pl.Int64) * 1000).alias("t_ms"),
            pl.lit(tag).alias("source"),
        )
        if start_ms is not None:
            lf = lf.filter(pl.col("t_ms") >= start_ms)
        if end_ms is not None:
            lf = lf.filter(pl.col("t_ms") < end_ms)
        scans.append(lf)

    if not scans:
        empty = pl.DataFrame(
            schema={
                "t": pl.Int64,
                "up": pl.Boolean,
                "seq": pl.Int64,
                "ts": pl.Int64,
                "recv": pl.Int64,
                "bid_best": pl.Float64,
                "bid_avg10": pl.Float64,
                "bid_fee10": pl.Float64,
                "bid_last10": pl.Float64,
                "bid_avg100": pl.Float64,
                "bid_fee100": pl.Float64,
                "bid_last100": pl.Float64,
                "ask_best": pl.Float64,
                "ask_avg10": pl.Float64,
                "ask_fee10": pl.Float64,
                "ask_last10": pl.Float64,
                "ask_avg100": pl.Float64,
                "ask_fee100": pl.Float64,
                "ask_last100": pl.Float64,
                "t_ms": pl.Int64,
                "source": pl.String,
            }
        )
        return empty.lazy() if lazy else empty

    combined = pl.concat(scans, how="vertical")
    return combined if lazy else combined.collect()


def _load_l2_raw_table(
    subdir: str,
    *,
    start=None,
    end=None,
    root=None,
    coin: str | None = "btc",
    lazy: bool = False,
) -> pl.DataFrame | pl.LazyFrame:
    base_dir = root_dir(root).joinpath("l2", "data", subdir)
    start_ms = None if start is None else millis(start)
    end_ms = None if end is None else millis(end)
    files = _select_nested_hour_parquets(base_dir, start_ms, end_ms)
    if not files:
        empty = pl.DataFrame()
        return empty.lazy() if lazy else empty
    lf = pl.scan_parquet(files)
    if coin is not None:
        lf = lf.filter(pl.col("coin").str.to_lowercase() == coin.lower())
    if start_ms is not None:
        lf = lf.filter(pl.col("ts").dt.epoch("ms") >= start_ms)
    if end_ms is not None:
        lf = lf.filter(pl.col("ts").dt.epoch("ms") < end_ms)
    return lf if lazy else lf.collect()


def load_polymarket_trades(
    start=None,
    end=None,
    *,
    root=None,
    coin: str | None = "btc",
    lazy: bool = False,
) -> pl.DataFrame | pl.LazyFrame:
    """只读加载 Polymarket 逐笔成交表（``l2/data/trades``）。"""
    return _load_l2_raw_table(
        "trades", start=start, end=end, root=root, coin=coin, lazy=lazy
    )


def load_polymarket_book_changes(
    start=None,
    end=None,
    *,
    root=None,
    coin: str | None = "btc",
    lazy: bool = False,
) -> pl.DataFrame | pl.LazyFrame:
    """只读加载 Polymarket 盘口增量变更表（``l2/data/book_changes``）。"""
    return _load_l2_raw_table(
        "book_changes", start=start, end=end, root=root, coin=coin, lazy=lazy
    )


def load_polymarket_book_snapshots(
    start=None,
    end=None,
    *,
    root=None,
    coin: str | None = "btc",
    lazy: bool = True,
) -> pl.DataFrame | pl.LazyFrame:
    """只读加载 Polymarket 完整多档原始 L2 快照（``l2/data/book_snapshots``，默认惰性）。"""
    return _load_l2_raw_table(
        "book_snapshots", start=start, end=end, root=root, coin=coin, lazy=lazy
    )


def status(root=None) -> dict[str, object]:
    """返回本地挂载的 ``crypto_btc5m`` 数据集只读概览（文件数与时间覆盖范围）。"""
    base = root_dir(root)
    z1m = sorted(base.glob("BTCUSDT-1m-*.zip"))
    z1s = sorted(base.glob("BTCUSDT-1s-*.zip"))
    gammas = sorted(base.glob("gamma-*.json"))
    prices = sorted(base.glob("price-*.json"))
    l2_recent = sorted((base / "l2" / "curves").glob("*.parquet"))
    l2_early = sorted((base / "l2" / "earlier").glob("*.parquet"))
    l2_raw_recent = sorted(
        base.joinpath("l2", "data", "book_snapshots").rglob("*.parquet")
    )
    l2_raw_early = sorted(
        base.joinpath("l2", "data", "crypto_updown").rglob("*.parquet")
    )
    l2_trades = sorted(base.joinpath("l2", "data", "trades").rglob("*.parquet"))
    l2_changes = sorted(base.joinpath("l2", "data", "book_changes").rglob("*.parquet"))

    def _span(files: list[Path]) -> tuple[str | None, str | None]:
        return (files[0].name, files[-1].name) if files else (None, None)

    return dict(
        root=str(base),
        binance_1m_zips=len(z1m),
        binance_1m_range=_span(z1m),
        binance_1s_zips=len(z1s),
        binance_1s_range=_span(z1s),
        polymarket_gamma_batches=len(gammas),
        polymarket_gamma_range=_span(gammas),
        polymarket_price_batches=len(prices),
        polymarket_l2_recent_hours=len(l2_recent),
        polymarket_l2_recent_range=_span(l2_recent),
        polymarket_l2_earlier_hours=len(l2_early),
        polymarket_l2_earlier_range=_span(l2_early),
        polymarket_l2_raw_book_snapshots=len(l2_raw_recent),
        polymarket_l2_raw_earlier_books=len(l2_raw_early),
        polymarket_l2_trade_files=len(l2_trades),
        polymarket_l2_book_change_files=len(l2_changes),
    )
