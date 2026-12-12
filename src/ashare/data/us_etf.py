"""美股 ETF / 指数 / 汇率本地缓存与 `panelbt` 行情面板构造（DESIGN 6.14）。

数据源为 Yahoo Finance v8 chart API（经 ``httpx`` 拉取），按标的落盘为本地 Parquet 与
JSON 元数据（默认 ``data/us_etf/``，经 ``ashare.paths.dataset_dir("us_etf")`` 解析，
不入库）。

关键口径：
- Yahoo v8 的 ``quote`` OHLC 与 ``events.dividends`` 已按后续拆并股复权（未按分红复权）；
- 落盘同时保留复权列和**还原后的未复权历史价格、拆股乘数 ``split``、拆股前每股现金分红
  ``cash_div``**，以便 ``panelbt`` 在真实除权日执行拆股、按真实历史股数计算整股与 IBKR
  按股佣金（``$0.005/股``）。
- 每次抓取都会用 ``(close_t + div_t) / close_{t-1}`` 对照 ``adjclose_t / adjclose_{t-1}``
  核验分红口径，最大偏差（bps）写入元数据。
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import panelbt as bt
import polars as pl

from ashare.paths import dataset_dir

LOG = logging.getLogger(__name__)
YAHOO_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
DEFAULT_HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"}
_SAFE_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _safe_filename(symbol: str) -> str:
    cleaned = _SAFE_RE.sub("_", symbol.strip().upper())
    if not cleaned:
        raise ValueError(f"非法美股代码：{symbol!r}")
    return cleaned


def _iso_date(value: str | dt.date | dt.datetime) -> str:
    if isinstance(value, dt.datetime):
        return value.date().isoformat()
    if isinstance(value, dt.date):
        return value.isoformat()
    s = str(value).strip()
    if len(s) == 8 and s.isdigit():
        return f"{s[:4]}-{s[4:6]}-{s[6:]}"
    return dt.date.fromisoformat(s[:10]).isoformat()


def _epoch_utc(date_str: str, *, end_of_day: bool = False) -> int:
    d = dt.date.fromisoformat(_iso_date(date_str))
    t = dt.time(23, 59, 59) if end_of_day else dt.time(0, 0, 0)
    return int(dt.datetime.combine(d, t, tzinfo=dt.UTC).timestamp())


def fetch_yahoo_chart(
    symbol: str,
    start: str = "2010-01-01",
    end: str | None = None,
    *,
    timeout: float = 20.0,
) -> dict[str, Any]:
    """拉取单个标的的 Yahoo Finance v8 日线 JSON（含分红与拆股事件）。"""
    end_iso = _iso_date(end) if end else dt.date.today().isoformat()
    p1 = _epoch_utc(start, end_of_day=False)
    p2 = _epoch_utc(end_iso, end_of_day=True) + 86400
    url = YAHOO_CHART_URL.format(symbol=symbol)
    resp = httpx.get(
        url,
        params={"period1": p1, "period2": p2, "interval": "1d", "events": "div,split"},
        headers=DEFAULT_HEADERS,
        timeout=timeout,
        follow_redirects=True,
    )
    resp.raise_for_status()
    payload = resp.json()
    chart = payload.get("chart", {})
    if chart.get("error"):
        raise RuntimeError(f"Yahoo Finance 返回错误（{symbol}）：{chart['error']}")
    results = chart.get("result") or []
    if not results:
        raise RuntimeError(f"Yahoo Finance 未返回数据：{symbol}")
    return results[0]


def parse_yahoo_chart(raw: dict[str, Any]) -> tuple[pl.DataFrame, dict[str, Any]]:
    """把 Yahoo v8 单标的响应解析为标准日线表（含还原未复权价、拆股乘数、拆股前分红）。"""
    ts = raw.get("timestamp") or []
    indicators = raw.get("indicators", {})
    quotes = indicators.get("quote") or [{}]
    q = quotes[0]
    adj_list = (indicators.get("adjclose") or [{}])[0].get("adjclose")
    events = raw.get("events") or {}

    divs: dict[str, float] = {}
    for k, v in (events.get("dividends") or {}).items():
        d = dt.datetime.fromtimestamp(int(k), tz=dt.UTC).strftime("%Y-%m-%d")
        amt = float(v["amount"])
        if amt > 0:
            divs[d] = divs.get(d, 0.0) + amt

    splits: dict[str, float] = {}
    for k, v in (events.get("splits") or {}).items():
        d = dt.datetime.fromtimestamp(int(k), tz=dt.UTC).strftime("%Y-%m-%d")
        num = float(v["numerator"])
        den = float(v["denominator"])
        if num > 0 and den > 0:
            splits[d] = splits.get(d, 1.0) * (num / den)

    # 按 UTC 日期去重（同一交易日保留最后一条有效行情）
    by_date: dict[str, tuple[float, float, float, float, float, float]] = {}
    opens = q.get("open") or []
    highs = q.get("high") or []
    lows = q.get("low") or []
    closes = q.get("close") or []
    vols = q.get("volume") or []
    for i, t in enumerate(ts):
        c = closes[i] if i < len(closes) else None
        o = opens[i] if i < len(opens) else None
        if c is None or o is None:
            continue
        cf, of = float(c), float(o)
        if not (np.isfinite(cf) and cf > 0 and np.isfinite(of) and of > 0):
            continue
        hf = float(highs[i]) if i < len(highs) and highs[i] is not None else max(of, cf)
        lf = float(lows[i]) if i < len(lows) and lows[i] is not None else min(of, cf)
        vf = float(vols[i]) if i < len(vols) and vols[i] is not None else 0.0
        af = (
            float(adj_list[i])
            if adj_list is not None and i < len(adj_list) and adj_list[i] is not None
            else cf
        )
        d = dt.datetime.fromtimestamp(int(t), tz=dt.UTC).strftime("%Y-%m-%d")
        by_date[d] = (of, hf, lf, cf, max(vf, 0.0), af)

    dates = sorted(by_date)
    if not dates:
        raise ValueError("解析结果为空：没有有效日线记录")

    n = len(dates)
    adj_open = np.empty(n, dtype=np.float64)
    adj_high = np.empty(n, dtype=np.float64)
    adj_low = np.empty(n, dtype=np.float64)
    adj_close = np.empty(n, dtype=np.float64)
    adj_vol = np.empty(n, dtype=np.float64)
    tr_close = np.empty(n, dtype=np.float64)
    split_arr = np.ones(n, dtype=np.float64)
    div_adj_arr = np.zeros(n, dtype=np.float64)

    for idx, d in enumerate(dates):
        of, hf, lf, cf, vf, af = by_date[d]
        adj_open[idx] = of
        adj_high[idx] = max(hf, of, cf)
        adj_low[idx] = min(lf, of, cf)
        adj_close[idx] = cf
        adj_vol[idx] = vf
        tr_close[idx] = af
        if d in splits:
            split_arr[idx] = splits[d]
        if d in divs:
            div_adj_arr[idx] = divs[d]

    # 核验分红与 adjclose 总收益的一致性（单位 bps）
    div_checks: list[float] = []
    for i in range(1, n):
        if div_adj_arr[i] > 0 and tr_close[i - 1] > 0 and adj_close[i - 1] > 0:
            r_tr = tr_close[i] / tr_close[i - 1]
            r_rec = (adj_close[i] + div_adj_arr[i]) / adj_close[i - 1]
            if r_tr > 0:
                div_checks.append(abs(r_rec / r_tr - 1.0) * 1e4)

    # 还原未复权历史价格与拆股前每股现金分红：
    # future_split[t] = prod_{u > t} split[u]；当日收盘已是拆股后价格，乘以 future_split 还原真实历史价；
    # panelbt 在拆股前按股数派现，因此 cash_div[t] = div_adj[t] * (future_split[t] * split[t])。
    future_split = np.ones(n, dtype=np.float64)
    running = 1.0
    for i in range(n - 1, -1, -1):
        future_split[i] = running
        running *= split_arr[i]
    pre_split_scale = future_split * split_arr

    raw_open = adj_open * future_split
    raw_high = adj_high * future_split
    raw_low = adj_low * future_split
    raw_close = adj_close * future_split
    raw_vol = np.divide(
        adj_vol, future_split, out=np.zeros_like(adj_vol), where=future_split > 0
    )
    raw_div = div_adj_arr * pre_split_scale

    frame = pl.DataFrame(
        {
            "date": dates,
            "open": raw_open,
            "high": raw_high,
            "low": raw_low,
            "close": raw_close,
            "volume": raw_vol,
            "split": split_arr,
            "cash_div": raw_div,
            "split_adj_open": adj_open,
            "split_adj_close": adj_close,
            "adj_close": tr_close,
            "split_adj_div": div_adj_arr,
        }
    )
    meta_raw = raw.get("meta") or {}
    meta = {
        "symbol": meta_raw.get("symbol", ""),
        "currency": meta_raw.get("currency", "USD"),
        "exchange": meta_raw.get("exchangeName", ""),
        "start": dates[0],
        "end": dates[-1],
        "rows": n,
        "n_splits": int(np.sum(split_arr != 1.0)),
        "n_dividends": int(np.sum(div_adj_arr > 0.0)),
        "dividend_max_diff_bps": round(max(div_checks), 2) if div_checks else 0.0,
        "updated_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
    }
    return frame, meta


class USEtfStore:
    """本地美股 ETF / 指数 / 汇率 Parquet 缓存库（离线优先，按需拉取）。"""

    def __init__(
        self,
        root: str | Path | None = None,
        *,
        path: str | Path | None = None,
        fetcher: Callable[..., dict[str, Any]] | None = None,
    ) -> None:
        self.root = dataset_dir("us_etf", path=path, root=root, create=True)
        self._fetcher = fetcher or fetch_yahoo_chart

    def _parquet_path(self, symbol: str) -> Path:
        return self.root / f"{_safe_filename(symbol)}.parquet"

    def _meta_path(self, symbol: str) -> Path:
        return self.root / f"{_safe_filename(symbol)}.meta.json"

    def has(self, symbol: str) -> bool:
        return self._parquet_path(symbol).is_file()

    def meta(self, symbol: str) -> dict[str, Any] | None:
        p = self._meta_path(symbol)
        if not p.is_file():
            return None
        return json.loads(p.read_text(encoding="utf-8"))

    def read(self, symbol: str) -> pl.DataFrame:
        p = self._parquet_path(symbol)
        if not p.is_file():
            raise FileNotFoundError(f"本地缓存里没有 {symbol!r}（目录：{self.root}）")
        return pl.read_parquet(p)

    def sync(
        self,
        symbol: str,
        *,
        start: str = "2010-01-01",
        end: str | None = None,
    ) -> tuple[pl.DataFrame, dict[str, Any]]:
        raw = self._fetcher(symbol, start=start, end=end)
        frame, info = parse_yahoo_chart(raw)
        if not info["symbol"]:
            info["symbol"] = symbol
        pq = self._parquet_path(symbol)
        tmp_pq = pq.with_suffix(".parquet.tmp")
        frame.write_parquet(tmp_pq)
        tmp_pq.replace(pq)
        mp = self._meta_path(symbol)
        tmp_mp = mp.with_suffix(".json.tmp")
        tmp_mp.write_text(
            json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        tmp_mp.replace(mp)
        return frame, info

    def load(
        self,
        symbol: str,
        *,
        start: str = "2010-01-01",
        end: str | None = None,
        refresh: bool = False,
    ) -> pl.DataFrame:
        """读取标的日线；本地不存在、区间不足或 ``refresh=True`` 时拉取并写回缓存。"""
        need_sync = refresh or not self.has(symbol)
        if not need_sync:
            m = self.meta(symbol)
            if m is None:
                need_sync = True
            else:
                req_start = _iso_date(start)
                if (
                    m.get("start", "9999-99-99") > req_start
                    and req_start >= "2010-01-01"
                ):
                    # 允许上市晚于 start 的标的避免重复拉取；记录 requested_start 判断
                    if m.get("requested_start", "9999-99-99") > req_start:
                        need_sync = True
                if end is not None and m.get("end", "0000-00-00") < _iso_date(end):
                    if m.get("requested_end", "0000-00-00") < _iso_date(end):
                        need_sync = True
        if need_sync:
            frame, info = self.sync(symbol, start=start, end=end)
            info["requested_start"] = _iso_date(start)
            info["requested_end"] = (
                _iso_date(end) if end else dt.date.today().isoformat()
            )
            self._meta_path(symbol).write_text(
                json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            return frame
        return self.read(symbol)


@dataclass(frozen=True)
class USMarketBundle:
    """对齐后的美股 `panelbt.Market`、交易日轴、可选参照指数与本币汇率。"""

    market: bt.Market
    dates: np.ndarray
    symbols: tuple[str, ...]
    ref_close: np.ndarray | None = None
    ref_symbol: str | None = None
    fx: np.ndarray | None = None
    fx_symbol: str | None = None
    adj_close: np.ndarray | None = None
    split_adj_close: np.ndarray | None = None


def _forward_fill_series(
    target_dates: list[str],
    source_dates: list[str],
    source_values: np.ndarray,
) -> np.ndarray:
    """按日期严格前值填充（不允许使用未来值）；首日前无值时回退到首条有效值。"""
    if not source_dates:
        raise ValueError("汇率/参照序列为空")
    out = np.empty(len(target_dates), dtype=np.float64)
    p = 0
    last = float(source_values[0])
    n_src = len(source_dates)
    for idx, d in enumerate(target_dates):
        while p < n_src and source_dates[p] <= d:
            v = float(source_values[p])
            if np.isfinite(v) and v > 0:
                last = v
            p += 1
        out[idx] = last
    return out


def build_us_market(
    store: USEtfStore,
    symbols: Sequence[str],
    *,
    start: str = "2018-01-01",
    end: str | None = None,
    exec_at: str = "open",
    ref_symbol: str | None = None,
    fx_symbol: str | None = "CNY=X",
    refresh: bool = False,
) -> USMarketBundle:
    """从本地缓存（按需拉取）组装对齐的未复权美股 ``panelbt.Market``。

    - ``exec_at``：``"open"`` 或 ``"close"``；
    - 多只标的时取交易日并集（未上市或缺失日价格为 NaN、可买卖掩码为 False）；
    - 若指定 ``ref_symbol``（如 ``"^NDX"``），取参照指数与主交易日的交集以保证信号日对齐；
    - ``fx_symbol``（如 ``"CNY=X"``）按交易日严格前值填充（无前视）。
    """
    if exec_at not in ("open", "close"):
        raise ValueError("exec_at 只能是 'open' 或 'close'")
    syms = tuple(dict.fromkeys(str(s).strip().upper() for s in symbols))
    if not syms:
        raise ValueError("symbols 不能为空")

    start_iso = _iso_date(start)
    end_iso = _iso_date(end) if end else None
    fetch_start = (dt.date.fromisoformat(start_iso) - dt.timedelta(days=30)).isoformat()

    frames: dict[str, pl.DataFrame] = {}
    for sym in syms:
        df = store.load(sym, start=fetch_start, end=end_iso, refresh=refresh)
        frames[sym] = df

    date_sets = [
        set(
            df.filter(
                (pl.col("date") >= start_iso)
                & (pl.col("date") <= end_iso if end_iso else pl.lit(True))
            )["date"].to_list()
        )
        for df in frames.values()
    ]
    union_dates = set().union(*date_sets)

    ref_df: pl.DataFrame | None = None
    if ref_symbol is not None:
        ref_df = store.load(ref_symbol, start=fetch_start, end=end_iso, refresh=refresh)
        ref_dates = set(
            ref_df.filter(
                (pl.col("date") >= start_iso)
                & (pl.col("date") <= end_iso if end_iso else pl.lit(True))
            )["date"].to_list()
        )
        union_dates &= ref_dates

    dates = sorted(union_dates)
    if not dates:
        raise ValueError(f"在 {start_iso}..{end_iso or '最新'} 区间内没有共同交易日")

    t, n = len(dates), len(syms)
    date_idx = {d: i for i, d in enumerate(dates)}

    exec_price = np.full((t, n), np.nan, dtype=np.float64)
    open_arr = np.full((t, n), np.nan, dtype=np.float64)
    high_arr = np.full((t, n), np.nan, dtype=np.float64)
    low_arr = np.full((t, n), np.nan, dtype=np.float64)
    close_arr = np.full((t, n), np.nan, dtype=np.float64)
    vol_arr = np.full((t, n), np.nan, dtype=np.float64)
    split_arr = np.ones((t, n), dtype=np.float64)
    div_arr = np.zeros((t, n), dtype=np.float64)
    adj_close = np.full((t, n), np.nan, dtype=np.float64)
    split_adj_close = np.full((t, n), np.nan, dtype=np.float64)
    can_buy = np.zeros((t, n), dtype=bool)
    can_sell = np.zeros((t, n), dtype=bool)

    for col, sym in enumerate(syms):
        df = frames[sym].filter(pl.col("date").is_in(dates))
        rows = df.select(
            "date",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "split",
            "cash_div",
            "adj_close",
            "split_adj_close",
        ).iter_rows()
        for d, o, h, low_v, c, v, sp, dv, ac, sac in rows:
            r = date_idx[d]
            open_arr[r, col] = o
            high_arr[r, col] = h
            low_arr[r, col] = low_v
            close_arr[r, col] = c
            exec_price[r, col] = o if exec_at == "open" else c
            vol_arr[r, col] = v
            split_arr[r, col] = sp
            div_arr[r, col] = dv
            adj_close[r, col] = ac
            split_adj_close[r, col] = sac
            valid = np.isfinite(exec_price[r, col]) and exec_price[r, col] > 0
            can_buy[r, col] = valid
            can_sell[r, col] = valid

    ref_close = None
    if ref_df is not None:
        ref_map = dict(
            ref_df.filter(pl.col("date").is_in(dates))
            .select("date", "split_adj_close")
            .iter_rows()
        )
        ref_close = np.array([float(ref_map[d]) for d in dates], dtype=np.float64)

    fx_arr = None
    if fx_symbol is not None:
        fx_df = store.load(fx_symbol, start=fetch_start, end=end_iso, refresh=refresh)
        fx_arr = _forward_fill_series(
            dates,
            fx_df["date"].to_list(),
            fx_df["close"].to_numpy(),
        )

    market = bt.Market(
        exec_price=exec_price,
        close=close_arr,
        can_buy=can_buy,
        can_sell=can_sell,
        volume=vol_arr,
        split=split_arr,
        cash_div=div_arr,
        open=open_arr,
        high=high_arr,
        low=low_arr,
    )
    return USMarketBundle(
        market=market,
        dates=np.array(dates, dtype="U10"),
        symbols=syms,
        ref_close=ref_close,
        ref_symbol=ref_symbol,
        fx=fx_arr,
        fx_symbol=fx_symbol,
        adj_close=adj_close,
        split_adj_close=split_adj_close,
    )


__all__ = [
    "USMarketBundle",
    "USEtfStore",
    "build_us_market",
    "fetch_yahoo_chart",
    "parse_yahoo_chart",
]
