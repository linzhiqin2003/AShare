"""币安 USDT 分钟级（默认 5m）市场构建：支持从 crypto_minute 归档或内存表构建 CryptoMarket。"""

from __future__ import annotations

import copy
from dataclasses import replace

import numpy as np
import panelbt as bt
import polars as pl
from panelbt import markets

from ashare.data.crypto import minute
from ashare.data.crypto.timeutil import HOUR, millis

# 默认合约规格（与币安 BTCUSDT / ETHUSDT 现行规则一致；若绑定 hourly_ds 则以数据层版本为准）。
_DEFAULT_SPECS = {
    "BTCUSDT": dict(
        multiplier=0.001,
        qty_step=1.0,
        min_qty=1.0,
        min_notional=5.0,
        spot_qty_step=1e-5,
        spot_min_qty=1e-5,
    ),
    "ETHUSDT": dict(
        multiplier=0.001,
        qty_step=1.0,
        min_qty=1.0,
        min_notional=5.0,
        spot_qty_step=1e-4,
        spot_min_qty=1e-4,
    ),
}


def _normalize_frame(frame: pl.DataFrame, bar_ms: int) -> pl.DataFrame:
    """接受 1m 原始表（含 open_time）或已聚合表（含 time），统一返回对齐到 bar_ms 的表。"""
    if "open_time" in frame.columns and "time" not in frame.columns:
        return minute.aggregate(frame, interval=bar_ms)
    if "time" not in frame.columns:
        raise ValueError("分钟/K 线表须含 open_time 或 time 列")
    t = frame["time"]
    if t.n_unique() != frame.height or (t % bar_ms != 0).any():
        raise ValueError("K 线时间戳重复或未对齐周期网格")
    out = frame if t.is_sorted() else frame.sort("time")
    if "complete" not in out.columns:
        out = out.with_columns(pl.lit(True).alias("complete"))
    return out


def _align_to_grid(
    frame: pl.DataFrame,
    times: np.ndarray,
    fields: tuple[str, ...],
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """将单标的聚合表精确对齐到 UTC 矩形网格，返回数组、存在掩码、完整掩码。"""
    t_len = len(times)
    out = {f: np.full(t_len, np.nan, dtype=np.float64) for f in fields}
    present = np.zeros(t_len, dtype=bool)
    complete = np.zeros(t_len, dtype=bool)
    if frame.is_empty():
        return out, present, complete
    ft = frame["time"].to_numpy()
    mask = (ft >= times[0]) & (ft <= times[-1])
    if not mask.any():
        return out, present, complete
    sub = frame.filter(
        (pl.col("time") >= int(times[0])) & (pl.col("time") <= int(times[-1]))
    )
    ft = sub["time"].to_numpy()
    idx = np.searchsorted(times, ft)
    if not np.array_equal(times[idx], ft):
        raise ValueError("输入 K 线时间戳与目标网格不一致")
    present[idx] = True
    complete[idx] = sub["complete"].to_numpy().astype(bool)
    for f in fields:
        if f in sub.columns:
            out[f][idx] = sub[f].to_numpy().astype(np.float64, copy=False)
    return out, present, complete


def _build_funding(
    times: np.ndarray,
    bar_ms: int,
    names: tuple[str, ...],
    mark_close: np.ndarray,
    multipliers: np.ndarray,
    *,
    hourly_ds=None,
    funding_rates=None,
) -> tuple[np.ndarray, str]:
    """构建 T×N 每张 USDT 资金费：只在真实结算边界（bar 右端）生效，其余子 bar 为 0。"""
    t_len, n = len(times), len(names)
    funding = np.zeros((t_len, n), dtype=np.float64)
    if hourly_ds is not None:
        h_start = int(times[0] // HOUR * HOUR)
        h_end = int((times[-1] + bar_ms + HOUR - 1) // HOUR * HOUR)
        frame = hourly_ds.read(start=h_start, end=h_end, instruments=list(names))
        if frame.is_empty():
            raise ValueError("hourly_ds 在请求时段内缺少资金费数据")
        # 小时行 H 的资金费在右端 H + HOUR 结算，对应子 bar t = H + HOUR - bar_ms。
        for j, name in enumerate(names):
            sub = frame.filter(pl.col("instrument") == name).sort("time")
            ht = sub["time"].to_numpy()
            hf = sub["funding"].to_numpy().astype(np.float64, copy=False)
            if not np.isfinite(hf).all():
                raise ValueError(f"{name} 小时资金费含缺失值，不能当成 0")
            settle_bar = ht + HOUR - bar_ms
            in_range = (settle_bar >= times[0]) & (settle_bar <= times[-1])
            if in_range.any():
                idx = np.searchsorted(times, settle_bar[in_range])
                if not np.array_equal(times[idx], settle_bar[in_range]):
                    raise ValueError("资金费结算时刻未落在子 bar 网格上")
                funding[idx, j] = hf[in_range]
        return funding, "hourly_dataset_exact_boundary"
    if funding_rates is None:
        return funding, "zero_unprovided"
    if isinstance(funding_rates, (int, float, np.floating)):
        rate = float(funding_rates)
        if not np.isfinite(rate):
            raise ValueError("funding_rates 须为有限数")
        # 仅在 00:00 / 08:00 / 16:00 UTC 右边界结算，其余子 bar 为 0。
        boundary = ((times + bar_ms) % (8 * HOUR)) == 0
        if boundary.any():
            funding[boundary] = rate * mark_close[boundary] * multipliers[None, :]
        return funding, f"constant_8h_rate({rate})"
    if isinstance(funding_rates, dict):
        for ts, rate in funding_rates.items():
            ts_ms = millis(ts)
            bar_t = ts_ms - bar_ms
            pos = int(np.searchsorted(times, bar_t))
            if pos < t_len and times[pos] == bar_t:
                r_vec = np.broadcast_to(np.asarray(rate, dtype=np.float64), (n,))
                if not np.isfinite(r_vec).all():
                    raise ValueError("funding_rates 含非有限数")
                funding[pos] = r_vec * mark_close[pos] * multipliers
        return funding, "explicit_timestamp_rates"
    arr = np.asarray(funding_rates, dtype=np.float64)
    if arr.ndim == 1 and len(arr) == t_len:
        arr = arr[:, None]
    if arr.shape != (t_len, n) or not np.isfinite(arr).all():
        raise ValueError("funding_rates 矩阵须为有限 T×N（每张 USDT 资金费）")
    return arr.copy(), "explicit_array"


def crypto_minute_market(
    symbols,
    start,
    end,
    kind="usdm",
    *,
    interval="5m",
    minute_root=None,
    minute_version=None,
    hourly_ds=None,
    frames=None,
    funding_rates=None,
    assume="conservative",
    leverage=1.0,
    allow_missing=False,
    allow_incomplete=False,
    initial_cash=10_000.0,
    max_participation=0.0,
    slippage=0.0,
    fee_switch=None,
    fee_rate=None,
    config=None,
):
    """构建分钟级（默认 5m）币安 USDT 现货或 U 本位永续 CryptoMarket。

    特点与防前视约束：
    - 统一在 bar 左端按成交 open 撮合，``signal_prices[t]`` 严格取 ``close[t-1]``（首行 NaN）。
    - U 本位资金费只在真实结算右边界生效（如 07:55 bar 结算 08:00 资金费），绝不均摊到每个 5m bar。
    - 费率与风险规则在整点网格查询后映射到子 bar，避免生成数十万条冗余诊断段。
    - 可传 ``fee_rate`` 覆盖默认吃单费率（如 0.0002 做 maker 敏感性研究），并显式写入诊断。
    - ``frames`` 可传入 ``{symbol: {"klines": df, "mark": df}}``（1m 或已聚合表），便于离线与合成研究。
    """
    from .crypto import CryptoMarket, intervals

    if kind not in ("spot", "usdm"):
        raise ValueError("kind 只能是 spot 或 usdm")
    bar_ms = minute.parse_interval(interval)
    raw_syms = tuple(str(s).split(":")[-1] for s in symbols)
    names = tuple(f"{kind}:{s}" for s in raw_syms)
    if not raw_syms or len(set(raw_syms)) != len(raw_syms):
        raise ValueError("symbols 须非空且不重复")
    start_ms, end_ms = millis(start), millis(end)
    if start_ms % bar_ms or end_ms % bar_ms or start_ms >= end_ms:
        raise ValueError(f"起止须为递增且对齐 {interval} 网格的 UTC 时间")

    times = np.arange(start_ms, end_ms, bar_ms, dtype=np.int64)
    t_len, n = len(times), len(raw_syms)

    # 读取规格档案（优先 hourly_ds，否则使用标准 USDT 永续/现货规格）。
    profiles = []
    hourly_profiles = {}
    if hourly_ds is not None:
        hourly_profiles = {p["instrument"]: p for p in hourly_ds.inputs()["profiles"]}
    for sym, name in zip(raw_syms, names, strict=True):
        if name in hourly_profiles:
            profiles.append(hourly_profiles[name])
        else:
            spec = _DEFAULT_SPECS.get(
                sym,
                dict(
                    multiplier=0.001,
                    qty_step=1.0,
                    min_qty=1.0,
                    min_notional=5.0,
                    spot_qty_step=1e-5,
                    spot_min_qty=1e-5,
                ),
            )
            profiles.append(
                dict(
                    instrument=name,
                    market=kind,
                    symbol=sym,
                    coin=sym.removesuffix("USDT"),
                    quote_asset="USDT",
                    margin_asset="USDT",
                    contract_type="PERPETUAL" if kind == "usdm" else "SPOT",
                    underlying_type="COIN",
                    multiplier=spec["multiplier"] if kind == "usdm" else 1.0,
                    rules=[
                        dict(
                            known_at=start_ms,
                            qty_step=spec["qty_step"]
                            if kind == "usdm"
                            else spec["spot_qty_step"],
                            min_qty=spec["min_qty"]
                            if kind == "usdm"
                            else spec["spot_min_qty"],
                            min_notional=spec["min_notional"],
                            source_url="default_binance_usdt_spec",
                        )
                    ],
                )
            )

    kline_fields = (
        "open",
        "high",
        "low",
        "close",
        "volume",
        "quote_volume",
        "taker_buy_volume",
        "taker_buy_quote_volume",
    )
    a = {f: np.full((t_len, n), np.nan, dtype=np.float64) for f in kline_fields}
    if kind == "usdm":
        for f in ("mark_open", "mark_high", "mark_low", "mark_close", "settlement"):
            a[f] = np.full((t_len, n), np.nan, dtype=np.float64)
    present = np.zeros((t_len, n), dtype=bool)
    complete = np.zeros((t_len, n), dtype=bool)

    for j, (sym, name) in enumerate(zip(raw_syms, names, strict=True)):
        if frames is not None:
            src = frames.get(name, frames.get(sym))
            if src is None:
                raise KeyError(f"frames 缺少标的 {sym}")
            if isinstance(src, pl.DataFrame):
                kdf = _normalize_frame(src, bar_ms)
                mdf = None
            else:
                kdf = _normalize_frame(src["klines"], bar_ms)
                mdf = (
                    _normalize_frame(src["mark"], bar_ms)
                    if "mark" in src and src["mark"] is not None
                    else None
                )
        else:
            kdf = minute.resampled_bars(
                sym,
                kind,
                "klines",
                start_ms,
                end_ms,
                interval=bar_ms,
                root=minute_root,
                version=minute_version,
            )
            mdf = (
                minute.resampled_bars(
                    sym,
                    "usdm",
                    "mark",
                    start_ms,
                    end_ms,
                    interval=bar_ms,
                    root=minute_root,
                    version=minute_version,
                )
                if kind == "usdm"
                else None
            )
        cols, pres, comp = _align_to_grid(kdf, times, kline_fields)
        for f in kline_fields:
            a[f][:, j] = cols[f]
        present[:, j] = pres
        complete[:, j] = comp
        if kind == "usdm":
            if mdf is not None:
                mcols, mpres, mcomp = _align_to_grid(
                    mdf, times, ("open", "high", "low", "close")
                )
                for f in ("open", "high", "low", "close"):
                    a["mark_" + f][:, j] = mcols[f]
                a["settlement"][:, j] = mcols["close"]
                present[:, j] &= mpres
                complete[:, j] &= mcomp
            else:
                for f in ("open", "high", "low", "close"):
                    a["mark_" + f][:, j] = a[f][:, j]
                a["settlement"][:, j] = a["close"][:, j]

    missing = ~present
    if not allow_incomplete:
        missing |= ~complete
    required = ("open", "high", "low", "close") + (
        ("mark_open", "mark_high", "mark_low", "mark_close", "settlement")
        if kind == "usdm"
        else ()
    )
    for f in required:
        missing |= ~np.isfinite(a[f]) | (a[f] <= 0)
    missing_notes = intervals(times, missing, names, bar_ms=bar_ms)
    if missing_notes and not allow_missing:
        raise ValueError(
            "分钟面板缺数据或不完整 bar: "
            + "; ".join(
                f"{r['symbol']} [{r['start']}, {r['end']})" for r in missing_notes
            )
        )

    multipliers = np.array(
        [float(p["multiplier"]) if kind == "usdm" else 1.0 for p in profiles],
        dtype=np.float64,
    )
    vol = np.nan_to_num(a["volume"], nan=0.0)
    a["volume_engine"] = vol / multipliers[None, :] if kind == "usdm" else vol.copy()
    a["tradable"] = (~missing) & (vol > 0)
    a["complete"] = complete
    a["lifecycle"] = np.full((t_len, n), "active", dtype=object)
    a["execution_symbol"] = np.tile(np.asarray(names, dtype=object), (t_len, 1))

    for j in range(n):
        for i in np.flatnonzero(missing[:, j]):
            if i == 0 or not np.isfinite(a["close"][i - 1, j]):
                raise ValueError(f"{names[j]} 首行缺失，没有此前估值")
            for f in ("open", "high", "low", "close"):
                a[f][i, j] = a["close"][i - 1, j]
            if kind == "usdm":
                for f in ("mark_open", "mark_high", "mark_low", "mark_close"):
                    a[f][i, j] = a["settlement"][i - 1, j]
                a["settlement"][i, j] = a["settlement"][i - 1, j]
            a["volume_engine"][i, j] = 0.0
            a["tradable"][i, j] = False

    # 在整点网格上查询币安官方费率与风险规则，再 O(T) 映射到分钟子 bar。
    profile = markets.get("binance_" + kind)
    h_start = start_ms // HOUR * HOUR
    h_end = ((end_ms - 1) // HOUR + 1) * HOUR
    hour_times = np.arange(h_start, h_end, HOUR, dtype=np.int64)
    hour_dates = hour_times.astype("datetime64[ms]")
    hour_idx = (times - h_start) // HOUR

    h_end_deliv = ((end_ms + bar_ms - 1) // HOUR + 1) * HOUR
    hour_times_deliv = np.arange(h_start, h_end_deliv, HOUR, dtype=np.int64)
    deliv_idx = (times + bar_ms - h_start) // HOUR

    fees_h = profile.fee_terms(hour_dates, fee_switch=fee_switch)
    delivery_fees_h = profile.fee_terms(
        hour_times_deliv.astype("datetime64[ms]"), fee_switch=fee_switch
    )
    if fee_rate is not None:
        if not np.isfinite(fee_rate) or fee_rate < 0:
            raise ValueError("fee_rate 须为非负有限数")
        taker_vec = np.full(t_len, float(fee_rate), dtype=np.float64)
        delivery_vec = np.full(t_len, float(fee_rate), dtype=np.float64)
        fee_prov = [
            dict(
                parameter="custom_fee_rate",
                value=float(fee_rate),
                confidence="explicit_override",
                reason="调用方显式指定费率（如 maker/VIP 敏感性研究）",
            )
        ]
    else:
        taker_vec = fees_h["taker"][hour_idx]
        delivery_vec = delivery_fees_h["delivery"][deliv_idx]
        fee_prov = [
            dict(r, parameter="taker", time_basis="execution_left_boundary")
            for r in fees_h["provenance"]
        ]

    config = config or bt.Config(
        initial_cash=initial_cash,
        max_participation=max_participation,
        carry_blocked=False,
    )
    if (
        config.margin.allow_short
        or config.margin.allow_financing
        or config.rules is not None
    ):
        raise ValueError("crypto 使用独立现金/合约账户；不接现货融资或通用退出规则")

    diagnostics = dict(
        bar_ms=int(bar_ms),
        interval=str(interval),
        migrations=[],
        rule_assumptions=[],
        rule_provenance=[],
        fee_provenance=fee_prov,
        delivery_fee_provenance=(
            [
                dict(r, parameter="delivery", time_basis="settlement_right_boundary")
                for r in delivery_fees_h["provenance"]
            ]
            if kind == "usdm" and fee_rate is None
            else []
        ),
        missing_intervals=missing_notes,
        incomplete_cells=int(np.count_nonzero(~complete)),
        halt_intervals=[],
        inferred_funding_intervals=[],
        partial_halt_cells=0,
        funding_price_approximation_cells=0,
        settlement_price_approximation_cells=0,
        rule_approximation_intervals=[],
    )

    futures = None
    if kind == "usdm":
        funding, funding_mode = _build_funding(
            times,
            bar_ms,
            names,
            a["mark_close"],
            multipliers,
            hourly_ds=hourly_ds,
            funding_rates=funding_rates,
        )
        a["funding"] = funding
        diagnostics["funding_mode"] = funding_mode
        active_h = np.ones((len(hour_times), n), dtype=bool)
        rules_h, notes = profile.rules(
            names, hour_dates, assume=assume, leverage=leverage, active=active_h
        )
        diagnostics["rule_provenance"] = notes
        diagnostics["rule_approximation_intervals"] += [
            dict(r, rule_family="risk") for r in notes if r.get("approximation")
        ]
        diagnostics["rule_assumptions"] += [
            r for r in notes if r["confidence"] == "assumption"
        ]

        def _expand_rule(arr):
            arr = np.asarray(arr, dtype=np.float64)
            if arr.ndim == 2 and arr.shape[0] == len(hour_times):
                return np.ascontiguousarray(arr[hour_idx])
            return arr

        qty_step = np.empty((t_len, n), dtype=np.float64)
        min_qty = np.empty((t_len, n), dtype=np.float64)
        min_notional = np.empty((t_len, n), dtype=np.float64)
        for j, p in enumerate(profiles):
            snap = min(p["rules"], key=lambda r: r["known_at"])
            qty_step[:, j] = snap["qty_step"]
            min_qty[:, j] = snap["min_qty"]
            min_notional[:, j] = snap["min_notional"]
        a["qty_step"] = qty_step
        a["min_qty"] = min_qty
        a["min_notional"] = min_notional
        futures = bt.Futures(
            is_future=np.ones(n, dtype=bool),
            multiplier=multipliers,
            margin_rate=_expand_rule(rules_h["margin_rate"]),
            maint_rate=_expand_rule(rules_h["maint_rate"]),
            settlement=a["settlement"],
            expiry=np.full(n, t_len, dtype=np.int64),
            fee_rate=taker_vec[:, None],
            delivery_fee_rate=delivery_vec[:, None],
            funding=funding,
            exec_at_open=True,
            qty_step=qty_step,
            min_qty=min_qty,
            min_notional=min_notional,
            liquidation=bt.Liquidation(
                a["mark_open"],
                a["mark_high"],
                a["mark_low"],
                _expand_rule(rules_h["clearance_fee_rate"]),
                _expand_rule(rules_h["tier_cap"]),
            ),
        )
        config = replace(config, min_qty=0.0, qty_step=0.0)
        costs = bt.Costs(
            commission_rate=0.0,
            commission_min=None,
            fee_rate_buy=0.0,
            fee_rate_sell=0.0,
            slippage=slippage,
        )
    else:
        minimum, step = [], []
        for p in profiles:
            snap = min(p["rules"], key=lambda r: r["known_at"])
            minimum.append(snap["min_qty"])
            step.append(snap["qty_step"])
        config = replace(config, min_qty=minimum, qty_step=step)
        costs = bt.Costs(
            commission_rate=0.0,
            commission_min=None,
            fee_rate_buy=taker_vec,
            fee_rate_sell=taker_vec.copy(),
            slippage=slippage,
        )

    market = bt.Market(
        exec_price=a["open"],
        close=a["close"],
        can_buy=a["tradable"],
        can_sell=a["tradable"],
        volume=a["volume_engine"],
        futures=futures,
        crypto_spot=kind == "spot",
    )
    signals = np.full(a["close"].shape, np.nan, dtype=np.float64)
    signals[1:] = np.where(~missing[:-1], a["close"][:-1], np.nan)
    return CryptoMarket(
        market,
        times,
        names,
        signals,
        costs,
        config,
        copy.deepcopy(diagnostics),
        a,
        profiles,
        [],
        kind,
        hourly_ds,
        bar_ms=bar_ms,
    )
