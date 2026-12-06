"""高频预测信号转仓位与基于 ``panelbt.run_batch_summary`` 的并行阈值扫描。"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import panelbt as bt


def _ffill_latch(enter: np.ndarray, reset: np.ndarray) -> np.ndarray:
    """向量化二态滞回锁存器（沿 axis=0）：enter 置 1，reset 置 0，其余保持。

    若同一根 bar 同时触发 enter 与 reset，以 reset 为准（由调用方保证互斥）。
    """
    t_len = enter.shape[0]
    event = enter | reset
    val = np.where(reset, 0, np.where(enter, 1, 0)).astype(np.int8)
    idx = np.arange(t_len, dtype=np.int64)
    if enter.ndim == 2:
        idx = idx[:, None]
    last_idx = np.where(event, idx, -1)
    np.maximum.accumulate(last_idx, axis=0, out=last_idx)
    if enter.ndim == 1:
        out = np.zeros(t_len, dtype=np.int8)
        hit = last_idx >= 0
        out[hit] = val[last_idx[hit]]
        return out
    out = np.zeros(enter.shape, dtype=np.int8)
    hit = last_idx >= 0
    cols = np.broadcast_to(np.arange(enter.shape[1]), enter.shape)
    out[hit] = val[last_idx[hit], cols[hit]]
    return out


def _state_machine_1d(
    s: np.ndarray,
    *,
    enter_long: float,
    exit_long: float,
    enter_short: float | None,
    exit_short: float | None,
    min_hold: int,
    cooldown: int,
    allow_short: bool,
    nan_policy: str,
) -> np.ndarray:
    """带最小持有期与冷却期的精确逐 bar 状态机。"""
    t_len = s.size
    pos = np.zeros(t_len, dtype=np.int8)
    state = 0
    held = 0
    cool = 0
    for i in range(t_len):
        v = s[i]
        if not math.isfinite(v):
            if nan_policy == "flat" and state != 0:
                state = 0
                held = 0
                cool = cooldown
            elif state != 0:
                held += 1
            elif cool > 0:
                cool -= 1
            pos[i] = state
            continue

        if state == 1:
            if held >= min_hold:
                if allow_short and enter_short is not None and v <= enter_short:
                    if cooldown == 0:
                        state = -1
                        held = 1
                    else:
                        state = 0
                        held = 0
                        cool = cooldown
                elif v <= exit_long and v < enter_long:
                    state = 0
                    held = 0
                    cool = cooldown
                else:
                    held += 1
            else:
                held += 1
        elif state == -1:
            if held >= min_hold:
                if v >= enter_long:
                    if cooldown == 0:
                        state = 1
                        held = 1
                    else:
                        state = 0
                        held = 0
                        cool = cooldown
                elif (
                    exit_short is not None
                    and v >= exit_short
                    and (enter_short is None or v > enter_short)
                ):
                    state = 0
                    held = 0
                    cool = cooldown
                else:
                    held += 1
            else:
                held += 1
        else:
            if cool > 0:
                cool -= 1
            elif v >= enter_long:
                state = 1
                held = 1
            elif allow_short and enter_short is not None and v <= enter_short:
                state = -1
                held = 1
        pos[i] = state
    return pos


def signal_to_positions(
    score,
    *,
    enter_long: float,
    exit_long: float | None = None,
    enter_short: float | None = None,
    exit_short: float | None = None,
    size: float = 1.0,
    min_hold: int = 1,
    cooldown: int = 0,
    allow_short: bool = True,
    nan_policy: str = "hold",
) -> np.ndarray:
    """将连续预测分数（如上涨概率或 z-score）映射为带滞回区间的目标仓位。

    - 支持 1-D ``(T,)`` 或 2-D ``(T, N)``；输出 float64，取值 ``{-size, 0, +size}``。
    - ``min_hold=1`` 且 ``cooldown=0`` 时走纯 NumPy 双锁存器向量化快路径（70 万 bar 约 2 ms），
      与逐 bar 状态机逐元素完全一致；启用最小持有期或冷却期时自动走精确状态机。
    - ``nan_policy``：``"hold"``（缺失信号维持原仓位）或 ``"flat"``（缺失信号平仓归零）。
    """
    if not (math.isfinite(size) and size > 0.0):
        raise ValueError("size 须为正有限数")
    if min_hold < 1 or cooldown < 0:
        raise ValueError("min_hold 须 >= 1 且 cooldown 须 >= 0")
    if nan_policy not in ("hold", "flat"):
        raise ValueError("nan_policy 只能是 'hold' 或 'flat'")
    if not math.isfinite(enter_long):
        raise ValueError("enter_long 须为有限数")
    ex_long = enter_long if exit_long is None else float(exit_long)
    if not math.isfinite(ex_long) or ex_long > enter_long:
        raise ValueError("须满足 exit_long <= enter_long")

    en_short: float | None
    ex_short: float | None
    if allow_short:
        en_short = -enter_long if enter_short is None else float(enter_short)
        ex_short = (
            (-ex_long if exit_long is not None else en_short)
            if exit_short is None
            else float(exit_short)
        )
        if not (math.isfinite(en_short) and math.isfinite(ex_short)):
            raise ValueError("enter_short 与 exit_short 须为有限数")
        if en_short > ex_short:
            raise ValueError("须满足 enter_short <= exit_short")
        if en_short >= enter_long:
            raise ValueError("多空开仓阈值须满足 enter_short < enter_long")
    else:
        en_short = None
        ex_short = None

    arr = np.asarray(score, dtype=np.float64)
    if arr.ndim not in (1, 2):
        raise ValueError("score 须为 1-D (T,) 或 2-D (T, N)")
    if arr.shape[0] == 0:
        return np.zeros(arr.shape, dtype=np.float64)

    if min_hold == 1 and cooldown == 0:
        finite = np.isfinite(arr)
        is_nan = ~finite
        flat_nan = is_nan if nan_policy == "flat" else np.zeros(arr.shape, dtype=bool)
        if allow_short and en_short is not None and ex_short is not None:
            l_enter = finite & (arr >= enter_long)
            l_reset = flat_nan | (finite & ((arr <= ex_long) | (arr <= en_short)))
            # 当 enter_long == exit_long 时，arr >= enter_long 的等号应触发入场而非重置。
            l_reset = l_reset & (~l_enter)
            s_enter = finite & (arr <= en_short)
            s_reset = flat_nan | (finite & ((arr >= ex_short) | (arr >= enter_long)))
            s_reset = s_reset & (~s_enter)
            long_on = _ffill_latch(l_enter, l_reset)
            short_on = _ffill_latch(s_enter, s_reset)
            states = long_on - short_on
        else:
            l_enter = finite & (arr >= enter_long)
            l_reset = (flat_nan | (finite & (arr <= ex_long))) & (~l_enter)
            states = _ffill_latch(l_enter, l_reset)
        return states.astype(np.float64) * float(size)

    if arr.ndim == 1:
        states = _state_machine_1d(
            arr,
            enter_long=enter_long,
            exit_long=ex_long,
            enter_short=en_short,
            exit_short=ex_short,
            min_hold=min_hold,
            cooldown=cooldown,
            allow_short=allow_short,
            nan_policy=nan_policy,
        )
        return states.astype(np.float64) * float(size)

    out = np.empty(arr.shape, dtype=np.float64)
    for j in range(arr.shape[1]):
        out[:, j] = _state_machine_1d(
            arr[:, j],
            enter_long=enter_long,
            exit_long=ex_long,
            enter_short=en_short,
            exit_short=ex_short,
            min_hold=min_hold,
            cooldown=cooldown,
            allow_short=allow_short,
            nan_policy=nan_policy,
        ).astype(np.float64) * float(size)
    return out


def positions_to_targets(
    positions,
    *,
    lag: int = 1,
    rebalance: str = "on_change",
) -> np.ndarray:
    """将 ``close[t]`` 决定的目标仓位防前视右移 ``lag`` 根 bar 并生成 ``panelbt`` 权重矩阵。

    - 默认 ``lag=1``：``positions[t]`` 在 ``open[t + 1]`` 成交，前 ``lag`` 行为 NaN（不交易）。
    - ``rebalance="on_change"``（默认）：仅在目标仓位发生变化（或从初始空仓首次出现非零仓位）
      的 bar 发出调仓目标，其余 bar 填 NaN 让 ``panelbt`` 保持原仓位，避免 5 分钟级频繁漂移再平衡。
    - ``rebalance="every_bar"``：每根有效 bar 都发出目标权重（按当前净值逐 bar 再平衡）。
    """
    if lag < 0:
        raise ValueError("lag 不能为负")
    if rebalance not in ("on_change", "every_bar"):
        raise ValueError("rebalance 只能是 'on_change' 或 'every_bar'")

    p = np.asarray(positions, dtype=np.float64)
    if p.ndim == 1:
        p = p[:, None]
    elif p.ndim != 2:
        raise ValueError("positions 须为 1-D (T,) 或 2-D (T, N)")
    t_len, n = p.shape
    shifted = np.full((t_len, n), np.nan, dtype=np.float64)
    if lag == 0:
        shifted[:] = p
    elif lag < t_len:
        shifted[lag:] = p[: t_len - lag]

    if rebalance == "every_bar":
        return shifted

    # 向量化变化检测：NaN 行跳过，首次出现非零仓位或与上一有效目标不同时触发调仓。
    row_valid = np.isfinite(shifted).all(axis=1)
    valid_idx = np.flatnonzero(row_valid)
    out = np.full((t_len, n), np.nan, dtype=np.float64)
    if valid_idx.size == 0:
        return out

    vals = shifted[valid_idx]
    changed = np.empty(valid_idx.size, dtype=bool)
    changed[0] = bool(np.any(vals[0] != 0.0))
    if valid_idx.size > 1:
        changed[1:] = np.any(vals[1:] != vals[:-1], axis=1)
    emit_rows = valid_idx[changed]
    out[emit_rows] = shifted[emit_rows]
    return out


def _positions_to_sparse_targets(
    positions,
    *,
    lag: int = 1,
    rebalance: str = "on_change",
) -> bt.Targets:
    """直接从目标仓位构建稀疏 ``panelbt.Targets``，避免为 70 万 bar 扫描构稠密矩阵。"""
    if lag < 0:
        raise ValueError("lag 不能为负")
    if rebalance not in ("on_change", "every_bar"):
        raise ValueError("rebalance 只能是 'on_change' 或 'every_bar'")

    p = np.asarray(positions, dtype=np.float64)
    if p.ndim == 1:
        p = p[:, None]
    elif p.ndim != 2:
        raise ValueError("positions 须为 1-D (T,) 或 2-D (T, N)")
    t_len, n = p.shape
    if lag >= t_len:
        return bt.Targets(
            days=np.empty(0, dtype=np.int64),
            indptr=np.zeros(1, dtype=np.int64),
            cols=np.empty(0, dtype=np.int64),
            weights=np.empty(0, dtype=np.float64),
            kind="weights",
        )

    src = p if lag == 0 else p[: t_len - lag]
    if n == 1:
        v = src[:, 0]
        finite = np.isfinite(v)
        valid_pos = np.flatnonzero(finite)
        if valid_pos.size == 0:
            emit_pos = valid_pos
        elif rebalance == "every_bar":
            emit_pos = valid_pos
        else:
            vv = v[valid_pos]
            changed = np.empty(valid_pos.size, dtype=bool)
            changed[0] = bool(vv[0] != 0.0)
            if valid_pos.size > 1:
                changed[1:] = vv[1:] != vv[:-1]
            emit_pos = valid_pos[changed]
        days = (emit_pos + lag).astype(np.int64, copy=False)
        emit_vals = v[emit_pos]
        nz = emit_vals != 0.0
        indptr = np.empty(days.size + 1, dtype=np.int64)
        indptr[0] = 0
        np.cumsum(nz, out=indptr[1:])
        nz_vals = np.ascontiguousarray(emit_vals[nz], dtype=np.float64)
        cols = np.zeros(nz_vals.size, dtype=np.int64)
        return bt.Targets(
            days=days,
            indptr=indptr,
            cols=cols,
            weights=nz_vals,
            kind="weights",
        )

    w = positions_to_targets(p, lag=lag, rebalance=rebalance)
    return bt.Targets.from_dense(w, kind="weights")


@dataclass(frozen=True)
class SweepRow:
    """并行阈值扫描单组参数的回测摘要。"""

    params: dict
    final_nav: float
    total_return: float
    annual_return: float
    sharpe: float
    max_drawdown: float
    total_turnover: float
    total_fee: float
    total_slippage: float
    total_funding: float
    total_clearance_fee: float
    bankruptcy_deficit: float
    liquidations: int
    tier_cap_exceeded: int
    valid: bool
    n_rebalances: int


def sweep_thresholds(
    crypto_market,
    score,
    grid,
    *,
    lag: int = 1,
    rebalance: str = "on_change",
    allow_short: bool | None = None,
    threads: int = 0,
) -> list[SweepRow]:
    """用 ``panelbt.run_batch_summary`` 恒定内存并行扫描多组滞回/持仓阈值。

    适合 BTC 5 分钟研究（T=70 万 bar × 数十至数百组阈值）：不分配 ``K×T`` 日序列，
    所有策略按真实币安规则（手续费、滑点、资金费、强平与第一档上限）一次并行回测。
    """
    params_list = [dict(p) for p in grid]
    if not params_list:
        return []
    if crypto_market.kind == "spot" and any(
        e.get("kind") == "delist" for e in crypto_market.events
    ):
        raise ValueError("含下架事件的现货市场请使用 crypto_market.run 逐 bar 调度")
    if any(
        p.get("contract_type") in ("CURRENT_QUARTER", "NEXT_QUARTER")
        for p in crypto_market.profiles
    ):
        raise ValueError("季度换月合约请使用 crypto_market.run 逐 bar 调度")

    default_short = (
        (crypto_market.kind == "usdm") if allow_short is None else bool(allow_short)
    )
    if crypto_market.kind == "spot" and default_short:
        raise ValueError("现货市场不支持做空，请设置 allow_short=False")

    targets_list: list[bt.Targets] = []
    rebal_counts: list[int] = []
    t_len, n = crypto_market.market.shape
    score_arr = np.asarray(score, dtype=np.float64)
    if score_arr.ndim == 1:
        if n != 1 or score_arr.shape[0] != t_len:
            raise ValueError(
                f"score 形状 {score_arr.shape} 与市场形状 {(t_len, n)} 不匹配"
            )
    elif score_arr.shape != (t_len, n):
        raise ValueError(f"score 形状 {score_arr.shape} 与市场形状 {(t_len, n)} 不匹配")

    for p in params_list:
        p_short = bool(p.get("allow_short", default_short))
        if crypto_market.kind == "spot" and p_short:
            raise ValueError("现货市场不支持做空")
        pos = signal_to_positions(
            score_arr,
            enter_long=float(p["enter_long"]),
            exit_long=p.get("exit_long"),
            enter_short=p.get("enter_short"),
            exit_short=p.get("exit_short"),
            size=float(p.get("size", 1.0)),
            min_hold=int(p.get("min_hold", 1)),
            cooldown=int(p.get("cooldown", 0)),
            allow_short=p_short,
            nan_policy=str(p.get("nan_policy", "hold")),
        )
        tgt = _positions_to_sparse_targets(pos, lag=lag, rebalance=rebalance)
        targets_list.append(tgt)
        rebal_counts.append(int(tgt.days.size))

    summary = bt.run_batch_summary(
        crypto_market.market,
        targets_list,
        crypto_market.costs,
        crypto_market.config,
        threads=threads,
    )

    periods_per_year = float(crypto_market.periods_per_year)
    sqrt_ppy = math.sqrt(periods_per_year)
    years = t_len / periods_per_year

    cov = summary.coverage
    liq_total = np.zeros(len(params_list), dtype=np.int64)
    for stage in (
        "liquidation_open",
        "liquidation_post_trade",
        "liquidation_intraday",
        "liquidation_close",
    ):
        if stage in cov:
            liq_total += cov[stage]
    tier_cap = (
        cov["tier_cap_exceeded"]
        if "tier_cap_exceeded" in cov
        else np.zeros(len(params_list), dtype=np.int64)
    )

    rows: list[SweepRow] = []
    for k, p in enumerate(params_list):
        u_nav = float(summary.final_unit_nav[k])
        total_ret = u_nav - 1.0
        ann_ret = (
            (u_nav ** (1.0 / years) - 1.0) if (u_nav > 0.0 and years > 0.0) else -1.0
        )
        r_mean = float(summary.return_mean[k])
        r_std = float(summary.return_std[k])
        sharpe = (
            (r_mean / r_std * sqrt_ppy)
            if (math.isfinite(r_std) and r_std > 0.0)
            else math.nan
        )
        fee = float(
            summary.total_commission[k]
            + summary.total_tax[k]
            + summary.total_other_fee[k]
        )
        funding = (
            float(summary.total_funding[k])
            if summary.total_funding is not None
            else 0.0
        )
        clear_fee = (
            float(summary.total_clearance_fee[k])
            if summary.total_clearance_fee is not None
            else 0.0
        )
        deficit = (
            float(summary.total_bankruptcy_deficit[k])
            if summary.total_bankruptcy_deficit is not None
            else 0.0
        )
        tc = int(tier_cap[k])
        rows.append(
            SweepRow(
                params=p,
                final_nav=float(summary.final_nav[k]),
                total_return=total_ret,
                annual_return=ann_ret,
                sharpe=sharpe,
                max_drawdown=float(summary.max_drawdown[k]),
                total_turnover=float(summary.total_turnover[k]),
                total_fee=fee,
                total_slippage=float(summary.total_slippage[k]),
                total_funding=funding,
                total_clearance_fee=clear_fee,
                bankruptcy_deficit=deficit,
                liquidations=int(liq_total[k]),
                tier_cap_exceeded=tc,
                valid=(tc == 0),
                n_rebalances=rebal_counts[k],
            )
        )
    return rows
