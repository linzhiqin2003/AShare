"""现金流 / 定投 / 回撤阶梯加仓策略构造器与原生 ``panelbt`` 运行入口（DESIGN 6.14）。

所有策略均编译为 ``panelbt`` 原生输入（``Config(initial_cash=..., cash_flow=...,
reinvest_dividends=...)`` + ``Targets(kind="delta_cash")``），由 Rust 内核执行。
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import panelbt as bt
from panelbt import metrics
from panelbt.markets import US, convert_home_flows, home_currency_ledger


@dataclass(frozen=True)
class DrawdownTier:
    """一档回撤加仓触发规则：参照序列相对历史高点回撤 >= drawdown 时买入 multiple 倍基准额。"""

    drawdown: float
    multiple: float

    def __post_init__(self) -> None:
        if not (0.0 < self.drawdown < 1.0):
            raise ValueError(f"drawdown 必须在 (0, 1) 内，收到 {self.drawdown}")
        if not (np.isfinite(self.multiple) and self.multiple > 0.0):
            raise ValueError(f"multiple 必须为正有限数，收到 {self.multiple}")


@dataclass(frozen=True)
class TriggerEvent:
    """一次加仓触发记录（用于明细表与图表落点标注）。"""

    cycle: int
    ath_date: str
    ath_value: float
    signal_date: str
    exec_date: str
    exec_idx: int
    tier_label: str
    tier_drawdown: float
    actual_drawdown: float
    unit_multiple: float
    home_amount: float
    fx: float
    security_amount: float


@dataclass(frozen=True)
class CashflowPlan:
    """可直接传给 ``panelbt.run`` 的现金流与增量目标计划。"""

    cash_flow: np.ndarray
    home_flows: np.ndarray
    targets: bt.Targets
    triggers: tuple[TriggerEvent, ...]
    dates: np.ndarray
    n_cycles: int


@dataclass(frozen=True)
class CashflowRun:
    """原生 ``panelbt`` 现金流回测完整结果。"""

    result: bt.Result
    plan: CashflowPlan
    summary: dict[str, Any]
    home_ledger: dict[str, Any] | None
    currency: str
    home_currency: str | None
    reserve_check: dict[str, dict[str, Any]] | None = None


def _normalize_tiers(
    tiers: Sequence[DrawdownTier | tuple[float, float]],
) -> tuple[DrawdownTier, ...]:
    out = [
        t if isinstance(t, DrawdownTier) else DrawdownTier(float(t[0]), float(t[1]))
        for t in tiers
    ]
    if not out:
        raise ValueError("tiers 不能为空")
    out.sort(key=lambda x: x.drawdown)
    for a, b in zip(out, out[1:], strict=False):
        if abs(a.drawdown - b.drawdown) < 1e-12:
            raise ValueError(f"tiers 存在重复回撤档位：{a.drawdown}")
    return tuple(out)


def drawdown_ladder_plan(
    ref_close: Sequence[float] | np.ndarray,
    dates: Sequence[str] | np.ndarray,
    *,
    unit_amount: float,
    tiers: Sequence[DrawdownTier | tuple[float, float]] = (
        (0.10, 1.0),
        (0.20, 2.0),
        (0.30, 4.0),
    ),
    col: int = 0,
    n_cols: int = 1,
    fx: Sequence[float] | np.ndarray | None = None,
    fx_spread: float = 0.0,
    exec_mode: str = "next_open",
    reset_on_ath: bool = True,
) -> CashflowPlan:
    """构造「参照指数回撤阶梯加仓」的严格因果现金流与 ``delta_cash`` 目标计划。

    - ``exec_mode="next_open"``：信号日收盘确认跌破档位，下一个交易日开盘入金并买入（严格因果）；
    - ``exec_mode="same_close"``：信号日当日收盘入金并买入；
    - ``reset_on_ath=True``：只有参照序列创出新历史高点后才重置各档位，反弹过程中绝不加仓；
    - 同一天触发多个档位时合并为当日同一笔入金与增量买单，同时保留逐档 ``triggers`` 记录。
    """
    if exec_mode not in ("next_open", "same_close"):
        raise ValueError("exec_mode 只能是 'next_open' 或 'same_close'")
    if not (np.isfinite(unit_amount) and unit_amount > 0):
        raise ValueError("unit_amount 必须为正有限数")
    if not (0 <= col < n_cols):
        raise ValueError(f"col={col} 超出列数 n_cols={n_cols}")

    ref = np.asarray(ref_close, dtype=np.float64)
    days = np.asarray([str(d) for d in dates])
    t = len(days)
    if ref.shape != (t,) or t == 0:
        raise ValueError("ref_close 与 dates 长度必须一致且非空")
    if not np.all(np.isfinite(ref) & (ref > 0)):
        raise ValueError("ref_close 必须全为有限正数")

    if fx is not None:
        fx_arr = np.asarray(fx, dtype=np.float64)
        if fx_arr.shape != (t,) or not np.all(np.isfinite(fx_arr) & (fx_arr > 0)):
            raise ValueError("fx 长度必须与 dates 一致且全为有限正数")
    else:
        fx_arr = np.ones(t, dtype=np.float64)

    norm_tiers = _normalize_tiers(tiers)
    lag = 1 if exec_mode == "next_open" else 0

    ath = -1.0
    ath_date = ""
    cycle_id = 0
    triggered: set[float] = set()
    home_flows = np.zeros(t, dtype=np.float64)
    triggers: list[TriggerEvent] = []

    for i in range(t):
        ic = float(ref[i])
        if ic >= ath:
            if triggered and reset_on_ath:
                triggered = set()
            ath = ic
            ath_date = str(days[i])
            continue
        dd = 1.0 - ic / ath
        for tier in norm_tiers:
            if dd >= tier.drawdown and tier.drawdown not in triggered:
                if not triggered:
                    cycle_id += 1
                triggered.add(tier.drawdown)
                exec_i = i + lag
                if exec_i >= t:
                    continue
                home_amt = float(unit_amount * tier.multiple)
                fx_exec = float(fx_arr[exec_i])
                sec_amt = float(
                    home_amt / (fx_exec * (1.0 + fx_spread))
                    if fx is not None
                    else home_amt
                )
                home_flows[exec_i] += home_amt
                pct_int = round(tier.drawdown * 100, 1)
                tier_label = (
                    f"-{int(pct_int)}%"
                    if abs(pct_int - round(pct_int)) < 1e-9
                    else f"-{pct_int}%"
                )
                triggers.append(
                    TriggerEvent(
                        cycle=cycle_id,
                        ath_date=ath_date,
                        ath_value=ath,
                        signal_date=str(days[i]),
                        exec_date=str(days[exec_i]),
                        exec_idx=exec_i,
                        tier_label=tier_label,
                        tier_drawdown=tier.drawdown,
                        actual_drawdown=dd,
                        unit_multiple=tier.multiple,
                        home_amount=home_amt,
                        fx=fx_exec,
                        security_amount=sec_amt,
                    )
                )

    sec_flows = (
        convert_home_flows(home_flows, fx_arr, fx_spread=fx_spread)
        if fx is not None
        else home_flows.copy()
    )
    dense = np.full((t, n_cols), np.nan, dtype=np.float64)
    buy_rows = np.flatnonzero(sec_flows > 0)
    dense[buy_rows, col] = sec_flows[buy_rows]
    targets = bt.Targets.from_dense(dense, kind="delta_cash")

    return CashflowPlan(
        cash_flow=sec_flows,
        home_flows=home_flows,
        targets=targets,
        triggers=tuple(triggers),
        dates=days,
        n_cycles=cycle_id,
    )


def periodic_dca_plan(
    dates: Sequence[str] | np.ndarray,
    *,
    amount_per_period: float,
    freq: str = "month",
    col: int = 0,
    n_cols: int = 1,
    fx: Sequence[float] | np.ndarray | None = None,
    fx_spread: float = 0.0,
) -> CashflowPlan:
    """构造等额定期定投计划（每月或每周首个交易日入金买入）。"""
    if freq not in ("month", "week"):
        raise ValueError("freq 只能是 'month' 或 'week'")
    if not (np.isfinite(amount_per_period) and amount_per_period > 0):
        raise ValueError("amount_per_period 必须为正有限数")
    if not (0 <= col < n_cols):
        raise ValueError(f"col={col} 超出列数 n_cols={n_cols}")

    days = np.asarray([str(d) for d in dates])
    t = len(days)
    if t == 0:
        raise ValueError("dates 不能为空")
    fx_arr = (
        np.asarray(fx, dtype=np.float64)
        if fx is not None
        else np.ones(t, dtype=np.float64)
    )
    if fx_arr.shape != (t,) or not np.all(np.isfinite(fx_arr) & (fx_arr > 0)):
        raise ValueError("fx 长度必须与 dates 一致且全为有限正数")

    home_flows = np.zeros(t, dtype=np.float64)
    triggers: list[TriggerEvent] = []
    seen: set[str] = set()
    for i, d in enumerate(days):
        iso = f"{d[:4]}-{d[4:6]}-{d[6:]}" if len(d) == 8 and d.isdigit() else d[:10]
        if freq == "month":
            key = iso[:7]
        else:
            yr, wk, _ = dt.date.fromisoformat(iso).isocalendar()
            key = f"{yr}-W{wk:02d}"
        if key not in seen:
            seen.add(key)
            home_flows[i] = float(amount_per_period)
            fx_i = float(fx_arr[i])
            sec_amt = float(
                amount_per_period / (fx_i * (1.0 + fx_spread))
                if fx is not None
                else amount_per_period
            )
            triggers.append(
                TriggerEvent(
                    cycle=len(seen),
                    ath_date=iso,
                    ath_value=0.0,
                    signal_date=iso,
                    exec_date=iso,
                    exec_idx=i,
                    tier_label="DCA",
                    tier_drawdown=0.0,
                    actual_drawdown=0.0,
                    unit_multiple=1.0,
                    home_amount=float(amount_per_period),
                    fx=fx_i,
                    security_amount=sec_amt,
                )
            )

    sec_flows = (
        convert_home_flows(home_flows, fx_arr, fx_spread=fx_spread)
        if fx is not None
        else home_flows.copy()
    )
    dense = np.full((t, n_cols), np.nan, dtype=np.float64)
    buy_rows = np.flatnonzero(sec_flows > 0)
    dense[buy_rows, col] = sec_flows[buy_rows]
    targets = bt.Targets.from_dense(dense, kind="delta_cash")

    return CashflowPlan(
        cash_flow=sec_flows,
        home_flows=home_flows,
        targets=targets,
        triggers=tuple(triggers),
        dates=days,
        n_cycles=len(seen),
    )


def salary_reserve_check(
    triggers: Sequence[TriggerEvent],
    start_date: str,
    monthly_salary: float,
    save_rates: Sequence[float] = (1.0, 0.5, 0.3),
) -> dict[str, dict[str, Any]]:
    """按不同月储蓄比例核算回测期间现金储备池的最低余额与是否曾出现资金缺口。"""
    s = str(start_date)
    d0 = dt.date.fromisoformat(
        f"{s[:4]}-{s[4:6]}-{s[6:]}" if len(s) == 8 and s.isdigit() else s[:10]
    )
    out: dict[str, dict[str, Any]] = {}
    for rate in save_rates:
        min_bal = 0.0
        cum_spent = 0.0
        for tr in triggers:
            ex = tr.exec_date
            d_tr = dt.date.fromisoformat(
                f"{ex[:4]}-{ex[4:6]}-{ex[6:]}"
                if len(ex) == 8 and ex.isdigit()
                else ex[:10]
            )
            months = max(1, (d_tr.year - d0.year) * 12 + (d_tr.month - d0.month) + 1)
            saved = months * monthly_salary * rate
            cum_spent += tr.home_amount
            bal = saved - cum_spent
            if bal < min_bal:
                min_bal = bal
        out[f"save_{int(round(rate * 100))}pct"] = {
            "save_rate": float(rate),
            "min_cash_balance": round(min_bal, 2),
            "ever_shortfall": bool(min_bal < 0.0),
        }
    return out


def run_cashflow_strategy(
    market: bt.Market,
    plan: CashflowPlan,
    *,
    dates: Sequence[str] | np.ndarray | None = None,
    fx: Sequence[float] | np.ndarray | None = None,
    fx_spread: float = 0.0,
    costs: bt.Costs | None = None,
    initial_cash: float = 0.0,
    initial_fx: float | None = None,
    fractional: bool = True,
    reinvest_dividends: bool = True,
    withholding: float = 0.10,
    slippage: float = 0.0,
    rules: bt.Rules | None = None,
    currency: str = "USD",
    home_currency: str | None = "CNY",
    monthly_salary: float | None = None,
) -> CashflowRun:
    """用原生 Rust ``panelbt`` 引擎执行现金流策略并计算资金加权与跨币种绩效。"""
    t, n = market.shape
    day_axis = np.asarray(plan.dates if dates is None else [str(d) for d in dates])
    if len(day_axis) != t:
        raise ValueError(f"日期长度 {len(day_axis)} 与行情行数 {t} 不一致")

    if costs is None:
        costs = US.costs(day_axis, slippage=slippage)
    cfg = US.config(
        n=n,
        fractional=fractional,
        initial_cash=initial_cash,
        cash_flow=plan.cash_flow,
        withholding=withholding,
        reinvest_dividends=reinvest_dividends,
        record_trades=True,
        rules=rules,
    )
    res = bt.run(market, plan.targets, costs, cfg)
    summary = metrics.cashflow_summary(res, day_axis, initial_cash=initial_cash)
    ledger = None
    if fx is not None:
        ledger = home_currency_ledger(
            res,
            fx,
            dates=day_axis,
            home_flows=plan.home_flows,
            initial_cash=initial_cash,
            initial_fx=initial_fx,
            fx_spread=fx_spread,
        )
    reserve = (
        salary_reserve_check(plan.triggers, str(day_axis[0]), monthly_salary)
        if monthly_salary is not None and monthly_salary > 0
        else None
    )
    return CashflowRun(
        result=res,
        plan=plan,
        summary=summary,
        home_ledger=ledger,
        currency=currency,
        home_currency=home_currency if fx is not None else None,
        reserve_check=reserve,
    )


__all__ = [
    "CashflowPlan",
    "CashflowRun",
    "DrawdownTier",
    "TriggerEvent",
    "drawdown_ladder_plan",
    "periodic_dca_plan",
    "run_cashflow_strategy",
    "salary_reserve_check",
]
