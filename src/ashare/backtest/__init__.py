"""把研究信号和数据层面板接到 `panelbt`：信号与成交的错位、A 股行情与账户规则、现金流策略。"""

from .cashflow import (
    CashflowPlan,
    CashflowRun,
    DrawdownTier,
    TriggerEvent,
    drawdown_ladder_plan,
    periodic_dca_plan,
    run_cashflow_strategy,
    salary_reserve_check,
)
from .futures import book_from_table, futures_portfolio
from .market import (
    BacktestMarket,
    boards,
    iso_dates,
    market_from_panel,
    market_inputs,
    required_fields,
)
from .timing import execution_days, execution_targets

__all__ = [
    "BacktestMarket",
    "CashflowPlan",
    "CashflowRun",
    "DrawdownTier",
    "TriggerEvent",
    "boards",
    "book_from_table",
    "drawdown_ladder_plan",
    "execution_days",
    "execution_targets",
    "futures_portfolio",
    "iso_dates",
    "market_from_panel",
    "market_inputs",
    "periodic_dca_plan",
    "required_fields",
    "run_cashflow_strategy",
    "salary_reserve_check",
]
