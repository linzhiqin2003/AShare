"""Panel portfolio backtesting with NumPy as the only runtime dependency."""

from . import markets
from ._numpy_compat import check_reduction_order as _check_reduction_order
from .api import run, run_batch, run_batch_summary
from .futures import HedgeRoundingWarning
from .futures_book import FuturesAccount, FuturesBook
from .group_weights import (
    GroupExposureCache,
    run_group_weights,
    run_group_weights_batch,
)
from .models import (
    Config,
    CorporateActions,
    Costs,
    DelistEvent,
    ExpiryEvent,
    Futures,
    Liquidation,
    MarginModel,
    Market,
    PortfolioRules,
    Result,
    Rules,
    SparsePositions,
    SummaryBatchResult,
    Targets,
    Trade,
    TradeReason,
    TradesTable,
)
from .step import DayRecord, Simulator, State
from .strategy import Context, PositionView, Strategy, StrategyRunner, run_strategy
from .weights import GroupWeightTargets, WeightResult, run_weights, run_weights_batch

_check_reduction_order()
del _check_reduction_order

__all__ = [
    "Config",
    "Context",
    "PositionView",
    "Strategy",
    "StrategyRunner",
    "run_strategy",
    "CorporateActions",
    "Costs",
    "DayRecord",
    "DelistEvent",
    "ExpiryEvent",
    "Futures",
    "Liquidation",
    "FuturesAccount",
    "FuturesBook",
    "HedgeRoundingWarning",
    "GroupWeightTargets",
    "GroupExposureCache",
    "WeightResult",
    "Market",
    "PortfolioRules",
    "MarginModel",
    "Result",
    "Rules",
    "SparsePositions",
    "SummaryBatchResult",
    "Simulator",
    "State",
    "Targets",
    "Trade",
    "TradeReason",
    "TradesTable",
    "markets",
    "run",
    "run_batch",
    "run_batch_summary",
    "run_weights",
    "run_weights_batch",
    "run_group_weights",
    "run_group_weights_batch",
]
