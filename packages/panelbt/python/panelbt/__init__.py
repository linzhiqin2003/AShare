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
    Costs,
    DelistEvent,
    ExpiryEvent,
    Futures,
    Liquidation,
    MarginModel,
    Market,
    Result,
    Rules,
    SummaryBatchResult,
    Targets,
    Trade,
    TradeReason,
)
from .step import DayRecord, Simulator, State
from .weights import GroupWeightTargets, WeightResult, run_weights, run_weights_batch

_check_reduction_order()
del _check_reduction_order

__all__ = [
    "Config",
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
    "MarginModel",
    "Result",
    "Rules",
    "SummaryBatchResult",
    "Simulator",
    "State",
    "Targets",
    "Trade",
    "TradeReason",
    "markets",
    "run",
    "run_batch",
    "run_batch_summary",
    "run_weights",
    "run_weights_batch",
    "run_group_weights",
    "run_group_weights_batch",
]
