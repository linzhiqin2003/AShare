"""高频（含 BTC 5 分钟）涨跌预测研究工具包。

提供严格防前视的完整研究链路：
- ``labels``：未来收益与涨跌方向标签（支持开盘/收盘口径、死区过滤与永续资金费扣除）；
- ``splits``：带 purge 与 embargo 的滚动/扩展 Walk-Forward 与 Purged K-Fold 切分；
- ``metrics``：向量化 ROC-AUC、Brier、LogLoss、IC、Newey-West HAC 与无重叠相位 t 检验；
- ``backtest``：滞回阈值信号转仓位与基于 ``panelbt.run_batch_summary`` 的并行阈值扫描；
- ``causal``：前缀截断一致性的防前视自检。
"""

from .backtest import (
    SweepRow,
    positions_to_targets,
    signal_to_positions,
    sweep_thresholds,
)
from .causal import CausalCheckResult, assert_causal, check_causal
from .labels import direction_labels, forward_returns, funding_rates_from_market
from .metrics import (
    PredictionReport,
    balanced_accuracy,
    brier_score,
    evaluate_predictions,
    hit_rate,
    information_coefficient,
    log_loss,
    newey_west_tstat,
    non_overlapping_tstat,
    roc_auc,
)
from .splits import Split, purged_kfold, purged_walk_forward

__all__ = [
    "CausalCheckResult",
    "PredictionReport",
    "Split",
    "SweepRow",
    "assert_causal",
    "balanced_accuracy",
    "brier_score",
    "check_causal",
    "direction_labels",
    "evaluate_predictions",
    "forward_returns",
    "funding_rates_from_market",
    "hit_rate",
    "information_coefficient",
    "log_loss",
    "newey_west_tstat",
    "non_overlapping_tstat",
    "positions_to_targets",
    "purged_kfold",
    "purged_walk_forward",
    "roc_auc",
    "signal_to_positions",
    "sweep_thresholds",
]
