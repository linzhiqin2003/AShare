"""A 股时点财务库与面板回放矩阵。

同时提供：
- 独立研究目录的三张合并报表日终时点库（``FinancialDB`` / ``build`` / ``release`` / ``supplement``）；
- 面向主面板与扩展字段 ``ashare.stock_fields/2`` 的按日回放矩阵（``PITMatrix`` / ``pit_columns`` / ``pit_events``）。
"""

from .archive import build, release
from .matrix import (
    OBSERVATION_KEYS,
    PITMatrix,
    pit_columns,
    pit_events,
)
from .matrix import (
    _applicable as _applicable,
)
from .matrix import (
    _observation_rows as _observation_rows,
)
from .matrix import (
    _observations as _observations,
)
from .matrix import (
    _ordinal as _ordinal,
)
from .matrix import (
    _report_kinds as _report_kinds,
)
from .reader import FinancialDB
from .sources import ITEMS, supplement

__all__ = [
    "FinancialDB",
    "ITEMS",
    "OBSERVATION_KEYS",
    "PITMatrix",
    "build",
    "pit_columns",
    "pit_events",
    "release",
    "supplement",
]
