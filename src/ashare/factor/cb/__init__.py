"""可转债横截面研究。"""

from dataclasses import asdict

from .inputs import EXPOSURES, FIELDS, CBConfig, align_stock
from .labels import ForwardReturns, forward_returns
from .model import SCENARIOS, Clause, european_call
from .study import CBStudy, research

__all__ = [
    "catalog",
    "EXPOSURES",
    "FIELDS",
    "CBConfig",
    "CBStudy",
    "Clause",
    "ForwardReturns",
    "align_stock",
    "european_call",
    "forward_returns",
    "research",
]


def catalog():
    """不打开本地库即可查字段和默认设置。"""
    return dict(
        fields=FIELDS.copy(),
        exposures=EXPOSURES.copy(),
        defaults=asdict(CBConfig()),
        scenarios={
            k: dict(window=w, required=n, ratio=r) for k, (w, n, r) in SCENARIOS.items()
        },
    )
