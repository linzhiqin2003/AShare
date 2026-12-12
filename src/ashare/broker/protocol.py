"""同步券商、行情和钩子契约。推送线程只入队，查询由调度线程发起。"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

from .types import (
    BrokerEvent,
    CashBalance,
    ConnectionStatus,
    Fill,
    Order,
    OrderRequest,
    Position,
)

if TYPE_CHECKING:
    from ashare.paper.source import Batch


@runtime_checkable
class BrokerAdapter(Protocol):
    name: str
    is_live: bool

    def connect(self) -> None: ...
    def close(self) -> None: ...
    def status(self) -> ConnectionStatus: ...
    def submit(self, order: OrderRequest) -> str:
        """返回客户订单号，同一编号重复提交不可再下单。"""
        ...

    def cancel(self, client_order_id: str) -> bool:
        """仅表示受理撤单，最终状态查 orders。"""
        ...

    def orders(self) -> list[Order]: ...
    def trades(self) -> list[Fill]: ...
    def positions(self) -> list[Position]: ...
    def cash(self) -> CashBalance: ...
    def events(self) -> list[BrokerEvent]: ...


@runtime_checkable
class FeedAdapter(Protocol):
    name: str
    interval: float

    def connect(self) -> None: ...
    def close(self) -> None: ...
    def status(self) -> ConnectionStatus: ...
    def subscribe(self, symbols: list[str]) -> None: ...
    def poll(self) -> Batch | None: ...


@runtime_checkable
class HookPlugin(Protocol):
    name: str

    def on_before_order(
        self, order: OrderRequest, context: dict
    ) -> OrderRequest | None: ...
    def on_after_order(
        self, order: OrderRequest, client_order_id: str, context: dict
    ) -> None: ...
    def on_fill(self, fill: Fill, context: dict) -> None: ...
    def on_day_settled(self, day: str, report: dict, context: dict) -> None: ...
    def on_error(self, stage: str, error: Exception, context: dict) -> None: ...


class BaseHook:
    """默认原样放行，子类只需实现关心的事件。"""

    name = "base"

    def on_before_order(
        self, order: OrderRequest, context: dict
    ) -> OrderRequest | None:
        return order

    def on_after_order(
        self, order: OrderRequest, client_order_id: str, context: dict
    ) -> None:
        pass

    def on_fill(self, fill: Fill, context: dict) -> None:
        pass

    def on_day_settled(self, day: str, report: dict, context: dict) -> None:
        pass

    def on_error(self, stage: str, error: Exception, context: dict) -> None:
        pass
