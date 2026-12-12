"""券商边界的不可变值。金额、价格用元，时间用毫秒，数量用股。"""

import math
import time
from base64 import urlsafe_b64encode
from dataclasses import asdict, dataclass
from enum import Enum, StrEnum
from itertools import count
from os import getpid


class BrokerError(RuntimeError):
    """券商操作失败。"""


class BrokerConnectionError(BrokerError):
    """未连接或连接已断开，由上层决定是否重连。"""


class BrokerQueryError(BrokerError):
    """查询失败。成功但没有记录时应返回空列表。"""


class RiskRejectedError(BrokerError):
    def __init__(self, rule: str, reason: str):
        self.rule, self.reason = rule, reason
        super().__init__(f"{rule}：{reason}")


class PluginError(RuntimeError):
    def __init__(self, origin: str, reason: str):
        self.origin = origin
        super().__init__(f"插件 {origin}：{reason}")


class OrderSide(StrEnum):
    BUY = "buy"
    SELL = "sell"


class OrderType(StrEnum):
    LIMIT = "limit"
    MARKET = "market"


class OrderStatus(StrEnum):
    PENDING = "pending"
    SUBMITTED = "submitted"
    PARTIAL = "partial"
    FILLED = "filled"
    CANCELING = "canceling"
    CANCELED = "canceled"
    PARTIAL_CANCELED = "partial_canceled"
    REJECTED = "rejected"
    UNKNOWN = "unknown"

    def is_terminal(self) -> bool:
        return self in (
            self.FILLED,
            self.CANCELED,
            self.PARTIAL_CANCELED,
            self.REJECTED,
        )

    def is_active(self) -> bool:
        # 未知状态须人工核查，不能推断已撤或可以重发。
        return self in (self.PENDING, self.SUBMITTED, self.PARTIAL, self.CANCELING)


class ConnectionStatus(StrEnum):
    DISCONNECTED = "disconnected"
    CONNECTED = "connected"
    ERROR = "error"


_sequence = count(time.time_ns())


def make_client_order_id(prefix: str = "as") -> str:
    """进程号和单调序列；重试时复用首次生成的编号。"""
    if not isinstance(prefix, str) or not prefix.isascii():
        raise ValueError("订单前缀须为 ASCII")
    serial = getpid().to_bytes(4) + next(_sequence).to_bytes(8)
    return prefix[:8] + urlsafe_b64encode(serial).decode("ascii")


class _Record:
    def to_dict(self) -> dict:
        return asdict(
            self,
            dict_factory=lambda items: {
                k: v.value if isinstance(v, Enum) else v for k, v in items
            },
        )


@dataclass(frozen=True)
class OrderRequest(_Record):
    symbol: str
    side: OrderSide
    quantity: int
    order_type: OrderType = OrderType.LIMIT
    limit_price: float | None = None
    client_order_id: str | None = None
    reference_price: float | None = None
    reason: str = ""

    def __post_init__(self):
        object.__setattr__(self, "side", OrderSide(self.side))
        object.__setattr__(self, "order_type", OrderType(self.order_type))
        if not isinstance(self.symbol, str) or not self.symbol.strip():
            raise ValueError("证券代码不能为空")
        cid = self.client_order_id
        if cid is not None and (
            not isinstance(cid, str)
            or not cid.strip()
            or len(cid) > 24
            or not cid.isascii()
        ):
            raise ValueError("client_order_id 须为 1 至 24 个 ASCII 字符")
        if type(self.quantity) is not int or self.quantity <= 0:
            raise ValueError("quantity 须为正整数")
        if self.order_type == OrderType.LIMIT and self.limit_price is None:
            raise ValueError("限价单须给出 limit_price")
        for price in (self.limit_price, self.reference_price):
            if price is not None and (
                type(price) not in (float, int)
                or not math.isfinite(price)
                or price <= 0
            ):
                raise ValueError("委托价与参考价须为有限正数")


@dataclass(frozen=True)
class Order(_Record):
    client_order_id: str
    symbol: str
    side: OrderSide
    quantity: int
    status: OrderStatus
    filled_quantity: int = 0
    limit_price: float | None = None
    order_type: OrderType = OrderType.LIMIT
    broker_order_id: str | None = None
    reason: str = ""
    timestamp: int = 0

    @property
    def remaining(self) -> int:
        return self.quantity - self.filled_quantity


@dataclass(frozen=True)
class Fill(_Record):
    client_order_id: str
    symbol: str
    side: OrderSide
    quantity: int
    price: float
    trade_id: str = ""
    timestamp: int = 0
    commission: float = 0
    tax: float = 0
    other_fee: float = 0


@dataclass(frozen=True)
class Position(_Record):
    symbol: str
    quantity: int
    sellable: int
    frozen: int = 0
    cost_price: float = 0
    market_value: float = 0
    mark: float = 0


@dataclass(frozen=True)
class CashBalance(_Record):
    available: float
    frozen: float = 0
    equity: float = 0
    market_value: float | None = None
    flows: float | None = None
    dividend: float = 0
    interest: float = 0


@dataclass(frozen=True)
class BrokerEvent(_Record):
    type: str
    client_order_id: str | None = None
    fill: Fill | None = None
    timestamp: int = 0
    status: OrderStatus | None = None
    reason: str = ""
    sequence: int = 0
