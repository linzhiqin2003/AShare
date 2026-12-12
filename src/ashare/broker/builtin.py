"""内置行情适配器与生命周期审计。行情客户端由调用方统一管理。"""

from pathlib import Path
from time import time

from .paper_adapter import PaperBrokerAdapter
from .protocol import BaseHook
from .risk import audit
from .types import BrokerConnectionError, ConnectionStatus


class SourceFeed:
    """订阅时建立证券表，回放按原始证券表解释行号。"""

    def __init__(self, name, *, symbols=None, interval=None, **options):
        self.name, self.options = name, options
        self.symbols = list(symbols or [])
        self.interval = (
            interval if interval is not None else (3 if name == "tushare_rt" else 0)
        )
        self._connected = False
        self.source = None

    def connect(self):
        self._connected = True

    def close(self):
        self._connected = False

    def status(self):
        return (
            ConnectionStatus.CONNECTED
            if self._connected
            else ConnectionStatus.DISCONNECTED
        )

    def subscribe(self, symbols):
        from ashare.paper.source import LiveSource, MinuteSource, ReplaySource

        if not self._connected:
            raise BrokerConnectionError("行情未连接")
        if self.name == "replay":
            self.source = ReplaySource(
                Path(self.options["directory"]), self.options.get("day")
            )
            self.symbols = self.symbols or list(symbols)
        elif self.name == "minute":
            self.source = MinuteSource(symbols=list(symbols), **self.options)
        else:
            self.source = LiveSource(
                symbols=self.symbols or list(symbols),
                watchlist=list(symbols),
                interval=self.interval,
                **self.options,
            )
            self.interval = self.source.interval

    def poll(self):
        if not self._connected or self.source is None:
            raise BrokerConnectionError("行情未连接或未订阅")
        batch = self.source.poll()
        if batch is not None and self.name == "replay":
            batch.symbols = self.symbols
        return batch


class AuditLog(BaseHook):
    name = "audit_log"

    def __init__(self, path=None):
        self.path = Path(path) if path else None

    def _log(self, event, **fields):
        audit(self.path, time=time(), event=event, **fields)

    def on_before_order(self, order, context):
        self._log(
            "before_order",
            client_order_id=order.client_order_id,
            symbol=order.symbol,
            quantity=order.quantity,
            side=order.side.value,
        )
        return order

    def on_after_order(self, order, client_order_id, context):
        self._log("after_order", client_order_id=client_order_id)

    def on_fill(self, fill, context):
        self._log("fill", **fill.to_dict())

    def on_day_settled(self, day, report, context):
        self._log("day_settled", day=day)

    def on_error(self, stage, error, context):
        self._log("error", stage=stage, error=type(error).__name__)


def register(hub):
    from functools import partial

    for name in ("paper", "paperbroker"):
        hub.add_broker(name, PaperBrokerAdapter, "本地模拟券商", is_live=False)
    for name, desc in (
        ("tushare_rt", "实时快照"),
        ("replay", "录制回放"),
        ("minute", "分钟合成快照"),
    ):
        hub.add_feed(name, partial(SourceFeed, name), desc)
    hub.add_hook("audit_log", AuditLog, "生命周期审计日志")
