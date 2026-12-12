"""将模拟盘的当日定点账本转换成券商协议，撮合与结算仍由原内核负责。"""

import json
from threading import RLock

from paperbroker import SCALE, Broker
from paperbroker.journal import canonical, durable_write

from .risk import query
from .types import (
    BrokerConnectionError,
    BrokerEvent,
    BrokerQueryError,
    CashBalance,
    ConnectionStatus,
    Fill,
    Order,
    OrderRequest,
    OrderSide,
    OrderStatus,
    OrderType,
    Position,
    make_client_order_id,
)


def _status(raw):
    partial = raw["remaining"] < raw["qty"]
    match raw["status"]:
        case "open":
            return OrderStatus.PARTIAL if partial else OrderStatus.SUBMITTED
        case "filled":
            return OrderStatus.FILLED
        case "cancelled" | "canceled" | "expired":
            return OrderStatus.PARTIAL_CANCELED if partial else OrderStatus.CANCELED
        case _:
            return OrderStatus.UNKNOWN


class PaperBrokerAdapter:
    name = "paper"
    is_live = False

    def __init__(
        self,
        broker: Broker | None = None,
        *,
        symbols=None,
        initial_cash=1_000_000,
        config=None,
        **options,
    ):
        if broker is None:
            from ashare.paper.profiles import configuration

            self._factory = lambda: Broker(
                symbols, initial_cash, config or configuration(symbols), **options
            )
        else:
            if options or symbols is not None or config is not None:
                raise ValueError("传入现成账本时不能另给建账参数")
            self._factory = None
        self._broker = broker
        self._connected = False
        self._lock = RLock()
        self._ids = {}
        self._by_seq = {}
        self._rejected = {}
        self._path = None

    @property
    def broker(self) -> Broker:
        if not self._connected:
            raise BrokerConnectionError("模拟券商未连接")
        return self._broker

    def connect(self):
        if self._connected:
            return
        if self._broker is None:
            self._broker = self._factory()
        journal = self._broker.journal
        if journal:
            self._path = journal.directory / "client_orders.json"
            if self._path.exists():
                self._by_seq = {
                    int(k): v for k, v in json.loads(self._path.read_bytes()).items()
                }
                for _seq, request in self._by_seq.items():
                    self._ids[request["client_order_id"]] = None
                for event in self._broker.history:
                    if event["seq"] in self._by_seq:
                        self._remember(
                            event, OrderRequest(**self._by_seq[event["seq"]])
                        )
        self._connected = True

    def close(self):
        if self._factory and self._broker and self._broker.journal:
            self._broker.close()
            self._broker = None
        self._connected = False

    def status(self):
        return (
            ConnectionStatus.CONNECTED
            if self._connected
            else ConnectionStatus.DISCONNECTED
        )

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, *args):
        self.close()

    def _state(self):
        return json.loads(query(self.broker.dump))

    def _remember(self, event, request):
        cid = request.client_order_id
        if event["type"] == "accepted":
            self._ids[cid] = event["id"]
        elif event["type"] == "rejected":
            self._ids[cid] = None
            self._rejected[cid] = (
                event["day"],
                Order(
                    cid,
                    request.symbol,
                    request.side,
                    request.quantity,
                    OrderStatus.REJECTED,
                    limit_price=request.limit_price,
                    order_type=request.order_type,
                    timestamp=event["time"],
                    reason=event["reason"],
                ),
            )

    def submit(self, order: OrderRequest) -> str:
        with self._lock:
            broker = self.broker
            cid = order.client_order_id or make_client_order_id()
            if cid in self._ids:
                return cid
            price = order.limit_price or order.reference_price
            if price is None:
                raise ValueError("模拟盘市价单须指定保护价或参考价")
            state = self._state()
            # 客户号在内核写日志前占位。若崩溃，按输出序号恢复受理或废单结果。
            seq = state["event_sequence"] + 1
            request = order.to_dict() | dict(client_order_id=cid, reason="")
            self._by_seq[seq] = request
            if self._path:
                durable_write(self._path, canonical(self._by_seq))
            self._ids[cid] = None
            result = broker.order(
                state["time"],
                order.symbol,
                order.side.value,
                order.quantity,
                price,
                order.order_type.value,
            )
            self._remember(result["events"][0], OrderRequest(**request))
            return cid

    def _clients(self):
        return {oid: cid for cid, oid in self._ids.items() if oid is not None}

    def cancel(self, client_order_id):
        with self._lock:
            broker = self.broker
            oid = self._ids.get(client_order_id)
            if oid is None:
                return False
            return broker.cancel(self._state()["time"], oid)["accepted"]

    def orders(self) -> list[Order]:
        state = self._state()
        clients = self._clients()
        result = []
        for raw in state["orders"]:
            oid = raw["id"]
            cid = clients.get(oid, f"paper-{oid}")
            self._ids.setdefault(cid, oid)
            result.append(
                Order(
                    cid,
                    self.broker.symbols[raw["symbol"]],
                    OrderSide(raw["side"]),
                    raw["qty"],
                    _status(raw),
                    raw["qty"] - raw["remaining"],
                    raw["price"] / SCALE,
                    OrderType(raw["kind"]),
                    str(oid),
                    timestamp=raw["time"],
                )
            )
        result.extend(o for day, o in self._rejected.values() if day == state["day"])
        return sorted(result, key=lambda o: o.timestamp)

    def _fill(self, event, clients):
        fees = event["fees"]
        return Fill(
            clients.get(event["id"], f"paper-{event['id']}"),
            self.broker.symbols[event["symbol"]],
            OrderSide(event["side"]),
            event["qty"],
            event["price"] / SCALE,
            str(event["seq"]),
            event["time"],
            fees["commission"] / SCALE,
            fees["tax"] / SCALE,
            fees["other"] / SCALE,
        )

    def trades(self) -> list[Fill]:
        clients = self._clients()
        history = self.broker.history
        if history is None:
            raise BrokerQueryError("模拟盘成交查询失败")
        return [self._fill(e, clients) for e in history if e["type"] == "fill"]

    def positions(self) -> list[Position]:
        account = query(self.broker.account)
        marks = self._state()["marks"]
        return [
            Position(
                s,
                pos["total"],
                pos["sellable"],
                pos["frozen"],
                pos["cost"] / pos["total"] / SCALE,
                pos["total"] * mark / SCALE,
                mark / SCALE,
            )
            for s, pos, mark in zip(
                self.broker.symbols, account["positions"], marks, strict=True
            )
            if pos["total"]
        ]

    def cash(self) -> CashBalance:
        raw = query(self.broker.account)
        return CashBalance(
            *(
                raw[key] / SCALE
                for key in ("cash", "frozen", "equity", "market_value", "flows")
            )
        )

    def events(self) -> list[BrokerEvent]:
        clients = self._clients()
        result = []
        for e in query(self.broker.events):
            oid = e.get("id")
            cid = clients.get(oid, f"paper-{oid}" if oid else None)
            status = None
            if e["type"] == "rejected":
                cid = self._by_seq.get(e["seq"], {}).get("client_order_id", cid)
                status = OrderStatus.REJECTED
            elif e["type"] == "accepted":
                status = OrderStatus.SUBMITTED
            elif e["type"] == "ended":
                status = _status(
                    e
                    | {
                        "qty": next(
                            (
                                o.quantity
                                for o in self.orders()
                                if o.client_order_id == cid
                            ),
                            e["remaining"],
                        )
                    }
                )
            result.append(
                BrokerEvent(
                    e["type"],
                    cid,
                    self._fill(e, clients) if e["type"] == "fill" else None,
                    e["time"],
                    status,
                    e.get("reason", ""),
                    e["seq"],
                )
            )
        return result

    def daily_report(self) -> dict:
        from ashare.paper.runner import report

        return report(self.broker, self.broker.history)
