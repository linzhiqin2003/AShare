"""两种独立实现运行同一组契约，模拟柜台推送只入队。"""

import json
from dataclasses import replace

import pytest
from paperbroker import Broker

from ashare.broker import (
    BrokerAdapter,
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
    PaperBrokerAdapter,
    Position,
    make_client_order_id,
)
from ashare.paper.market import normalize, timestamp
from ashare.paper.runner import report

SYMBOL = "600000.SH"
DAY = 20261116
T = timestamp("2026-11-16 10:00:00")
ORDER = OrderRequest(SYMBOL, OrderSide.BUY, 500, limit_price=10, client_order_id="once")


class MockQmtStyleBroker:
    """独立柜台替身。撤单受理与交易所确认分离，推送可丢失或重复。"""

    name = "mock_qmt"
    is_live = True
    codes = {
        48: OrderStatus.PENDING,
        49: OrderStatus.PENDING,
        50: OrderStatus.SUBMITTED,
        51: OrderStatus.CANCELING,
        52: OrderStatus.CANCELING,
        53: OrderStatus.PARTIAL_CANCELED,
        54: OrderStatus.CANCELED,
        55: OrderStatus.PARTIAL,
        56: OrderStatus.FILLED,
        57: OrderStatus.REJECTED,
    }

    def __init__(self):
        self.connected = self.failed = self.in_callback = False
        self.requests = {}
        self.filled = {}
        self.state = {}
        self.queue = []
        self.deals = []
        self.sent = []

    def connect(self):
        self.connected = True

    def close(self):
        self.connected = False

    def status(self):
        return (
            ConnectionStatus.CONNECTED
            if self.connected
            else ConnectionStatus.DISCONNECTED
        )

    def _check(self):
        if not self.connected:
            raise BrokerConnectionError("未连接")
        assert not self.in_callback, "回调里同步查询将阻塞"

    def _query(self, result):
        self._check()
        if result is None:
            raise BrokerQueryError("查询失败")
        return result

    def callback(self, event):
        self.in_callback = True
        try:
            self.queue.append(event)
        finally:
            self.in_callback = False

    def submit(self, order):
        self._check()
        cid = order.client_order_id or make_client_order_id()
        if cid not in self.requests:
            self.sent.append(order)
            self.requests[cid] = order
            self.filled[cid] = 0
            self.state[cid] = 57 if order.quantity % 100 else 50
            self.callback(BrokerEvent("order", cid))
        return cid

    def cancel(self, client_order_id):
        self._check()
        if self.state.get(client_order_id) not in (50, 55):
            return False
        self.state[client_order_id] = 52 if self.filled[client_order_id] else 51
        return True

    def confirm_cancel(self, cid):
        self.state[cid] = 53 if self.filled[cid] else 54

    def fill(self, cid, qty):
        order = self.requests[cid]
        self.filled[cid] += qty
        self.state[cid] = 56 if self.filled[cid] == order.quantity else 55
        deal = Fill(
            cid, order.symbol, order.side, qty, 10, str(len(self.deals)), commission=5
        )
        self.deals.append(deal)
        self.callback(BrokerEvent("fill", cid, deal))

    def orders(self):
        return self._query(
            None
            if self.failed
            else [
                Order(
                    cid,
                    r.symbol,
                    r.side,
                    r.quantity,
                    self.codes.get(self.state[cid], OrderStatus.UNKNOWN),
                    self.filled[cid],
                    r.limit_price,
                    reason="quantity" if self.state[cid] == 57 else "",
                )
                for cid, r in self.requests.items()
            ]
        )

    def positions(self):
        total = sum(self.filled.values())
        return self._query(
            None
            if self.failed
            else [Position(SYMBOL, total, 0, market_value=total * 10)]
            if total
            else []
        )

    def cash(self):
        return self._query(
            None
            if self.failed
            else CashBalance(
                100_000 - sum(self.filled.values()) * 10 - len(self.deals) * 5,
                equity=100_000 - len(self.deals) * 5,
            )
        )

    def trades(self):
        return self._query(None if self.failed else list(self.deals))

    def events(self):
        self._check()
        result, self.queue = self.queue, []
        return result


def quote(broker, volume):
    t = T + volume
    data = normalize(
        [
            dict(
                ts_code=SYMBOL,
                close=10,
                vol=volume,
                trade_time="2026-11-16 10:00:0" + str(volume // 1000),
            )
        ],
        [SYMBOL],
    )
    broker.feed(data, received_at=t)


def prepare(broker):
    broker.session(T, DAY, "continuous")
    quote(broker, 0)
    return broker


@pytest.fixture(params=["paper", "qmt"])
def adapter(request):
    a = (
        PaperBrokerAdapter(prepare(Broker([SYMBOL], 100_000)))
        if request.param == "paper"
        else MockQmtStyleBroker()
    )
    assert isinstance(a, BrokerAdapter)
    assert a.status() == ConnectionStatus.DISCONNECTED
    a.connect()
    assert a.status() == ConnectionStatus.CONNECTED
    yield a
    a.close()


def test_disconnect_and_idempotent_restart(adapter):
    assert adapter.submit(ORDER) == adapter.submit(ORDER) == "once"
    assert len(adapter.orders()) == 1
    adapter.close()
    for method in (
        adapter.cash,
        adapter.events,
        adapter.orders,
        adapter.positions,
        adapter.trades,
        lambda: adapter.submit(ORDER),
        lambda: adapter.cancel("once"),
    ):
        with pytest.raises(BrokerConnectionError):
            method()
        assert adapter.status() == ConnectionStatus.DISCONNECTED
    adapter.connect()
    assert adapter.submit(ORDER) == "once"
    assert len(adapter.orders()) == 1


@pytest.mark.parametrize("partial", [False, True])
def test_cancel_after_query(adapter, partial):
    cid = adapter.submit(ORDER)
    assert adapter.orders()[0].status == OrderStatus.SUBMITTED
    if partial:
        if adapter.is_live:
            adapter.fill(cid, 100)
        else:
            quote(adapter.broker, 1000)
        assert adapter.orders()[0].status == OrderStatus.PARTIAL
        assert adapter.orders()[0].remaining == 400
        (fill,) = adapter.trades()
        assert (fill.client_order_id, fill.price, fill.commission, fill.quantity) == (
            cid,
            10,
            5,
            100,
        )
        assert adapter.positions()[0].quantity == 100
        assert adapter.positions()[0].sellable == 0
        assert adapter.cash().equity == 99995
        assert any(e.fill == fill for e in adapter.events())
    assert adapter.cancel(cid)
    if adapter.is_live:
        assert adapter.orders()[0].status == OrderStatus.CANCELING
        adapter.confirm_cancel(cid)
    (order,) = adapter.orders()
    assert order.status == (
        OrderStatus.PARTIAL_CANCELED if partial else OrderStatus.CANCELED
    )
    assert order.status.is_terminal() and not order.status.is_active()
    assert not adapter.cancel(cid)
    assert adapter.cash().available == (98995 if partial else 100000)
    assert json.loads(json.dumps(order.to_dict()))["status"] == order.status.value


def test_complete_fill_and_report(adapter):
    cid = adapter.submit(ORDER)
    if adapter.is_live:
        adapter.fill(cid, 500)
    else:
        quote(adapter.broker, 5000)
        result = adapter.daily_report()
        assert result == report(adapter.broker, adapter.broker.history)
        assert result["version"] == 2 and result["fills"][0]["price"] == 100000
    assert adapter.orders()[0].status == OrderStatus.FILLED
    assert not adapter.cancel(cid)
    assert adapter.trades()[0].quantity == 500


def test_rejected_order(adapter):
    rejected = replace(ORDER, quantity=1)
    assert adapter.submit(rejected) == adapter.submit(rejected) == "once"
    (order,) = adapter.orders()
    assert order.status == OrderStatus.REJECTED and order.reason
    assert not adapter.cancel("once")
    assert adapter.trades() == []


def test_empty_differs_from_query_failure(adapter, monkeypatch):
    assert adapter.positions() == adapter.orders() == adapter.trades() == []
    if adapter.is_live:
        adapter.failed = True
    else:
        monkeypatch.setattr(adapter.broker, "account", lambda: None)
        monkeypatch.setattr(adapter.broker, "dump", lambda: None)
        monkeypatch.setattr(adapter.broker, "history", None)
    for method in (adapter.positions, adapter.cash, adapter.orders, adapter.trades):
        with pytest.raises(BrokerQueryError):
            method()


def test_unknown_and_pending_status():
    a = MockQmtStyleBroker()
    a.connect()
    a.submit(ORDER)
    a.state["once"] = 48
    assert a.orders()[0].status == OrderStatus.PENDING
    a.state["once"] = 999
    status = a.orders()[0].status
    assert (
        status == OrderStatus.UNKNOWN
        and not status.is_active()
        and not status.is_terminal()
    )
    assert set(a.codes.values()) == set(OrderStatus) - {OrderStatus.UNKNOWN}


def test_journal_recovers_client_ids(tmp_path):
    for attempt in range(2):
        with PaperBrokerAdapter(symbols=[SYMBOL], journal=tmp_path) as adapter:
            if attempt == 0:
                prepare(adapter.broker)
            assert adapter.submit(ORDER) == "once"
            assert (
                adapter.submit(replace(ORDER, client_order_id="bad", quantity=1))
                == "bad"
            )
            assert [(o.client_order_id, o.status) for o in adapter.orders()] == [
                ("once", OrderStatus.SUBMITTED),
                ("bad", OrderStatus.REJECTED),
            ]
    assert (
        sum(
            json.loads(row)["body"]["kind"] == "event"
            for row in (tmp_path / "events.jsonl").read_text().splitlines()
        )
        == 3
    )


@pytest.mark.parametrize(
    "changes",
    [dict(client_order_id=x) for x in ("", " ", "汉字", "x" * 25)]
    + [
        dict(quantity=0),
        dict(quantity=0.1),
        dict(quantity=True),
        dict(limit_price=None),
        dict(limit_price=-2),
        dict(limit_price=float("nan")),
        dict(reference_price=float("inf")),
    ],
)
def test_bad_request(changes):
    with pytest.raises(ValueError):
        replace(ORDER, **changes)


def test_generated_ids():
    ids = {make_client_order_id("as") for _ in range(2000)}
    assert len(ids) == 2000 and all(
        i.startswith("as") and i.isascii() and len(i) <= 24 for i in ids
    )
