"""发现、风控、审计和查询驱动的回报分发。"""

import json
from dataclasses import dataclass, replace

import pytest

from ashare.broker import (
    BaseHook,
    BrokerConnectionError,
    BrokerPlugin,
    BrokerQueryError,
    ConnectionStatus,
    FeedAdapter,
    FeedPlugin,
    HookPlugin,
    HookPluginSpec,
    OrderSide,
    OrderType,
    PluginError,
    RiskConfig,
    RiskGuard,
    RiskRejectedError,
    create_broker,
    create_feed,
    create_hook,
    discover,
    plugins,
)
from ashare.paper.market import normalize
from ashare.paper.storage import ParquetStore
from test.paper.ops.helpers import FakeClient, FakeClock

from .test_broker_contract import ORDER, SYMBOL, MockQmtStyleBroker, T


@dataclass
class Entry:
    group: str
    name: str
    target: object
    value: str = "extension:factory"

    def load(self):
        if isinstance(self.target, Exception):
            raise self.target
        return self.target


def test_discovery(monkeypatch):
    seen = []

    def bundle(hub):
        seen.append("bundle")
        hub.add_broker(BrokerPlugin("mock", MockQmtStyleBroker))
        hub.add_feed(FeedPlugin("custom", lambda: create_feed("minute", records=[])))
        hub.add_hook(HookPluginSpec("hook", BaseHook))

    eps = [
        Entry("ashare.mods", "z", bundle),
        Entry("ashare.mods", "a", lambda hub: seen.append("a")),
        Entry("ashare.brokers", "qmt", MockQmtStyleBroker),
        Entry("ashare.hooks", "other", BaseHook),
        Entry("ashare.feeds", "stream", lambda: create_feed("minute", records=[])),
        Entry("other.mods", "unrelated", AssertionError("不应加载其他组")),
    ]
    scans = []

    def entries(group=None):
        scans.append(group)
        return [e for e in eps if group is None or e.group == group]

    monkeypatch.setattr(plugins, "_cache", None)
    monkeypatch.setattr(plugins.metadata, "entry_points", entries)
    reg = discover(refresh=True)
    assert reg.brokers["mock"].origin == "ashare.mods:z = extension:factory"
    assert reg.feeds["stream"].origin == "ashare.feeds:stream = extension:factory"
    assert isinstance(create_broker("qmt"), MockQmtStyleBroker)
    assert isinstance(create_feed("custom"), FeedAdapter)
    assert isinstance(create_hook("other"), HookPlugin)
    assert seen == ["a", "bundle"]
    assert set(discover(entry_points=[]).brokers) == {"paper", "paperbroker"}
    assert discover().brokers == reg.brokers
    discover(refresh=True)
    assert seen == ["a", "bundle", "a", "bundle"]
    assert scans == [None, None]  # 初次发现和显式刷新各一次

    # 加载失败时，已经登记的一半不能覆盖上次的完整快照。
    previous = discover()
    eps.append(Entry("ashare.hooks", "zz", RuntimeError("unavailable")))
    with pytest.raises(ImportError, match="ashare.hooks:zz"):
        discover(refresh=True)
    assert discover() is previous
    assert scans == [None, None, None]


@pytest.mark.parametrize(
    ("group", "name", "target", "error"),
    [
        ("ashare.brokers", "paper", MockQmtStyleBroker, PluginError),
        ("ashare.feeds", "not-valid", BaseHook, PluginError),
        ("ashare.hooks", "class", BaseHook, PluginError),
        ("ashare.mods", "bad", lambda: None, TypeError),
        ("ashare.mods", "bad", lambda hub, extra: None, TypeError),
        ("ashare.mods", "bad", lambda hub: 1 / 0, PluginError),
        (
            "ashare.mods",
            "dupe",
            lambda hub: hub.add_hook("audit_log", BaseHook),
            PluginError,
        ),
        ("ashare.hooks", "bad", 42, TypeError),
        ("ashare.feeds", "bad", ImportError("missing"), ImportError),
    ],
)
def test_fail_fast_with_origin(group, name, target, error):
    ep = Entry(group, name, target)
    with pytest.raises(error) as raised:
        discover(entry_points=[ep])
    origin = f"{group}:{name} = {ep.value}"
    assert origin in str(raised.value)
    if error is PluginError:
        assert raised.value.origin == origin


def test_builtin_feeds_and_alias(tmp_path):
    with create_broker("paperbroker", symbols=[SYMBOL]) as adapter:
        assert not adapter.is_live and adapter.name == "paper"
    client = FakeClient(FakeClock())
    record = dict(
        ts_code=SYMBOL,
        trade_time="2026-11-16 10:00:00",
        close=10,
        open=10,
        high=10,
        low=10,
        vol=100,
        amount=1000,
    )
    store = ParquetStore(tmp_path)
    store.received_at = T
    store.put(1, normalize([record], [SYMBOL]))
    for feed in (
        create_feed("tushare_rt", client=client),
        create_feed("minute", records=[record]),
        create_feed("replay", directory=tmp_path),
    ):
        assert feed.status() == ConnectionStatus.DISCONNECTED
        with pytest.raises(BrokerConnectionError):
            feed.poll()
        feed.connect()
        feed.subscribe([SYMBOL])
        assert feed.poll().quotes[0, 2] == 100000
        if feed.name != "tushare_rt":
            assert feed.poll() is None
        feed.close()
        with pytest.raises(BrokerConnectionError):
            feed.poll()


@pytest.fixture
def broker():
    instance = MockQmtStyleBroker()
    instance.connect()
    return instance


@pytest.mark.parametrize(
    ("rule", "value", "changes"),
    [
        ("blacklist", [SYMBOL], {}),
        ("max_order_notional", 4999.99, {}),
        (
            "max_order_notional",
            5000,
            dict(order_type=OrderType.MARKET, limit_price=None),
        ),
        ("max_position_weight", 0.049, {}),
        ("max_price_deviation", 0.05, dict(reference_price=9)),
        ("check_sellable", True, dict(side=OrderSide.SELL)),
        ("max_daily_orders", 0, {}),
        ("max_orders_per_second", 0, {}),
    ],
)
def test_rejections_before_submit(broker, rule, value, changes):
    guard = RiskGuard(broker, RiskConfig(dry_run=False, **{rule: value}))
    with pytest.raises(RiskRejectedError) as raised:
        guard.submit(replace(ORDER, **changes))
    assert raised.value.rule == rule and raised.value.reason
    assert broker.sent == []


def test_dry_run_and_audit(broker, tmp_path):
    path = tmp_path / "audit.jsonl"
    guard = RiskGuard(broker, audit_path=path, context={"password": "excluded"})
    assert guard.config.dry_run is True
    assert guard.submit(replace(ORDER, reason="excluded")) == "once"
    assert broker.sent == []
    assert json.loads(path.read_text())["status"] == "dry_run"
    assert "excluded" not in path.read_text()
    with create_broker("paper", symbols=[SYMBOL]) as paper:
        assert not RiskGuard(paper).config.dry_run
        assert not RiskGuard(paper, RiskConfig(max_daily_orders=2)).config.dry_run
        assert RiskGuard(paper, RiskConfig(dry_run=True)).submit(ORDER) == "once"
        assert paper.orders() == []


def test_pause_and_cancel_active_only(broker, tmp_path):
    path = tmp_path / "audit.jsonl"
    guard = RiskGuard(broker, RiskConfig(dry_run=False), audit_path=path)
    guard.pause()
    with pytest.raises(RiskRejectedError, match="paused"):
        guard.submit(ORDER)
    guard.resume()
    for cid in ("once", "twice", "done"):
        assert guard.submit(replace(ORDER, client_order_id=cid)) == cid
    broker.fill("twice", 100)
    broker.fill("done", 500)
    guard.pause()
    assert guard.cancel_all() == ["once", "twice"]
    assert json.loads(path.read_text().splitlines()[-1])["status"] == "cancel_all"


def test_rolling_limits_midnight_and_restart(broker, tmp_path):
    clock = FakeClock("2026-11-16T23:59:58+08:00")
    path = tmp_path / "audit.jsonl"
    config = RiskConfig(dry_run=False, max_daily_orders=2, max_orders_per_second=1)
    guard = RiskGuard(broker, config, clock=clock, audit_path=path)
    assert guard.submit(ORDER) == guard.submit(ORDER) == "once"
    guard = RiskGuard(broker, config, clock=clock, audit_path=path)
    clock.sleep(0.99)
    with pytest.raises(RiskRejectedError, match="max_orders_per_second"):
        guard.submit(replace(ORDER, client_order_id="two"))
    clock.sleep(0.01)
    guard.submit(replace(ORDER, client_order_id="two"))
    with pytest.raises(RiskRejectedError, match="max_daily_orders"):
        guard.submit(replace(ORDER, client_order_id="three"))
    clock.sleep(1)
    guard.submit(replace(ORDER, client_order_id="three"))
    assert len(broker.sent) == 3


def test_pending_buy_counts_and_failed_queries(broker):
    guard = RiskGuard(broker, RiskConfig(dry_run=False, max_position_weight=0.05))
    guard.submit(ORDER)
    with pytest.raises(RiskRejectedError, match="max_position_weight"):
        guard.submit(replace(ORDER, client_order_id="two"))
    broker.failed = True
    with pytest.raises(BrokerQueryError):
        guard.submit(replace(ORDER, client_order_id="two"))
    assert len(broker.sent) == 1


def test_hook_chain_and_query_authority(broker, tmp_path):
    log = []

    class Hook(BaseHook):
        def on_before_order(self, order, context):
            log.append("before")
            if order.quantity == 100:
                return None
            return replace(order, quantity=order.quantity * 2)

        def on_after_order(self, order, client_order_id, context):
            log.append(("after", order.quantity, client_order_id))

        def on_fill(self, fill, context):
            log.append(("fill", fill.quantity))

        def on_day_settled(self, day, report, context):
            log.append(day)

        def on_error(self, stage, error, context):
            log.append(("error", stage))

    path = tmp_path / "audit.jsonl"
    guard = RiskGuard(
        broker,
        RiskConfig(dry_run=False, max_order_notional=10000),
        [Hook()],
        audit_path=path,
    )
    assert guard.submit(replace(ORDER, quantity=100)) is None
    assert json.loads(path.read_text())["status"] == "vetoed"
    with pytest.raises(RiskRejectedError):
        guard.submit(replace(ORDER, quantity=600))
    guard.submit(ORDER)
    assert len(broker.sent) == 1 and broker.sent[0].quantity == 1000
    broker.fill("once", 200)
    broker.queue.extend(broker.queue)
    guard.poll_events()
    guard.poll_events()
    broker.fill("once", 800)
    broker.queue.clear()
    guard.poll_events()
    guard.notify_settled("20261116", {})
    assert log == [
        "before",
        "before",
        ("error", "risk"),
        "before",
        ("after", 1000, "once"),
        ("fill", 200),
        ("fill", 800),
        "20261116",
    ]


def test_uncertain_delivery_does_not_claim_success(broker, tmp_path, monkeypatch):
    path = tmp_path / "guard.jsonl"

    def timeout(order):
        raise TimeoutError("excluded")

    monkeypatch.setattr(broker, "submit", timeout)
    guard = RiskGuard(broker, RiskConfig(dry_run=False), audit_path=path)
    with pytest.raises(TimeoutError):
        guard.submit(ORDER)
    for instance in (
        guard,
        RiskGuard(broker, RiskConfig(dry_run=False), audit_path=path),
    ):
        with pytest.raises(BrokerQueryError):
            instance.submit(ORDER)
    assert "excluded" not in path.read_text()


def test_delayed_cancel_can_still_fill(broker):
    guard = RiskGuard(broker, RiskConfig(dry_run=False))
    guard.submit(ORDER)
    assert guard.cancel_all() == ["once"]
    broker.fill("once", 500)
    assert broker.orders()[0].status.value == "filled"
    assert guard.cancel_all() == []


def test_position_value_and_named_prefix(broker, monkeypatch):
    from ashare.broker import Position, make_client_order_id

    monkeypatch.setattr(
        broker, "positions", lambda: [Position(SYMBOL, 100, 100, market_value=1500)]
    )
    guard = RiskGuard(broker, RiskConfig(dry_run=False, max_position_weight=0.061))
    with pytest.raises(RiskRejectedError, match="max_position_weight"):
        guard.submit(ORDER)
    assert make_client_order_id("test").startswith("test")
