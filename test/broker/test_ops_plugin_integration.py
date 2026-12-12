"""独立柜台、行情和钩子通过入口点运行，影子回测使用真实的原生引擎。"""

import json
import subprocess
import sys
from dataclasses import replace
from datetime import time
from importlib.metadata import EntryPoint

import pytest

from ashare.broker import (
    BaseHook,
    CashBalance,
    ConnectionStatus,
    Fill,
    OrderSide,
    Position,
    plugins,
)
from ashare.paper.market import normalize, timestamp
from ashare.paper.ops import accounts
from ashare.paper.ops.cli import main
from ashare.paper.ops.context import Exit, read_json, write_json
from ashare.paper.ops.reconcile import reconcile_account
from ashare.paper.ops.run import run
from ashare.paper.ops.strategy import Strategy, load
from ashare.paper.source import Batch
from test.paper.ops.helpers import context
from test.paper.ops.test_run import CAL, TODAY, digest_tree, go, setup_account
from test.paper.test_p3_closed_loop import NAMES, panel_files

from .test_broker_contract import MockQmtStyleBroker

START = "2026-11-16T14:50:00+08:00"


class ExternalBroker(MockQmtStyleBroker):
    """独立账本，直接按市价成交，不暴露模拟盘内核和日报方法。"""

    name = "external"

    def __init__(self, capital):
        super().__init__()
        self.available = capital
        self.portfolio = {}

    def submit(self, order):
        cid = super().submit(order)
        if self.filled[cid]:
            return cid
        self.state[cid] = 56
        self.filled[cid] = order.quantity
        px = order.reference_price
        value = order.quantity * px
        fee = value * 0.00001
        self.available -= value + 5 + fee
        self.portfolio[order.symbol] = Position(
            order.symbol, order.quantity, 0, market_value=value, mark=px
        )
        self.deals.append(
            Fill(
                cid,
                order.symbol,
                order.side,
                order.quantity,
                px,
                trade_id=cid,
                commission=5,
                other_fee=fee,
            )
        )
        return cid

    def positions(self):
        return list(self.portfolio.values())

    def cash(self):
        value = sum(p.market_value for p in self.positions())
        return CashBalance(
            self.available, equity=self.available + value, market_value=value
        )


class ExternalFeed:
    name = "offline"

    def __init__(self, clock, delay):
        self.clock, self.interval = clock, delay
        self.connected = False
        self.volume = 0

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

    def subscribe(self, symbols):
        self.symbols = symbols

    def poll(self):
        now = self.clock.now()
        self.volume += 100000
        names = self.symbols[::-1]
        quotes = normalize(
            [
                dict(
                    ts_code=s,
                    trade_time=now.isoformat(),
                    close=10 if s == NAMES[0] else 20,
                    vol=self.volume,
                )
                for s in names
            ],
            names,
        )
        return Batch(timestamp(now), quotes, "fixture", symbols=names)


class Observer(BaseHook):
    name = "observer"

    def __init__(self):
        self.events = []

    def on_before_order(self, order, context):
        self.events.append(("before", order.quantity))
        return order

    def on_after_order(self, order, client_order_id, context):
        self.events.append(("after", client_order_id))

    def on_fill(self, fill, context):
        self.events.append(("fill", fill.quantity))

    def on_day_settled(self, day, report, context):
        self.events.append(("settled", day, report["version"]))


@pytest.fixture
def setup(tmp_path, monkeypatch):
    ctx = context(tmp_path, START)
    broker = ExternalBroker(100000)
    feed = ExternalFeed(ctx.clock, 60)
    observer = Observer()

    def register(hub):
        def make_broker(*, capital):
            assert capital == broker.available
            return broker

        def make_feed(*, delay):
            assert delay == feed.interval
            return feed

        hub.add_broker("external", make_broker)
        hub.add_feed("offline", make_feed)
        hub.add_hook("observer", lambda: observer)

    ep = EntryPoint(name="demo", value="demo:register", group="ashare.mods")
    monkeypatch.setattr(EntryPoint, "load", lambda self: register)
    monkeypatch.setattr(plugins, "_cache", plugins.discover(entry_points=[ep]))
    return ctx, broker, feed, observer


def configure(ctx, risk=None, *, paper=False):
    directory = ctx.paper / "demo"
    accounts.create(
        ctx,
        "demo",
        source="close",
        capital=10,
        settings={"slippage_bps": 0, "trade_at": "open"},
        broker="paper" if paper else "external",
        broker_options={} if paper else {"capital": 100000},
        feed="offline",
        feed_options={"delay": 60},
        hooks=["observer", "audit_log"],
        risk=risk,
    )
    write_json(
        directory / "ops/targets" / f"{TODAY}.json",
        dict(
            version=1,
            at="14:50:00",
            execution_day=TODAY,
            weights={NAMES[1]: 0.0402, NAMES[0]: 0.201},
        ),
    )
    return directory


def drive(ctx, **kwargs):
    def no_network(*args):
        pytest.fail("自定义行情不得创建 Tushare 客户端")

    return run(
        ctx, calendar=CAL, until=time(15, 5), client_factory=no_network, **kwargs
    )


@pytest.mark.parametrize("paper", [False, True])
def test_plugin_execution_and_reconciliation(setup, paper):
    ctx, broker, feed, observer = setup
    panel_files(ctx.data)
    directory = configure(ctx, None if paper else {"dry_run": False}, paper=paper)
    result = drive(ctx)
    assert result.code == Exit.OK and result.details["accounts"] == {
        "demo": "已结算"
    }, result
    assert not feed.connected and not broker.connected
    assert feed.symbols == NAMES[::-1]
    if not paper:
        assert [r.quantity for r in broker.sent] == [201, 2000]
        assert all(r.side == OrderSide.BUY for r in broker.sent)
    assert [e[0] for e in observer.events] == [
        "before",
        "after",
        "before",
        "after",
        "fill",
        "fill",
        "settled",
    ]
    assert observer.events[-1] == ("settled", TODAY, 2)
    archived = read_json(directory / "days" / f"{TODAY}.json")
    assert archived["version"] == 2 and archived["money_scale"] == 10000
    assert archived == read_json(directory / "latest.json")
    assert [p["total"] for p in archived["account"]["positions"]] == [201, 2000]
    assert sum(e["qty"] for e in archived["fills"]) == 2201
    assert archived["account"]["day_fees"] == dict(commission=100000, tax=0, other=2402)
    assert read_json(directory / "ops/runs" / f"{TODAY}.json")["residual_weights"] == {}
    assert (directory / "ops/audit" / f"{TODAY}-hooks.jsonl").exists()
    summary = reconcile_account(directory, ctx.data)
    assert summary.daily[0]["turnover_paper"] > 0
    assert summary.unexplained_diff == 0.0
    assert (
        main(
            [
                "daily",
                "reconcile",
                "--data-dir",
                str(ctx.data),
                "--paper-dir",
                str(ctx.paper),
            ]
        )
        == 0
    )
    assert (
        read_json(directory / "ops/reconcile" / f"{TODAY}.json")["unexplained_diff"]
        == 0.0
    )
    ctx.clock.value = ctx.clock.value.replace(minute=1)
    assert drive(ctx).details == dict(skipped={"demo": "今天已结算"})


@pytest.mark.parametrize("preview", [True, False])
def test_live_defaults_and_cli_dry_run(setup, preview):
    ctx, broker, _, _ = setup
    directory = configure(ctx, {"dry_run": False} if preview else None)
    before = digest_tree(directory)
    assert drive(ctx, dry_run=preview).code == Exit.OK
    assert not broker.sent
    if preview:
        assert before == digest_tree(directory)
    else:
        records = (directory / "ops/audit" / f"{TODAY}.jsonl").read_text().splitlines()
        assert [json.loads(line)["status"] for line in records] == [
            "dry_run",
            "dry_run",
        ]


def test_paper_guard_with_live_schedule(tmp_path):
    ctx = context(tmp_path, "2026-11-16T09:20:00+08:00")
    setup_account(ctx, weights={NAMES[0]: 0.4})
    directory = ctx.paper / "demo"
    write_json(
        directory / "strategy.json",
        replace(load(directory), hooks=["audit_log"]).to_dict(),
    )
    result, client, _ = go(ctx, until=time(15, 30), poll_seconds=600)
    assert result.code == Exit.OK and "stk_limit" in client.calls
    assert read_json(directory / "days" / f"{TODAY}.json")["version"] == 2
    assert (
        read_json(directory / "latest.json")["account"]["positions"][0]["total"]
        == 40000
    )
    events = (directory / "ops/audit" / f"{TODAY}-hooks.jsonl").read_text().splitlines()
    assert "fill" in [json.loads(row)["event"] for row in events]


def test_strategy_compatibility_and_cli(tmp_path):
    ctx = context(tmp_path, START)
    accounts.create(ctx, "old", source="close")
    path = ctx.paper / "old/strategy.json"
    original = path.read_bytes()
    assert not set(json.loads(original)).intersection(
        {"broker", "feed", "broker_options", "feed_options", "hooks", "risk"}
    )
    accounts.set_enabled(ctx, "old", True)
    assert path.read_bytes() == original
    raw = json.loads(original)
    for bad in (
        {"broker": 1},
        {"feed": "bad-name"},
        {"feed_options": None},
        {"broker_options": {"nested": {"token": "placeholder"}}},
        {"hooks": "audit_log"},
        {"hooks": [False]},
        {"risk": {"dry_run": 0}},
        {"risk": {"unexpected": False}},
    ):
        with pytest.raises(ValueError):
            Strategy.from_dict(raw | bad)
    assert (
        main(
            [
                "account",
                "create",
                "bound",
                "--data-dir",
                str(ctx.data),
                "--expression",
                "close",
                "--broker",
                "paper",
                "--feed",
                "minute",
                "--hook",
                "audit_log",
                "--paper-dir",
                str(ctx.paper),
            ]
        )
        == 0
    )
    bound = load(ctx.paper / "bound")
    assert (bound.broker, bound.feed, bound.hooks) == ("paper", "minute", ["audit_log"])
    result = subprocess.run(
        [sys.executable, "-m", "ashare.paper", "plugins", "list", "--json"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(result.stdout)["brokers"]["paper"]["is_live"] is False


def test_failed_query_stops_and_notifies(setup, monkeypatch):
    from ashare.broker import BrokerQueryError

    ctx, broker, feed, observer = setup
    directory = configure(ctx, {"dry_run": False})
    failures = []
    monkeypatch.setattr(
        observer, "on_error", lambda stage, error, context: failures.append(type(error))
    )
    monkeypatch.setattr(broker, "orders", lambda: None)
    result = drive(ctx)
    assert result.code == Exit.FAILED and not broker.sent and not feed.connected
    assert not (directory / "days" / f"{TODAY}.json").exists()
    assert failures == [BrokerQueryError]


def test_external_reconcile_detects_missing_cash(setup):
    ctx, _, _, _ = setup
    panel_files(ctx.data)
    directory = configure(ctx, {"dry_run": False})
    assert drive(ctx).code == Exit.OK
    day = directory / "days" / f"{TODAY}.json"
    report = read_json(day)
    report["account"]["equity"] -= 10000
    write_json(day, report)
    assert reconcile_account(directory, ctx.data).unexplained_diff == pytest.approx(
        -1 / 100000
    )
