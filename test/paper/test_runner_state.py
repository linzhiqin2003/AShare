"""轮询只取当前时段与必要行情，禁止每次导出整个账户。"""

from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest
from paperbroker import Broker, money

from ashare.paper.market import timestamp
from ashare.paper.runner import LiveRunner, PluginRunner
from ashare.paper.schedule import Schedule
from ashare.paper.source import Batch

from .test_sources import FakeClock

DAY = "20261111"


def deny_export():
    pytest.fail("盘中轮询不应序列化完整状态或持仓")


def test_live_poll_uses_latest_session_and_isolated_quotes(monkeypatch):
    b = Broker(["A", "B"])
    clock = FakeClock("2026-11-11T10:00:00+08:00")
    now = timestamp(clock.now())
    schedule = Schedule([dict(cal_date=DAY, is_open=1)])
    row = np.zeros((1, 18), np.int64)
    row[0, 1] = now
    row[0, 2:7] = money(10)
    source = SimpleNamespace(poll=lambda: Batch(now, row, "test"))
    assert b.session(now - 2, int(DAY), "continuous")["accepted"]
    snapshots = []
    with monkeypatch.context() as patch:
        patch.setattr(b, "dump", deny_export)
        patch.setattr(b, "account", deny_export)
        runner = LiveRunner(
            b,
            source,
            schedule,
            clock,
            None,
            dict(at="09:30", weights={"A": 0.2}),
            order_handler=snapshots.append,
        )
        runner.metadata_day = DAY
        # 内核时段可由外部事件改变，不能依赖运行器上次记住的时段。
        assert b.session(now - 1, int(DAY), "break")["accepted"]
        assert runner.step()
        assert snapshots == [[row[0].tolist(), None]]
        snapshots[0][0][2] = -1
        assert runner.events == b.history
        assert runner.events is not b.history
        assert not b.events()
        before = b.request_id
        runner._session(DAY, "continuous")
        assert before == b.request_id
    assert b.account()["phase"] == "continuous"
    assert b.quote_snapshot()[0][2] == money(10)


def test_plugin_paper_clock_does_not_export_positions(monkeypatch):
    b = Broker(["A"])
    schedule = Schedule([dict(cal_date=DAY, is_open=1)])
    now = datetime.fromisoformat("2026-11-11T12:30:00+08:00")
    assert b.session(timestamp(now) - 1, int(DAY), "continuous")["accepted"]
    runner = SimpleNamespace(schedule=schedule, day=DAY, paper=b)
    with monkeypatch.context() as patch:
        patch.setattr(b, "account", deny_export)
        patch.setattr(b, "dump", deny_export)
        assert not PluginRunner._advance(runner, now)
        assert not PluginRunner._advance(runner, now)
    assert b.request_id == 2
    assert b.account()["phase"] == "break"
