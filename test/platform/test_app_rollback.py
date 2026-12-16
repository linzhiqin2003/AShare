"""平台构造或生命周期中断时不遗留轮询线程。"""

import asyncio

import pytest

from ashare.platform import app
from ashare.platform.backtest import api


@pytest.fixture
def resources(monkeypatch):
    opened = []
    closed = []

    def track(cls):
        init, close = cls.__init__, cls.close

        def create(self, *args, **kwargs):
            init(self, *args, **kwargs)
            opened.append(self)

        def finish(self):
            closed.append(self)
            close(self)

        monkeypatch.setattr(cls, "__init__", create)
        monkeypatch.setattr(cls, "close", finish)

    for cls in (app.Store, app.Manager, api.Backtests):
        track(cls)
    try:
        yield opened, closed
    finally:
        for item in reversed(opened):
            if item not in closed:
                item.close()


def reject(*args, **kwargs):
    raise RuntimeError("init interrupted")


def assert_released(resources):
    opened, closed = resources
    assert opened
    assert closed == opened[::-1]
    assert all(not r.monitor.is_alive() for r in opened if hasattr(r, "monitor"))


@pytest.mark.parametrize("phase", ["manager", "config", "router", "fastapi", "late"])
def test_construction_failure_unwinds_monitors(tmp_path, resources, monkeypatch, phase):
    with monkeypatch.context() as fault:
        options = {}
        if phase == "manager":
            options["manager_factory"] = reject
        elif phase == "config":
            fault.setenv("ASHARE_PLATFORM_BACKTEST_MAX_BYTES", "invalid")
        elif phase == "router":
            fault.setattr(api, "APIRouter", reject)
        elif phase == "fastapi":
            fault.setattr(app, "FastAPI", reject)
        else:
            fault.setattr(app.datastatus, "routes", reject)
        error = ValueError if phase == "config" else RuntimeError
        match = "invalid" if phase == "config" else "init interrupted"
        with pytest.raises(error, match=match):
            app.create_app(tmp_path, **options)
    assert_released(resources)


def test_rollback_error_does_not_hide_initial_failure(tmp_path, resources, monkeypatch):
    close = api.Backtests.close

    def fail_after_close(self):
        close(self)
        raise OSError("close failed")

    monkeypatch.setattr(api.Backtests, "close", fail_after_close)
    monkeypatch.setattr(app.datastatus, "routes", reject)
    with pytest.raises(RuntimeError, match="init interrupted"):
        app.create_app(tmp_path)
    assert_released(resources)


@pytest.mark.parametrize("phase", ["normal", "lifespan", "closing"])
def test_shutdown_still_closes_store(tmp_path, resources, monkeypatch, phase):
    if phase == "closing":
        close = app.Manager.close

        def close_and_fail(self):
            close(self)
            raise RuntimeError("manager cleanup")

        monkeypatch.setattr(app.Manager, "close", close_and_fail)
    service = app.create_app(tmp_path)
    assert len(resources[0]) == 3

    async def serve():
        async with service.router.lifespan_context(service):
            assert all(r.monitor.is_alive() for r in resources[0][1:])
            if phase == "lifespan":
                raise RuntimeError("lifespan interrupted")

    if phase == "normal":
        asyncio.run(serve())
    else:
        with pytest.raises(
            RuntimeError,
            match="manager cleanup" if phase == "closing" else "lifespan interrupted",
        ):
            asyncio.run(serve())
    assert_released(resources)


def test_standalone_backtest_router_releases_monitor(tmp_path, resources, monkeypatch):
    monkeypatch.setattr(api, "APIRouter", reject)
    with pytest.raises(RuntimeError, match="init interrupted"):
        api.router(tmp_path)
    opened, closed = resources
    assert closed == opened[::-1]
    assert all(not r.monitor.is_alive() for r in opened)
