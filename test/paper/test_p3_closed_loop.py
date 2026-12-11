"""P3 闭环回归。合成行情只写入测试目录，结算和回测均走原生引擎。"""

import json
from datetime import datetime, time

import numpy as np
import panelbt
import polars as pl
import pytest
from paperbroker import SCALE, Broker, money

import ashare.data
from ashare.backtest.market import market_from_panel
from ashare.paper.market import TZ
from ashare.paper.ops import accounts
from ashare.paper.ops.cli import main
from ashare.paper.ops.context import Exit, write_json
from ashare.paper.ops.reconcile import reconcile_backtest_parity
from ashare.paper.ops.signal import signal_account
from ashare.paper.ops.strategy import LivePanel
from ashare.paper.profiles import configuration, instrument

from .ops.helpers import FakeClient, context
from .ops.test_run import CAL, SYMBOLS, TODAY, go, setup_account

DAYS = ["20261116", "20261117", "20261118"]
NAMES = ["600000.SH", "688001.SH"]
CAPITAL = 100_000.0


def panel_files(root):
    """最小的真实 Data.panel 盘上布局，含公司行为和可买可卖掩码。"""
    close = np.array([[10.0, 20.0], [5.0, 20.0], [6.0, 20.0]])
    arrays = dict(
        open=close.copy(),
        close=close,
        volume=np.full((3, 2), 100_000.0),
        split=np.array([[1.0, 1.0], [2.0, 1.0], [1.0, 1.0]]),
        cash_dividend=np.array([[0.0, 0.0], [0.5, 0.0], [0.0, 0.0]]),
        delist=np.zeros((3, 2), bool),
        can_buy_open=np.ones((3, 2), bool),
        can_sell_open=np.ones((3, 2), bool),
    )
    path = root / "cn" / "panel" / "p3"
    write_json(path.parent / "current.json", {"version": "p3"})
    write_json(
        path / "metadata.json",
        dict(version="p3", symbols=NAMES, dates=DAYS, fields={k: {} for k in arrays}),
    )
    for key, array in arrays.items():
        np.save(path / f"{key}.npy", array)
    pl.DataFrame(
        dict(
            ts_code=NAMES,
            name=NAMES,
            market=["主板", "科创板"],
            exchange=["SSE"] * 2,
            list_date=["20000101"] * 2,
            delist_date=[None] * 2,
        )
    ).write_parquet(path / "securities.parquet")


def quotes(broker, time_ms, marks, volume, *, ask_premium=0):
    rows = []
    for j, symbol in enumerate(NAMES):
        p = money(marks[j])
        rows.append(
            [
                broker.symbol_ids[symbol],
                time_ms,
                p,
                p,
                p,
                p,
                p,
                volume,
                0,
                p + money(ask_premium),
                100_000,
                p,
                100_000,
                0,
                0,
                0,
                0,
                0,
            ]
        )
    broker.feed(np.array(rows, dtype=np.int64), received_at=time_ms)


@pytest.mark.parametrize("perturbed", [False, True])
def test_shadow_native_parity_and_attribution(tmp_path, perturbed):
    ctx = context(tmp_path, "2026-11-18T18:40:00+08:00")
    panel_files(ctx.data)
    strategy = accounts.create(
        ctx,
        "demo",
        source="close",
        capital=10,
        settings={"slippage_bps": 0, "trade_at": "open"},
    )
    directory = ctx.paper / "demo"
    weights = {NAMES[0]: 0.201, NAMES[1]: 0.0402}
    targets = {DAYS[0]: weights, DAYS[2]: {}}
    bundle = market_from_panel(
        ashare.data.open(ctx.data), start=DAYS[0], end=DAYS[-1], symbols=NAMES
    )
    shadow = panelbt.run(
        bundle.market,
        panelbt.Targets([0, 2], [0, 2, 2], [0, 1], list(weights.values())),
        bundle.costs(commission_rate=0.00025, commission_min=5, slippage=0),
        bundle.config(initial_cash=CAPITAL, record_trades=True, dividend_tax_rate=0.2),
    )
    config = configuration(NAMES, settings=strategy.settings)
    # 账本顺序故意与面板相反，成交事件里的整数 ID 不能直接充当面板列号。
    with Broker(NAMES[::-1], CAPITAL, config, journal=directory) as broker:
        accounts_by_day = []
        for i, day in enumerate(DAYS):
            t = int(
                datetime.strptime(day, "%Y%m%d").replace(tzinfo=TZ).timestamp() * 1000
            )
            broker.session(t, int(day), "preopen")
            if i == 1:
                action = dict(
                    symbol=broker.symbol_ids[NAMES[0]],
                    cash_per_share=money(0.5),
                    split_num=2,
                    split_den=1,
                    reference_price=money(5),
                )
                assert broker.apply(
                    dict(type="corporate", time=t, day=int(day), actions=[action])
                )["accepted"]
            broker.session(t + 1, int(day), "continuous")
            prices = bundle.market.exec_price[i]
            premium = 0.1 if perturbed and i == 0 else 0
            quotes(broker, t + 2, prices, 0, ask_premium=premium)
            if day in targets:
                write_json(
                    directory / "ops" / "targets" / f"{day}.json",
                    dict(
                        version=1,
                        at="09:30:00",
                        execution_day=day,
                        weights=targets[day],
                    ),
                )
                write_json(
                    directory / "ops" / "runs" / f"{day}.json",
                    dict(targets=f"{day}.json", settled=True),
                )
            if i == 0:
                for symbol, qty, price in zip(
                    NAMES, [1900 if perturbed else 2000, 201], prices, strict=True
                ):
                    assert broker.order(t + 3, symbol, "buy", qty, price + premium)[
                        "accepted"
                    ]
            elif i == 2:
                for symbol, price in zip(NAMES, prices, strict=True):
                    qty = broker.account()["positions"][broker.symbol_ids[symbol]][
                        "sellable"
                    ]
                    assert broker.order(t + 3, symbol, "sell", qty, price)["accepted"]
            quotes(broker, t + 4, prices, 0, ask_premium=premium)
            quotes(broker, t + 5, prices, 100_000, ask_premium=premium)
            broker.session(t + 6, int(day), "closed")
            assert broker.settle(t + 7, int(day))["accepted"]
            accounts_by_day.append(broker.account())
        summary = reconcile_backtest_parity(
            broker.events(after=0),
            shadow,
            market=bundle.market,
            dates=DAYS,
            symbols=NAMES,
            broker_symbols=broker.symbols,
        )
    args = [
        "daily",
        "reconcile",
        "--account",
        "demo",
        "--data-dir",
        str(ctx.data),
        "--paper-dir",
        str(ctx.paper),
    ]
    assert main(args) == Exit.OK
    path = directory / "ops" / "reconcile" / f"{DAYS[-1]}.json"
    report = json.loads(path.read_bytes())
    assert [row["date"] for row in report["daily"]] == DAYS
    for i, row in enumerate(report["daily"]):
        assert abs(row["unexplained_diff"] * CAPITAL) < 0.0001
        assert row == summary.daily[i]
        if not perturbed:
            account = accounts_by_day[i]
            np.testing.assert_array_equal(
                [p["total"] for p in account["positions"]][::-1], shadow.positions[i]
            )
            for key, series in [
                ("commission", shadow.commission),
                ("tax", shadow.tax),
                ("other", shadow.other_fee),
            ]:
                assert abs(account["day_fees"][key] / SCALE - series[i]) <= 0.0001
            assert abs(account["cash"] / SCALE - shadow.cash[i]) <= 0.0001
            assert abs(account["equity"] / SCALE - shadow.nav[i] * CAPITAL) <= 0.0001
            assert row["turnover_paper"] == pytest.approx(row["turnover_backtest"])
    if perturbed:
        # 少买 100 股主板，拆股后少赚 200 元、少收税后股息 40 元；所有买单贵 0.1 元。
        assert report["fill_residual_diff"] * CAPITAL == pytest.approx(-200)
        assert report["dividend_cash_diff"] * CAPITAL == pytest.approx(-40)
        assert report["price_slippage_diff"] * CAPITAL == pytest.approx(-210.1)
        expected_fees = (
            sum(shadow.commission + shadow.tax + shadow.other_fee)
            - sum(accounts_by_day[-1]["fees"].values()) / SCALE
        )
        assert report["fee_tax_diff"] * CAPITAL == pytest.approx(expected_fees)
        assert expected_fees != 0
    else:
        assert shadow.positions[0].tolist() == [2000, 201]
        assert shadow.dividend_tax.tolist() == [0.0, 200.0, 0.0]
        assert np.max(np.abs([r["diff_bps"] for r in report["daily"]])) < 1e-9
    # 人为改坏最后一个结算余额；归因不能把这笔差错塞入任一类别。
    reports = [
        json.loads((directory / "days" / f"{d}.json").read_bytes()) for d in DAYS
    ]
    reports[-1]["account"]["equity"] += money(7)
    damaged = reconcile_backtest_parity(
        reports,
        shadow,
        market=bundle.market,
        dates=DAYS,
        symbols=NAMES,
        broker_symbols=NAMES[::-1],
    )
    assert damaged.unexplained_diff * CAPITAL == pytest.approx(7.0)
    assert main(args + ["--start", DAYS[-1], "--end", DAYS[-1]]) == Exit.OK
    assert json.loads(path.read_bytes())["daily"] == report["daily"][-1:]


def custom(panel, day, params):
    assert day == panel.dates[-1]
    assert panel["close"].shape == (3, 2)
    return params["weights"]


def test_callable_create_and_daily_signal(tmp_path, monkeypatch):
    from ashare.paper.ops import calendar as calendar_module
    from ashare.paper.ops import context as context_module

    ctx = context(tmp_path, "2026-11-18T18:40:00+08:00")
    panel_files(ctx.data)
    base = [
        "account",
        "create",
        "--data-dir",
        str(ctx.data),
        "--paper-dir",
        str(ctx.paper),
    ]
    spec = __name__ + ":custom"
    weights = {NAMES[1]: 0.4}
    assert (
        main(
            base
            + [
                "custom",
                "--callable",
                spec,
                "--fields",
                "close",
                "--params",
                json.dumps(dict(weights=weights)),
            ]
        )
        == 0
    )
    directory = ctx.paper / "custom"
    assert accounts.load(directory).origin == {"kind": "callable"}
    for invalid in [
        "invalid()",
        __name__ + ":DAYS",
        __name__ + ":absent",
        "absent.module:fn",
    ]:
        assert main(base + ["bad", "--callable", invalid]) == Exit.USAGE
    assert not (ctx.paper / "bad").exists()
    monkeypatch.setattr(context_module, "SystemClock", lambda: ctx.clock)
    monkeypatch.setattr(calendar_module.TradingCalendar, "from_store", lambda root: CAL)
    write_json(
        ctx.ops / "state/after-close-done.json", dict(day=DAYS[-1], panel_version="p3")
    )
    args = [
        "daily",
        "signal",
        "--data-dir",
        str(ctx.data),
        "--paper-dir",
        str(ctx.paper),
    ]
    assert main(args) == 0
    target = directory / "ops/targets/20261119.json"
    assert json.loads(target.read_bytes())["weights"] == weights
    raw = json.loads((directory / "strategy.json").read_bytes())
    for bad in [
        {},
        {"UNKNOWN": 0.1},
        {NAMES[1]: -1},
        {NAMES[1]: float("nan")},
        {NAMES[1]: float("inf")},
        {NAMES[1]: 1.1},
        {NAMES[1]: "1"},
    ]:
        write_json(directory / "strategy.json", raw | dict(params=dict(weights=bad)))
        assert main(args) == Exit.FAILED
        assert json.loads(target.read_bytes())["weights"] == weights
    write_json(directory / "strategy.json", raw | dict(callable="missing.module:bad"))
    assert main(args) == Exit.FAILED
    write_json(
        directory / "strategy.json",
        raw | dict(params=dict(weights={NAMES[0]: 1 + 5e-10})),
    )
    assert main(args) == Exit.OK
    assert json.loads(target.read_bytes())["weights"] == {NAMES[0]: 1.0}
    write_json(
        directory / "strategy.json",
        raw | dict(allow_empty=True, params=dict(weights={})),
    )
    assert main(args) == Exit.OK
    assert json.loads(target.read_bytes())["weights"] == {}


class WatchClient(FakeClient):
    def __init__(self, clock, halted=None):
        super().__init__(clock)
        self.watched = []
        self.halted = halted

    def call(self, api_name, params=None, fields=""):
        if api_name == "rt_k":
            self.watched.append(self.symbols(params))
        if api_name == "suspend_d" and self.halted:
            return [dict(ts_code=self.halted, suspend_type="S", suspend_timing="")]
        return super().call(api_name, params, fields)


def test_rotated_out_symbol_is_removed_from_polling(tmp_path):
    ctx = context(tmp_path, "2026-11-16T09:20:00+08:00")
    setup_account(ctx, weights={SYMBOLS[0]: 0.4})
    directory = ctx.paper / "demo"
    client = WatchClient(ctx.clock)
    for i, day in enumerate(DAYS):
        ctx.clock.value = ctx.clock.value.replace(day=16 + i, hour=9, minute=20)
        if i == 1:
            write_json(
                directory / "ops/targets" / f"{day}.json",
                dict(
                    version=1,
                    at="09:30:00",
                    weights={SYMBOLS[1]: 0.4},
                    execution_day=day,
                ),
            )
        client.watched.clear()
        assert (
            go(ctx, client=client, until=time(15, 30), poll_seconds=600)[0].code
            == Exit.OK
        )
        if i == 2:
            assert client.watched and all(
                names == [SYMBOLS[1]] for names in client.watched
            )
            state = json.loads((directory / "latest.json").read_bytes())
            assert [p["symbol"] for p in state["account"]["positions"]] == SYMBOLS
            assert state["account"]["positions"][0]["total"] == 0
            assert state["account"]["positions"][1]["total"] > 0


@pytest.mark.parametrize("carry", [True, False])
def test_halt_residual_carries_only_when_enabled(tmp_path, carry):
    ctx = context(tmp_path, "2026-11-16T09:20:00+08:00")
    weights = dict(zip(SYMBOLS, [0.3, 0.4], strict=True))
    setup_account(ctx, weights=weights)
    directory = ctx.paper / "demo"
    path = directory / "strategy.json"
    strategy = json.loads(path.read_bytes())
    strategy["settings"].update(rebalance="week", carry_blocked=carry)
    write_json(path, strategy)
    result, _, _ = go(
        ctx,
        client=WatchClient(ctx.clock, SYMBOLS[0]),
        until=time(15, 30),
        poll_seconds=600,
    )
    assert result.code == Exit.OK
    run = json.loads((directory / "ops/runs" / f"{TODAY}.json").read_bytes())
    assert run["residual_weights"] == {SYMBOLS[0]: 0.3}
    panel_files(ctx.data)
    args = (directory, LivePanel(ctx.data), CAL, TODAY, DAYS[1], ctx)
    target = directory / "ops/targets" / f"{DAYS[1]}.json"
    if carry:
        plan_path = directory / "ops/plan.json"
        plan = json.loads(plan_path.read_bytes())
        write_json(plan_path, plan | dict(residual_day=None))
        assert signal_account(*args) == "非调仓日"
        assert not target.exists()
        write_json(plan_path, plan)
    signal_account(*args)
    assert target.exists() == carry
    if carry:
        written = json.loads(target.read_bytes())
        assert written["reason"] == f"顺延补单：{TODAY}"
        assert written["weights"] == {
            SYMBOLS[0]: 0.3,
            SYMBOLS[1]: run["held_weights"][SYMBOLS[1]],
        }
        assert signal_account(*args) == "已是最新"
        assert len((directory / "ops/signals.jsonl").read_text().splitlines()) == 1
        write_json(
            plan_path, json.loads(plan_path.read_bytes()) | dict(residual_day=None)
        )
        assert signal_account(*args) == "非调仓日"
        assert not target.exists()


def test_backtest_profile_units_and_fund_exemptions():
    settings = dict(
        commission=0.00017,
        commission_min=2.51,
        dividend_tax=0.1,
        slippage_bps=2.5,
        lots="none",
    )
    symbols = [*NAMES, "510300.SH", "159915.SZ", "920001.BJ"]
    config = configuration(symbols, settings=settings)
    assert config.dividend_tax_ppm == 100_000 and config.slippage_ppm == 250
    assert (instrument(NAMES[1]).lots.minimum, instrument(NAMES[1]).lots.step) == (
        200,
        1,
    )
    for s, profile in config.instruments.items():
        assert profile.lots.step == profile.lots.minimum == 1
        assert profile.costs.commission_ppm == 170 and profile.costs.minimum == money(
            2.51
        )
        fund = s in symbols[2:4]
        assert profile.costs.sell_tax_ppm == (0 if fund else 500)
        assert (
            profile.costs.fee_rate_buy_ppm
            == profile.costs.fee_rate_sell_ppm
            == (0 if fund else 10)
        )


def test_v3_settlement_interest_and_external_cash_have_separate_evidence():
    market = panelbt.Market(
        np.ones((1, 1)), np.ones((1, 1)), np.ones((1, 1), bool), np.ones((1, 1), bool)
    )
    shadow = panelbt.run(
        market,
        panelbt.Targets([], [0], [], []),
        config=panelbt.Config(initial_cash=CAPITAL, record_trades=True),
    )
    broker = Broker([NAMES[0]], CAPITAL)
    broker.session(1, int(TODAY), "closed")
    assert broker.transfer(2, 23)["accepted"]
    assert broker.settle(3, int(TODAY), interest=7.5)["accepted"]
    result = reconcile_backtest_parity(
        broker.events(after=0), shadow, market=market, dates=[TODAY], symbols=NAMES[:1]
    )
    assert result.dividend_cash_diff * CAPITAL == pytest.approx(30.5)
    assert abs(result.unexplained_diff * CAPITAL) < 1e-4


def test_nightly_reconciliation_waits_for_covered_panel(tmp_path):
    from ashare.paper.ops.context import StageResult
    from ashare.paper.ops.nightly import nightly

    ctx = context(tmp_path, "2026-11-18T18:40:00+08:00")
    accounts.create(ctx, "demo", source="close")
    # 只有明天的结算文件；盘后阶段尚未覆盖它，本次对账须正常跳过。
    write_json(ctx.paper / "demo/days/20261119.json", {})
    results = nightly(
        ctx,
        run_reconcile=True,
        after_close_fn=lambda *a, **kw: StageResult("after-close", Exit.OK, "", TODAY),
        signal_fn=lambda ctx: StageResult("signal", Exit.OK, "", TODAY),
    )
    assert all(r.code == Exit.OK for r in results)
    status = json.loads((ctx.ops / "state/reconcile.json").read_bytes())
    assert status["status"] == "ok"
    assert status["details"]["accounts"] == {"demo": "区间内没有结算日报"}


def test_reconcile_handles_unsorted_target_keys(tmp_path):
    """回归：目标 JSON 键序非升序时，reconcile_account 仍须按列号升序构造 Targets。"""
    from ashare.paper.ops.reconcile import reconcile_account

    ctx = context(tmp_path, "2026-11-16T09:20:00+08:00")
    panel_files(ctx.data)
    unsorted_weights = {NAMES[1]: 0.25, NAMES[0]: 0.35}
    assert list(unsorted_weights) != sorted(unsorted_weights)
    strategy = accounts.create(
        ctx,
        "demo",
        source="close",
        capital=10,
        settings={"slippage_bps": 0, "trade_at": "open"},
    )
    directory = ctx.paper / "demo"
    target_path = directory / "ops/targets" / f"{DAYS[0]}.json"
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text(
        json.dumps(
            dict(
                version=1,
                at="09:30:00",
                execution_day=DAYS[0],
                weights=unsorted_weights,
            ),
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    write_json(
        directory / "ops/runs" / f"{DAYS[0]}.json",
        dict(targets=f"{DAYS[0]}.json", settled=True),
    )
    config = configuration(NAMES, settings=strategy.settings)
    with Broker(NAMES, CAPITAL, config, journal=directory) as broker:
        t = int(
            datetime.strptime(DAYS[0], "%Y%m%d").replace(tzinfo=TZ).timestamp() * 1000
        )
        broker.session(t, int(DAYS[0]), "continuous")
        quotes(broker, t + 1, [10.0, 20.0], 100_000)
        broker.session(t + 2, int(DAYS[0]), "closed")
        assert broker.settle(t + 3, int(DAYS[0]))["accepted"]
    summary = reconcile_account(directory, ctx.data)
    assert summary is not None and len(summary.daily) == 1
    assert abs(summary.unexplained_diff * summary.initial_cash) < 1e-4
