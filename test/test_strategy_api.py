"""End-to-end order semantics, causal data and native sparse position access."""

from dataclasses import replace
from time import perf_counter

import numpy as np
import panelbt as bt
import pytest

from .test_step import assert_bitwise

ZERO = bt.Costs(
    commission_rate=0, commission_min=0, slippage=0, fee_rate_buy=0, fee_rate_sell=0
)
CFG = bt.Config(initial_cash=1000, min_qty=0, qty_step=0, record_trades=True)
SYMBOLS = ("A", "B", "C")


def market(t=6, n=3):
    p = np.full((t, n), 10.0)
    return bt.Market(p, p, p > 0, p > 0, open=p, high=p + 1, low=p - 1, volume=p * 100)


@pytest.mark.parametrize("kind", ["weight", "shares", "delta_shares", "delta_cash"])
def test_orders_match_explicit_rows(kind):
    m = market()
    dates = np.arange(10, 16)
    limit = np.full(m.shape, np.nan)
    cfg = CFG
    if kind in ("weight", "shares"):
        limit[0, 0] = 10.5
        cfg = replace(CFG, rules=bt.Rules(fill_time="open"))
    rows = {
        "weight": [
            [0.2, 0.3, 0],
            [0.1, 0.3, 0],
            [0, 0.3, 0],
            [0, 0.3, 0.1],
            [0.4, 0, 0],
            [0, 0, 0],
        ],
        "shares": [
            [20, 30, 0],
            [15, 30, 0],
            [0, 30, 0],
            [0, 30, 7],
            [0, 30, 9],
            [0, 0, 0],
        ],
        "delta_shares": [
            [20, 30, 0],
            [-5, 0, 0],
            [-15, 0, 0],
            [0, 0, 7],
            [0, 0, 2],
            [0, -30, -9],
        ],
        "delta_cash": [
            [200, 300, 0],
            [-50, 0, 0],
            [-150, 0, 0],
            [0, 0, 70],
            [0, 0, 20],
            [0, -300, -90],
        ],
    }
    flows = np.array([0.0, 0, 0, 0, 50, -30])
    target = bt.Targets.from_dense(
        rows[kind], kind=kind, limits=limit if cfg.rules else None
    )
    expected = bt.run(m, target, ZERO, replace(cfg, cash_flow=flows))
    hooks = []

    class Orders(bt.Strategy):
        def on_start(self, ctx):
            assert ctx.day == 0 and ctx.cash == ctx.equity == 1000
            assert ctx.unit_nav == ctx.nav == ctx.peak_nav == 1
            assert not ctx.margin_call and not ctx.bankrupt and not ctx.positions
            hooks.append("start")

        def on_bar(self, ctx):
            d = ctx.day
            assert ctx.date == dates[d] and ctx.symbols == SYMBOLS
            assert (ctx.n_days, ctx.n_securities) == m.shape
            assert ctx.open_price("B") == 10 and ctx.can_buy(2) and ctx.can_sell("A")
            if d == 1:
                assert set(ctx.positions) == {"A", "B"}
                assert ctx.position("A") == ctx.position(0) == ctx.positions["A"]
                assert ctx.position("C") is None
                np.testing.assert_array_equal(ctx.held_cols, [0, 1])
                assert not ctx.held_cols.flags.writeable
                b = ctx.positions["B"]
                assert b == bt.PositionView(
                    1, "B", 30.0, 10.0, 0, 10.0, 300.0, 0.3, 0.0, 0.0
                )
            if d == 4:
                ctx.deposit(70)
                ctx.withdraw(20)
            if d == 5:
                ctx.withdraw(30)
            if kind == "weight":
                if d == 0:
                    ctx.order_target_percent("A", 0.2, limit=10.5)
                    ctx.order_target_percent(1, 0.3)
                elif d == 1:
                    ctx.order_target_percent("A", 0.1)
                elif d == 2:
                    ctx.close_position("A")
                elif d == 3:
                    ctx.order_target_weights((["C"], [0.1]), clear_others=False)
                elif d == 4:
                    ctx.order_target_weights({"A": 0.4})
                else:
                    ctx.close_all()
            elif kind == "shares":
                if d == 0:
                    ctx.order_target_shares("A", 20, limit=10.5)
                    ctx.order_target_shares(1, 30)
                elif d == 1:
                    ctx.order_shares(0, -2)
                    ctx.order_shares("A", -3)
                elif d == 2:
                    ctx.close_position(0)
                elif d == 3:
                    ctx.order_shares(2, 7)
                elif d == 4:
                    ctx.order_target_shares("C", 9)
                else:
                    ctx.close_all()
            elif kind == "delta_shares":
                if d == 2:
                    ctx.close_position("A")
                elif d == 5:
                    ctx.close_all()
                else:
                    for i, dq in enumerate(rows[kind][d]):
                        if dq:
                            ctx.order_shares(SYMBOLS[i], dq)
            else:
                for i, cash in enumerate(rows[kind][d]):
                    if cash:
                        ctx.order_value(SYMBOLS[i], cash / 2)
                        ctx.order_value(i, cash / 2)

        def on_after_bar(self, ctx, record):
            assert ctx.day == record.day + 1
            assert ctx.unit_nav == record.unit_nav
            hooks.append(record.day)

        def on_end(self, ctx, result):
            assert ctx.date is None and ctx.day == 6
            hooks.append("end")

    actual = bt.run_strategy(
        m, Orders(), ZERO, cfg, kind=kind, dates=dates, symbols=SYMBOLS
    )
    assert hooks == ["start", *range(6), "end"]
    assert_bitwise(actual, expected)


def test_drawdown_ladder_zero_cash():
    p = np.array([100, 85, 70, 95, 60, 80, 100.0])[:, None]
    m = bt.Market(p, p, p > 0, p > 0)

    class Ladder(bt.Strategy):
        def on_bar(self, ctx):
            assert ctx.nav == ctx.unit_nav
            if not ctx.day:
                return
            drawdown = 1 - ctx.prev_close("TQQQ") / max(
                ctx.history("close", 30, "TQQQ")
            )
            amount = 300 if drawdown >= 0.25 else 150 if drawdown >= 0.1 else 50
            ctx.deposit(amount)
            ctx.order_value("TQQQ", amount)

    cash = np.array([0.0, 50, 150, 300, 50, 300, 150])
    cfg = replace(CFG, initial_cash=0)
    planned = bt.Targets.from_dense(
        np.where(cash, cash, np.nan)[:, None], kind="delta_cash"
    )
    expected = bt.run(m, planned, ZERO, replace(cfg, cash_flow=cash))
    actual = bt.run_strategy(
        m, Ladder(), ZERO, cfg, kind="delta_cash", symbols=["TQQQ"]
    )
    assert_bitwise(actual, expected)


def test_strict_history_and_read_only():
    m = market()
    cutoff = 3

    def observe(market):
        seen = []

        class Test(bt.Strategy):
            def on_bar(self, ctx):
                if ctx.day > cutoff:
                    return
                for field in ("open", "close", "high", "low", "volume", "exec_price"):
                    a = ctx.history(field, 2)
                    assert a.shape == (min(2, ctx.day), 3)
                    assert not a.flags.writeable
                    b = ctx.history(field, 2, "A")
                    assert not b.flags.writeable
                    np.testing.assert_array_equal(a[:, 0], b)
                    seen.append(a.tobytes())
                if ctx.day == 0:
                    assert np.isnan(ctx.prev_close()).all() and np.isnan(
                        ctx.prev_close(0)
                    )
                else:
                    weight = ctx.prev_close(0) / 100
                    seen.append(weight)
                    ctx.order_target_percent(0, weight)

        r = bt.run_strategy(market, Test(), ZERO, CFG, symbols=SYMBOLS)
        return seen, r.trades[: np.count_nonzero(r.trades.day <= cutoff)]

    close, high, low = m.close.copy(), m.high.copy(), m.low.copy()
    close[cutoff:] = 50
    high[cutoff:] = 55
    low[cutoff:] = 2
    assert observe(m) == observe(replace(m, close=close, high=high, low=low))


def test_position_revaluation_and_actions():
    p = np.array([[10.0], [8.0], [4.0], [5.0]])
    sell = p > 0
    sell[1] = False
    m = bt.Market(
        p,
        p,
        p > 0,
        sell,
        split=[[1], [1], [2], [1]],
        delist=[[False], [False], [False], [True]],
    )

    class Test(bt.Strategy):
        def on_bar(self, ctx):
            if ctx.day == 0:
                ctx.order_target_percent(0, 1)
            elif ctx.day == 1:
                ctx.close_all()
            elif ctx.day == 2:
                assert ctx.positions[0] == bt.PositionView(
                    0, None, 200, 5, 0, 4, 800, 1, -200, -0.2
                )
                assert ctx.peak_nav == 1 and ctx.drawdown == 1 - 0.8
            else:
                assert not ctx.positions

    bt.run_strategy(m, Test(), ZERO, replace(CFG, carry_blocked=False))


def test_restore_stateful_strategy_and_policy():
    p = np.array([10.0, 11.0, 7.0, 9.0, 8.0, 10.0, 9.0, 7.0])[:, None]
    m = bt.Market(p, p, p > 0, p > 0)
    cfg = replace(
        CFG,
        portfolio_rules=bt.PortfolioRules(
            vol_target=0.5, vol_window=2, vol_rebalance_only=False
        ),
    )

    class Stateful(bt.Strategy):
        def on_start(self, ctx):
            self.events = []
            self.values = np.zeros(2)

        def on_bar(self, ctx):
            self.events.append((ctx.day, ctx.drawdown))
            self.values[ctx.day % 2] += 1
            if ctx.day % 2 == 0:
                ctx.order_target_percent(0, 1 / len(self.events))

        def on_end(self, ctx, result):
            self.events.append("done")

    def restore(blob):
        return bt.StrategyRunner.restore(blob, m, Stateful(), ZERO, cfg, symbols=["A"])

    runner = bt.StrategyRunner(m, Stateful(), ZERO, cfg, symbols=["A"])
    for _ in range(4):
        runner.step()
    blob = runner.snapshot()
    other = restore(blob)
    expected = runner.run()
    assert_bitwise(other.run(), expected)
    assert other.strategy.events == runner.strategy.events
    np.testing.assert_array_equal(other.strategy.values, runner.strategy.values)
    assert_bitwise(restore(other.snapshot()).run(), expected)
    with pytest.raises(ValueError, match="checksum"):
        restore(blob[:-1])
    with pytest.raises(ValueError, match="symbols"):
        bt.StrategyRunner.restore(blob, m, Stateful(), ZERO, cfg, symbols=["B"])


@pytest.mark.parametrize(
    "kind,method,args,match",
    [
        ("shares", "order_target_percent", [0, 1], "weight"),
        ("weight", "order_shares", [0, 1], "shares"),
        ("weight", "order_value", [0, 1], "delta_cash"),
        ("delta_cash", "close_position", [0], "delta_shares"),
        ("delta_shares", "order_target_shares", [0, 1], "shares"),
        ("weight", "withdraw", [-1], "amount"),
        ("weight", "deposit", [np.nan], "amount"),
        ("weight", "history", ["unknown", 1], "field"),
        ("weight", "prev_close", ["unknown"], "symbol"),
        ("weight", "position", [-1], "asset"),
        ("weight", "open_price", [], "open"),
    ],
)
def test_errors(kind, method, args, match):
    class Invalid(bt.Strategy):
        def on_bar(self, ctx):
            getattr(ctx, method)(*args)

    m = replace(market(), open=None, high=None, low=None)
    with pytest.raises(ValueError, match=match):
        bt.run_strategy(m, Invalid(), kind=kind)


def test_sparse_strategy_latency():
    m = market(500, 2000)
    cols = np.arange(0, 30 * 60, 60)

    class Hold(bt.Strategy):
        def on_bar(self, ctx):
            if ctx.day == 0:
                ctx.order_target_weights((cols, np.full(30, 0.02)))
            else:
                assert len(ctx.positions) == len(ctx.held_cols) == 30
                assert ctx.position(1999) is None

    start = perf_counter()
    r = bt.run_strategy(m, Hold(), ZERO)
    elapsed = perf_counter() - start
    assert r.diagnostics["trades"] == 30
    assert elapsed < 0.5, elapsed


def test_strategy_boundary_is_read_only_and_extra_panels_are_fingerprinted():
    m = market()
    runner = bt.StrategyRunner(m, bt.Strategy())
    with pytest.raises(AttributeError):
        runner.ctx.day = 2
    runner.step()
    with pytest.raises(ValueError):
        runner.ctx.history("open", 1).flags.writeable = True
    with pytest.raises(ValueError, match="market"):
        bt.StrategyRunner.restore(
            runner.snapshot(), replace(m, high=m.high + 1), bt.Strategy()
        )
    assert runner.day == 1
