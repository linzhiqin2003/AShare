"""P-039 品种换月驱动与逐日 Python 模拟器的逐位对照。"""

from dataclasses import fields, is_dataclass, replace
from pathlib import Path

import numpy as np
import panelbt as bt
import pytest

from ashare.backtest import futures_step
from ashare.backtest.futures import futures_portfolio
from ashare.data.futures_reader import FuturesData
from test.backtest import test_futures_step as cases


def assert_identical(actual, expected, path="result"):
    """Compare every field, including signed zeros, NaN bits, and trade reasons."""
    if isinstance(expected, (float, np.float64)):
        assert isinstance(actual, (float, np.float64)), path
        assert np.float64(actual).tobytes() == np.float64(expected).tobytes(), path
        return
    assert type(actual) is type(expected), path
    if isinstance(expected, np.ndarray):
        assert actual.dtype == expected.dtype, path
        assert actual.shape == expected.shape, path
        a, b = actual, expected
        if b.dtype == np.float64:
            a, b = a.view(np.uint64), b.view(np.uint64)
        np.testing.assert_array_equal(a, b, err_msg=path)
    elif isinstance(expected, bt.TradesTable):
        assert len(expected.to_dict()) == 10
        assert_identical(actual.to_dict(), expected.to_dict(), path)
    elif is_dataclass(expected):
        for f in fields(expected):
            assert_identical(
                getattr(actual, f.name), getattr(expected, f.name), f"{path}.{f.name}"
            )
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys(), path
        for key in expected:
            assert_identical(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(expected, list):
        assert len(actual) == len(expected), path
        for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
            assert_identical(a, b, f"{path}[{i}]")
    else:
        assert actual == expected, path


def parity(pf, w, kind):
    result = pf.run(w, kind)
    assert_identical(result, futures_step.simulate_reference(pf, w, kind))
    return result


@pytest.mark.parametrize(
    "scenario,args",
    [
        (cases.test_carried_landing_is_not_resent_by_another_roll, ()),
        (cases.test_carried_order_of_another_product_survives_a_roll_row, ()),
        (cases.test_target_on_a_contract_end_row_trades_that_row, ()),
        (cases.test_roll_and_carry_round_toward_zero_and_report_the_rest, ()),
        (cases.test_roll_with_old_contract_untradable_holds_both_for_a_row, ()),
        (cases.test_uncarried_residual_is_closed_on_the_next_written_row, ()),
        *(
            (cases.test_target_before_the_contract_trades_waits_in_every_kind, (kind,))
            for kind in ("lots", "notional", "margin")
        ),
        (cases.test_waiting_target_lands_and_closes_a_leftover_old_contract, ()),
        *(
            (cases.test_nothing_is_reopened_after_a_liquidation, (cash,))
            for cash in (1.6e4, 2e4)
        ),
        *(
            (cases.test_liquidation_on_an_end_row_carries_what_is_left, args)
            for args in [(4.2e4, 14), (4.5e4, 17)]
        ),
        (cases.test_liquidation_drops_what_was_waiting_before_it, ()),
        (cases.test_rebalance_on_an_end_row_carries_with_the_multiplier_ratio, ()),
        (cases.test_landing_waits_for_the_products_order_in_flight, ()),
        (cases.test_roll_respects_the_callers_order_in_flight_on_the_new_contract, ()),
    ],
)
def test_scenario_parity(scenario, args, monkeypatch):
    # Reuse each scenario's inputs and its independent expected-fill assertions.
    native = futures_step.simulate

    def checked(pf, w, kind):
        result = native(pf, w, kind)
        assert_identical(result, futures_step.simulate_reference(pf, w, kind))
        return result

    monkeypatch.setattr(futures_step, "simulate", checked)
    scenario(*args)


@pytest.mark.parametrize("seed", range(200))
def test_random_parity(seed):
    pf, w, kind = cases._random_case(seed)
    parity(pf, w, kind)


@pytest.mark.parametrize("record_trades", [False, True])
@pytest.mark.parametrize("record_positions", [False, True])
@pytest.mark.parametrize("kind", ["lots", "notional", "margin"])
def test_recording_and_cash_buffer(record_trades, record_positions, kind):
    pf, _ = cases._carried_then_liquidated()
    pf.book.config = replace(
        pf.book.config,
        cash_buffer=0.25,
        record_trades=record_trades,
        record_positions=record_positions,
    )
    w = np.full(pf.held.shape, np.nan)
    w[0] = {"lots": [8, 2], "notional": [0.5, 0.8], "margin": [0.05, 0.08]}[kind]
    result = parity(pf, w, kind)
    assert isinstance(result.trades, bt.TradesTable) == record_trades
    assert (result.positions is not None) == record_positions


@pytest.mark.parametrize("cash", [1.6e4, 2e4])
def test_simultaneous_expiries_after_liquidation(cash):
    t = 8
    s = np.column_stack(
        (np.full(t, 100.0), [100, 100, 100, 70, 70, 70, 70, 70], np.full(t, 80.0))
    )
    price = s.copy()
    price[2, 0] = np.nan
    pf = cases.portfolio(
        s,
        [100.0] * 3,
        [4, 4, t],
        [[0]] * 2 + [[1]] * 3 + [[2]] * 3,
        ["A"],
        price=price,
        cash=cash,
        carry_blocked=False,
    )
    w = np.full((t, 1), np.nan)
    w[0] = 5
    r = parity(pf, w, "lots")
    assert r.positions[3].tolist() == [5, 5, 0] and r.margin_call[3]
    assert r.liquidation_events and all(e.day == 4 for e in r.liquidation_events)
    assert [e.col for e in r.expiry_events] == ([] if cash == 1.6e4 else [0, 1])
    assert r.positions[5, 2] == sum(e.qty for e in r.expiry_events)


def test_liquidation_drops_units_from_an_earlier_expiry():
    t = 8
    s = np.column_stack(
        (np.full(t, 100.0), [100, 100, 100, 85, 85, 85, 85, 85], np.full(t, 80.0))
    )
    pf = cases.portfolio(
        s,
        [100.0] * 3,
        [3, t, t],
        [[0, 1]] * 4 + [[-1, 1]] + [[2, 1]] * 3,
        ["A", "B"],
        cash=4.2e4,
    )
    w = np.full((t, 2), np.nan)
    w[0] = [1, 20]
    r = parity(pf, w, "lots")
    assert r.margin_call[3] and [(e.day, e.col, e.qty) for e in r.expiry_events] == [
        (3, 0, 1)
    ]
    stats = r.diagnostics["futures_portfolio"]
    assert stats["liquidation_dropped_waits"] == 1
    assert stats["liquidation_dropped_units"] == 100.0
    assert not r.positions[:, 2].any()


def test_mixed_market_margin_and_spot_rules():
    t = 6
    s = np.full((t, 3), 100.0)
    s[1:, 0] = 85.0
    pf = cases.portfolio(
        s, [1, 10, 10], [t] * 3, [[0, 1]] * 3 + [[0, 2]] * 3, ["A", "B"]
    )
    pf.book = bt.FuturesBook(
        settlement=s,
        close=s,
        exec_price=s,
        open=s,
        high=s,
        low=s,
        multiplier=[1, 10, 10],
        margin_rate=0.1,
        expiry=[t] * 3,
        is_future=[False, True, True],
        config=bt.Config(
            record_trades=True, rules=bt.Rules(stop_loss=0.1, fill_time="open")
        ),
    )
    w = np.full((t, 2), np.nan, order="F")
    w[0] = [0.2, 0.03]
    pf.held = np.asfortranarray(pf.held)
    r = parity(pf, w, "margin")
    assert r.positions[0, 0] > 0 and r.positions[2, 0] == 0
    assert r.positions[3, 1] == 0 and r.positions[3, 2] > 0


def test_unavailable_schedule_and_empty_rebalance():
    pf, w = cases._carried_then_liquidated()
    pf.held.fill(-1)
    assert not parity(pf, w, "lots").positions.any()
    pf.held[:, 0] = 0
    w[1] = [0, np.nan]
    r = parity(pf, w, "lots")
    assert r.positions[0, 0] == 1 and not r.positions[1:].any()


def test_owner_is_last_product_in_schedule():
    pf, _ = cases._carried_then_liquidated()
    pf.held[:] = [[-1, 0], [0, 1]] + [[0, 1]] * 8
    w = np.full(pf.held.shape, np.nan)
    w[0, 1] = 2
    r = parity(pf, w, "lots")
    assert r.positions[1, :2].tolist() == [0, 2]


def test_margin_goal_outside_window():
    pf, w = cases._carried_then_liquidated()
    pf.book.margin_rate[0, 0] = 0.0
    for run in [pf.run, lambda w, kind: futures_step.simulate_reference(pf, w, kind)]:
        with pytest.raises(
            ValueError, match="margin targets outside the trading window"
        ):
            run(w, "margin")


def test_product_input_validation():
    pf, w = cases._carried_then_liquidated()
    book, held = pf.book, pf.held
    for h in [-2, book.shape[1]]:
        invalid = held.copy()
        invalid[-1, -1] = h
        with pytest.raises(ValueError, match="held"):
            book.simulate_products(invalid, w)
    for invalid in [
        held.astype(float),
        held.ravel(),
        held[1:],
        np.full_like(held, 2**64 - 1, dtype=np.uint64),
    ]:
        with pytest.raises(ValueError, match="held"):
            book.simulate_products(invalid, w)
    with pytest.raises(ValueError, match="weights"):
        book.simulate_products(held, w.T)
    with pytest.raises(ValueError, match="kind"):
        pf.run_batch([], kind="shares")
    with pytest.raises(ValueError, match="threads"):
        pf.run_batch([], threads=-1)
    duplicate = held.copy()
    duplicate[0] = 0
    with pytest.raises(ValueError, match="duplicate"):
        book.simulate_products(duplicate, w)
    w[0, 0] = 0.5
    with pytest.raises(ValueError, match="must be integers"):
        pf.run(w, "lots")
    with pytest.raises(ValueError, match="kind"):
        book.simulate_products(held, bt.Targets.from_dense(w, kind="shares"))


def test_batch_determinism_and_sparse_inputs():
    pf, w = cases._carried_then_liquidated()
    plans = [w * i for i in range(-2, 3)]
    sparse = [bt.Targets.from_dense(plan) for plan in plans]
    expected = [parity(pf, plan, "lots") for plan in plans]
    for threads in [1, 4]:
        assert_identical(pf.run_batch(sparse, "lots", threads), expected)
        assert_identical(
            pf.book.simulate_products_batch(pf.held, plans, "lots", threads), expected
        )
    assert_identical(pf.book.simulate_products(pf.held, sparse[0], "lots"), expected[0])
    assert pf.run_batch([]) == []


def real_portfolio(fut, **cfg):
    products = "AG AL IF BU CU HC NI RB RU ZN I J JM M P PP V Y CF SR".split()
    return futures_portfolio(
        fut,
        products,
        start="2020-01-01",
        end="2025-12-31",
        missing={"margin_rate": 0.12, "fee_rate": 1e-4, "fee_per_contract": 0.0},
        config=bt.Config(initial_cash=1e7, **cfg),
    )


def real_plan(pf, kind, daily=False):
    # Alternate long/short exposures with different phases across products.
    day, product = np.indices(pf.held.shape)
    signal = np.sign(np.sin(day / 30.0 + product))
    scale = {"notional": 0.04, "margin": 0.004, "lots": 4}[kind]
    w = signal * scale
    if not daily:
        months = pf.dates.astype("U6")
        first_of_month = np.r_[True, months[1:] != months[:-1]]
        w[~first_of_month] = np.nan
    return w


def test_real_product_parity():
    if not Path("data/cn/futures_panel").is_dir():
        pytest.skip("data/cn/futures_panel is absent from this checkout")
    pf = real_portfolio(
        FuturesData(Path("data/cn")), record_trades=True, record_positions=True
    )
    for kind in ("notional", "margin", "lots"):
        w = real_plan(pf, kind)
        expected = [parity(pf, plan, kind) for plan in (w, -w)]
        assert_identical(pf.run_batch([w, -w], kind, threads=4), expected)
