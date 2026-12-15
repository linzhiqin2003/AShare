"""构建对账中的稀疏摊薄、完整来源统计及跨年计数。"""

import json

import numpy as np
import polars as pl
import pytest

from ashare.data import panel_actions as actions


def _inputs(order="C"):
    shape = 171, 65
    previous = np.full(shape, 10.0, order=order)
    factor = np.ones(shape, order=order)
    cash = np.zeros(shape, order=order)
    split = np.ones(shape, order=order)
    listed = np.ones(shape, dtype=bool, order=order)
    source = np.zeros(shape, dtype=np.uint8)
    for col, k in enumerate((0.95, 0.83, 1.0, 0.89)):
        factor[129:, col] = 1 + k
        split[129, col] = 2
        source[129, col] = 5
    listed[129, 3] = False
    factor[130:, 9] = 10 / (10 - 0.93)
    cash[130, 9] = 1
    source[130, 9] = 5
    for a in (previous, factor, cash, split, listed, source):
        a.flags.writeable = False
    return previous, factor, split, cash, listed, source


@pytest.mark.parametrize("order", ["C", "F"])
def test_dilution_uses_the_declared_values_with_the_original_layout(order):
    previous, factor, split, cash, listed, source = _inputs(order)
    check, bad, ratio, theta = actions.reconciliation_check(
        previous, factor, split, cash, listed, source=source
    )
    assert check == dict(checked=4, failed=2, over_one_percent=0)
    assert np.argwhere(bad).tolist() == [[129, 1], [129, 2]]
    assert theta[129, 3] == 2.0
    assert theta[129, 0] == ratio[129, 0]
    assert theta.flags.c_contiguous
    assert not any(
        a.flags.writeable for a in (previous, factor, split, cash, listed, source)
    )


def test_only_listed_source_five_enters_sparse_dilution(monkeypatch):
    previous, factor, split, cash, listed, source = _inputs()
    original = actions.dilution_ratios
    calls = []

    def track(p, ratio, split, cash):
        calls.append(p.size)
        return original(p, ratio, split, cash)

    monkeypatch.setattr(actions, "dilution_ratios", track)
    actions.reconciliation_check(previous, factor, split, cash, listed, source=source)
    actions.reconciliation_check(previous, factor, split, cash, listed)
    assert calls == [4]


def test_synthetic_counts_across_columns_year_and_repeat_run():
    ds = np.array(["20231228", "20231229", "20240102", "20240103", "20250102"])
    symbols = np.array([f"S{k}" for k in range(260)])
    factor = np.ones((len(ds), len(symbols)))
    factor[1:, (0, 128, 259)] = 2
    factor[2:, 258] = 1.5
    arrays = dict(
        close=np.full_like(factor, 10),
        adj_factor=factor,
        is_listed=np.ones_like(factor, bool),
        split=np.ones_like(factor),
        cash_dividend=np.zeros_like(factor),
        action_source=np.zeros_like(factor, dtype=np.uint8),
    )
    table = pl.DataFrame(
        dict(
            ts_code=["S128"],
            div_proc=["实施"],
            ex_date=["20231229"],
            imp_ann_date=["20231228"],
            stk_div=[1.0],
            cash_div_tax=[0.0],
        )
    )
    first = actions.reconcile(arrays, ds, symbols, table)
    second = actions.reconcile(arrays, ds, symbols, table)
    assert first["synthetic_by_year"] == {"2023": 2, "2024": 1, "2025": 0}
    assert first["source_counts"] == {"0": 1296, "1": 1, "2": 0, "3": 3, "4": 0, "5": 0}
    assert json.dumps(first, allow_nan=False) == json.dumps(second, allow_nan=False)


def test_wide_event_table_keeps_terms_counts_and_announcement_guard(monkeypatch):
    n = 1025
    dates = np.array(["20250102", "20250103"])
    symbols = np.array([f"S{i:04}" for i in range(n)])
    factor = np.ones((2, n))
    factor[1] = 2.0
    arrays = dict(
        close=np.full_like(factor, 10.0),
        adj_factor=factor,
        is_listed=np.ones_like(factor, bool),
        split=np.ones_like(factor),
        cash_dividend=np.zeros_like(factor),
        action_source=np.zeros_like(factor, dtype=np.uint8),
    )
    table = pl.DataFrame(
        dict(
            ts_code=symbols[::-1],
            div_proc=["实施"] * n,
            ex_date=["20250103"] * n,
            imp_ann_date=["20250106"] + ["20250102"] * (n - 1),
            stk_div=[1.0] * n,
            cash_div_tax=[0.0] * n,
            extra=["unused"] * n,
        )
    )
    table = pl.concat([table, table.tail(1)])
    observed = []
    original = pl.DataFrame.iter_rows

    def capture(frame, *args, **kwargs):
        if "_records" in frame.columns:
            observed.append(frame.columns)
        return original(frame, *args, **kwargs)

    monkeypatch.setattr(pl.DataFrame, "iter_rows", capture)
    result = actions.reconcile(arrays, dates, symbols, table)
    assert result["failed"] == 0 and result["checked"] == n
    assert arrays["action_source"][1].tolist() == [2] + [1] * (n - 2) + [3]
    assert observed and all("extra" not in fields for fields in observed)
