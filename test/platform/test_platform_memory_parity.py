"""研究、平台回测和报告省内存路径的逐位回归。"""

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import panelbt
import panelops
import pytest

from ashare.backtest.market import market_inputs
from ashare.factor.groupbt.api import _adjusted, _forward_return
from ashare.platform import analysis
from ashare.platform.backtest import engine
from ashare.platform.runner import PanelCache
from ashare.report import build_tearsheet
from ashare.report import extras as ex


def assert_bits(actual, expected):
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert actual.tobytes() == expected.tobytes()


@pytest.mark.parametrize("t", [0, 1, 2, 17])
def test_lagged_ic_matches_dense_shift(t, monkeypatch):
    rng = np.random.default_rng(42)
    alpha = rng.integers(0, 5, (t, 12)).astype(float)
    forward = rng.normal(size=alpha.shape)
    pool = rng.random(alpha.shape) > 0.25
    alpha[3:4] = np.nan
    forward[4::5, 0] = np.nan
    pool[5:6] = False
    pool[7:8, 1:] = False
    shifted = np.full_like(alpha, np.nan)
    shifted_pool = np.zeros_like(pool)
    shifted[1:], shifted_pool[1:] = alpha[:-1], pool[:-1]
    original = panelops.rank_ic
    expected = original(shifted, forward, mask=shifted_pool)

    def from_views(x, y, *, mask):
        assert np.shares_memory(x, alpha)
        assert np.shares_memory(y, forward)
        assert np.shares_memory(mask, pool)
        return original(x, y, mask=mask)

    monkeypatch.setattr(panelops, "rank_ic", from_views)
    assert_bits(analysis._lagged_ic(alpha, forward, pool), expected)


@pytest.mark.parametrize("t", [0, 1, 2, 17, 256, 257, 513])
def test_ic_inputs_match_filled_adjusted_prices(t):
    rng = np.random.default_rng(7)
    price = rng.normal(5, 3, (t, 9)).astype(np.float32)
    price[:2, 0] = np.nan
    price[4:9, 2] = np.inf
    factor = rng.random(price.shape)
    factor[::2, 3] = 0
    factor[3::3, 4] = np.nan
    cut = {"open": price, "adj_factor": factor, "is_listed": price > 0}
    expected = _forward_return(_adjusted(cut, "open"))
    pool, forward = analysis._compute_ic_inputs(cut, "ALL", None, "open")
    assert_bits(forward, expected)
    assert_bits(pool, cut["is_listed"])
    assert not pool.flags.writeable and not forward.flags.writeable


@pytest.fixture
def panels():
    t, n = 15, 12
    prices = 10 + np.arange(t * n).reshape(t, n) * 0.013
    prices[6:9, 7] = np.nan
    split = np.ones((t, n))
    cash_div = np.zeros((t, n))
    cash_div[[0, 2, 6, 6, 6, 10, 12, 13], [7, 7, 2, 7, 9, 2, 2, 7]] = 0.31
    split[6, 7] = 1.5
    split[7, 7] = 1.2
    actions = panelbt.CorporateActions.from_dense(split, cash_div)
    arrays = dict(
        open=prices,
        close=prices,
        can_buy_open=np.isfinite(prices),
        can_sell_open=np.isfinite(prices),
        delist=np.zeros((t, n), bool),
        volume=np.full((t, n), 1e6),
        is_listed=np.ones((t, n), bool),
        industry=np.broadcast_to(np.arange(n) % 3, (t, n)),
        is_suspended=~np.isfinite(prices),
        has_quote=np.isfinite(prices),
    )
    arrays["delist"][11, 2] = True
    base = dict(
        dates=np.arange("2020-12-25", "2021-01-09", dtype="datetime64[D]"),
        symbols=[f"S{i}" for i in range(n)],
    )

    def cache(fields, data):
        loaded = {}
        return SimpleNamespace(
            **base,
            data=data,
            arrays=loaded,
            ensure=lambda wanted: loaded.update({f: fields[f] for f in wanted}),
        )

    sparse = cache(
        arrays,
        SimpleNamespace(
            has_corporate_actions=lambda: True,
            _action_columns=(
                actions.days,
                actions.cols,
                actions.split,
                actions.cash_div,
            ),
        ),
    )
    dense = cache(dict(arrays, split=split, cash_dividend=cash_div), SimpleNamespace())
    return dense, sparse


def run_window(cache, sparse):
    engine.ensure_fields(cache, {"trade_at": "open", "universe": "ALL"})
    view = engine.WindowPanel(cache, 2, 13)
    market = panelbt.Market(**market_inputs(view, "open", sparse_actions=sparse))
    targets = panelbt.Targets([1, 7], [0, 2, 4], [2, 7, 2, 10], [0.4, 0.5, 0.3, 0.6])
    result = panelbt.run(
        market,
        targets,
        panelbt.Costs(commission_rate=0.002, slippage=0.001),
        panelbt.Config(initial_cash=1e5, record_trades=True, dividend_tax_rate=0.15),
    )
    return view, market, targets, result


def test_window_actions_equal_dense_backtest(panels):
    dense, sparse = panels
    old_view, old_market, _, old = run_window(dense, False)
    view, market, _, new = run_window(sparse, True)
    assert {"split", "cash_dividend"}.isdisjoint(sparse.arrays)
    assert {"split", "cash_dividend"} <= dense.arrays.keys()
    assert old_view.corporate_actions() is None
    del dense.data
    assert old_view.corporate_actions() is None
    assert {"split", "cash_dividend"} <= engine.fields(
        {"trade_at": "open", "universe": "ALL"}, dense
    )
    local = view.corporate_actions()
    assert local[0].tolist() == [0, 4, 4, 4, 5, 8, 10]
    assert all(not a.flags.writeable for a in local)
    assert_bits(market.actions.days, local[0])
    for a, b in zip(
        market.actions.to_dense(), (old_market.split, old_market.cash_div), strict=True
    ):
        assert_bits(a, b)
    assert old.dividend_gross.sum() > 0 and old.dividend_tax.sum() > 0
    assert len(old.delist_events) > 0
    for key, expected in vars(old).items():
        actual = getattr(new, key)
        if isinstance(expected, np.ndarray):
            assert_bits(actual, expected)
        elif isinstance(expected, dict):
            assert actual.keys() == expected.keys()
            for k, v in expected.items():
                if isinstance(v, np.ndarray):
                    assert_bits(actual[k], v)
                else:
                    assert actual[k] == v
        else:
            assert actual == expected


def forbid_iteration(*args):
    pytest.fail("列式成交被装箱或稀疏公司行为被展开")


@pytest.mark.parametrize("empty", [False, True])
def test_trade_arrays_list_tuple_and_table(empty, monkeypatch):
    trades = (
        []
        if empty
        else [
            panelbt.Trade(1, 2, 1.5, 12.0, 0.1, 0.2, 0.3, 0.4, 0.05),
            panelbt.Trade(3, 0, -1.5, 13.0, 0.2, 0.1, 0.4, 0.5, 0.07),
        ]
    )
    table = panelbt.TradesTable.from_trades(trades)
    symbols = ["AB", "C", "D"]
    expected = dict(
        day=np.array([t.day for t in trades], np.int32),
        symbol=np.asarray(symbols)[[t.col for t in trades]],
        qty=np.array([t.qty for t in trades]),
        price=np.array([t.price for t in trades]),
        commission=np.array([t.commission for t in trades]),
        tax=np.array([t.tax for t in trades]),
        other=np.array([t.other_fee for t in trades]),
        slippage=np.array([t.slippage_cost + t.impact_cost for t in trades]),
    )
    monkeypatch.setattr(panelbt.TradesTable, "__iter__", forbid_iteration)
    for fills in (trades, table, tuple(trades)):
        actual = engine.trade_arrays(SimpleNamespace(trades=fills), symbols)
        assert actual.keys() == expected.keys()
        for k in expected:
            assert_bits(actual[k], expected[k])


@pytest.mark.parametrize("extras", [False, True])
def test_tearsheet_sparse_matches_dense_json(panels, monkeypatch, extras):
    dense, sparse = panels
    view, old_market, targets, old = run_window(dense, False)
    _, market, _, new = run_window(sparse, True)
    old = replace(old, trades=list(old.trades))
    args = (targets, view.dates, view.symbols)
    kw = dict(industry=view["industry"], extras=extras)
    t, n = old.positions.shape
    expected = build_tearsheet(old, old_market, *args, **kw)
    flows = ex.security_flows(old, old_market, t, n)
    monkeypatch.setattr(panelbt.CorporateActions, "_dense_column", forbid_iteration)
    monkeypatch.setattr(panelbt.TradesTable, "__iter__", forbid_iteration)
    actual = build_tearsheet(new, market, *args, **kw)
    assert json.dumps(actual, allow_nan=False) == json.dumps(expected, allow_nan=False)
    if extras:
        full_mark = old_market.close.copy()
        for d in range(1, t):
            missing = ~np.isfinite(full_mark[d])
            full_mark[d, missing] = full_mark[d - 1, missing]
        assert actual["concentration"] == ex.concentration(
            old.positions,
            full_mark,
            old.long_value,
            old.equity,
            actual["daily"]["date"],
            view["industry"],
            3,
        )
    assert_bits(ex.marks(market, t, n), ex.marks(old_market, t, n))
    for k, v in ex.security_flows(new, market, t, n).items():
        assert_bits(v, flows[k])


@pytest.mark.parametrize("extras", [False, True])
def test_tearsheet_sparse_positions_matches_dense_json(panels, monkeypatch, extras):
    _, sparse = panels
    engine.ensure_fields(sparse, {"trade_at": "open", "universe": "ALL"})
    view = engine.WindowPanel(sparse, 2, 13)
    market = panelbt.Market(**market_inputs(view, "open", sparse_actions=True))
    targets = panelbt.Targets([1, 7], [0, 2, 4], [2, 7, 2, 10], [0.4, 0.5, 0.3, 0.6])
    costs = panelbt.Costs(commission_rate=0.002, slippage=0.001)
    dense_res = panelbt.run(
        market,
        targets,
        costs,
        panelbt.Config(initial_cash=1e5, record_trades=True, dividend_tax_rate=0.15),
    )
    sparse_res = panelbt.run(
        market,
        targets,
        costs,
        panelbt.Config(
            initial_cash=1e5,
            record_trades=True,
            record_positions="sparse",
            dividend_tax_rate=0.15,
        ),
    )
    assert isinstance(sparse_res.positions, panelbt.SparsePositions)
    args = (targets, view.dates, view.symbols)
    kw = dict(industry=view["industry"], extras=extras)
    expected = build_tearsheet(dense_res, market, *args, **kw)
    monkeypatch.setattr(panelbt.SparsePositions, "todense", forbid_iteration)
    monkeypatch.setattr(panelbt.CorporateActions, "_dense_column", forbid_iteration)
    monkeypatch.setattr(panelbt.TradesTable, "__iter__", forbid_iteration)
    actual = build_tearsheet(sparse_res, market, *args, **kw)
    assert json.dumps(actual, allow_nan=False) == json.dumps(expected, allow_nan=False)


def test_contributions_compact_columns_and_full_width_totals(monkeypatch):
    # 全宽与紧凑向量的成对求和分组不同；列 27 当天买卖，日终从未持仓。
    cols = [1, 2, 3, 6, 8, 21, 24, 26, 29]
    pos = np.zeros((2, 32))
    pos[1, cols] = 1.0
    close = np.full(pos.shape, 0.1)
    close[:, 1] = 1e15
    trades = [panelbt.Trade(1, 27, q, 4.0, 0.125, 0, 0, 0) for q in (1, -1)]
    result = SimpleNamespace(
        positions=pos, trades=trades, delist_events=[], dividend_tax=None
    )
    symbols = [str(i) for i in range(32)]
    marks = ex.marks

    def compact_marks(market, t, n, *, columns):
        np.testing.assert_array_equal(columns, sorted([*cols, 27]))
        return marks(market, t, n, columns=columns)

    monkeypatch.setattr(ex, "marks", compact_marks)
    total = ex.contributions(
        result,
        SimpleNamespace(close=close),
        pos,
        np.ones(2),
        ["a", "b"],
        symbols,
        {},
        [("all", 0, 1, False)],
        np.zeros(2),
    )["total"]
    price = pos[1] * close[1]
    assert total["total_price"] == round(float(price.sum()), 2)
    price[27] -= 0.25
    assert total["total_pnl"] == round(float(price.sum()), 2)
    item = next(row for row in total["top"] if row["symbol"] == "27")
    assert item["holding_days"] == 0 and item["pnl"] == -0.25


def test_industry_l1_int64_readonly():
    industry = np.array([[0, 1, -7], [5, 0, 2]], dtype=np.int32)
    cache = PanelCache.__new__(PanelCache)
    cache.arrays = {}
    cache.end = "20240102"
    cache.data = SimpleNamespace(panel=lambda fields, end: {"industry": industry})
    cache.ensure({"industry_l1"})
    mapped = cache["industry_l1"]
    assert_bits(mapped, np.array([[-1, 1, -1], [5, -1, 2]], dtype=np.int64))
    assert not mapped.flags.writeable
    assert industry.tolist() == [[0, 1, -7], [5, 0, 2]]
