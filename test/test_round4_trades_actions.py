"""Round-4 regressions for recording, sparse actions, snapshots and panel publication."""

import io
import json
from dataclasses import asdict, fields, replace
from pathlib import Path

import numpy as np
import panelbt as bt
import polars as pl
import pytest
from panelbt import reference

from ashare import data as ad
from ashare.backtest.market import market_from_panel, market_inputs
from ashare.data.panel import build
from ashare.factor.mining.search import _obj_digest

from . import generators, generators_crypto, generators_futures, generators_rules
from .comparison import assert_results_equal
from .data.conftest import make_store as make_store
from .data.conftest import tables as tables
from .test_crypto import scenario
from .test_engine import ZERO
from .test_extended import extended_case
from .test_perf_round2_regressions import _assert_result_bitwise


def _resume(market, plan, costs, config, restore_market=None, fingerprint="sample"):
    rows = {}
    for i, day in enumerate(plan.days):
        sl = slice(plan.indptr[i], plan.indptr[i + 1])
        rows[day] = (plan.cols[sl], plan.weights[sl])
        if plan.limits is not None:
            rows[day] += (plan.limits[sl],)
    kw = dict(kind=plan.kind, fingerprint=fingerprint)
    sim = bt.Simulator(market, costs, config, **kw)
    for day in range(market.shape[0]):
        if day == market.shape[0] // 2:
            sim = bt.Simulator.restore(
                sim.snapshot(), restore_market or market, costs, config, **kw
            )
        sim.step(rows.get(day))
    return sim.result()


@pytest.mark.parametrize(
    "make",
    (
        generators.case,
        extended_case,
        generators_futures.case,
        generators_rules.case,
        generators_crypto.case,
    ),
    ids=("spot", "long_short", "futures", "rules", "crypto"),
)
@pytest.mark.parametrize("trades", [False, True])
@pytest.mark.parametrize("positions", [False, True, None])
def test_recording_combinations(make, trades, positions):
    m, plan, costs, cfg = make(4)
    cfg = replace(cfg, record_trades=trades, record_positions=positions)
    r = bt.run(m, plan, costs, cfg)
    assert (r.positions is not None) == (trades if positions is None else positions)
    assert isinstance(r.trades, bt.TradesTable) == trades
    if trades:
        assert len(r.trades) > 0
    else:
        assert r.trades is None
    baseline = bt.run(
        m, plan, costs, replace(cfg, record_trades=True, record_positions=None)
    )
    _assert_result_bitwise(
        r,
        replace(
            baseline,
            positions=baseline.positions if r.positions is not None else None,
            trades=baseline.trades if trades else None,
        ),
    )
    assert_results_equal(r, reference.run(m, plan, costs, cfg))
    stepped = _resume(m, plan, costs, cfg)
    _assert_result_bitwise(r, stepped)
    batch = bt.run_batch(m, [plan, plan], costs, cfg, threads=2)
    for i in range(2):
        _assert_result_bitwise(r, batch, k=i)
    assert (batch.trades is None) == (not trades)
    assert (stepped.trades is None) == (not trades)


@pytest.mark.parametrize("value", [0, 1, "false", np.int64(1)])
def test_record_positions_type(value):
    with pytest.raises(ValueError, match="record_positions"):
        bt.Config(record_positions=value)


def test_mining_config_digest():
    assert (
        _obj_digest(bt.Config())
        == "be6a6d4dbeef15fd54f6a40b2df78ef23ef5d9dd708c0dbb225212a84d14e269"
    )
    assert (
        len({_obj_digest(bt.Config(record_positions=x)) for x in (False, True, None)})
        == 3
    )


def test_trade_columns():
    trades = [
        bt.Trade(i, 2, -3.0, 4.0, 0.5, 1.0, 2.0, 3.0, 4.0, reason)
        for i, reason in enumerate(bt.TradeReason)
    ]
    t = bt.TradesTable.from_trades(trades)
    assert t and len(t) == len(trades) and str(len(t)) in repr(t)
    assert t[0] == trades[0] and t[-1] == trades[-1]
    assert type(t[-1].reason) is bt.TradeReason
    for bad in (-len(t) - 1, len(t)):
        with pytest.raises(IndexError):
            _ = t[bad]
    assert list(t) == t.to_list() == trades
    assert (
        t == tuple(trades) and trades == t and t == bt.TradesTable.from_trades(trades)
    )
    assert t != trades[:-1] and t != list(reversed(trades)) and t != 5
    assert not bt.TradesTable.empty() and bt.TradesTable.empty() == []
    assert t[::-2] == trades[::-2]
    assert list(t.to_dict()) == [f.name for f in fields(bt.Trade)]
    for name, col in t.to_dict().items():
        dtype = (
            np.int64
            if name in ("day", "col")
            else np.uint8
            if name == "reason"
            else np.float64
        )
        assert col.dtype == dtype and col.ndim == 1 and not col.flags.writeable
        assert np.shares_memory(getattr(t[::-2], name), col)
        assert col.tolist() == [getattr(x, name) for x in trades]
        with pytest.raises(ValueError):
            col[0] = 0
        changed = t.to_dict()
        changed[name] = col.copy()
        changed[name][0] += 1
        assert bt.TradesTable(**changed) != t


@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize("legacy", [False, True])
def test_result_archive(tmp_path, batch, legacy):
    m, plan, costs, cfg = generators_rules.case(4)
    empty_plan = bt.Targets.from_dense(np.full(m.shape, np.nan))
    r = (
        bt.run_batch(m, [empty_plan, plan, empty_plan], costs, cfg)
        if batch
        else bt.run(m, plan, costs, cfg)
    )
    path = tmp_path / "fills.npz"
    if legacy:
        arrays = {k: v for k, v in vars(r).items() if isinstance(v, np.ndarray)}
        meta = {k: v for k, v in vars(r).items() if k not in arrays}
        meta["trades"] = (
            [x.to_list() for x in r.trades] if batch else r.trades.to_list()
        )
        np.savez(
            path,
            **arrays,
            format_version=1,
            metadata=json.dumps(
                meta,
                default=lambda v: (
                    v.tolist() if isinstance(v, np.ndarray) else asdict(v)
                ),
            ),
        )
    else:
        r.to_npz(path)
        with np.load(path, allow_pickle=False) as z:
            assert not json.loads(z["metadata"].item()).get("trades")
            assert {k for k in z.files if k.startswith("trades__")} == {
                "trades__" + f.name for f in fields(bt.Trade)
            } | ({"trades__indptr"} if batch else set())
            if batch:
                assert z["trades__indptr"].tolist() == [
                    0,
                    0,
                    len(r.trades[1]),
                    len(r.trades[1]),
                ]
    restored = bt.Result.from_npz(path)
    assert restored.trades == r.trades
    assert all(
        isinstance(t, bt.TradesTable)
        for t in (restored.trades if batch else [restored.trades])
    )
    np.testing.assert_array_equal(restored.positions, r.positions)


def _action_case():
    p = np.full((6, 3), 10.0)
    close = p.copy()
    close[1:5, 1] = np.nan
    close[0, 1] = 40.0
    yes = np.ones_like(p, bool)
    s, d = np.ones_like(p), np.zeros_like(p)
    s[1, 1], d[2, 1], s[3, 1] = 2.0, 4.0, 2.0
    s[2, 0], d[2, 0], d[4, 0] = 2.0, 1.0, 0.5
    delist = np.zeros_like(yes)
    delist[4, 0] = True
    kw = dict(delist=delist, open=p, high=p, low=p)
    dense = bt.Market(p, close, yes, yes, split=s, cash_div=d, **kw)
    actions = bt.CorporateActions.from_dense(s, d)
    sparse = bt.Market(p, close, yes, yes, actions=actions, **kw)
    # Enter column 1 during a suspension of its close: the last valuation
    # must carry the intervening split, dividend and second split.
    plan = bt.Targets([0, 3], [0, 1, 3], [0, 0, 1], [10.0, 20.0, 5.0], kind="shares")
    return dense, sparse, plan


@pytest.mark.parametrize("drip", [False, True])
@pytest.mark.parametrize("rules", [False, True])
@pytest.mark.parametrize("fingerprint", ["sample", "full"])
def test_sparse_dense_actions(drip, rules, fingerprint):
    dense, sparse, plan = _action_case()
    cfg = bt.Config(
        initial_cash=1000,
        record_trades=True,
        reinvest_dividends=drip,
        rules=bt.Rules(fill_time="open", dividend_adjusts_cost=True) if rules else None,
    )
    for a, b in zip(
        sparse.actions.to_dense(), (dense.split, dense.cash_div), strict=True
    ):
        np.testing.assert_array_equal(a, b)
    for name in ("action_indptr", "action_cols", "action_split", "action_div"):
        np.testing.assert_array_equal(getattr(dense, name), getattr(sparse, name))
    r = bt.run(sparse, plan, ZERO, cfg)
    _assert_result_bitwise(r, bt.run(dense, plan, ZERO, cfg))
    assert (
        r.diagnostics["dividend"] and r.diagnostics["delist"] and r.diagnostics["split"]
    )
    assert r.dividend_gross[2] == 10
    assert r.positions[3, 1] == 5
    if not drip:
        assert r.equity[3] - r.cash[3] == 20 * 10 + 5 * 8
    assert_results_equal(r, reference.run(sparse, plan, ZERO, cfg))
    for m, other in [(dense, sparse), (sparse, dense)]:
        _assert_result_bitwise(r, _resume(m, plan, ZERO, cfg, other, fingerprint))
    _assert_result_bitwise(r, bt.run_batch(sparse, [plan], ZERO, cfg), k=0)
    assert "_array" not in vars(sparse.split) and "_array" not in vars(sparse.cash_div)


@pytest.mark.parametrize(
    "name,bad",
    [
        ("split", np.inf),
        ("split", 0.0),
        ("split", -1.0),
        ("cash_div", np.inf),
        ("cash_div", -1.0),
    ],
)
def test_sparse_validation(name, bad):
    p = np.ones((2, 3))
    yes = np.ones_like(p, bool)
    s, d = p.copy(), p * 0
    (s if name == "split" else d)[1, 2] = bad
    with pytest.raises(ValueError, match=name + ":"):
        bt.CorporateActions.from_dense(s, d)
    actions = bt.CorporateActions.from_dense(s, d, validate=False)
    with pytest.raises(ValueError, match=name + ":"):
        bt.Market(p, p, yes, yes, actions=actions)
    bt.Market(p, p, yes, yes, actions=actions, validate=False)


def test_action_structure_and_nan():
    p = np.ones((2, 3))
    yes = np.ones_like(p, bool)
    for days, cols in (
        ([0, 0], [2, 2]),
        ([0, 0], [2, 1]),
        ([1, 0], [0, 0]),
        ([2], [0]),
        ([0], [-1]),
        ([0], [3]),
    ):
        with pytest.raises(ValueError, match="actions"):
            bt.CorporateActions(
                days, cols, np.ones(len(days)), np.zeros(len(days)), p.shape
            )
    s, d = p.copy(), np.zeros_like(p)
    s[0, 1] = d[0, 2] = np.nan
    d[0, 1] = 0.5
    actions = bt.CorporateActions.from_dense(s, d)
    assert actions.days.tolist() == [0] and actions.cols.tolist() == [1]
    assert actions.split.tolist() == [1.0] and actions.cash_div.tolist() == [0.5]
    for arr in (actions.days, actions.cols, actions.split, actions.cash_div):
        assert not arr.flags.writeable
    with pytest.raises(ValueError, match="split:"):
        bt.CorporateActions.from_dense(s, d, nan_as_none=False)
    with pytest.raises(ValueError, match="split:"):
        bt.Market(p, p, yes, yes, split=s)
    for kw in ({"split": p}, {"cash_div": d}, {"split": p, "cash_div": d}):
        with pytest.raises(ValueError, match="actions"):
            bt.Market(p, p, yes, yes, actions=actions, **kw)
    with pytest.raises(ValueError, match="shape"):
        bt.Market(p, p, yes, yes, actions=replace(actions, shape=(3, 3)))


def test_panel_sidecar_publication_and_projection(make_store, tables, monkeypatch):
    store = make_store(tables)
    build(store, end="20260106")
    first = ad.open(store.data_root)
    assert first.has_corporate_actions()
    initial = first.panel(["split", "cash_dividend"])

    def check(panel):
        dense = market_inputs_from_fields(panel)
        sparse = bt.CorporateActions(*panel.corporate_actions(), shape=panel.shape)
        for x, y in zip(dense, sparse.to_dense(), strict=True):
            np.testing.assert_array_equal(x, y)

    check(initial)
    meta = build(store, incremental=True, keep=2)
    assert meta["reused_rows"] == 3
    data = ad.open(store.data_root)
    assert data.has_corporate_actions()
    with np.load(data._path / "corporate_actions.npz") as z:
        assert set(z.files) == {"days", "cols", "split", "cash_div", "shape"}
        for k in z.files:
            assert z[k].dtype == (
                np.float64 if k in ("split", "cash_div") else np.int64
            )
        assert tuple(z["shape"]) == tuple(meta["shape"])
    cols = ["000003.SZ", "000001.SZ"]
    for syms in (None, cols, cols[1:], []):
        panel = data.panel(["split", "cash_dividend"], start="20260105", symbols=syms)
        check(panel)
    sliced = data.panel(["close"], start="20260105", symbols=cols)
    days, cols_local, *_ = sliced.corporate_actions()
    assert list(zip(days, cols_local, strict=True)) == [(2, 0)]
    loaded = []
    real_load = np.load

    def watch(path, *args, **kwargs):
        if isinstance(path, (str, Path)):
            loaded.append(Path(path).name)
        return real_load(path, *args, **kwargs)

    monkeypatch.setattr(np, "load", watch)
    cold = ad.open(store.data_root)
    m = market_from_panel(cold, symbols=cols)
    assert not {"split.npy", "cash_dividend.npy"}.intersection(loaded)
    assert "corporate_actions.npz" in loaded
    assert m.market.actions is not None
    market_from_panel(cold, fields=["cash_dividend"])
    assert "cash_dividend.npy" in loaded and "split.npy" not in loaded
    (data._path / "corporate_actions.npz").unlink()
    old = ad.open(store.data_root)
    assert not old.has_corporate_actions()
    assert old.panel(["close"]).corporate_actions() is None
    loaded.clear()
    fallback = market_from_panel(old, symbols=cols)
    assert {"split.npy", "cash_dividend.npy"}.issubset(loaded)
    for name in ("days", "cols", "split", "cash_div"):
        np.testing.assert_array_equal(
            getattr(m.market.actions, name), getattr(fallback.market.actions, name)
        )


def market_inputs_from_fields(panel):
    return tuple(
        np.where(np.isnan(panel[k]), fill, panel[k])
        for k, fill in (("split", 1.0), ("cash_dividend", 0.0))
    )


def test_market_inputs_keys_and_nonfinite_values():
    p = np.full((3, 2), 10.0)
    yes = np.ones_like(p, bool)
    split, cash_div = np.ones_like(p), np.zeros_like(p)
    split[0, 0], cash_div[1, 0], split[2, 1] = np.nan, np.inf, -np.inf
    panel = dict(
        open=p,
        close=p,
        can_buy_open=yes,
        can_sell_open=yes,
        volume=p,
        split=split,
        cash_dividend=cash_div,
        delist=~yes,
    )
    dense = market_inputs(panel)
    sparse = market_inputs(panel, sparse_actions=True)
    common = {"exec_price", "close", "can_buy", "can_sell", "volume", "delist"}
    assert set(dense) == common | {"split", "cash_div"}
    assert set(sparse) == common | {"actions"}
    for name, arr in zip(
        ("split", "cash_div"), sparse["actions"].to_dense(), strict=True
    ):
        np.testing.assert_array_equal(dense[name], arr)
    assert (
        dense["split"][0, 0] == 1.0
        and np.isneginf(dense["split"][2, 1])
        and np.isposinf(dense["cash_div"][1, 0])
    )
    with pytest.raises(ValueError, match="split:"):
        bt.Market(**sparse)


def _account_case(account):
    rows = [[4, 0], [np.nan, np.nan], [0, 3], [0, 0]]
    price = np.full((4, 2), 16.0)
    if account == "crypto":
        return scenario(price, rows, costs=ZERO)
    mask = np.ones_like(price, bool)
    market = bt.Market(price, price, mask, mask, open=price, high=price, low=price)
    cfg = bt.Config(initial_cash=1024, min_qty=1, qty_step=1)
    if account == "futures":
        market = replace(
            market, futures=bt.Futures([False, True], [1, 2], 0.25, price, [4, 4])
        )
    elif account == "long-short":
        cfg = replace(cfg, margin=bt.MarginModel(allow_short=True))
        rows[2] = [0, -3]
    elif account == "rules":
        cfg = replace(cfg, rules=bt.Rules(fill_time="open", max_hold=1))
    return market, bt.Targets.from_dense(rows, kind="shares"), ZERO, cfg


@pytest.mark.parametrize(
    "account", ["spot", "long-short", "futures", "crypto", "rules"]
)
@pytest.mark.parametrize("record", [False, True])
@pytest.mark.parametrize("positions", [False, True, None])
def test_recording_matrix(account, record, positions):
    market, plan, costs, base = _account_case(account)
    cfg = replace(base, record_trades=record, record_positions=positions)
    single = bt.run(market, plan, costs, cfg)
    expected = bt.run(
        market, plan, costs, replace(cfg, record_trades=True, record_positions=True)
    )
    oracle = reference.run(market, plan, costs, cfg)
    enabled = record if positions is None else positions
    for result in (single, oracle):
        np.testing.assert_array_equal(result.nav, expected.nav)
        if enabled:
            assert result.positions.tobytes() == expected.positions.tobytes()
        else:
            assert result.positions is None
        if record:
            assert isinstance(result.trades, bt.TradesTable)
            assert result.trades == expected.trades and result.trades
        else:
            assert result.trades is None
    batch = bt.run_batch(market, [plan, plan], costs, cfg, threads=2)
    assert (batch.trades is not None) == record
    for i in range(2):
        _assert_result_bitwise(single, batch, i)
    sim = bt.Simulator(market, costs, cfg, kind=plan.kind)
    for i, row in enumerate(plan.to_dense(*market.shape)):
        if i == 2:
            sim = bt.Simulator.restore(
                sim.snapshot(), market, costs, cfg, kind=plan.kind
            )
        sim.step(row)
    _assert_result_bitwise(single, sim.result())


def test_lazy_trade_columns_and_slices():
    trades = [
        bt.Trade(i, 2 * i, 0.25 * i, 5.0, 0.1, 0.2, 0.3, 0.4, 0.5, reason)
        for i, reason in enumerate(bt.TradeReason)
    ]
    t = bt.TradesTable.from_trades(trades)
    assert len(t) == len(trades) and t and str(len(trades)) in repr(t)
    assert t == trades and tuple(trades) == t and list(t) == t.to_list() == trades
    assert t[-1] == trades[-1] and t[np.int64(1)] == trades[1]
    assert isinstance(t[-1].reason, bt.TradeReason)
    assert t != trades[:-1] and t != t[::-1] and t != object()
    for i in (len(t), -len(t) - 1):
        with pytest.raises(IndexError):
            t[i]
    assert t.to_dict().keys() == {f.name for f in fields(bt.Trade)}
    sliced = t[::-2]
    assert sliced == trades[::-2]
    for key, column in t.to_dict().items():
        assert getattr(t, key) is column
        assert column.dtype == (
            np.int64
            if key in ("day", "col")
            else np.uint8
            if key == "reason"
            else np.float64
        )
        np.testing.assert_array_equal(column, [getattr(row, key) for row in trades])
        assert column.flags.c_contiguous and not column.flags.writeable
        assert np.shares_memory(column, sliced.to_dict()[key])
        with pytest.raises(ValueError):
            column[0] = 0
    assert bt.TradesTable.empty() == [] and not t[:0]
    assert t == bt.TradesTable(**t.to_dict())


@pytest.mark.parametrize("batch", [False, True])
def test_column_archives_and_v1_json(batch):
    m, plan, cost, cfg = _account_case("rules")
    cfg = replace(cfg, record_trades=True, record_positions=False)
    empty = bt.Targets([], [0], [], [])
    r = (
        bt.run_batch(m, [empty, plan, empty], cost, cfg)
        if batch
        else bt.run(m, plan, cost, cfg)
    )
    current = io.BytesIO()
    r.to_npz(current)
    current.seek(0)
    restored = bt.Result.from_npz(current)
    assert restored.trades == r.trades and restored.positions is None
    current.seek(0)
    with np.load(current, allow_pickle=False) as archive:
        assert archive["format_version"] == 2
        assert "trades" not in json.loads(archive["metadata"].item())
        assert (
            archive["trades__qty"].ndim == 1
            and archive["trades__reason"].dtype == np.uint8
        )
        if batch:
            n = len(r.trades[1])
            np.testing.assert_array_equal(archive["trades__indptr"], [0, 0, n, n])
        legacy = {
            key: archive[key] for key in archive.files if not key.startswith("trades__")
        }
    meta = json.loads(legacy["metadata"].item())
    meta["trades"] = (
        [[asdict(row) for row in table] for table in r.trades]
        if batch
        else [asdict(row) for row in r.trades]
    )
    old = io.BytesIO()
    legacy.update(metadata=np.array(json.dumps(meta)), format_version=np.array(1))
    np.savez(old, **legacy)
    old.seek(0)
    old_result = bt.Result.from_npz(old)
    assert old_result.trades == r.trades
    for table in old_result.trades if batch else [old_result.trades]:
        assert isinstance(table, bt.TradesTable)


def test_frozen_config_digest_and_strict_flag():
    assert (
        _obj_digest(bt.Config())
        == "be6a6d4dbeef15fd54f6a40b2df78ef23ef5d9dd708c0dbb225212a84d14e269"
    )
    assert (
        len({_obj_digest(bt.Config(record_positions=p)) for p in (None, False, True)})
        == 3
    )
    for bad in (0, 1, "", "false", []):
        with pytest.raises(ValueError, match="record_positions"):
            bt.Config(record_positions=bad)


@pytest.mark.parametrize("fingerprint", ["sample", "full"])
def test_sparse_accounting_and_interchangeable_snapshots(fingerprint):
    # Column 1 is first bought after two corporate actions in a close gap.
    # On the last day a dividend, split and delisting coincide for column 0.
    p = np.full((6, 2), 8.0)
    close = p.copy()
    close[1:5, 1] = np.nan
    split, div = np.ones_like(p), np.zeros_like(p)
    split[2, 1], div[1, 1], div[2, 0] = 2, 2, 1
    split[5, 0], div[5, 0] = 2, 1
    dead = np.zeros_like(p, bool)
    dead[5, 0] = True
    mask = np.ones_like(dead)
    dense = bt.Market(
        p,
        close,
        mask,
        mask,
        split=split,
        cash_div=div,
        delist=dead,
        open=p,
        high=p,
        low=p,
    )
    actions = bt.CorporateActions.from_dense(split, div)
    sparse = replace(dense, split=None, cash_div=None, actions=actions)
    for a in (actions.days, actions.cols, actions.split, actions.cash_div):
        assert a.ndim == 1 and not a.flags.writeable
    cfg = bt.Config(
        initial_cash=128,
        min_qty=0,
        qty_step=0,
        record_trades=True,
        reinvest_dividends=True,
        rules=bt.Rules(fill_time="open", stop_loss=0.875, dividend_adjusts_cost=True),
    )
    plan = bt.Targets([0, 3], [0, 1, 3], [0, 0, 1], [4.0, 4.0, 2.0], kind="shares")
    dense_r = bt.run(dense, plan, ZERO, cfg)
    assert dense_r.dividend_gross[2] == 4 and dense_r.positions[2, 0] == 4.5
    assert dense_r.delist_events and dense_r.long_value[3] == 4 * 8 + 2 * 3
    _assert_result_bitwise(dense_r, bt.run(sparse, plan, ZERO, cfg))
    _assert_result_bitwise(
        reference.run(dense, plan, ZERO, cfg), reference.run(sparse, plan, ZERO, cfg)
    )
    _assert_result_bitwise(dense_r, bt.run_batch(sparse, [plan], ZERO, cfg), 0)
    sims = [
        bt.Simulator(m, ZERO, cfg, kind="shares", fingerprint=fingerprint)
        for m in (dense, sparse)
    ]
    for i, row in enumerate(plan.to_dense(*p.shape)):
        if i == 3:
            assert sims[0].snapshot() == sims[1].snapshot()
            sims = [
                bt.Simulator.restore(
                    sim.snapshot(), m, ZERO, cfg, kind="shares", fingerprint=fingerprint
                )
                for sim, m in zip(sims, (sparse, dense), strict=True)
            ]
        for sim in sims:
            sim.step(row)
    for sim in sims:
        _assert_result_bitwise(dense_r, sim.result())


@pytest.mark.parametrize(
    "split,div,field",
    [
        (np.inf, 0, "split"),
        (0, 0, "split"),
        (-1, 0, "split"),
        (1, -1, "cash_div"),
        (1, np.inf, "cash_div"),
    ],
)
def test_sparse_invalid_values_survive_extraction(split, div, field):
    s, d = np.array([[split]], float), np.array([[div]], float)
    a = bt.CorporateActions.from_dense(s, d, validate=False)
    assert len(a.days) == 1
    market = (np.ones((1, 1)),) * 2 + (np.ones((1, 1), bool),) * 2
    with pytest.raises(ValueError, match=field + ":"):
        bt.Market(*market, actions=a)
    with pytest.raises(ValueError, match=field + ":"):
        bt.CorporateActions.from_dense(s, d)


def test_sparse_structural_checks_and_nan_policy():
    p = np.ones((2, 2))
    inputs = (p, p, p > 0, p > 0)
    missing = np.full_like(p, np.nan)
    a = bt.CorporateActions.from_dense(missing, missing)
    assert len(a.days) == 0
    with pytest.raises(ValueError, match="split:"):
        bt.Market(*inputs, split=missing)
    with pytest.raises(ValueError, match="split:"):
        bt.CorporateActions.from_dense(missing, missing, nan_as_none=False)
    with pytest.raises(ValueError, match="actions"):
        bt.Market(*inputs, split=p, actions=a)
    with pytest.raises(ValueError, match="shape"):
        bt.Market(*inputs, actions=replace(a, shape=(1, 2)))
    for days, cols in (
        ([1, 0], [0, 0]),
        ([1, 1], [0, 0]),
        ([0, 0], [1, 0]),
        ([0, 0], [0, 2]),
        ([-1, 0], [0, 1]),
    ):
        with pytest.raises(ValueError, match="actions"):
            bt.CorporateActions(days, cols, [2, 2], [0, 0], p.shape)


def test_sidecar_generation_projection_and_cold_reads(tables, make_store, monkeypatch):
    # Two same-day actions exercise sorting after a non-monotone projection.
    tables["adj_factor"] = tables["adj_factor"].with_columns(
        pl.when(
            (pl.col("trade_date") == "20260105")
            & pl.col("ts_code").is_in(["000001.SZ", "000003.SZ"])
        )
        .then(pl.lit(2.0))
        .otherwise(pl.col("adj_factor"))
        .alias("adj_factor")
    )
    store = make_store(tables)
    first = build(store, end="20260106")
    old = ad.open(store.data_root).panel(["close"])
    assert first["reused_rows"] == 0
    meta = build(store, incremental=True)
    assert meta["reused_rows"] > 0
    data = ad.open(store.data_root)
    assert data.has_corporate_actions()
    panel = data.panel(["split", "cash_dividend"])
    s = np.where(np.isnan(panel["split"]), 1.0, panel["split"])
    d = np.where(np.isnan(panel["cash_dividend"]), 0.0, panel["cash_dividend"])
    with np.load(data._path / "corporate_actions.npz", allow_pickle=False) as archive:
        row, col = np.nonzero((s != 1) | (d != 0))
        np.testing.assert_array_equal(archive["shape"], s.shape)
        for name, expected in (
            ("days", row),
            ("cols", col),
            ("split", s[row, col]),
            ("cash_div", d[row, col]),
        ):
            assert archive[name].dtype == expected.dtype
            np.testing.assert_array_equal(archive[name], expected)
    old_actions = bt.CorporateActions(*old.corporate_actions(), shape=old.shape)
    np.testing.assert_array_equal(old_actions.to_dense()[0], s[: len(old.dates)])
    names = ["000003.SZ", "000001.SZ"]
    kwargs = dict(start="20260105", symbols=names)
    orig = np.load
    opened = []

    def track(path, *args, **kwargs):
        opened.append(Path(path).name)
        return orig(path, *args, **kwargs)

    monkeypatch.setattr(np, "load", track)
    ready = market_from_panel(ad.open(store.data_root), **kwargs)
    assert {"split.npy", "cash_dividend.npy"}.isdisjoint(opened)
    sub = ready.market.actions
    assert list(zip(sub.days[:2], sub.cols[:2], strict=True)) == [(0, 0), (0, 1)]
    sp, dv = sub.to_dense()
    np.testing.assert_array_equal(sp, s[1:, [2, 0]])
    np.testing.assert_array_equal(dv, d[1:, [2, 0]])
    requested = market_from_panel(data, fields=["split"], **kwargs)
    assert "split.npy" in opened and "cash_dividend.npy" not in opened
    np.testing.assert_array_equal(requested.panel["split"], panel["split"][1:, [2, 0]])
    (data._path / "corporate_actions.npz").unlink()
    legacy = ad.open(store.data_root)
    assert not legacy.has_corporate_actions()
    assert legacy.panel(["close"]).corporate_actions() is None
    opened.clear()
    fallback = market_from_panel(legacy, **kwargs)
    assert {"split.npy", "cash_dividend.npy"}.issubset(opened)
    for actual, expected in zip(
        fallback.market.actions.to_dense(), (sp, dv), strict=True
    ):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("present", ["split", "cash_div", "both", "neither"])
@pytest.mark.parametrize("fingerprint", ["full", "sample"])
def test_sparse_restore_from_legacy_dense_header(present, fingerprint, monkeypatch):
    from panelbt.step import _market_digest

    # Old headers distinguished a missing panel from an explicitly neutral one.
    # Exercise a full hash with multiple chunks and a strided sample.
    p = np.ones((176, 800))
    mask = np.ones_like(p, bool)
    split, div = p.copy(), np.zeros_like(p)
    if present in ("split", "both"):
        split[1, 1] = 2
    if present in ("cash_div", "both"):
        div[-1, 10] = 0.25
    dense = bt.Market(
        p,
        p,
        mask,
        mask,
        split=split if present in ("split", "both") else None,
        cash_div=div if present in ("cash_div", "both") else None,
    )
    sim = bt.Simulator(dense, fingerprint=fingerprint)
    sim.step()
    digest = _market_digest(sim._legacy_panels, p.shape[1], fingerprint == "full")
    legacy = bytes(sim._core.snapshot(digest))
    actions = bt.CorporateActions.from_dense(split, div)
    sparse = bt.Market(p, p, mask, mask, actions=actions)

    def no_dense(*args):
        pytest.fail("restoring a sparse market materialized the dense action panel")

    monkeypatch.setattr(bt.CorporateActions, "_dense_column", no_dense)
    resumed = bt.Simulator.restore(legacy, sparse, fingerprint=fingerprint)
    dense_resume = bt.Simulator.restore(legacy, dense, fingerprint=fingerprint)
    assert bytes(resumed._core.snapshot(digest)) == legacy
    assert resumed.day == 1 and resumed.snapshot() == dense_resume.snapshot() == legacy
    assert resumed.step() == dense_resume.step()


def test_explicit_neutral_sparse_entry_has_same_snapshot():
    p = np.ones((2, 2))
    mask = p > 0
    delist = np.array([[False, False], [True, False]])
    dense = bt.Market(p, p, mask, mask, delist=delist)
    sparse = replace(
        dense,
        actions=bt.CorporateActions([0, 1], [1, 0], [1.0, 1.0], [-0.0, -0.0], p.shape),
    )
    assert bt.Simulator(dense).snapshot() == bt.Simulator(sparse).snapshot()


@pytest.mark.parametrize("fingerprint", ["full", "sample"])
@pytest.mark.parametrize("include", ["split", "cash_div", "both"])
def test_legacy_dense_snapshot_restores_against_sparse(fingerprint, include):
    from panelbt.step import _market_digest

    price = np.full((7, 3), 8.0)
    split, div = np.ones_like(price), np.zeros_like(price)
    args = (price, price, price > 0, price > 0)
    old_fields = {}
    if include in ("split", "both"):
        split[3, 1] = 2.0
        old_fields["split"] = split
    if include in ("cash_div", "both"):
        div[4, 0] = 1.0
        old_fields["cash_div"] = div
    dense = bt.Market(*args, **old_fields)
    sparse = bt.Market(*args, actions=bt.CorporateActions.from_dense(split, div))
    cfg = bt.Config(record_trades=True)
    before = bt.Simulator(dense, ZERO, cfg, fingerprint=fingerprint)
    before.step(([0, 1], [0.25, 0.5]))
    # Recreate the exact pre-P040 Python header over the original dense panels.
    digest = _market_digest(
        before._legacy_panels, price.shape[1], fingerprint == "full"
    )
    old = bytes(before._core.snapshot(digest))
    restored = bt.Simulator.restore(old, sparse, ZERO, cfg, fingerprint=fingerprint)
    assert bytes(restored._core.snapshot(digest)) == old
    assert restored.snapshot() == old
    assert (
        restored.snapshot()
        == bt.Simulator.restore(
            old, dense, ZERO, cfg, fingerprint=fingerprint
        ).snapshot()
    )
    while before.day < before.n_days:
        before.step()
        restored.step()
    _assert_result_bitwise(before.result(), restored.result())
    assert "_array" not in vars(sparse.split) and "_array" not in vars(sparse.cash_div)
