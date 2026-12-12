"""Portfolio policy contract, native entry points and independent scalar replay."""

import hashlib
from dataclasses import replace

import numpy as np
import panelbt as bt
import pytest
from panelbt.models import PORTFOLIO_COUNTERS
from panelbt.reference_portfolio_rules import run as reference

from .test_step import assert_bitwise

ZERO = bt.Costs(
    commission_rate=0, commission_min=0, slippage=0, fee_rate_buy=0, fee_rate_sell=0
)
TIERS = ((0.025, 0.75), (0.06, 0.4), (0.15, 0.0))
P = bt.PortfolioRules


@pytest.mark.parametrize(
    "kwargs",
    [
        {"drawdown_tiers": x}
        for x in [
            None,
            (1,),
            ((0.2,),),
            ((0, 0.5),),
            ((1, 0.5),),
            ((0.2, -1),),
            ((0.2, 1.1),),
            ((0.1, 0.2), (0.2, 0.3)),
            ((0.2, 0.5), (0.2, 0.1)),
            ((0.2, 0.5), (0.1, 0.1)),
            ((np.nan, 0.5),),
            ((0.1, np.inf),),
            (("0.2", 0.5),),
        ]
    ]
    + [
        dict(drawdown_recover=0),
        dict(drawdown_tiers=TIERS, drawdown_recover=0.025),
        dict(drawdown_tiers=TIERS, drawdown_recover=-0.1),
        dict(drawdown_tiers=TIERS, drawdown_recover=np.nan),
        dict(de_risk_on_trigger=1),
        dict(vol_rebalance_only="false"),
        dict(portfolio_stop=0),
        dict(portfolio_stop=1),
        dict(portfolio_stop=np.nan),
        dict(portfolio_cooldown=-1),
        dict(portfolio_stop=0.2, portfolio_cooldown=-2),
        dict(portfolio_stop=0.2, portfolio_cooldown=1.5),
        dict(portfolio_cooldown=False),
        dict(vol_target=0),
        dict(vol_target=np.inf),
        dict(vol_window=True),
        dict(vol_window=1),
        dict(vol_window=2.0),
        dict(vol_ewma_halflife=0),
        dict(vol_ewma_halflife=np.nan),
        dict(vol_periods_per_year=-1),
        dict(vol_periods_per_year=np.inf),
        dict(vol_min_scale=-0.1),
        dict(vol_max_scale=np.nan),
        dict(vol_max_scale=np.inf),
        dict(vol_min_scale=1.5, vol_max_scale=1),
    ],
)
def test_invalid(kwargs):
    with pytest.raises(ValueError):
        P(**kwargs)


def make_market(prices, **kwargs):
    p = np.array(prices, float).reshape(-1, 1)
    return bt.Market(p, p, p > 0, p > 0, **kwargs)


def settings(**rules):
    return bt.Config(
        initial_cash=1000,
        min_qty=0,
        qty_step=0,
        record_trades=True,
        portfolio_rules=P(**rules),
    )


@pytest.mark.parametrize("kind", ["shares", "delta_shares", "delta_cash"])
def test_incompatible(kind):
    m = make_market([10, 9])
    t = bt.Targets.from_dense([[1]], kind=kind)
    for fn, plan in ((bt.run, t), (bt.run_batch, [t]), (bt.run_batch_summary, [t])):
        with pytest.raises(ValueError, match="weight"):
            fn(m, plan, config=settings())
    with pytest.raises(ValueError, match="weight"):
        bt.Simulator(m, config=settings(), kind=kind)
    with pytest.raises(ValueError, match="futures"):
        f = bt.Futures([True], [1], 0.1, m.close, [2])
        bt.Simulator(replace(m, futures=f), config=settings())
    with pytest.raises(ValueError, match="portfolio_rules"):
        bt.Config(portfolio_rules={})


def test_none_digest_and_active_config():
    from ashare.factor.mining.search import _obj_digest

    original = bt.Config(portfolio_rules=None)
    assert (
        _obj_digest(original)
        == "be6a6d4dbeef15fd54f6a40b2df78ef23ef5d9dd708c0dbb225212a84d14e269"
    )
    active = replace(original, portfolio_rules=P(portfolio_stop=0.2))
    assert replace(active, record_trades=True).portfolio_rules == active.portfolio_rules
    assert replace(active, portfolio_rules=None) == original
    assert (
        len(
            {
                _obj_digest(c)
                for c in (original, active, replace(active, portfolio_rules=P()))
            }
        )
        == 3
    )
    assert set(bt.TradeReason.__members__.values()) == {
        bt.TradeReason(i) for i in range(8)
    }


def case(seed, rules, exits=False):
    rng = np.random.default_rng(seed)
    t, n = 87, 6
    p = 20 * np.exp(rng.normal(0, 0.055, (t, n)).cumsum(axis=0))
    close = p * rng.uniform(0.94, 1.06, p.shape)
    m = bt.Market(
        p,
        close,
        rng.random(p.shape) > 0.09,
        rng.random(p.shape) > 0.08,
        open=p,
        high=np.maximum(p, close) * 1.02,
        low=np.minimum(p, close) * 0.98,
        volume=rng.uniform(100, 900, p.shape),
    )
    w = rng.uniform(0, 0.22, (t, n))
    if seed % 2:
        w[:, 0] *= -1
    w /= np.maximum(1, np.abs(w).sum(axis=1, keepdims=True))
    w[1::3, :] = np.nan
    w[2::3, :] = np.nan
    limits = np.where(rng.random(p.shape) < 0.08, p, np.nan) if exits else None
    targets = bt.Targets.from_dense(w, limits=limits)
    cfg = bt.Config(
        initial_cash=50000,
        record_trades=True,
        max_participation=0.3,
        margin=bt.MarginModel(allow_short=bool(seed % 2)),
        min_qty=1,
        qty_step=1,
        portfolio_rules=rules,
        cash_flow=np.where(np.arange(t) % 13 == 0, 100.0, 0.0),
        rules=bt.Rules(
            fill_time="open" if seed % 2 else "close",
            stop_loss=0.09,
            max_hold=8,
            limit_valid="until_next",
        )
        if exits
        else None,
    )
    return m, targets, bt.Costs(), cfg


CASES = (
    [
        P(drawdown_tiers=TIERS, drawdown_recover=recover, de_risk_on_trigger=auto)
        for recover in (None, 0.01)
        for auto in (True, False)
    ]
    + [P(portfolio_stop=0.035, portfolio_cooldown=k) for k in (0, 5, -1)]
    + [
        P(
            vol_target=0.25,
            vol_window=5,
            vol_ewma_halflife=half,
            vol_min_scale=0.3,
            vol_max_scale=1.2,
            vol_rebalance_only=only,
        )
        for half in (None, 3.5)
        for only in (True, False)
    ]
    + [
        P(
            drawdown_tiers=TIERS,
            portfolio_stop=0.05,
            portfolio_cooldown=3,
            vol_target=0.24,
            vol_window=3,
            vol_ewma_halflife=half,
            vol_rebalance_only=False,
        )
        for half in (None, 2.0)
    ]
)


@pytest.mark.parametrize("rules", CASES)
def test_random_bitwise_parity(rules):
    for seed in range(6):
        m, t, c, cfg = case(
            seed, rules, bool(rules.portfolio_stop and rules.vol_target)
        )
        args = m, t, c, cfg
        actual = bt.run(*args)
        assert_bitwise(actual, reference(*args))
        batch = bt.run_batch(m, [t, t], c, cfg, threads=1 if seed % 2 else 2)
        summary = bt.run_batch_summary(m, [t, t], c, cfg, threads=1 if seed % 2 else 2)
        for i in range(2):
            assert_bitwise(batch[i], actual)
            for key in ("nav", "unit_nav", "cash", "equity"):
                assert (
                    getattr(summary, "final_" + key)[i].tobytes()
                    == getattr(actual, key)[-1].tobytes()
                )
            assert {
                key: v[i] for key, v in summary.diagnostics.items()
            } == actual.diagnostics
        sim = bt.Simulator(m, c, cfg)
        for day in range(m.shape[0]):
            if day in (0, 2, 19, 38, 69):
                blob = sim.snapshot()
                assert blob.startswith(b"PBTSTEP5")
                sim = bt.Simulator.restore(blob, m, c, cfg)
                assert blob == sim.snapshot()
            if day % 3 == 0:
                sl = slice(*t.indptr[day // 3 : day // 3 + 2])
                sim.step(
                    (
                        t.cols[sl],
                        t.weights[sl],
                        None if t.limits is None else t.limits[sl],
                    )
                )
            else:
                sim.step()
        assert_bitwise(sim.result(), actual)


@pytest.mark.parametrize("cooldown", [0, 2, -1])
def test_stop_resets_peak_and_blocks_trigger_row(cooldown):
    m = make_market([10, 8, 8, 8, 8, 8, 7, 7])
    w = np.ones((8, 1))
    if cooldown == -1:
        w[3:5] = np.nan
    r = bt.run(
        m,
        bt.Targets.from_dense(w),
        ZERO,
        settings(portfolio_stop=0.1, portfolio_cooldown=cooldown),
    )
    assert r.diagnostics["portfolio_stop_triggers"] == 2
    assert list(r.trades.reason) == [0, 7, 0, 7]
    assert list(r.trades.day) == [0, 2, 3 if cooldown == 0 else 5, 7]


def test_exact_tiers_recovery_and_causality():
    m = make_market([10, 8, 8, 9, 9, 12, 12])
    t = bt.Targets.from_dense([[1], [np.nan], [np.nan], [np.nan], [1], [np.nan], [1]])
    cfg = settings(drawdown_tiers=((0.1, 0.5),), drawdown_recover=0.02)
    result = bt.run(m, t, ZERO, cfg)
    assert result.trades[1].reason is bt.TradeReason.PORTFOLIO_DRAWDOWN
    assert result.trades[1].qty == -50
    assert result.positions[4, 0] == 0.5 * 850 / 9
    assert result.positions[6, 0] > result.positions[4, 0]
    for day in range(7):
        price, close = m.exec_price.copy(), m.close.copy()
        price[day + 1 :] *= 2
        close[day:] *= 3
        other = bt.run(replace(m, exec_price=price, close=close), t, ZERO, cfg)
        assert (
            result.trades[: np.count_nonzero(result.trades.day <= day)]
            == other.trades[: np.count_nonzero(other.trades.day <= day)]
        )
        assert (
            result.positions[: day + 1].tobytes()
            == other.positions[: day + 1].tobytes()
        )


def test_rolling_and_ewma_hand_example():
    m = make_market([10, 5, 5])
    t = bt.Targets.from_dense([[1], [1], [1]])
    for half, annual in [(None, float(np.sqrt(0.125))), (1, 0.25)]:
        r = bt.run(
            m,
            t,
            ZERO,
            settings(
                vol_target=0.1,
                vol_periods_per_year=1,
                vol_window=2,
                vol_ewma_halflife=half,
            ),
        )
        assert r.positions[1, 0] == 100
        assert r.positions[2, 0] == (0.1 / annual) * 500 / 5
        assert r.diagnostics["portfolio_vol_scales"] == 1


@pytest.mark.parametrize(
    "name,value",
    [
        ("drawdown_tiers", TIERS),
        ("de_risk_on_trigger", False),
        ("portfolio_stop", 0.08),
        ("portfolio_cooldown", 5),
        ("vol_target", 0.5),
        ("vol_window", 4),
        ("vol_ewma_halflife", 5),
        ("vol_periods_per_year", 100.0),
        ("vol_min_scale", 0.2),
        ("vol_max_scale", 2.0),
        ("vol_rebalance_only", False),
    ],
)
def test_snapshot_rejects_change(name, value):
    cfg = settings(portfolio_stop=0.2)
    m = make_market([10, 9])
    sim = bt.Simulator(m, config=cfg)
    sim.step([0.2])
    blob = sim.snapshot()
    other = replace(cfg, portfolio_rules=replace(cfg.portfolio_rules, **{name: value}))
    for c in (other, bt.Config()):
        with pytest.raises(ValueError, match="settings"):
            bt.Simulator.restore(blob, m, config=c)
    with pytest.raises(ValueError, match="checksum"):
        bt.Simulator.restore(blob[:-1], m, config=cfg)


@pytest.mark.parametrize("wallet", [False, True])
def test_legacy_bytes(wallet):
    # SHA-256 of the unmodified release extension, for both native layouts.
    m = make_market([10, 9, 11])
    if wallet:
        p = m.close
        f = bt.Futures(
            [True],
            [1.0],
            0.1,
            p,
            [3],
            maint_rate=0.05,
            liquidation=bt.Liquidation(p, p, p, 0, 1e7),
            exec_at_open=True,
        )
        m = replace(m, futures=f)
    cfg = bt.Config(record_trades=True, portfolio_rules=None)
    sim = bt.Simulator(m, config=cfg)
    sim.step([0.5])
    blob = sim.snapshot()
    assert blob.startswith(b"PBTSTEP4" if wallet else b"PBTSTEP3")
    expected = (
        "c7f5bf481727947b1b932ce38d96f89be3a6b41b506d0782baa0220d127ba2a1"
        if wallet
        else "7939858f95564e4a2d99f2dc73af8ebbca2a9acc93383b448eacac1c7e47ae0e"
    )
    assert hashlib.sha256(blob).hexdigest() == expected
    sim = bt.Simulator.restore(blob, m, config=cfg)
    sim.step()
    sim.step()
    assert not set(PORTFOLIO_COUNTERS).intersection(sim.result().diagnostics)


def test_carried_stop_fill_does_not_reset_peak_again():
    # A blocked exit carried past the end of cooldown must not move the reset.
    m = make_market([10, 8, 8, 7, 7])
    sell = m.can_sell.copy()
    sell[2] = False
    m = replace(m, can_sell=sell)
    t = bt.Targets.from_dense([[1], [np.nan], [np.nan], [np.nan], [1]])
    result = bt.run(m, t, ZERO, settings(portfolio_stop=0.1))
    assert result.diagnostics["portfolio_stop_triggers"] == 2
    assert list(result.trades.day) == [0, 3]
    assert list(result.trades.reason) == [0, 7]


def test_inactive_policy_identity_and_sparse_recording():
    m, t, c, cfg = case(1, P(), True)
    cfg = replace(cfg, record_positions="sparse")
    other = replace(cfg, portfolio_rules=None)
    ordinary = bt.run(m, t, c, other)
    active = bt.run(m, t, c, cfg)
    assert not set(PORTFOLIO_COUNTERS).intersection(ordinary.diagnostics)
    for name in PORTFOLIO_COUNTERS:
        assert active.diagnostics.pop(name) == 0
    assert active.positions.shape == ordinary.positions.shape
    for key in ("indptr", "cols", "shares"):
        a, b = getattr(active.positions, key), getattr(ordinary.positions, key)
        assert a.dtype == b.dtype and a.shape == b.shape
        assert a.tobytes() == b.tobytes()
    active.positions = active.positions.todense()
    ordinary.positions = ordinary.positions.todense()
    assert_bitwise(active, ordinary)
    assert (
        bt.Simulator(m, c, other).snapshot()
        == bt.Simulator(m, c, replace(other, portfolio_rules=None)).snapshot()
    )


def test_snapshot_hysteresis_and_signed_reduction():
    m = make_market([10, 12, 12, 10, 10, 10])
    t = bt.Targets.from_dense([[-0.5], [np.nan], [np.nan], [np.nan], [-0.5], [0]])
    cfg = replace(
        settings(drawdown_tiers=((0.09, 0.5),), drawdown_recover=0.01),
        margin=bt.MarginModel(allow_short=True),
    )
    r = bt.run(m, t, ZERO, cfg)
    assert list(r.trades.reason) == [0, 6, 0, 0]
    assert r.positions[2, 0] == -25
    assert r.positions[4, 0] == -0.25 * 950 / 10
    sim = bt.Simulator(m, ZERO, cfg)
    sim.step([-0.5])
    sim.step()
    blob = sim.snapshot()
    with pytest.raises(ValueError, match="settings"):
        bt.Simulator.restore(
            blob,
            m,
            ZERO,
            replace(
                cfg, portfolio_rules=replace(cfg.portfolio_rules, drawdown_recover=None)
            ),
        )
    sim = bt.Simulator.restore(blob, m, ZERO, cfg)
    dense = t.to_dense(6, 1)
    assert_bitwise(sim.run(lambda d, state: dense[d]), r)


def test_step2_reader_with_legacy_counter_width():
    # Version 2 predates the 19 crypto counters. This spot snapshot has no
    # trade/position recording or delisting events, so their slots are empty.
    import zlib

    m = make_market([10, 11, 12])
    sim = bt.Simulator(m)
    sim.step([0.5])
    current = sim.snapshot()
    offset = 8
    for _ in range(2):
        length = int.from_bytes(current[offset : offset + 8], "little")
        offset += (length + 1) * 8
    assert current[offset : offset + 10] == bytes(10)
    offset += 10
    body = b"PBTSTEP2" + current[8 : offset + 39 * 8] + current[offset + 58 * 8 : -4]
    legacy = body + zlib.crc32(body).to_bytes(4, "little")
    resumed = bt.Simulator.restore(legacy, m)
    assert resumed.snapshot() == current
    assert_bitwise(resumed.run(lambda *_: None), sim.run(lambda *_: None))
