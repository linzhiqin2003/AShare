"""BTC 5 分钟涨跌预测研究工具包（ashare.factor.prediction）测试。"""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest

from ashare.backtest.crypto import crypto_minute_market
from ashare.data.crypto.timeutil import millis
from ashare.factor.prediction import (
    assert_causal,
    balanced_accuracy,
    brier_score,
    check_causal,
    direction_labels,
    evaluate_predictions,
    forward_returns,
    funding_rates_from_market,
    hit_rate,
    information_coefficient,
    log_loss,
    newey_west_tstat,
    non_overlapping_tstat,
    positions_to_targets,
    purged_kfold,
    purged_walk_forward,
    roc_auc,
    signal_to_positions,
    sweep_thresholds,
)
from ashare.factor.prediction.backtest import _state_machine_1d

START = millis("2025-03-01T00:00:00")
FIVE_MIN = 300_000


def _synthetic_5m_market(n_bars: int = 576, *, kind: str = "usdm", seed: int = 1234):
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0, 0.0018, size=n_bars)
    close = 80_000.0 * np.exp(np.cumsum(rets))
    open_p = np.concatenate([[80_000.0], close[:-1]])
    high = np.maximum(open_p, close) * 1.0008
    low = np.minimum(open_p, close) * 0.9992
    times = np.arange(START, START + n_bars * FIVE_MIN, FIVE_MIN, dtype=np.int64)
    df = pl.DataFrame(
        dict(
            time=times,
            open=open_p,
            high=high,
            low=low,
            close=close,
            volume=np.full(n_bars, 25.0),
            quote_volume=25.0 * close,
            taker_buy_volume=np.full(n_bars, 13.0),
            taker_buy_quote_volume=13.0 * close,
            complete=np.ones(n_bars, dtype=bool),
        )
    )
    return crypto_minute_market(
        ["BTCUSDT"],
        int(times[0]),
        int(times[-1] + FIVE_MIN),
        kind=kind,
        interval="5m",
        frames={"BTCUSDT": {"klines": df, "mark": df}},
        funding_rates=0.0001 if kind == "usdm" else None,
        fee_rate=0.0002,
    )


def test_forward_returns_zero_lookahead_and_funding() -> None:
    open_p = np.array([100.0, 102.0, 104.0, 100.0, 110.0, 121.0])
    close_p = np.array([101.0, 103.0, 101.0, 108.0, 120.0, 125.0])
    fr = np.array([0.001, 0.002, 0.003, 0.004, 0.005, 0.006])

    # execution="open", horizon=1: at t=0 enter open[1]=102, exit open[2]=104, pay funding[1]=0.002
    r_open = forward_returns(
        open_p, close_p, horizon=1, execution="open", funding_rate=fr
    )
    assert r_open[0] == pytest.approx(104.0 / 102.0 - 1.0 - 0.002)
    assert r_open[3] == pytest.approx(121.0 / 110.0 - 1.0 - 0.005)
    assert np.isnan(r_open[4]) and np.isnan(r_open[5])

    # horizon=2: at t=0 enter open[1]=102, exit open[3]=100, pay funding[1] + funding[2]
    r_h2 = forward_returns(
        open_p, close_p, horizon=2, execution="open", funding_rate=fr
    )
    assert r_h2[0] == pytest.approx(100.0 / 102.0 - 1.0 - (0.002 + 0.003))
    assert np.all(np.isnan(r_h2[3:]))

    # execution="close", horizon=2: at t=0 close[2]/close[0] - 1
    r_close = forward_returns(open_p, close_p, horizon=2, execution="close")
    assert r_close[0] == pytest.approx(101.0 / 101.0 - 1.0)
    assert np.all(np.isnan(r_close[4:]))

    # direction_labels with deadzone & drop_zero
    lbl0 = direction_labels(np.array([0.002, 0.0, -0.002, np.nan]))
    assert lbl0[0] == 1.0 and np.isnan(lbl0[1]) and lbl0[2] == 0.0 and np.isnan(lbl0[3])
    lbl_dz = direction_labels(
        np.array([0.002, 0.0005, -0.0005, -0.002]), deadzone=0.001
    )
    assert (
        lbl_dz[0] == 1.0
        and np.isnan(lbl_dz[1])
        and np.isnan(lbl_dz[2])
        and lbl_dz[3] == 0.0
    )

    # funding_rates_from_market extracts exact 8h rate on 07:55/15:55/23:55 bars.
    mkt = _synthetic_5m_market(n_bars=288, kind="usdm")
    fmat = funding_rates_from_market(mkt)
    assert np.flatnonzero(fmat[:, 0] != 0.0).tolist() == [95, 191, 287]
    np.testing.assert_allclose(fmat[[95, 191, 287], 0], 0.0001, rtol=1e-12)


def test_purged_walk_forward_and_purged_kfold_zero_overlap() -> None:
    horizon = 6
    embargo = 3
    wf_roll = purged_walk_forward(
        1000,
        train_size=200,
        test_size=100,
        horizon=horizon,
        embargo=embargo,
        expanding=False,
    )
    assert len(wf_roll) > 0
    for tr, te in wf_roll:
        assert len(tr) == 200
        # Strict purge + embargo separation before test_start
        assert int(te[0]) - int(tr[-1]) - 1 == horizon + embargo
        # Train sample t's open-to-open label ends at open[t + 1 + horizon] <= open[te[0]]
        assert int(tr[-1]) + 1 + horizon <= int(te[0])

    wf_exp = purged_walk_forward(
        1000, train_size=200, test_size=100, horizon=horizon, expanding=True
    )
    assert wf_exp[0].train_idx[0] == 0
    assert len(wf_exp[-1].train_idx) > len(wf_exp[0].train_idx)

    kf = purged_kfold(500, n_splits=5, horizon=horizon, embargo=embargo)
    assert len(kf) == 5
    covered = np.concatenate([s.test_idx for s in kf])
    np.testing.assert_array_equal(covered, np.arange(500))
    for s in kf:
        t0, t1 = int(s.test_idx[0]), int(s.test_idx[-1]) + 1
        assert not np.any(
            (s.train_idx >= t0 - horizon) & (s.train_idx < t1 + horizon + embargo)
        )


def test_metrics_roc_auc_ties_hac_and_non_overlapping() -> None:
    # Exact tie-aware ROC-AUC compared against brute-force O(n^2) Mann-Whitney U.
    rng = np.random.default_rng(1001)
    y = rng.integers(0, 2, size=150).astype(float)
    s = np.round(rng.uniform(0.0, 1.0, size=150), 1)  # heavy ties!
    s[10] = np.nan
    y[20] = np.nan
    got = roc_auc(y, s)

    mask = np.isfinite(y) & np.isfinite(s)
    yv, sv = y[mask], s[mask]
    pos = sv[yv == 1.0]
    neg = sv[yv == 0.0]
    diff = pos[:, None] - neg[None, :]
    ref_auc = float(np.mean((diff > 0.0) + 0.5 * (diff == 0.0)))
    assert got == pytest.approx(ref_auc, rel=0.0, abs=1e-14)

    # Calibration & classification metrics
    p = np.clip(0.5 + 0.3 * (yv - 0.5), 0.01, 0.99)
    assert brier_score(yv, p) < 0.25
    assert log_loss(yv, p) < math.log(2.0)
    assert hit_rate(yv, p, threshold=0.5) == 1.0
    assert balanced_accuracy(yv, p, threshold=0.5) == 1.0
    assert information_coefficient(p, yv, method="spearman") > 0.8

    # Overlapping MA(5) series: Newey-West HAC t-stat must shrink relative to naive t-stat!
    eps = rng.normal(0.002, 0.01, size=2000)
    overlap = np.convolve(eps, np.ones(6), mode="valid")
    naive_t = float(overlap.mean() / (overlap.std(ddof=1) / math.sqrt(len(overlap))))
    nw_t, nw_p = newey_west_tstat(overlap, lags=5)
    assert nw_t < naive_t * 0.65
    assert 0.0 <= nw_p <= 1.0

    no = non_overlapping_tstat(overlap, step=6)
    assert len(no["phase_tstats"]) == 6
    assert no["median_tstat"] < naive_t * 0.7

    rep = evaluate_predictions(p, yv - 0.5, is_prob=True, horizon=1)
    assert rep.auc == pytest.approx(1.0)
    assert rep.spread_ret > 0.0
    assert math.isfinite(rep.brier) and math.isfinite(rep.log_loss)


@pytest.mark.parametrize("allow_short", [False, True])
@pytest.mark.parametrize("nan_policy", ["hold", "flat"])
@pytest.mark.parametrize(
    "thresholds",
    [
        (0.6, 0.52, 0.4, 0.48),  # standard symmetric hysteresis
        (0.6, 0.45, 0.4, 0.55),  # overlapping exit thresholds
        (0.5, 0.5, 0.4, 0.4),  # enter == exit boundary tie-break
        (0.6, 0.35, 0.4, 0.65),  # cross-over exit beyond opposite entry
    ],
)
def test_vectorized_signal_to_positions_matches_state_machine(
    allow_short: bool,
    nan_policy: str,
    thresholds: tuple[float, float, float, float],
) -> None:
    el, xl, es, xs = thresholds
    rng = np.random.default_rng(1002)
    # Discrete grid ensures frequent exact hits on every threshold!
    grid_vals = np.array(
        [0.2, 0.35, 0.4, 0.45, 0.48, 0.5, 0.52, 0.55, 0.6, 0.65, 0.8, np.nan]
    )
    score_1d = rng.choice(grid_vals, size=400)
    score_2d = rng.choice(grid_vals, size=(300, 3))

    for arr in (score_1d, score_2d):
        fast = signal_to_positions(
            arr,
            enter_long=el,
            exit_long=xl,
            enter_short=es,
            exit_short=xs,
            size=1.5,
            min_hold=1,
            cooldown=0,
            allow_short=allow_short,
            nan_policy=nan_policy,
        )
        if arr.ndim == 1:
            ref = (
                _state_machine_1d(
                    arr,
                    enter_long=el,
                    exit_long=xl,
                    enter_short=es if allow_short else None,
                    exit_short=xs if allow_short else None,
                    min_hold=1,
                    cooldown=0,
                    allow_short=allow_short,
                    nan_policy=nan_policy,
                ).astype(np.float64)
                * 1.5
            )
        else:
            ref = np.column_stack(
                [
                    _state_machine_1d(
                        arr[:, j],
                        enter_long=el,
                        exit_long=xl,
                        enter_short=es if allow_short else None,
                        exit_short=xs if allow_short else None,
                        min_hold=1,
                        cooldown=0,
                        allow_short=allow_short,
                        nan_policy=nan_policy,
                    ).astype(np.float64)
                    * 1.5
                    for j in range(arr.shape[1])
                ]
            )
        np.testing.assert_array_equal(fast, ref)


def test_signal_to_positions_min_hold_cooldown_and_targets_alignment() -> None:
    s = np.array([0.7, 0.1, 0.1, 0.1, 0.8, 0.8, 0.1])
    pos = signal_to_positions(
        s,
        enter_long=0.6,
        exit_long=0.5,
        enter_short=0.2,
        exit_short=0.4,
        min_hold=3,
        cooldown=2,
        allow_short=True,
    )
    # t=0 enter +1 (held=1), t=1..2 locked by min_hold (held=2,3), t=3 exit to 0 (cool=2),
    # t=4 cool->1, t=5 cool->0, t=6 enter -1!
    np.testing.assert_array_equal(pos, np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0, -1.0]))

    # positions_to_targets lag=1 + on_change
    tgt = positions_to_targets(pos, lag=1, rebalance="on_change")
    assert tgt.shape == (7, 1)
    assert np.isnan(tgt[0, 0])
    assert tgt[1, 0] == 1.0
    assert np.isnan(tgt[2, 0]) and np.isnan(tgt[3, 0])
    assert tgt[4, 0] == 0.0
    assert np.isnan(tgt[5, 0]) and np.isnan(tgt[6, 0])


@pytest.mark.parametrize("kind", ["usdm", "spot"])
def test_sweep_thresholds_matches_crypto_market_run(kind: str) -> None:
    mkt = _synthetic_5m_market(n_bars=576, kind=kind, seed=1005)
    # Build a strictly causal momentum score from close (available at close[t]).
    close = mkt.arrays["close"][:, 0]
    score = np.full_like(close, np.nan)
    score[12:] = (close[12:] / close[:-12] - 1.0) / 0.005

    grid = [
        dict(enter_long=0.5, exit_long=0.0, enter_short=-0.5, exit_short=0.0, size=1.0),
        dict(
            enter_long=1.0, exit_long=0.2, enter_short=-1.0, exit_short=-0.2, size=0.8
        ),
        dict(enter_long=0.8, exit_long=0.0, min_hold=3, cooldown=1, size=1.0),
    ]
    rows = sweep_thresholds(mkt, score, grid, rebalance="on_change")
    assert len(rows) == len(grid)

    for row, p in zip(rows, grid, strict=True):
        pos = signal_to_positions(
            score,
            enter_long=p["enter_long"],
            exit_long=p.get("exit_long"),
            enter_short=p.get("enter_short"),
            exit_short=p.get("exit_short"),
            size=p.get("size", 1.0),
            min_hold=p.get("min_hold", 1),
            cooldown=p.get("cooldown", 0),
            allow_short=(kind == "usdm"),
        )
        w = positions_to_targets(pos, lag=1, rebalance="on_change")
        ref = mkt.run(w)
        assert row.final_nav == pytest.approx(float(ref.nav[-1]), rel=0.0, abs=1e-11)
        assert row.total_return == pytest.approx(
            float(ref.unit_nav[-1] - 1.0), rel=0.0, abs=1e-12
        )
        assert row.total_turnover == pytest.approx(
            float(ref.turnover.sum()), rel=1e-12, abs=1e-12
        )
        ref_fee = float(ref.commission.sum() + ref.tax.sum() + ref.other_fee.sum())
        assert row.total_fee == pytest.approx(ref_fee, rel=1e-12, abs=1e-12)
        if kind == "usdm":
            assert row.total_funding == pytest.approx(
                float(ref.funding.sum()), rel=1e-12, abs=1e-12
            )
        assert row.valid == bool(ref.diagnostics["crypto"]["valid"])


def test_check_causal_accepts_causal_and_catches_lookahead() -> None:
    rng = np.random.default_rng(1006)
    close = 80_000.0 * np.exp(np.cumsum(rng.normal(0.0, 0.002, size=300)))
    panel = {"close": close, "volume": rng.uniform(10, 50, size=300)}

    def causal_momentum(d):
        c = d["close"]
        out = np.full_like(c, np.nan)
        if len(c) > 6:
            out[6:] = c[6:] / c[:-6] - 1.0
        return out

    res_ok = assert_causal(causal_momentum, panel, n_cuts=6)
    assert res_ok.ok and res_ok.max_abs_diff == 0.0

    # Global z-score leaks future mean/std!
    def leaky_global_zscore(d):
        c = d["close"]
        return (c - c.mean()) / c.std()

    res_leak1 = check_causal(leaky_global_zscore, panel, n_cuts=5)
    assert not res_leak1.ok
    assert res_leak1.first_violation_cut is not None

    # Future 1-bar shift leaks next close!
    def leaky_future_ret(d):
        c = d["close"]
        out = np.full_like(c, np.nan)
        out[:-1] = c[1:] / c[:-1] - 1.0
        return out

    res_leak2 = check_causal(leaky_future_ret, panel, n_cuts=5)
    assert not res_leak2.ok
    with pytest.raises(AssertionError, match="疑似前视泄露"):
        assert_causal(leaky_future_ret, panel)
