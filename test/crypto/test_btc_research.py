"""BTC 表达式、按小时标签、日频闸门和滚动组合的独立检验。"""

from collections import Counter

import numpy as np
import polars as pl
import pytest

from ashare.data.crypto.timeutil import DAY, HOUR
from ashare.factor import Evaluator, btc
from ashare.factor.btc.expressions import HourlyPanel
from ashare.factor.btc.research import _labels
from ashare.factor.btc.sources import EXTERNAL
from ashare.factor.timing import Study, View, lookahead_check
from ashare.platform.language import parse
from test.crypto.btc_fixture import study_files
from test.crypto.test_timing_c8 import Synthetic, T, settings


def test_catalog_defaults_and_stock_parser_isolation():
    items = btc.catalog()
    assert Counter(c.family for c in items) == {
        "price": 50,
        "volatility": 30,
        "flow": 40,
        "position": 40,
        "derivatives": 30,
        "market": 40,
        "cross_exchange": 20,
    }
    assert (
        len({c.name for c in items}) == len({c.expression.digest for c in items}) == 250
    )
    assert parse("close", factors={})[0].expression.fields == {"close", "adj_factor"}
    assert btc.expand("close")[0].expression.fields == {"close"}
    selected = btc.select(
        names=["momentum_24h"], expressions=["close/ts_delay(close,[24,72])-1"]
    )
    assert len(selected) == 2
    alias = btc.expand("p = close; p / ts_delay(p, 24) - 1")[0]
    assert alias.factor.definition_hash == selected[0].factor.definition_hash
    assert alias.factor.definition_hash != selected[1].factor.definition_hash


@pytest.mark.parametrize(
    "source",
    [
        "rank(close)",
        "scale(close)",
        "adv(20)",
        "adj_factor",
        "ts_delay(close,-1)",
        "close[0]",
        "open.__class__",
        "1",
        "ts_sum(close,[1,2,3,4,5,6,7,8,9])",
    ],
)
def test_no_cross_section_future_or_python(source):
    with pytest.raises(ValueError):
        btc.expand(source)


def test_all_templates_same_in_batch_and_frozen_view(tmp_path):
    ds, cfg, _ = study_files(tmp_path)
    n = len(ds.read(instruments=["usdm:BTCUSDT"]))
    idx = np.arange(n)
    frame = pl.DataFrame(
        {
            "available_at": T + (idx + 1) * HOUR,
            **{k: 1.5 + np.cos(idx / (j + 1)) for j, k in enumerate(sorted(EXTERNAL))},
        }
    )
    study = Study(cfg, ds, features=btc.Features([btc.Observations(frame)]))
    view = study.view()
    items = btc.catalog()
    panel = HourlyPanel(view)
    for j, v in Evaluator().evaluate_many([c.expression for c in items], panel):
        t, single = items[j].factor(view)
        np.testing.assert_equal(t, panel.dates)
        np.testing.assert_equal(v[:, 0], single)
        assert np.isfinite(single).any(), items[j].name
    for idx in [5, 50, 80, 120, 164, 189, 218]:
        lookahead_check(items[idx].factor, view)
    out = btc.sweep(
        study,
        items,
        horizons=[1, 4],
        targets=["return", "downside", "volatility"],
        min_samples=20,
        top=2,
    )
    assert out["tests"] == out["attempts"] == 1500
    assert len(out["groups"]) == 6
    assert all(len(g["items"]) == 2 for g in out["groups"])


def test_label_clock_cash_and_no_gap_compression():
    frame = pl.DataFrame(
        dict(
            time=T + np.arange(7) * HOUR,
            open=[80.0, 100.0, 110.0, 120.0, 90.0, 80.0, 81.0],
            low=[50.0, 98.0, 94.0, 90.0, 89.0, 78.0, 77.0],
            tradable=True,
            quality=0,
            funding_rate=[0.9, 0.01, 0.02, 0.5, np.nan, np.nan, np.nan],
            funding_price=[80.0, 110.0, 115.0, 120.0, 90.0, 80.0, 81.0],
        )
    )

    def panel(df):
        return HourlyPanel(View(df, symbol="BTCUSDT", cutoff=T + 8 * HOUR))

    p = panel(frame)
    # 第 0 根收完后按 100 买入、第 3 根开盘 120 退出，仅扣中间两次实际名义资金费。
    assert _labels(p, 2, "return")[0] == pytest.approx((20 - 1.1 - 2.3) / 100)
    assert _labels(p, 2, "downside")[0] == pytest.approx(0.06)
    assert _labels(p, 2, "volatility")[0] == pytest.approx(
        np.hypot(np.log(1.1), np.log(120 / 110))
    )
    assert np.isnan(_labels(p, 2, "return")[-3:]).all()
    with pytest.raises(ValueError, match="连续"):
        panel(frame.filter(pl.col("time") != T + HOUR))
    frame[2, "quality"] = 1
    for target in ["return", "downside", "volatility"]:
        y = _labels(panel(frame), 2, target)
        assert np.isnan(y[:2]).all() and np.isfinite(y[2])


def test_exploration_dedup_no_ledger_shortcut(tmp_path):
    cfg = settings(ledger=str(tmp_path / "ledger"))
    ds = Synthetic()
    study = Study(cfg, ds)
    candidates = btc.select(
        expressions=["close", "close*2", "-close", "open_interest", "close"]
    )
    opts = dict(horizons=(4, 4), max_corr=0.9)
    first = btc.sweep(study, candidates, **opts)
    assert first["attempts"] == 3 and len(first["unavailable"]) == 1
    assert first["groups"][0]["eligible"] == 3 and len(first["groups"][0]["items"]) == 1
    assert (
        study.ledger.cached(
            study.test_hash(candidates[0].factor), candidates[0].factor.definition_hash
        )
        is None
    )
    # 挖掘期结束以后改行情，不应改变任何探索数值或增加相同尝试。
    end = cfg.bounds("mining")[1]
    ds.frame = ds.frame.with_columns(
        pl.when(pl.col("time") >= end)
        .then(1e7)
        .otherwise(pl.col("close"))
        .alias("close")
    )
    assert btc.sweep(study, candidates, **opts) == first
    tested = btc.evaluate(study, candidates[:1])
    assert tested["attempts"] == 4 and tested["items"][0][
        "test_hash"
    ] == study.test_hash(candidates[0].factor)
    with pytest.raises(ValueError, match="名单"):
        study.evaluate(candidates[0].factor, stage="validation")
    assert {r["stage"] for r in study.ledger.records()} == {"mining"}


@pytest.mark.parametrize("method", ["equal", "ic", "ridge"])
def test_portfolio_purges_labels_compares_with_fees_and_shifts_once(tmp_path, method):
    ds, cfg, _ = study_files(tmp_path)
    study = Study(cfg, ds)
    candidates = btc.expand("ts_delta(close,[12,24])")
    result = btc.combine(study, candidates, method=method, train_days=14, refit_days=7)
    assert result.available_at[0] == T + 17 * DAY
    assert len(result.available_at) == len(result.positions) == 23
    assert np.isfinite(result.positions).all() and np.max(np.abs(result.positions)) <= 1
    report = result.report
    assert set(report["strategies"]) == {"combined", "hold", "trend"}
    assert all(f["last_exit"] < f["first_signal"] for f in report["folds"])
    assert report["strategies"]["combined"]["fees"] > 0
    assert report["strategies"]["hold"]["funding_paid"] > 0
    if method == "equal":
        frame = study.view().hourly()
        close = frame["close"].to_numpy()
        # 首日没有 24 小时前的收盘，24h 列只用第 2 至 14 天，严禁负下标回绕。
        scores = []
        for lag in (12, 24):
            ends = np.arange(1, 15) * 24 - 1
            ends = ends[ends >= lag]
            history = close[ends] - close[ends - lag]
            now = close[17 * 24 - 1] - close[17 * 24 - 1 - lag]
            scores.append((now - history.mean()) / history.std(ddof=1))
        expected = np.mean(scores)
        assert result.positions[0] == pytest.approx(np.clip(expected, -1, 1))
    assert {r["stage"] for r in study.ledger.records()} == {"mining"}


def test_real_gate_with_frozen_expression_and_exploration(tmp_path):
    """用真实封存入口和 panelbt，数据和名单全部由临时夹具产生。"""
    import json

    from ashare.data.crypto.storage import digest
    from ashare.factor.timing import Settings

    ds, initial, _ = study_files(tmp_path)
    c = btc.select(names=["momentum_24h"])[0]
    key = initial.test_hash(c.factor.definition_hash)
    path = tmp_path / "candidates.json"
    path.write_text(json.dumps([key]))
    sha = digest(path.read_bytes())
    cfg = Settings.from_dict(
        {**initial.value, "validation_hash": sha, "confirmation_hash": sha}
    )
    s = Study(cfg, ds)
    btc.sweep(s, [c], horizons=[24])
    with pytest.raises(ValueError, match="挖掘记录"):
        s.evaluate(c.factor, stage="validation", list_path=path)
    daily = btc.evaluate(s, [c])
    assert daily["items"][0]["test_hash"] == key
    s.evaluate(c.factor, stage="validation", list_path=path)
    with pytest.raises(ValueError, match="只能运行一次"):
        s.evaluate(c.factor, stage="validation", list_path=path)
    out = s.confirm([c.factor], list_path=path)
    assert out["family_size"] == 1
    assert (
        out["strategies"]["combined"]["valid"]
        and out["strategies"]["combined"]["fees"] > 0
    )
    with pytest.raises(ValueError, match="只能运行一次"):
        s.confirm([c.factor], list_path=path)


def test_forecast_prefix_stable_when_future_changes(tmp_path):
    """来源：筛选与组合都必须只用当前可知的特征，标签结算日也要留隔离带。"""
    ds, cfg, _ = study_files(tmp_path)
    t = T + np.arange(40) * DAY

    def run(values):
        frame = pl.DataFrame({"available_at": t, "open_interest": values})
        features = btc.Features([btc.Observations(frame)])
        return btc.combine(
            Study(cfg, ds, features=features),
            btc.expand("open_interest"),
            method="ridge",
            train_days=14,
            refit_days=5,
        )

    obs = np.sin(np.arange(40))
    first = run(obs)
    obs[30:] += 20
    second = run(obs)
    pre = first.available_at < t[30]
    np.testing.assert_array_equal(first.positions[pre], second.positions[pre])
    assert np.any(first.positions[~pre] != second.positions[~pre])
    assert first.report["data_version"] != second.report["data_version"]
    assert second.report["attempts"] == 1
