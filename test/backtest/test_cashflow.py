"""端到端测试：现金流回测构造器 + 原生 panelbt 引擎 + 通用报告 HTML / PNG 导出。"""

from __future__ import annotations

import math

import numpy as np
import panelbt as bt
import pytest

from ashare.backtest import (
    DrawdownTier,
    drawdown_ladder_plan,
    periodic_dca_plan,
    run_cashflow_strategy,
)
from ashare.report import Tearsheet, tearsheet


def _synthetic_us_fixture():
    # 12 trading days with a clear -10% and -20% drawdown, recovery to new ATH, then another -10%!
    dates = np.array(
        [
            "2024-01-02",
            "2024-01-03",
            "2024-01-04",
            "2024-01-05",
            "2024-01-08",
            "2024-01-09",
            "2024-01-10",
            "2024-02-01",
            "2024-02-02",
            "2024-02-05",
            "2024-02-06",
            "2024-02-07",
        ],
        dtype="U10",
    )
    # ATH=100 (d0), -12% on d1 (triggers -10% -> buy d2), rebound to 92 on d2 (NO buy!),
    # -22% on d3 (triggers -20% -> buy d4), new ATH=105 on d6 (resets!), -11% on d8 (93.45 -> buy d9)
    ref = np.array(
        [100.0, 88.0, 92.0, 78.0, 82.0, 98.0, 105.0, 106.0, 94.0, 96.0, 102.0, 110.0]
    )
    tqqq_c = np.array(
        [50.0, 32.0, 36.0, 22.0, 25.0, 44.0, 56.0, 58.0, 39.0, 42.0, 50.0, 62.0]
    )
    tqqq_o = np.r_[50.0, tqqq_c[:-1]]
    fx = np.linspace(7.10, 7.21, len(dates))
    div = np.zeros((len(dates), 1))
    div[7, 0] = 0.50  # ex-div on 2024-02-01
    m = bt.Market(
        exec_price=tqqq_o[:, None],
        close=tqqq_c[:, None],
        can_buy=np.ones((len(dates), 1), bool),
        can_sell=np.ones((len(dates), 1), bool),
        cash_div=div,
    )
    return dates, ref, m, fx


def test_drawdown_ladder_causality_reset_and_reserve_check():
    dates, ref, m, fx = _synthetic_us_fixture()
    plan = drawdown_ladder_plan(
        ref,
        dates,
        unit_amount=15_000.0,
        tiers=(
            DrawdownTier(0.10, 1.0),
            DrawdownTier(0.20, 2.0),
            DrawdownTier(0.30, 4.0),
        ),
        fx=fx,
        fx_spread=0.001,
        exec_mode="next_open",
        reset_on_ath=True,
    )
    # Expected 3 buys:
    # 1) sig d1 (88 vs 100 = -12%) -> exec d2, -10%, 15k
    # 2) sig d3 (78 vs 100 = -22%) -> exec d4, -20%, 30k (rebound on d2 did NOT trigger!)
    # 3) new ATH on d6/d7 -> sig d8 (94 vs 106 = -11.3%) -> exec d9, -10%, 15k
    assert plan.n_cycles == 2
    assert len(plan.triggers) == 3
    assert [t.exec_idx for t in plan.triggers] == [2, 4, 9]
    assert [t.tier_label for t in plan.triggers] == ["-10%", "-20%", "-10%"]
    assert math.isclose(plan.home_flows.sum(), 60_000.0)

    run = run_cashflow_strategy(
        m,
        plan,
        fx=fx,
        fx_spread=0.001,
        initial_cash=0.0,
        fractional=True,
        reinvest_dividends=True,
        monthly_salary=15_000.0,
    )
    assert run.home_ledger is not None
    hs = run.home_ledger["summary"]
    assert math.isclose(hs["total_invested"], 60_000.0, rel_tol=1e-9)
    assert hs["final_equity"] > 60_000.0
    assert run.reserve_check is not None
    assert run.reserve_check["save_30pct"]["ever_shortfall"] is True


def test_periodic_dca_and_tearsheet_html_png_export(tmp_path):
    dates, ref, m, fx = _synthetic_us_fixture()
    ladder_plan = drawdown_ladder_plan(
        ref, dates, unit_amount=15_000.0, fx=fx, fx_spread=0.001
    )
    ladder_run = run_cashflow_strategy(m, ladder_plan, fx=fx, fx_spread=0.001)

    dca_plan = periodic_dca_plan(
        dates, amount_per_period=30_000.0, freq="month", fx=fx, fx_spread=0.001
    )
    assert len(dca_plan.triggers) == 2  # Jan and Feb
    dca_run = run_cashflow_strategy(m, dca_plan, fx=fx, fx_spread=0.001)

    ts = tearsheet(
        ladder_run.result,
        m,
        ladder_plan.targets,
        dates,
        ["TQQQ"],
        title="纳指回撤阶梯买 TQQQ",
        currency="USD",
        fx=fx,
        home_currency="CNY",
        home_flows=ladder_plan.home_flows,
        fx_spread=0.001,
        ref_series={"name": "纳指100 (^NDX)", "values": ref},
        events=ladder_plan.triggers,
        comparisons=[
            {
                "name": "等额月定投 TQQQ",
                "equity": dca_run.home_ledger["equity_home"],
                "xirr": dca_run.home_ledger["summary"]["xirr"],
            }
        ],
    )
    assert "cashflow" in ts.data
    assert ts.data["cashflow"]["summary"]["total_invested"] == pytest.approx(60_000.0)
    txt = ts.text(["summary", "cashflow"])
    assert "累计投入" in txt and "XIRR" in txt

    html_path = ts.save(tmp_path / "cashflow.html")
    html = html_path.read_text(encoding="utf-8")
    assert '"cashflow":' in html and "实盘市值与累计投入本金" in html

    png_path = ts.save_png(tmp_path / "cashflow.png", dpi=150)
    assert png_path.is_file() and png_path.stat().st_size > 10_000

    # Round-trip save_json -> load -> save_png
    js_path = tmp_path / "cashflow.json"
    ts.save_json(js_path)
    loaded = Tearsheet.load(js_path)
    png2 = loaded.save_png(tmp_path / "cashflow2.png", dpi=120)
    assert png2.is_file() and png2.stat().st_size > 10_000

    # Standard non-cashflow Tearsheet PNG export also works cleanly!
    std_cfg = bt.Config(
        initial_cash=100_000.0, min_qty=1.0, qty_step=1.0, record_trades=True
    )
    std_tgt = bt.Targets.from_dense(
        np.r_[np.full((1, 1), np.nan), np.ones((len(dates) - 1, 1))], kind="weights"
    )
    std_res = bt.run(
        m, std_tgt, bt.Costs(commission_rate=0, commission_min=0, slippage=0), std_cfg
    )
    std_ts = tearsheet(std_res, m, std_tgt, dates, ["TQQQ"], title="标准净值回测")
    assert "cashflow" not in std_ts.data
    std_png = std_ts.save_png(tmp_path / "standard.png", dpi=120)
    assert std_png.is_file() and std_png.stat().st_size > 10_000


def test_mining_config_digest_preserves_legacy_default_and_distinguishes_drip():
    """回归（2026-12-07）：Config 新增 reinvest_dividends=False 不改变既有挖掘台账摘要，True 则区分。"""
    from ashare.factor.mining.search import _obj_digest

    d_default = _obj_digest(bt.Config())
    d_false = _obj_digest(bt.Config(reinvest_dividends=False))
    d_true = _obj_digest(bt.Config(reinvest_dividends=True))
    assert d_default == d_false
    assert d_true != d_false
