"""外部回测引擎（RQAlpha）独立对账测试。

未安装隔离 RQAlpha 环境（`.cache/rqalpha-venv` 或 `ASHARE_RQALPHA_PYTHON`）时明确跳过，
不污染主项目依赖与 GitHub Actions CI；本地安装了环境时自动在合成 A 股面板上验证：
- 开盘/收盘精确重放逐笔一致（持仓 0 股差、佣金/印花税 0 元差、2023-08-28 印花税减半、
  现金分红、送转股、科创板 200 股起步 / 1 股步长与涨跌停拦截）；
- 独立目标权重撮合在统一盘前估值口径下偏差可控并输出完整归因字段。
"""

from __future__ import annotations

import numpy as np
import panelbt as bt
import pytest
from panelbt.markets import Board

from ashare.recon import find_rqalpha_python, reconcile_orders, reconcile_weights


class _SyntheticPanel:
    def __init__(self, dates, symbols, arrays):
        self.dates = np.asarray(dates, dtype="U8")
        self.symbols = np.asarray(symbols)
        self._arrays = arrays

    @property
    def shape(self):
        return len(self.dates), len(self.symbols)

    def __getitem__(self, name):
        return self._arrays[name]


def _rqalpha_or_skip():
    try:
        return find_rqalpha_python()
    except FileNotFoundError as exc:
        pytest.skip(str(exc))


def _build_synthetic_panel():
    # 跨 2023-08-28 印花税减半（0.1% -> 0.05%），覆盖主板 + 创业板 + 科创板 + 分红 + 拆股 + 涨停拦截。
    dates = [
        "20230824",
        "20230825",
        "20230828",
        "20230829",
        "20230830",
        "20230831",
    ]
    symbols = ["000001.SZ", "600519.SH", "688001.SH"]
    board_arr = np.array([Board.MAIN, Board.MAIN, Board.STAR], dtype=np.int64)
    t_len, n_len = len(dates), len(symbols)

    close_p = np.array(
        [
            [10.0, 100.0, 30.0],
            [10.2, 101.0, 30.6],
            [8.6, 102.0, 31.0],
            [8.8, 103.0, 31.5],
            [8.9, 102.5, 31.2],
            [9.0, 103.5, 32.0],
        ],
        dtype=np.float64,
    )
    open_p = np.array(
        [
            [10.0, 100.0, 30.0],
            [10.1, 100.5, 30.2],
            [8.5, 101.5, 30.8],
            [8.7, 102.2, 31.1],
            [8.8, 102.8, 31.4],
            [8.95, 103.0, 31.6],
        ],
        dtype=np.float64,
    )
    high_p = np.maximum(open_p, close_p) * 1.01
    low_p = np.minimum(open_p, close_p) * 0.99
    upper = np.full((t_len, n_len), 200.0, dtype=np.float64)
    lower = np.full((t_len, n_len), 1.0, dtype=np.float64)
    # 第 1 天让 000001.SZ 开盘一字涨停（测试涨停买单拦截）
    upper[1, 0] = open_p[1, 0]
    high_p[1, 0] = open_p[1, 0]
    low_p[1, 0] = open_p[1, 0]
    close_p[1, 0] = open_p[1, 0]

    split = np.full((t_len, n_len), np.nan, dtype=np.float64)
    cash_div = np.full((t_len, n_len), np.nan, dtype=np.float64)
    # 第 2 天（2023-08-28）：000001.SZ 10 送 2 + 每股分红 0.5 元
    split[2, 0] = 1.2
    cash_div[2, 0] = 0.5

    arrays = {
        "open": open_p,
        "high": high_p,
        "low": low_p,
        "close": close_p,
        "volume": np.full((t_len, n_len), 1e7, dtype=np.float64),
        "upper_limit": upper,
        "lower_limit": lower,
        "is_suspended": np.zeros((t_len, n_len), dtype=bool),
        "has_quote": np.ones((t_len, n_len), dtype=bool),
        "split": split,
        "cash_dividend": cash_div,
        "delist": np.zeros((t_len, n_len), dtype=bool),
        "can_buy_open": np.array(
            [
                [True, True, True],
                [False, True, True],
                [True, True, True],
                [True, True, True],
                [True, True, True],
                [True, True, True],
            ],
            dtype=bool,
        ),
        "can_sell_open": np.ones((t_len, n_len), dtype=bool),
    }
    return _SyntheticPanel(dates, symbols, arrays), board_arr


def test_rqalpha_exact_orders_parity_across_tax_cut_div_split_and_star():
    rq_py = _rqalpha_or_skip()
    panel, board_arr = _build_synthetic_panel()
    w = np.full((6, 3), np.nan, dtype=np.float64)
    w[0] = [0.30, 0.30, 0.30]  # 建仓（含科创板 688001.SH）
    w[1] = [
        0.40,
        0.20,
        0.25,
    ]  # 2023-08-25 税改前减仓（0.1% 印花税），000001.SZ 涨停被拦
    w[3] = [0.10, 0.40, 0.15]  # 2023-08-29 税改后 + 除权除息后减仓（0.05% 印花税）
    w[5] = [0.0, 0.0, 0.0]  # 全平
    targets = bt.Targets.from_dense(w)

    rep = reconcile_orders(
        panel,
        board_arr,
        targets,
        name="synthetic_exact",
        exec_price="open",
        initial_cash=1_000_000.0,
        include_transfer_fee=False,
        slippage=0.0,
        carry_blocked=False,
        rqalpha_python=rq_py,
    )
    assert rep.matched_trades == rep.panelbt_trades == rep.rqalpha_trades > 0
    assert rep.max_abs_pos_diff == 0.0
    assert abs(rep.panelbt_commission - rep.rqalpha_commission) < 1e-6
    assert abs(rep.panelbt_tax - rep.rqalpha_tax) < 1e-6
    assert rep.max_abs_nav_diff_bps < 0.02
    assert rep.dividend_events == 1 and rep.split_events == 1
    assert rep.first_divergence_day is None


def test_rqalpha_target_weights_independent_reconciliation():
    rq_py = _rqalpha_or_skip()
    panel, board_arr = _build_synthetic_panel()
    w = np.full((6, 3), np.nan, dtype=np.float64)
    w[0] = [0.30, 0.30, 0.30]
    w[3] = [0.15, 0.35, 0.20]
    w[5] = [0.0, 0.0, 0.0]
    targets = bt.Targets.from_dense(w)

    rep = reconcile_weights(
        panel,
        board_arr,
        targets,
        name="synthetic_weights",
        exec_price="open",
        initial_cash=1_000_000.0,
        include_transfer_fee=False,
        slippage=0.0,
        carry_blocked=False,
        valuation_basis="exec",
        rqalpha_python=rq_py,
    )
    assert rep.panelbt_trades > 0 and rep.rqalpha_trades > 0
    assert rep.max_abs_nav_diff_bps < 5.0
    assert "other_fee_bps" in rep.attribution
