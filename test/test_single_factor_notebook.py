"""单因子检查 notebook（docs/notebooks/）的回归测试。"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = REPO_ROOT / "docs" / "notebooks"
HELPER_PATH = NOTEBOOK_DIR / "ashare_single_factor.py"
NOTEBOOK_PATH = NOTEBOOK_DIR / "single_factor_check.ipynb"


def _load_helper():
    spec = importlib.util.spec_from_file_location("ashare_single_factor", HELPER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _synthetic_panel(t=40, n=30, seed=11):
    rng = np.random.default_rng(seed)
    dates = np.array(
        [f"202001{d + 1:02d}" for d in range(min(t, 28))]
        + [f"202002{d + 1:02d}" for d in range(max(0, t - 28))]
    )
    symbols = np.array([f"{i:06d}.SZ" for i in range(n)])
    returns = rng.normal(0.0005, 0.015, (t, n))
    close = 10.0 * np.exp(np.cumsum(returns, axis=0))
    open_ = close * (1.0 + rng.normal(0.0, 0.003, (t, n)))
    high = np.maximum(open_, close) * 1.01
    low = np.minimum(open_, close) * 0.99
    pe = 10.0 + np.abs(rng.normal(5.0, 2.0, (t, n)))
    ones = np.ones((t, n), dtype=float)
    listed = np.ones((t, n), dtype=bool)
    fields = {
        "open": open_,
        "close": close,
        "high": high,
        "low": low,
        "vwap": 0.5 * (open_ + close),
        "volume": np.full((t, n), 1e6, dtype=float),
        "amount": close * 1e6,
        "adj_factor": ones.copy(),
        "pe": pe,
        "pe_ttm": pe,
        "total_market_cap": np.full((t, n), 1e10, dtype=float),
        "is_listed": listed,
        "is_suspended": np.zeros((t, n), dtype=bool),
        "has_quote": listed,
        "member_csi300": listed,
        "member_csi500": listed,
        "member_csi1000": listed,
    }

    class _Panel:
        version = "synthetic-v1"

        def __init__(self):
            self.dates = dates
            self.symbols = symbols

        def __getitem__(self, name):
            return fields[name]

    return _Panel(), fields


def test_notebook_json_syntax_and_no_personal_paths():
    raw = NOTEBOOK_PATH.read_text(encoding="utf-8")
    helper_raw = HELPER_PATH.read_text(encoding="utf-8")
    for forbidden in ("C:\\Users\\", "Users\\zsc", "自营投研"):
        assert forbidden not in raw
        assert forbidden not in helper_raw

    nb = json.loads(raw)
    assert nb["nbformat"] == 4
    assert nb["nbformat_minor"] >= 5
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 3
    for cell in code_cells:
        assert cell.get("id")
        compile("".join(cell["source"]), f"<cell:{cell['id']}>", "exec")


def test_expression_parsing_dsl_and_brain_fallback():
    mod = _load_helper()
    # 默认 BRAIN 风格表达式（含 ts_backfill + ts_zscore）应可解析
    expr = mod._parse_expression(
        "ts_mean(rank(ts_zscore(ts_backfill(pe, 240), 20)), 60)"
    )
    assert expr is not None
    # 平台 DSL 表达式同样可解析
    dsl_expr = mod._parse_expression("-ts_mean(close, 5)")
    assert dsl_expr is not None
    with pytest.warns(UserWarning, match="winsorize"):
        mod._parse_expression("winsorize(pe)")
    with pytest.raises(ValueError, match="不支持的算子"):
        mod._parse_expression("not_a_real_op(pe)")


def test_spearman_uses_midranks_for_ties():
    mod = _load_helper()
    x = np.array([1.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 5.0])
    y = np.array([0.5, -0.2, 0.1, 0.4, 0.0, 0.3, 0.8, 0.6, 0.9, 1.2])
    expected = float(spearmanr(x, y).statistic)
    assert np.isclose(mod._spearman(x, y), expected, rtol=0, atol=1e-12)
    # 排列同值组内顺序不应改变 Spearman 相关系数
    perm = np.array([2, 0, 1, 4, 3, 6, 5, 8, 7, 9])
    assert np.isclose(mod._spearman(x[perm], y[perm]), expected, rtol=0, atol=1e-12)


def test_turnover_and_stats_align_to_valid_pnl_days():
    mod = _load_helper()
    w1 = {0: 0.5, 1: 0.5}
    w2 = {1: 0.5, 2: 0.5}
    assert np.isclose(mod._turnover(None, w1), 0.5)
    assert np.isclose(mod._turnover(w1, w1), 0.0)
    assert np.isclose(mod._turnover(w1, w2), 0.5)
    assert np.isclose(mod._turnover(w1, {2: 1.0}), 1.0)

    # 第 0 天与最后一天 pnl=NaN，对应 turnover=0 不应稀释有效交易日的平均换手
    pnl = [np.nan, 0.01, -0.005, 0.02, np.nan]
    turn = [0.0, 0.5, 0.2, 0.5, 0.0]
    stats = mod._stats(pnl, turn)
    assert np.isclose(stats["turnover"], (0.5 + 0.2 + 0.5) / 3.0)
    assert np.isfinite(stats["sharpe"])
    # 单点或空序列的 IR 必须是 NaN 而非异常
    assert np.isnan(mod._series_ir(mod.pd.Series(dtype=float)))
    assert np.isnan(mod._series_ir(mod.pd.Series([0.05])))
    assert np.isnan(mod._series_ir(mod.pd.Series([0.05, 0.05])))


def test_run_single_factor_synthetic_and_no_post_end_lookahead():
    mod = _load_helper()
    panel, fields = _synthetic_panel(t=40, n=30, seed=7)
    res1 = mod.run_single_factor(
        "rank(-ts_mean(pe, 5))",
        universe="ALL",
        start="2020-01-01",
        end="2020-02-01",
        trade_at="open",
        n_groups=5,
        top_n_list=(5, 10),
        rebalance=1,
        show_figures=False,
        build_figures=False,
        panel=panel,
    )
    assert res1["figures"] == {}
    assert np.isfinite(res1["summary"]["longshort_sharpe"])
    assert np.isfinite(res1["summary"]["pure_long_sharpe"])
    assert 0.0 < res1["summary"]["coverage_mean"] <= 1.0
    assert 0.0 < res1["summary"]["unique_ratio_mean"] <= 1.0

    # 破坏 end（20200201）之后的全部行情和因子输入，窗口内结果必须逐位不变（零前视）
    cut = int(np.searchsorted(panel.dates, "20200201"))
    fields["pe"][cut:] = 1e9
    fields["open"][cut:] = 1e9
    fields["close"][cut:] = 1e9
    res2 = mod.run_single_factor(
        "rank(-ts_mean(pe, 5))",
        universe="ALL",
        start="2020-01-01",
        end="2020-02-01",
        trade_at="open",
        n_groups=5,
        top_n_list=(5, 10),
        rebalance=1,
        show_figures=False,
        build_figures=False,
        panel=panel,
    )
    for key in ("longshort", "pure_long", "group_1", "top5_head"):
        np.testing.assert_array_equal(
            res1["pnl"][key].to_numpy(), res2["pnl"][key].to_numpy()
        )
    np.testing.assert_array_equal(res1["ic"].to_numpy(), res2["ic"].to_numpy())
    np.testing.assert_array_equal(
        res1["rank_ic"].to_numpy(), res2["rank_ic"].to_numpy()
    )


def test_run_single_factor_validation_and_missing_plotly_hint(monkeypatch):
    mod = _load_helper()
    panel, _ = _synthetic_panel(t=20, n=20, seed=3)
    with pytest.raises(ValueError, match="trade_at"):
        mod.run_single_factor("pe", trade_at="vwap", panel=panel)
    with pytest.raises(ValueError, match="n_groups"):
        mod.run_single_factor("pe", n_groups=1, panel=panel)
    with pytest.raises(ValueError, match="rebalance"):
        mod.run_single_factor("pe", rebalance=0, panel=panel)
    with pytest.raises(ValueError, match="top_n_list"):
        mod.run_single_factor("pe", top_n_list=(0,), panel=panel)

    # 模拟未安装 plotly 时的中文提示
    def _fail():
        raise ImportError(
            "画图需要可选依赖 plotly，请执行：uv pip install plotly nbformat"
        )

    monkeypatch.setattr(mod, "_import_plotly_go", _fail)
    with pytest.raises(ImportError, match="plotly"):
        mod._series_fig({"a": [1.0, 2.0]}, title="t")

    # 注入轻量 stub 验证 8 张图正常组装
    class _Fig:
        def __init__(self):
            self.traces = []
            self.layout = {}

        def add_trace(self, trace):
            self.traces.append(trace)

        def update_layout(self, **kwargs):
            self.layout.update(kwargs)

    fake_go = SimpleNamespace(
        Figure=_Fig,
        Scatter=lambda **kwargs: kwargs,
    )
    monkeypatch.setattr(mod, "_import_plotly_go", lambda: fake_go)
    res = mod.run_single_factor(
        "rank(-pe)",
        universe="ALL",
        start="2020-01-01",
        end="2020-01-20",
        n_groups=5,
        top_n_list=(5,),
        rebalance=2,
        show_figures=False,
        build_figures=True,
        panel=panel,
    )
    assert len(res["figures"]) == 8


def test_import_does_not_leak_ashare_data_dir(monkeypatch):
    """回归（2026-12-12 CI run 48972675967）：导入单因子辅助模块不得向 os.environ
    写入 ASHARE_DATA_DIR，否则随机执行顺序下会污染同 worker 的后续测试。"""
    monkeypatch.delenv("ASHARE_DATA_DIR", raising=False)
    mod = _load_helper()
    assert "ASHARE_DATA_DIR" not in os.environ
    assert mod._default_data_root() == mod.DATA_DIR

    monkeypatch.setenv("ASHARE_DATA_DIR", "/tmp/custom-ashare-data")
    assert mod._default_data_root() == Path("/tmp/custom-ashare-data")


@pytest.mark.parametrize("value", [None, "", " ", "  \t", "other"])
def test_changed_root_never_reuses_import_directory(monkeypatch, tmp_path, value):
    # 旧版在取消配置和空值时会退回导入时的目录，或把空串变成当前目录。
    import ashare.data
    from ashare.paths import DataLocationError, data_root

    monkeypatch.setenv("ASHARE_DATA_DIR", str(tmp_path / "previous"))
    mod = _load_helper()
    if value is None:
        monkeypatch.delenv("ASHARE_DATA_DIR")
    else:
        if value == "other":
            value = str(tmp_path / "new root")
        monkeypatch.setenv("ASHARE_DATA_DIR", value)

    class Resolved(Exception):
        pass

    def probe(root=None):
        # 走实际路径校验，但在接触行情前停下。
        raise Resolved(data_root(root))

    if value is not None and not value.strip():
        with pytest.raises(DataLocationError, match="ASHARE_DATA_DIR"):
            mod.run_single_factor("pe")
    else:
        monkeypatch.setattr(ashare.data, "open", probe)
        expected = Path(value) if value else REPO_ROOT.parent / "ashare-data"
        with pytest.raises(Resolved) as seen:
            mod.run_single_factor("pe")
        assert seen.value.args == (expected.resolve(),)
    assert os.environ.get("ASHARE_DATA_DIR") == value
