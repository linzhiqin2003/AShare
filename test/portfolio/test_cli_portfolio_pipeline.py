"""多因子合成与风险约束组合优化 CLI 端到端测试。"""

import json

import numpy as np
import pytest

from test.fixtures.synthetic_datadir import cached_datadir


@pytest.fixture
def pf_cli(tmp_path, monkeypatch, capsys):
    from ashare.cli import main

    synthetic = cached_datadir()
    monkeypatch.setenv("ASHARE_DATA_DIR", str(synthetic.root))
    monkeypatch.setenv("ASHARE_PLATFORM_DIR", str(tmp_path / "platform"))
    monkeypatch.setenv("ASHARE_MINING_DIR", str(tmp_path / "mining"))

    def run(*args):
        code = main([*map(str, args), "--json", "--foreground"])
        captured = capsys.readouterr()
        stdout = json.loads(captured.out) if captured.out.strip() else None
        errors = [
            json.loads(line) for line in captured.err.splitlines() if line.strip()
        ]
        return code, stdout, errors, len(captured.out.encode("utf-8"))

    return run, tmp_path


def test_portfolio_combine_methods_dedup_and_report(pf_cli):
    run, tmp_path = pf_cli

    c1, o1, e1, _ = run("alpha", "run", "-ts_std(turnover, 20)", "--universe", "ALL")
    assert c1 == 0, (o1, e1)
    entry_a = o1["data"]["items"][0]["entry"]

    # 高度相关的两个表达式（含重复）测试 --max-corr 去重与四种加权方式
    for method in ("equal", "icir", "sharpe", "min_corr"):
        cc, oc, ec, nbytes = run(
            "portfolio",
            "combine",
            entry_a,
            "--expr",
            "-rank(turnover)",
            "--expr",
            "rank(close / ts_delay(close, 5))",
            "--method",
            method,
            "--universe",
            "ALL",
        )
        assert cc == 0, (method, oc, ec)
        assert nbytes < 4096
        weights = [f["weight"] for f in oc["data"]["factors"]]
        assert abs(sum(weights) - 1.0) < 1e-4
        assert all(w >= 0.0 for w in weights)
        assert "validation" not in oc["data"]

    # 测试去重、保存信号 NPZ、验证期开关与登记报告中心
    sig_path = tmp_path / "combined.npz"
    cd, od, ed, _ = run(
        "portfolio",
        "combine",
        entry_a,
        "--expr",
        "-ts_std(turnover, 20)",
        "--expr",
        "-rank(turnover)",
        "--max-corr",
        "0.95",
        "--universe",
        "ALL",
        "--validation",
        "--save-signal",
        str(sig_path),
        "--report",
        "--no-png",
    )
    assert cd == 0, (od, ed)
    assert len(od["data"]["dropped"]) == 1
    assert len(od["data"]["factors"]) == 2
    assert "validation" in od["data"]
    assert od["data"]["report_id"].startswith("factor-")
    assert sig_path.is_file()
    with np.load(sig_path, allow_pickle=False) as saved:
        assert set(saved.files) == {"dates", "symbols", "alpha"}
        # 严格止于验证期末，不泄漏 2026 TEST
        assert all(str(d) < "20260101" for d in saved["dates"])


def test_portfolio_optimize_backtest_weights_and_report_hub(pf_cli):
    run, tmp_path = pf_cli

    c1, o1, e1, _ = run("alpha", "run", "-ts_std(turnover, 20)", "--universe", "ALL")
    assert c1 == 0, (o1, e1)
    entry_a = o1["data"]["items"][0]["entry"]

    weights_npz = tmp_path / "opt_weights.npz"
    html_out = tmp_path / "opt_tearsheet.html"

    # 1. 风险约束 SOCP 优化 + 真实 panelbt 成本回测 + 登记报告中心 + 导出权重
    co, oo, eo, nbytes = run(
        "portfolio",
        "optimize",
        entry_a,
        "--expr",
        "-rank(turnover)",
        "--method",
        "min_corr",
        "--universe",
        "ALL",
        "--rebalance",
        "quarter",
        "--max-weight",
        "0.15",
        "--industry-bound",
        "0.15",
        "--cost-bps",
        "15",
        "--lots",
        "none",
        "--validation",
        "--weights-out",
        str(weights_npz),
        "--html",
        str(html_out),
        "--no-png",
    )
    assert co == 0, (oo, eo)
    assert nbytes < 4096
    data = oo["data"]
    assert data["mode"] == "optimize"
    assert data["optimization"]["solved"] == data["optimization"]["rebalances"]
    assert data["optimization"]["rebalances"] >= 2
    assert data["is"]["annual_return"] is not None
    assert data["validation"] is not None
    assert data["report_id"].startswith("backtest-")
    assert (
        html_out.is_file()
        and "<!doctype html>" in html_out.read_text(encoding="utf-8").lower()
    )
    assert weights_npz.is_file()

    # 2. 导出的权重 NPZ 可直接交给 backtest weights 复算
    cb, ob, eb, _ = run(
        "backtest",
        "weights",
        str(weights_npz),
        "--settings",
        '{"lots":"none"}',
    )
    assert cb == 0, (ob, eb)
    assert ob["data"]["parts"]

    # 3. 报告中心可查到刚登记的组合报告
    cl, ol, el, _ = run("report", "list", "--kind", "backtest")
    assert cl == 0, (ol, el)
    assert any(item["id"] == data["report_id"] for item in ol["data"]["items"])

    # 4. top_n 对照模式同样可用
    ct, ot, et, _ = run(
        "portfolio",
        "optimize",
        entry_a,
        "--mode",
        "top_n",
        "--top-n",
        "5",
        "--universe",
        "ALL",
        "--rebalance",
        "quarter",
        "--lots",
        "none",
        "--no-register",
    )
    assert ct == 0, (ot, et)
    assert ot["data"]["mode"] == "top_n"
    assert ot["data"]["report_id"] is None
