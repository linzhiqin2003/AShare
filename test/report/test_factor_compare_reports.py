"""因子报告、多因子对比报告与统一报告中心的端到端验证。"""

import json
import re
from pathlib import Path

import pytest

from ashare.report import hub
from test.fixtures.synthetic_datadir import cached_datadir


def _extract_embedded_json(html_text: str) -> dict:
    match = re.search(
        r'<script type="application/json" id="report-data">(.*?)</script>',
        html_text,
        re.S,
    )
    assert match, "HTML 缺少内嵌 JSON 数据块"
    return json.loads(match.group(1))


def test_report_hub_crud_and_path_traversal_guard(tmp_path):
    root = tmp_path / "reports"
    saved = hub.save_report(
        kind="factor",
        title="换手波动率因子",
        subtitle="TOP1800 · 行业中性",
        html="<html><body>ok</body></html>",
        png_bytes=b"\x89PNG\r\n\x1a\nfake",
        metrics={"sharpe": 1.85},
        expression="-ts_std(turnover, 20)",
        root=root,
    )
    rid = saved["id"]
    assert Path(saved["html_path"]).is_file()
    assert Path(saved["png_path"]).is_file()
    assert saved["viewer_url"] == f"/#/reports?id={rid}"

    listed = hub.list_reports(root=root)
    assert listed["total"] == 1
    assert listed["counts"] == {"factor": 1, "compare": 0, "backtest": 0, "all": 1}
    assert listed["items"][0]["id"] == rid

    filtered = hub.list_reports(kind="compare", root=root)
    assert filtered["total"] == 0
    assert filtered["counts"]["factor"] == 1

    searched = hub.list_reports(query="turnover", root=root)
    assert searched["total"] == 1

    assert hub.get_report(rid, root=root)["title"] == "换手波动率因子"
    assert hub.report_asset(rid, "index.html", root=root).is_file()
    assert hub.report_asset(rid, "summary.png", root=root).is_file()

    for bad in ("../etc", "a/b", "..", "", "bad id", "a..b"):
        with pytest.raises(ValueError):
            hub.get_report(bad, root=root)
        with pytest.raises(ValueError):
            hub.delete_report(bad, root=root)
    with pytest.raises(ValueError):
        hub.report_asset(rid, "../secret.txt", root=root)

    assert hub.delete_report(rid, root=root) is True
    assert hub.list_reports(root=root)["total"] == 0
    with pytest.raises(FileNotFoundError):
        hub.get_report(rid, root=root)


@pytest.fixture
def report_cli(tmp_path, monkeypatch, capsys):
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


def test_factor_compare_and_backtest_reports_end_to_end(report_cli):
    run, tmp_path = report_cli

    # 1. 入库两个因子
    c1, o1, e1, _ = run("alpha", "run", "-ts_std(turnover, 20)", "--universe", "ALL")
    assert c1 == 0, (o1, e1)
    entry_a = o1["data"]["items"][0]["entry"]

    c2, o2, e2, _ = run("alpha", "run", "-rank(turnover)", "--universe", "ALL")
    assert c2 == 0, (o2, e2)
    entry_b = o2["data"]["items"][0]["entry"]

    # 2. 基于库内条目的快速因子报告（含 PNG 与离线 HTML）
    extra_html = tmp_path / "custom_factor.html"
    extra_png = tmp_path / "custom_factor.png"
    cf, of, ef, raw_bytes = run(
        "report",
        "factor",
        entry_a,
        "--html",
        str(extra_html),
        "--png",
        str(extra_png),
    )
    assert cf == 0, (of, ef)
    assert raw_bytes < 4096, f"CLI stdout 过大（{raw_bytes} B），可能撑爆 Agent 上下文"
    data_f = of["data"]
    assert data_f["kind"] == "factor"
    assert data_f["entry"] == entry_a
    assert data_f["id"].startswith("factor-")
    assert extra_html.is_file() and extra_png.is_file()
    assert extra_png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

    html_f = extra_html.read_text(encoding="utf-8")
    urls = set(re.findall(r"https?://[^\s\"'<>]+", html_f))
    assert urls <= {"http://www.w3.org/2000/svg"}
    embedded_f = _extract_embedded_json(html_f)
    assert embedded_f["kind"] == "factor"
    assert embedded_f["curves"]["dates"]
    # 严禁泄漏 TEST 期（2026-01-01 及之后）
    assert all(d < "2026-01-01" for d in embedded_f["curves"]["dates"])
    assert len(embedded_f["deciles"]["is"]) == 10

    # 3. 直接对原始表达式生成报告并叠加行业中性对比
    ce, oe, ee, _ = run(
        "report",
        "factor",
        "rank(close / ts_delay(close, 5))",
        "--universe",
        "ALL",
        "--compare-neutral",
        "--no-png",
    )
    assert ce == 0, (oe, ee)
    emb_expr = _extract_embedded_json(
        Path(oe["data"]["html"]).read_text(encoding="utf-8")
    )
    assert emb_expr["curves"]["compare"] is not None
    assert len(emb_expr["curves"]["compare"]["long_short"]) == len(
        emb_expr["curves"]["dates"]
    )

    # 4. 多因子对比报告（默认不含验证期）
    cc, oc, ec, cmp_bytes = run("report", "compare", entry_a, entry_b)
    assert cc == 0, (oc, ec)
    assert cmp_bytes < 4096
    assert oc["data"]["validation"] is False
    assert oc["data"]["count"] == 2
    assert Path(oc["data"]["png"]).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    emb_cmp = _extract_embedded_json(
        Path(oc["data"]["html"]).read_text(encoding="utf-8")
    )
    assert emb_cmp["meta"]["include_validation"] is False
    assert all(d < "2025-01-01" for d in emb_cmp["dates"])
    assert "__blend__" in emb_cmp["curves"]
    assert len(emb_cmp["correlation"]) == 2

    # 含验证期对比
    ccv, ocv, ecv, _ = run(
        "report", "compare", entry_a, entry_b, "--validation", "--no-png"
    )
    assert ccv == 0, (ocv, ecv)
    assert ocv["data"]["validation"] is True
    emb_cmp_v = _extract_embedded_json(
        Path(ocv["data"]["html"]).read_text(encoding="utf-8")
    )
    assert emb_cmp_v["meta"]["include_validation"] is True
    assert emb_cmp_v["split_index"] is not None

    # 5. 回测 Tearsheet 登记到报告中心
    from ashare.report import Tearsheet
    from test.report.helpers import build, make_case

    bt_json = tmp_path / "bt.json"
    bt_html = tmp_path / "bt.html"
    Tearsheet(build(make_case(T=80))).save_json(bt_json)
    cb, ob, eb, _ = run(
        "report",
        "html",
        str(bt_json),
        "--output",
        str(bt_html),
        "--register",
        "--title",
        "测试回测",
    )
    assert cb == 0, (ob, eb)
    assert ob["data"]["report_id"].startswith("backtest-")

    # 6. 统一索引查询
    cl, ol, el, _ = run("report", "list")
    assert cl == 0, (ol, el)
    assert ol["data"]["counts"] == {
        "factor": 2,
        "compare": 2,
        "backtest": 1,
        "all": 5,
    }
    assert ol["data"]["total"] == 5
