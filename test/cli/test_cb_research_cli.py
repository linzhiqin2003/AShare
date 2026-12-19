"""验证批量入口的参数、文件和输出。"""

import json
from types import SimpleNamespace

from test.factor.test_cb_research import DAYS, sample


def test_cb_cli(cli, tmp_path, monkeypatch):
    monkeypatch.setattr("ashare.data.open", lambda root: SimpleNamespace(funds=sample))
    expr = tmp_path / "expressions.txt"
    expr.write_text("# 样例\n-conversion_premium\nts_mean(close,[2,3])\n")
    clauses = tmp_path / "clauses.json"
    clauses.write_text(
        json.dumps(
            [
                dict(
                    symbol="113001.SH",
                    kind="call",
                    announced=DAYS[0],
                    start=DAYS[0],
                    end=DAYS[-1],
                    window=3,
                    required=2,
                    ratio=1.3,
                )
            ]
        )
    )
    target = tmp_path / "results.json"
    code, out, errors = cli(
        "cb",
        "research",
        "--file",
        expr,
        "--expr",
        "call_progress",
        "--clauses",
        clauses,
        "--start",
        DAYS[0],
        "--end",
        DAYS[-1],
        "--groups",
        2,
        "--horizons",
        "1,2",
        "--rebalance",
        "day",
        "--curves",
        "--output",
        target,
    )
    assert code == 0, (errors, cli.failures)
    assert out["command"] == "cb research"
    assert out["data"]["trials"] == 4
    report = json.loads(target.read_text())
    assert report["dates"] == DAYS
    assert report["config"]["clauses"][0]["ratio"] == 1.3
    assert any("逐券条款" in note for note in report["warnings"])
    assert len(report["items"]) == 4
    assert cli("cb", "research", "--expr", "delist")[0] == 1
    assert cli("cb", "research", "--expr", "open", "--end", "20250101")[0] == 1
