"""CL1 命令契约快照：本地计算走合成库，联网/服务转调只验证帮助和调用边界。"""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ashare.cli.registry import COMMANDS, FORWARDS

SNAPSHOTS = json.loads(Path(__file__).with_name("contracts.json").read_text())


@pytest.mark.parametrize("command", [c.name for c in COMMANDS])
def test_every_command_json_snapshot(
    command, cli, entry, cli_env, synthetic, monkeypatch
):
    import ashare.cli.forward as forward
    from ashare.cli.core import store

    extra = {
        "help": [],
        "guide": ["windows"],
        "status": [],
        "alpha check": ["ts_ir(turnover,20)"],
        "alpha run": ["rank(turnover)", "--no-save"],
        "alpha sweep": [
            "--expr",
            "-ts_std(turnover,[5,20])",
            "--workers",
            "1",
            "--threads",
            "2",
        ],
        "timing": ["guide"],
        "alpha test": [entry, "--once"],
        "alpha corr": [entry],
        "library list": [],
        "library show": [entry],
        "library series": [entry],
        "library compare": [entry],
        "library rename": [entry, "测试名称"],
        "library tag": [entry, "reviewed"],
        "library export": ["--output", str(cli_env / "library.json")],
        "data status": [],
        "data fields": [],
        "data field": ["close"],
        "data search": ["close"],
        "data quote": [synthetic.symbols[0]],
        "data locations": [],
        "backtest entry": [entry, "--settings", '{"top_n":3,"lots":"none"}'],
        "portfolio combine": [entry, "--expr", "-rank(turnover)", "--universe", "ALL"],
        "portfolio optimize": [
            entry,
            "--expr",
            "-rank(turnover)",
            "--universe",
            "ALL",
            "--rebalance",
            "quarter",
            "--lots",
            "none",
            "--no-png",
        ],
        "ml fuse": [
            entry,
            "--expr",
            "-rank(turnover)",
            "--models",
            "ridge,mlp",
            "--epochs",
            "3",
            "--universe",
            "ALL",
            "--retrain",
            "halfyear",
            "--backend",
            "numpy",
            "--no-png",
        ],
        "memory status": [],
        "memory log": [],
        "memory note": ["契约测试假设", "--family", "vol", "--status", "open"],
        "eval factor": ["rank(turnover)"],
        "mine run": ["--strategy", "enumerate", "--count", "1", "--screen-t", "999"],
        "mine status": [],
        "mine ledger": [],
        "mine unlock": ["missing"],
        "platform service": ["status"],
    }
    if command == "alpha import-views":
        path = cli_env / "views.jsonl"
        path.write_text(
            json.dumps({"expression": "-ts_std_dev(turnover,20)", "window": "TEST"})
            + "\n"
        )
        extra[command] = [str(path)]
    if command.startswith("jobs "):
        with store() as database:
            with database.connect() as db:
                job = db.execute(
                    "SELECT id FROM cli_jobs ORDER BY created LIMIT 1"
                ).fetchone()[0]
        extra[command] = [] if command == "jobs list" else [job]
    if command == "backtest weights":
        path = cli_env / "weights.npz"
        dates = np.array([d for d in synthetic.dates if d < "20260101"])[::10]
        np.savez(
            path,
            dates=dates,
            symbols=np.array(synthetic.symbols[:3]),
            weights=np.full((len(dates), 3), 0.25),
        )
        extra[command] = [str(path), "--settings", '{"lots":"none"}']
    if command in ("report show", "report html"):
        from ashare.report import Tearsheet
        from test.report.helpers import build, make_case

        path = cli_env / "report.json"
        Tearsheet(build(make_case(T=80))).save_json(path)
        extra[command] = [str(path)] + (
            ["--output", str(cli_env / "report.html")]
            if command.endswith("html")
            else []
        )
    if command == "report factor":
        extra[command] = [entry, "--no-png"]
    if command == "report compare":
        code2, out2, errs2 = cli("alpha", "run", "-rank(turnover)")
        assert code2 == 0, (out2, errs2)
        second = out2["data"]["items"][0]["entry"]
        extra[command] = [entry, second, "--no-png"]
    if command == "report list":
        extra[command] = []
    if command in FORWARDS:
        extra[command] = ["--", "--help"]
    if command == "paper report":
        paper = cli_env / "paper"
        paper.mkdir()
        (paper / "latest.json").write_text('{"account": {}, "fills": []}')
        extra[command] = ["--", str(paper)]
    if command == "btc catalog":
        extra[command] = ["--family", "price"]
    if command in ("btc sweep", "btc evaluate", "btc combine"):
        from test.crypto.btc_fixture import study_files

        dataset, _, path = study_files(cli_env / "btc")
        extra[command] = [
            str(path),
            "--data",
            str(dataset.root),
            "--name",
            "momentum_24h",
        ]
        if command == "btc combine":
            extra[command].extend(["--train-days", "14"])
    if command == "platform serve":
        # 服务调用不可阻塞测试；单独转调测试覆盖实际 argv。
        monkeypatch.setattr(
            forward,
            "run",
            lambda args: {
                "module": "ashare.platform.__main__",
                "result": {"text": "help"},
            },
        )
    if command == "platform service":
        monkeypatch.setattr(
            forward.subprocess,
            "run",
            lambda *a, **k: SimpleNamespace(returncode=0, stdout="state = running"),
        )
    code, output, errors = cli(*command.split(), *extra.get(command, []))
    expected = SNAPSHOTS[command]
    assert code == expected["exit"], (command, output, errors)
    if code:
        assert output is None
        assert sorted(errors[-1]) == expected["keys"]
        assert errors[-1]["error"] == expected["error"]
    else:
        assert sorted(output) == ["command", "data", "schema"]
        assert output["schema"] == "ashare.cli/1" and output["command"] == command
        assert sorted(output["data"]) == expected["keys"], output
    for error in errors:
        serialized = json.dumps(error)
        assert "Traceback" not in serialized and str(cli_env) not in serialized


def test_snapshots_cover_every_command():
    assert set(SNAPSHOTS) == {c.name for c in COMMANDS}


@pytest.mark.parametrize("command", [c.name for c in COMMANDS])
def test_every_command_usage_error_contract(command, cli):
    code, output, errors = cli(*command.split(), "--unexpected-cl1-argument")
    assert code == 1, (command, output, errors)
    assert output is None
    assert set(errors[-1]) == {"schema", "command", "error", "message", "hint"}
    assert "Traceback" not in json.dumps(errors)
