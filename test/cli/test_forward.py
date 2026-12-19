"""新模块转调与只读择时入口，全部使用临时目录或进程内替身。"""

import importlib
import json

import pytest


@pytest.mark.parametrize(
    "command,module,argv,expected",
    [
        (
            "spec",
            "ashare.data.spec.__main__",
            ["check", "PACKAGE"],
            ["check", "PACKAGE"],
        ),
        ("spec", "ashare.data.spec.__main__", ["seal", "PACKAGE"], ["seal", "PACKAGE"]),
        (
            "data sync-research",
            "ashare.data.__main__",
            ["--quarters", "8", "--root", "LOCAL"],
            ["--root", "LOCAL", "sync-research", "--quarters", "8"],
        ),
        (
            "data sync-equity",
            "ashare.data.__main__",
            ["--datasets", "slb_sec", "slb_len_mm", "--root", "LOCAL"],
            ["--root", "LOCAL", "sync-equity", "--datasets", "slb_sec", "slb_len_mm"],
        ),
        (
            "data export-fields",
            "ashare.data.__main__",
            ["--output-root", "PUBLISHED", "--root", "INPUT"],
            ["--root", "INPUT", "export-fields", "--output-root", "PUBLISHED"],
        ),
        (
            "data verify-research",
            "ashare.data.__main__",
            ["--datasets", "moneyflow", "--all-fields"],
            ["verify-research", "--datasets", "moneyflow", "--all-fields"],
        ),
        (
            "spec",
            "ashare.data.spec.__main__",
            ["export", "cn", "PACKAGE", "--root", "LOCAL"],
            ["export", "cn", "PACKAGE", "--root", "LOCAL"],
        ),
        (
            "crypto metrics",
            "ashare.data.crypto.metrics",
            ["verify", "--root", "LOCAL"],
            ["verify", "--root", "LOCAL"],
        ),
        (
            "data oss",
            "ashare.data.__main__",
            ["pull", "--dry-run"],
            ["oss", "pull", "--dry-run"],
        ),
        (
            "data oss",
            "ashare.data.__main__",
            ["push", "--dry-run"],
            ["oss", "push", "--dry-run"],
        ),
        (
            "paper plugins",
            "ashare.paper.ops.cli",
            ["list"],
            ["plugins", "list", "--json"],
        ),
        (
            "paper daily",
            "ashare.paper.ops.cli",
            ["reconcile", "--account", "A"],
            ["daily", "reconcile", "--account", "A"],
        ),
        (
            "paper run",
            "ashare.paper.__main__",
            ["--directory", "A"],
            ["start", "--directory", "A"],
        ),
        ("paper status", "ashare.paper.__main__", ["A"], ["status", "A"]),
    ],
)
def test_native_argv(cli, monkeypatch, command, module, argv, expected):
    calls = []

    def main(argv):
        calls.append(argv)
        print('{"ok":true}')
        return 0

    monkeypatch.setattr(importlib.import_module(module), "main", main)
    code, output, errors = cli(*command.split(), *argv)
    assert code == 0, errors
    assert calls == [expected]
    assert output["data"] == {"module": module, "result": {"ok": True}}


def test_real_readonly_entry_points(cli, cli_env, monkeypatch):
    import ashare.data.oss_sync as oss

    monkeypatch.setattr(oss.OssRunner, "cat_optional", lambda *a: None)
    code, out, errors = cli(
        "data",
        "oss",
        "status",
        "--bucket",
        "oss://example",
        "--scope",
        "cn-panel",
        "--root",
        cli_env,
    )
    assert code == 0, errors
    assert out["data"]["result"][0]["remote"] == "-"
    code, out, errors = cli("crypto", "metrics", "status", "--root", cli_env)
    assert code == 0 and out["data"]["result"]["built"] is False, errors
    code, out, errors = cli("paper", "plugins", "list")
    assert code == 0, errors
    assert "paper" in out["data"]["result"]["brokers"]
    code, out, errors = cli(
        "paper", "daily", "status", "--paper-dir", cli_env / "accounts"
    )
    assert code == 0 and "alerts" in out["data"]["result"], errors


def test_timing_check_never_reserves_ledger(cli, cli_env):
    from ashare.factor.timing.settings import STAGES, Settings

    path = cli_env / "study.json"
    config = dict(
        ledger="sealed.jsonl",
        symbol="BTCUSDT",
        trade_hour=0,
        horizon=1,
        validation_hash=None,
        confirmation_hash=None,
        stages={
            k: [f"{2020 + i}-01-01", f"{2021 + i}-01-01"] for i, k in enumerate(STAGES)
        },
    )
    path.write_text(json.dumps(config))
    code, out, errors = cli("timing", "check", path)
    assert code == 0, errors
    assert out["data"]["settings_hash"] == Settings.load(path).hash
    config["trade_hour"] = 24
    path.write_text(json.dumps(config))
    assert cli("timing", "check", path)[0] == 1
    assert not (cli_env / "sealed.jsonl").exists()


def test_help_exposes_nested_native_arguments(cli):
    code, output, errors = cli("help")
    assert code == 0, errors
    commands = {row["name"]: row["arguments"] for row in output["data"]["commands"]}
    for name, choices in {
        "spec": {"seal", "check", "export"},
        "paper plugins": {"list"},
        "paper daily": {"status", "reconcile", "nightly"},
    }.items():
        nested = next(
            row["subcommands"] for row in commands[name] if "subcommands" in row
        )
        assert choices <= nested.keys()
    assert any(row["flags"] == ["--scope"] for row in commands["data oss"])


def test_oss_subprocess_cannot_pollute_json(cli_env):
    import subprocess
    import sys

    # 原生工具可能绕过 redirect_stdout 直接写文件描述符，不能破坏 JSON 信封。
    probe = """import os
import ashare.data.oss_sync as oss
from ashare.cli import main
def native(argv):
    os.write(1, b'progress\\n')
    os.write(2, b'diagnostic\\n')
    print('{"ok": true}')
    return 0
oss.main = native
raise SystemExit(main(['data', 'oss', 'status', '--json', '--foreground']))
"""
    result = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=cli_env,
        text=True,
        capture_output=True,
        check=True,
    )
    assert json.loads(result.stdout)["data"]["result"] == {"ok": True}
    assert json.loads(result.stderr)["event"] == "job"


def test_spec_roundtrip(cli, cli_env, synthetic):
    package = cli_env / "package"
    code, out, errors = cli(
        "spec",
        "export",
        "cn",
        package,
        "--root",
        synthetic.root,
        "--start",
        "20240101",
        "--end",
        "20241231",
    )
    assert code == 0, errors
    exported = out["data"]["result"]
    assert exported["published"]
    code, out, errors = cli("spec", "check", package)
    assert code == 0 and out["data"]["result"]["ok"], errors
    code, out, errors = cli("spec", "seal", package)
    assert code == 0, errors
    assert out["data"]["result"]["version"] == exported["version"]
