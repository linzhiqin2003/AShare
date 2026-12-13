"""CL1：所有可写数据都在临时目录，行情来自合成库。"""

import json
import traceback

import pytest

from test.fixtures.synthetic_datadir import cached_datadir


@pytest.fixture(scope="session")
def synthetic():
    return cached_datadir()


@pytest.fixture
def cli_env(tmp_path, monkeypatch, synthetic):
    monkeypatch.setenv("ASHARE_DATA_DIR", str(synthetic.root))
    monkeypatch.setenv("ASHARE_PLATFORM_DIR", str(tmp_path / "platform"))
    monkeypatch.setenv("ASHARE_MINING_DIR", str(tmp_path / "mining"))
    return tmp_path


@pytest.fixture
def cli(cli_env, capsys, monkeypatch):
    from ashare.cli import core, main

    failures = []
    original = core.classify

    def record(error):
        failures.append(core.redact(traceback.format_exc()))
        return original(error)

    monkeypatch.setattr(core, "classify", record)

    def run(*args):
        failures.clear()
        code = main([*map(str, args), "--json", "--foreground"])
        captured = capsys.readouterr()
        stdout = json.loads(captured.out) if captured.out.strip() else None
        errors = [
            json.loads(line) for line in captured.err.splitlines() if line.strip()
        ]
        return code, stdout, errors

    run.failures = failures
    return run


@pytest.fixture
def entry(cli):
    code, out, err = cli(
        "alpha",
        "run",
        "-ts_std(turnover, 20)",
        "--universe",
        "ALL",
        "--neutralize",
        "industry",
    )
    assert code == 0, (out, err, cli.failures)
    return out["data"]["items"][0]["entry"]
