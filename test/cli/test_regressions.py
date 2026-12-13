"""来源：CL1 任务书的 spawn、口径、脱敏和测试期纪律事故。"""

import json
import subprocess
import sys

import numpy as np
import pytest


@pytest.mark.parametrize("name", ["open", "high", "low", "close", "volume", "vwap"])
def test_alpha_adjusts_once_and_quote_defaults_to_raw(cli, synthetic, name):
    import ashare.data
    from ashare.cli.expressions import prepare
    from ashare.factor import Evaluator, field
    from ashare.factor.formula import dsl
    from ashare.platform.language import parse

    # CL1 原分支曾把价格改回原始列。用实际送转后的合成行情核对数值与表达式身份。
    panel = ashare.data.open(synthetic.root).panel([name, "adj_factor"])
    i, j = np.argwhere(
        (panel["adj_factor"] != 1)
        & np.isfinite(panel["adj_factor"])
        & np.isfinite(panel[name])
        & (panel[name] > 0)
    )[0]
    raw, factor = float(panel[name][i, j]), float(panel["adj_factor"][i, j])
    adjusted = raw / factor if name == "volume" else raw * factor
    node = parse(name, factors={})[0].expression
    assert node == getattr(dsl, name) == prepare(name)[0][0].expression
    assert node != field(name)
    assert Evaluator().evaluate(node, panel)[i, j] == adjusted != raw
    for flags, value in (([], raw), (["--adjusted"], adjusted)):
        code, out, errors = cli(
            "data",
            "quote",
            panel.symbols[j],
            "--days",
            "1",
            "--end",
            panel.dates[i],
            *flags,
        )
        assert code == 0, errors
        assert out["data"]["adjusted"] is bool(flags)
        assert out["data"]["items"][0][name] == value
    guide = cli("guide", "fields")[1]["data"]["fields"]
    row = next(item for item in guide if item["name"] == name)
    assert "未复权" in row["quote"] and "自动复权" in row["alpha"]


def test_engine_accepts_external_targets():
    import inspect

    from ashare.platform.backtest.engine import run_window

    # CL1：外部权重应走网页同一函数，不复制费用/撮合/报告逻辑。
    assert "targets" in inspect.signature(run_window).parameters


@pytest.mark.parametrize(
    "old,new",
    [
        (
            "ts_ir(rank(close-open),20)",
            "ts_mean(rank(close-open),20)/ts_std(rank(close-open),20)",
        ),
        ("-ts_std_dev(turnover,20)", "-ts_std(turnover,20)"),
    ],
)
def test_registered_rewrites_share_identity(old, new):
    from ashare.cli.expressions import prepare

    before, info = prepare(old)
    after, _ = prepare(new)
    assert before[0].expression.digest == after[0].expression.digest
    assert len(info["rewrites"]) == 1


@pytest.mark.parametrize(
    "source,warn",
    [
        ("close/ts_delay(close,1)-1", False),
        ("close-ts_delay(close,1)", False),
        ("ts_delta(close,2)", False),
        ("p=close\np/ts_delay(p,1)", False),
        ("(close*adj_factor)/ts_delay(close*adj_factor,1)-1", True),
        ("close-open", False),
        ("volume / adj_factor", True),
        ("adj_factor * high", True),
    ],
)
def test_price_warning_only(source, warn):
    from ashare.cli.expressions import prepare
    from ashare.platform.language import parse

    variants, info = prepare(source)
    assert bool(info["warnings"]) == warn
    if warn:
        assert "重复复权" in info["warnings"][0]
    assert variants[0].expression.digest == parse(source)[0].expression.digest


def test_unknown_operator_lists_available(cli):
    code, _, errors = cli("alpha", "check", "ts_magic(close,20)")
    assert code == 1 and "ts_mean" in errors[-1]["hint"]


def test_once_requires_flag_and_records_canonical_digest(cli, entry):
    code, _, errors = cli("alpha", "test", entry)
    assert code == 3 and errors[-1]["error"] == "refused"
    assert cli("alpha", "test", entry, "--once")[0] == 0
    code, _, errors = cli(
        "alpha", "test", "-ts_std_dev(turnover,20)", "--once", "--universe", "TOP800"
    )
    assert code == 3 and errors[-1]["error"] == "refused"


def test_import_legacy_blocks_both_spellings(cli, cli_env):
    records = cli_env / "test_views.jsonl"
    sources = ["ts_ir(rank(close-open),20)", "-ts_std_dev(turnover,20)"]
    records.write_text(
        "\n".join(json.dumps({"expression": s, "window": "TEST"}) for s in sources * 2)
    )
    assert cli("alpha", "import-views", records)[1]["data"] == {
        "records": 4,
        "imported": 2,
        "duplicates": 2,
    }
    for source in [
        *sources,
        "ts_mean(rank(close-open),20)/ts_std(rank(close-open),20)",
        "-ts_std(turnover,20)",
    ]:
        assert cli("alpha", "test", source, "--once")[0] == 3


def test_failed_test_is_still_consumed(cli, monkeypatch):
    from ashare.factor import groupbt

    def fail(*a, **k):
        raise RuntimeError("injected")

    monkeypatch.setattr(groupbt, "run", fail)
    assert cli("alpha", "test", "rank(turnover)", "--once")[0] == 4
    assert cli("alpha", "test", "rank(turnover)", "--once")[0] == 3


def test_test_reservation_atomic(cli_env):
    from concurrent.futures import ThreadPoolExecutor

    from ashare.cli.alpha import reserve_test
    from ashare.cli.core import CLIError, store
    from ashare.cli.expressions import prepare

    with store() as database:
        variant = prepare("rank(turnover)")[0][0]

        def reserve(_):
            try:
                reserve_test(database, variant)
                return 0
            except CLIError as error:
                return error.code

        with ThreadPoolExecutor(max_workers=2) as pool:
            assert sorted(pool.map(reserve, range(2))) == [0, 3]


def test_full_panel_validation_is_bitwise_equal(cli_env):
    from ashare.cli.alpha import panel_for
    from ashare.cli.expressions import prepare
    from ashare.factor import Evaluator, groupbt
    from ashare.platform.analysis import run_variant
    from ashare.platform.config import expand_settings

    for source in ("-ts_std(turnover,20)", "ts_ir(rank(close-open),20)"):
        variants, _ = prepare(source)
        expression = variants[0].expression
        cut, full = panel_for(variants), panel_for(variants, full=True)
        a, b = (
            Evaluator().evaluate(expression, cut),
            Evaluator().evaluate(expression, full),
        )
        np.testing.assert_array_equal(
            a.view(np.uint64), b[: len(a)].view(np.uint64), strict=True
        )
        settings = expand_settings({"universe": "ALL", "group_neutralize": "industry"})[
            0
        ]
        _, arrays = run_variant(expression, cut, settings)
        result = groupbt.run(
            b, full, **(settings | {"sub_universes": False}), window=groupbt.VALIDATION
        )
        keep = np.asarray(result.dates) >= groupbt.VALIDATION[0]
        np.testing.assert_array_equal(
            arrays["validation.pnl.long_short"].view(np.uint64),
            result.pnl["long_short"][keep].view(np.uint64),
            strict=True,
        )
        np.testing.assert_array_equal(
            arrays["validation.groups"].view(np.uint64),
            result.group_pnl[:, keep].copy().view(np.uint64),
            strict=True,
        )


def test_unguarded_script_runs_once_without_spawn(cli_env):
    # 来源：用户未写 __main__ guard 导致 Manager 递归提交八次；直接调用 main 也应只有一个任务。
    path = cli_env / "unguarded.py"
    path.write_text(
        "from ashare.cli import main\nraise SystemExit(main(['alpha','run','-ts_std(turnover,20)','--json','--foreground']))\n"
    )
    result = subprocess.run(
        [sys.executable, str(path)],
        capture_output=True,
        text=True,
        timeout=60,
        cwd=cli_env,
    )
    assert result.returncode == 0, result.stderr
    from ashare.cli.core import store

    with store() as database:
        with database.connect() as db:
            assert db.execute("SELECT count(*) FROM jobs").fetchone()[0] == 1
            assert db.execute("SELECT count(*) FROM runs").fetchone()[0] == 1


@pytest.mark.parametrize(
    "error,code",
    [
        (ValueError("bad"), 1),
        (FileNotFoundError("/private/secret/file"), 2),
        (RuntimeError("private failure"), 4),
        (KeyboardInterrupt(), 3),
    ],
)
def test_error_mapping(error, code):
    from ashare.cli.core import classify

    assert classify(error).code == code


def test_error_redaction(cli, monkeypatch, cli_env):
    import ashare.cli.core as core

    monkeypatch.setenv("PRIVATE_API_KEY", "example-test-secret")

    private = str(cli_env / "example" / "private.py")

    def fail(args):
        raise ValueError(f"failure {private} C:\\private\\file example-test-secret")

    monkeypatch.setattr(core, "dispatch", fail)
    code, out, errors = cli("status")
    text = json.dumps(errors)
    assert code == 1 and out is None
    assert (
        "Traceback" not in text
        and str(cli_env) not in text
        and "private.py" not in text
        and "C:" not in text
        and "example-test-secret" not in text
    )
    assert "<path>" in text and "<redacted>" in text


def test_registry_covers_parser_and_handlers():
    import argparse
    import importlib

    from ashare.cli.core import make_parser
    from ashare.cli.registry import COMMANDS, REGISTRY

    actual = []

    def walk(parser):
        if parser.get_default("command"):
            actual.append(parser.get_default("command"))
        for action in parser._actions:
            if isinstance(action, argparse._SubParsersAction):
                for child in action.choices.values():
                    walk(child)

    walk(make_parser())
    assert sorted(actual) == sorted(REGISTRY)
    assert len(REGISTRY) == len(COMMANDS)
    for command in COMMANDS:
        module, name = command.handler.split(":")
        assert callable(getattr(importlib.import_module("ashare.cli." + module), name))


def test_help_is_registry(cli):
    from ashare.cli.registry import COMMANDS

    code, output, _ = cli("help")
    assert code == 0
    assert output["data"]["commands"] == [c.describe() for c in COMMANDS]


def test_status_fields_quote_do_not_open_full_panel(cli, monkeypatch, synthetic):
    import ashare.data

    monkeypatch.setattr(
        ashare.data, "open", lambda *a, **k: pytest.fail("full data open")
    )
    for args in [
        ("status",),
        ("data", "fields"),
        ("data", "quote", synthetic.symbols[0]),
    ]:
        code, out, errors = cli(*args)
        assert code == 0, errors
        assert out["schema"] == "ashare.cli/1"


def test_ir_window_scan_is_paired_not_cartesian():
    from ashare.cli.expressions import prepare

    variants, _ = prepare("ts_ir(turnover,[10,20])")
    assert len(variants) == 2
    expected = [
        prepare(f"ts_mean(turnover,{d})/ts_std(turnover,{d})")[0][0].expression.digest
        for d in (10, 20)
    ]
    assert [v.expression.digest for v in variants] == expected


def test_expression_correlation_never_inserts_temporary_entries(cli, monkeypatch):
    from ashare.platform.storage import Store

    def check_store(self, *args, **kwargs):
        with self.connect() as db:
            assert db.execute("SELECT count(*) FROM entries").fetchone()[0] == 0
        return []

    monkeypatch.setattr(Store, "correlations", check_store)
    code, out, err = cli("alpha", "corr", "rank(turnover)")
    assert code == 0, (out, err)


def test_alias_rewrite_cannot_bypass_ast_resource_limit():
    # 来源：CL1 检查改写边界，嵌套 ts_ir 会倍增 AST，仍须受平台资源上限约束。
    from ashare.cli.expressions import prepare
    from ashare.platform.language import ExpressionError

    source = "ts_ir(" * 8 + "turnover" + ",20)" * 8
    with pytest.raises(ExpressionError):
        prepare(source)
