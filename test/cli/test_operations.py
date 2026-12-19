"""CL1 开发发现的边界与接线回归。"""

import json
import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest


def test_install_wrapper_and_uninstall_only_in_temp(cli_env, synthetic):
    from bench.cli.install import REPOSITORY, script

    folder = cli_env / "bin with spaces"
    result = subprocess.run(
        ["make", "install-cli", f"CLI_BIN_DIR={folder}"],
        cwd=REPOSITORY,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    wrapper = folder / "ashare"
    assert wrapper.read_text() == script()
    environment = os.environ.get("UV_PROJECT_ENVIRONMENT") or ".venv"
    assert str(REPOSITORY / environment / "bin/python") in wrapper.read_text()
    assert str(REPOSITORY / "data") in wrapper.read_text()
    result = subprocess.run(
        [str(wrapper), "data", "quote", synthetic.symbols[0], "--json"],
        cwd=cli_env,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["data"]["version"] == synthetic.version
    result = subprocess.run(
        ["make", "uninstall-cli", f"CLI_BIN_DIR={folder}"],
        cwd=REPOSITORY,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0 and not wrapper.exists()


def test_default_result_location_matches_service(monkeypatch, tmp_path):
    from ashare.cli.core import result_root
    from ashare.platform.config import platform_dir

    monkeypatch.setenv("ASHARE_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("ASHARE_PLATFORM_DIR", raising=False)
    assert result_root() == tmp_path / "platform/results" == platform_dir(service=True)
    monkeypatch.setenv("ASHARE_PLATFORM_DIR", str(tmp_path / "copy"))
    assert result_root() == tmp_path / "copy"


def test_cli_result_visible_to_web_store(cli, entry):
    from ashare.cli.core import store
    from ashare.factor import groupbt
    from ashare.paths import data_root
    from ashare.platform.analysis import run_variant
    from ashare.platform.holdings import archive_arrays
    from ashare.platform.language import parse
    from ashare.platform.runner import PanelCache

    with store() as database:
        saved = database.entry(entry)
        arrays = database.series(saved["latest"])
        panel = PanelCache(str(data_root()))
        expression = parse(saved["source"])[0].expression
        panel.ensure(set(groupbt.FIELDS) | set(expression.fields))
        summary, expected = run_variant(expression, panel, saved["settings"])
        expected_holdings = archive_arrays(expected)
        for part in ("is", "validation"):
            assert saved["summary"][part] == summary[part]
        assert arrays.keys() == expected.keys()
        for key in expected:
            np.testing.assert_array_equal(arrays[key], expected[key], strict=True)
            assert arrays[key].tobytes() == expected[key].tobytes(), key
        # Store 按平台协议把持仓移入独立档案，不能误认为仍在日序列文件内。
        with np.load(database.root / "holdings" / f"{saved['latest']}.npz") as archive:
            assert set(archive.files) == set(expected_holdings)
            for key, expected_array in expected_holdings.items():
                observed = archive[key]
                assert observed.dtype == expected_array.dtype
                assert observed.shape == expected_array.shape
                assert observed.tobytes() == expected_array.tobytes(), key
        assert database.library()["total"] == 1


def test_no_save_keeps_library_unchanged(cli):
    assert cli("alpha", "run", "rank(turnover)", "--no-save")[0] == 0
    assert cli("library", "list")[1]["data"]["total"] == 0


def test_list_scans_and_names(cli):
    code, out, err = cli(
        "alpha",
        "run",
        "-ts_std(turnover,[10,20])",
        "--neutralize",
        "none,industry",
        "--name",
        "低波",
    )
    assert code == 0, err
    assert len(out["data"]["items"]) == 4
    assert len({r["entry"] for r in out["data"]["items"]}) == 4
    code, out, _ = cli("library", "list", "--group", "expression")
    assert len(out["data"]["groups"]) == 2 and out["data"]["total"] == 4


def test_export_roundtrip_preserves_float64(cli, entry, cli_env):
    path = cli_env / "series.json"
    code, out, errors = cli(
        "library",
        "series",
        entry,
        "--part",
        "validation",
        "--view",
        "all",
        "--output",
        path,
    )
    assert code == 0, errors
    from ashare.cli.core import store

    with store() as database:
        arrays = database.series(database.entry(entry)["latest"])
    rows = json.loads(path.read_text())["items"]
    actual = np.array(
        [r["long_short"] if r["long_short"] is not None else np.nan for r in rows]
    )
    np.testing.assert_array_equal(
        actual, arrays["validation.pnl.long_short"], strict=True
    )
    assert all(f"G{i}" in rows[0] for i in range(1, 11))


def test_forward_dispatch_calls_existing_function(cli, monkeypatch):
    import ashare.data.crypto.__main__ as original

    called = []

    def main(argv=None):
        called.append(argv)
        print('{"version":"synthetic"}')
        return 0

    monkeypatch.setattr(original, "main", main)
    code, out, err = cli("crypto", "build", "--", "--allow-missing")
    assert code == 0, err
    assert called == [["build", "--allow-missing"]]
    assert out["data"]["result"] == {"version": "synthetic"}


def test_negative_expression_and_global_flags_anywhere(cli):
    for args in [
        ("alpha", "check", "-ts_std(turnover,20)"),
        ("--json", "alpha", "check", "-close"),
    ]:
        assert cli(*args)[0] == 0


def test_missing_data_exit_two(cli, monkeypatch, tmp_path):
    monkeypatch.setenv("ASHARE_DATA_DIR", str(tmp_path / "absent"))
    code, out, errors = cli("alpha", "run", "rank(turnover)")
    assert code == 2 and out is None
    assert errors[-1]["error"] == "data_unavailable"


def test_queue_serializes_and_cancel_running(cli_env):
    # 来源 CL1 同时只能一个重任务；两个独立进程使用同一结果库，不能靠进程内锁。
    script = cli_env / "worker.py"
    script.write_text("""import time, sys
from types import SimpleNamespace
from ashare.cli.jobs import execute
from ashare.cli.core import configure
configure()
def task(args):
    print("START", flush=True)
    time.sleep(5)
    print("END", flush=True)
    return {"ok": True}
try:
    execute(SimpleNamespace(command="probe", json=True, foreground=True), task)
except KeyboardInterrupt:
    sys.exit(3)
""")
    first = subprocess.Popen(
        [sys.executable, str(script)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    second = None
    try:
        first_id = json.loads(first.stderr.readline())["id"]
        assert first.stdout.readline().strip() == "START"
        second = subprocess.Popen(
            [sys.executable, str(script)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        second_id = json.loads(second.stderr.readline())["id"]
        from ashare.cli.jobs import cancel, show

        assert show(SimpleNamespace(job=second_id))["status"] == "queued"
        cancel(SimpleNamespace(job=second_id))
        assert second.wait(timeout=10) == 3
        cancel(SimpleNamespace(job=first_id))
        assert first.wait(timeout=10) == 3
        assert show(SimpleNamespace(job=first_id))["status"] == "cancelled"
    finally:
        for process in (first, second):
            if process and process.poll() is None:
                process.kill()
                process.wait(timeout=5)


def test_diagnostics_never_load_test_rows(cli, monkeypatch):
    from ashare.factor.evaluate import FactorEvaluator

    original = FactorEvaluator.evaluate
    seen = []

    def checked(self, values, *args, **kwargs):
        seen.append(str(self.panel.dates[-1]))
        return original(self, values, *args, **kwargs)

    monkeypatch.setattr(FactorEvaluator, "evaluate", checked)
    assert cli("eval", "factor", "rank(turnover)")[0] == 0
    assert seen and all(d < "20260101" for d in seen)


def test_import_is_atomic_when_later_record_invalid(cli, cli_env):
    records = cli_env / "views-bad.jsonl"
    records.write_text('{"expression":"rank(turnover)"}\n{"wrong":"invalid"}\n')
    assert cli("alpha", "import-views", records)[0] == 1
    from ashare.cli.core import store

    with store() as database:
        with database.connect() as db:
            assert db.execute("SELECT count(*) FROM cli_test_views").fetchone()[0] == 0


def test_test_series_export_does_not_rerun(cli, entry, cli_env, monkeypatch):
    assert cli("alpha", "test", entry, "--once")[0] == 0
    from ashare.factor import groupbt

    monkeypatch.setattr(
        groupbt, "run", lambda *a, **k: pytest.fail("reran test window")
    )
    code, out, err = cli(
        "library", "series", entry, "--part", "test", "--view", "groups"
    )
    assert code == 0, err
    assert out["data"]["items"] and all(
        r["date"] >= "20260101" for r in out["data"]["items"]
    )


def test_mine_resume_and_unlock_once(cli):
    code, out, errors = cli(
        "mine", "run", "--strategy", "enumerate", "--count", "1", "--screen-t", "999"
    )
    assert code == 0, errors
    key = out["data"]["summary"]["search_id"]
    code, again, errors = cli(
        "mine", "run", "--strategy", "enumerate", "--count", "1", "--screen-t", "999"
    )
    assert code == 0, errors
    assert again["data"]["summary"]["search_id"] == key
    assert cli("mine", "unlock", key, "--once")[0] == 0
    assert cli("mine", "unlock", key, "--once")[0] == 3


def test_llm_search_snapshot_can_unlock_without_network(cli, cli_env, monkeypatch):
    import ashare.factor.mining.llm.__main__ as llm
    from ashare.factor.mining.llm import strategy
    from test.factor.test_mining_llm import Scripted, answer

    # TMPDIR 可以位于工作树内部。只有本例的私有临时目录可以存放转写记录。
    private = cli_env / "mining"
    monkeypatch.setattr(strategy, "DEFAULT_DATA_ROOT", private)
    with pytest.raises(ValueError, match="不能写进仓库"):
        strategy.check_location(strategy._REPO / "docs" / "transcript.jsonl")

    monkeypatch.setattr(
        llm, "_client", lambda args: Scripted([answer("ts_rank(volume, window=20)")])
    )
    code, out, errors = cli(
        "mine",
        "run",
        "--strategy",
        "llm",
        "--llm-args",
        "--synthetic --days 350 --stocks 48 --rounds 1 --batch 1 --screen-t 999 --memory off",
    )
    assert code == 0, errors
    assert len(list((private / "llm").glob("*.jsonl"))) == 1
    key = out["data"]["summary"]["search_id"]
    assert cli("mine", "unlock", key, "--once")[0] == 0
    assert cli("mine", "unlock", key, "--once")[0] == 3


def test_job_database_allows_store_initialization_with_active_reader(cli_env):
    # 来源：第一轮 CLI 契约在 data fields 的前置 alpha run 偶发计算失败；
    # job heartbeat 可能在 Store 切换 WAL 的瞬间占有读锁。先确定性复现这条竞争窗口。
    import sqlite3

    from ashare.cli.core import result_root, store
    from ashare.cli.jobs import connect

    with connect(write=True) as db:
        assert db.execute("SELECT count(*) FROM cli_jobs").fetchone()[0] == 0
    reader = sqlite3.connect(result_root() / "platform.sqlite3")
    try:
        reader.execute("BEGIN")
        reader.execute("SELECT * FROM cli_jobs").fetchall()
        with store() as database:
            assert database.trials() == 0
    finally:
        reader.close()


def test_export_includes_all_pages(cli, cli_env):
    assert cli("alpha", "run", "ts_mean(turnover,[5,10,20])")[0] == 0
    path = cli_env / "all.json"
    code, out, errors = cli("library", "export", "--limit", "1", "--output", path)
    assert code == 0, errors
    assert out["data"]["exported"] == 3
    assert len(json.loads(path.read_text())["items"]) == 3


def test_backend_value_error_is_calculation_failure(cli, monkeypatch):
    from ashare.platform import analysis

    def fail(*args, **kwargs):
        raise ValueError("所选研究窗口没有有效收益")

    monkeypatch.setattr(analysis, "run_variant", fail)
    code, _, errors = cli("alpha", "run", "rank(turnover)")
    assert code == 4 and errors[-1]["error"] == "calculation"


def test_chart_uses_simple_sum_ten_groups_and_direct_labels(
    cli, entry, cli_env, monkeypatch
):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import ashare.data
    from ashare.cli.charts import alpha_chart
    from ashare.cli.core import store

    with store() as database:
        row = database.entry(entry)
        arrays = database.series(row["latest"])
    captured = []
    original = plt.subplots

    def capture(*args, **kwargs):
        result = original(*args, **kwargs)
        captured.append(result)
        return result

    monkeypatch.setattr(plt, "subplots", capture)
    path = cli_env / "chart.png"
    # 两组相同数据用于检验重合终点的标签避让。
    rows = [
        (row["settings"] | {"group_neutralize": neutral}, row["summary"], arrays)
        for neutral in (None, "industry")
    ]
    alpha_chart(rows, ashare.data.open(), path, "合成因子")
    assert path.stat().st_size > 1000
    fig, (left, right) = captured[0]
    expected = np.cumsum(
        np.nan_to_num(
            np.concatenate(
                [arrays[f"{part}.pnl.long_short"] for part in ("is", "validation")]
            )
        )
    )
    np.testing.assert_array_equal(left.lines[0].get_ydata(), expected)
    assert (
        len(right.patches) == 20
        and left.get_legend() is None
        and right.get_legend() is None
    )
    assert [label.get_text() for label in right.get_xticklabels()] == [
        f"G{i}" for i in range(1, 11)
    ]
    assert any("夏普" in text.get_text() for text in left.texts)
    assert left.patches and plt.rcParams["font.sans-serif"][:2] == [
        "PingFang SC",
        "Hiragino Sans GB",
    ]
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.text import Text

    # 保存并关闭后的画布不保证仍有 renderer；按 PNG 的 dpi 重新渲染文字本体。
    fig.set_dpi(180)
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    renderer = canvas.get_renderer()
    labels = [
        Text.get_window_extent(text, renderer=renderer)
        for text in left.texts
        if "夏普" in text.get_text() or text.get_text() == "上证指数"
    ]
    for i, label in enumerate(labels):
        assert all(not label.overlaps(other) for other in labels[i + 1 :]), [
            box.bounds for box in labels
        ]


def test_status_can_read_result_database_in_readonly_directory(cli, cli_env):
    # 来源：CL1 实库预检，SQLite WAL 模式的空 sidecar 在只读目录上无法创建。
    from ashare.cli.core import result_root, store

    with store():
        pass
    folder = result_root()
    before = sorted(p.name for p in folder.iterdir())
    folder.chmod(0o500)
    try:
        code, out, errors = cli("status")
        assert code == 0, (out, errors, cli.failures)
        assert sorted(p.name for p in folder.iterdir()) == before
    finally:
        folder.chmod(0o700)


def test_real_validator_reads_summary_from_run_table(cli, entry):
    # 来源：CL1 持仓补验，entries 无 summary 列，验收器必须连接 runs。
    from ashare.cli.core import store
    from bench.cli.validate_real import find_reference

    with store() as database:
        saved = database.entry(entry)
        reference = find_reference(
            database.root / "platform.sqlite3",
            saved["expression_id"],
            saved["settings"],
        )
    assert reference["id"] == entry
    assert json.loads(reference["summary"]) == saved["summary"]


def test_sleep_recovery_keeps_queue_order_and_honors_cancellation(cli_env):
    """系统睡眠超过心跳期限，仍活着的任务须能恢复，且不能改写别人的状态。"""
    from ashare.cli.jobs import _reap, _touch, connect

    own = os.getpid()
    with connect(True) as db:
        for seq, (key, state, pid, cancelled) in enumerate(
            [
                ("active", "running", own, 0),
                ("first", "queued", own, 0),
                ("second", "queued", own, 0),
                ("other", "interrupted", own + 1, 0),
                ("requested", "interrupted", own, 1),
                ("failed", "failed", own, 0),
                ("complete", "complete", own, 0),
                ("cancelled", "cancelled", own, 1),
            ]
        ):
            db.execute(
                "INSERT INTO cli_jobs(id, command, status, created, updated, pid, cancel_requested) "
                "VALUES (?, 'data export-fields', ?, ?, 1, ?, ?)",
                (key, state, seq, pid, cancelled),
            )
        _reap(db)
        assert (
            db.execute(
                "SELECT count(*) FROM cli_jobs WHERE status='interrupted'"
            ).fetchone()[0]
            == 5
        )
        _touch(db, "second", "queued")
        _touch(db, "first", "queued")
        _touch(db, "active", "running")
        # 较早的心跳不能把正常运行中的进程退回队列。
        _touch(db, "active", "queued")
        for other in ("other", "requested", "failed", "complete", "cancelled"):
            _touch(db, other, "queued")
        _reap(db)
        assert [
            r[0]
            for r in db.execute(
                "SELECT id FROM cli_jobs WHERE status='queued' ORDER BY created"
            )
        ] == ["first", "second"]
        assert dict(db.execute("SELECT id,status FROM cli_jobs")) == {
            "first": "queued",
            "second": "queued",
            "active": "running",
            "other": "interrupted",
            "requested": "interrupted",
            "complete": "complete",
            "failed": "failed",
            "cancelled": "cancelled",
        }
