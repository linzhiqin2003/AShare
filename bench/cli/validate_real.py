"""CL1 实数验收：数据只读，结果库必须在本 worktree 的 tmp/ 副本上。"""

import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def same_arrays(observed, expected):
    assert set(observed) == set(expected), "存档数组清单不同"
    for key in expected:
        actual, reference = observed[key], expected[key]
        assert actual.shape == reference.shape and actual.dtype == reference.dtype, key
        assert actual.tobytes() == reference.tobytes(), key
    return len(expected)


def find_reference(path, expression_id, expected_settings):
    with closing(sqlite3.connect(path)) as db:
        db.row_factory = sqlite3.Row
        # summary 位于 runs；entries 只保存用于排序的摘要列。
        for row in db.execute(
            "SELECT e.*,r.summary FROM entries e JOIN runs r ON r.id=e.latest WHERE e.expression_id=?",
            (expression_id,),
        ):
            settings = json.loads(row["settings"])
            if all(
                settings.get(k, 1 if k == "rebalance" else None) == v
                for k, v in expected_settings.items()
            ):
                return dict(row)
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--results", type=Path, default=ROOT / "tmp/cl1-real/platform")
    args = parser.parse_args()
    data, target = args.data.resolve(), args.results.resolve()
    if not target.is_relative_to(ROOT / "tmp") or target.is_relative_to(data):
        parser.error("验收结果必须在本 worktree 的 tmp/ 中，且不能落到真实数据目录")
    source = data / "platform/results"
    before = digest(source / "platform.sqlite3")
    if target.exists():
        parser.error("副本目录已存在，请使用新的 --results")
    target.mkdir(parents=True)
    from ashare.cli.core import CLIError, readonly_uri, store

    # 复制已提交的 WAL 页，避免直接复制主文件而漏掉最近的试验。
    with (
        closing(
            sqlite3.connect(readonly_uri(source / "platform.sqlite3"), uri=True)
        ) as src,
        closing(sqlite3.connect(target / "platform.sqlite3")) as dst,
    ):
        src.backup(dst)
    shutil.copytree(source / "series", target / "series")
    environment = {
        **os.environ,
        "ASHARE_DATA_DIR": str(data),
        "ASHARE_PLATFORM_DIR": str(target),
        "MPLCONFIGDIR": str(ROOT / ".cache/mpl"),
        "GIT_OPTIONAL_LOCKS": "0",
        "POLARS_MAX_THREADS": "2",
        "RAYON_NUM_THREADS": "2",
    }
    os.environ.update(environment)
    import numpy as np

    from ashare.cli.alpha import reserve_test
    from ashare.cli.expressions import prepare

    expression = "-ts_std(turnover,20)"
    expected_digest = prepare(expression)[0][0].expression.digest
    from ashare.platform.config import expand_settings

    expected_settings = expand_settings(
        {"universe": "ALL", "group_neutralize": "industry"}
    )[0]
    reference = find_reference(
        target / "platform.sqlite3", expected_digest, expected_settings
    )
    reference_arrays = None
    if reference:
        with np.load(
            target / "series" / f"{reference['latest']}.npz", allow_pickle=False
        ) as f:
            reference_arrays = dict(f)

    def invoke(*argv):
        started = time.perf_counter()
        result = subprocess.run(
            [sys.executable, "-m", "ashare.cli", *argv, "--json"],
            cwd=ROOT / "tmp",
            env=environment,
            capture_output=True,
            text=True,
            timeout=300,
        )
        elapsed = time.perf_counter() - started
        if result.returncode:
            return result.returncode, None, elapsed
        return result.returncode, json.loads(result.stdout)["data"], elapsed

    timings = {}
    for name, argv in {
        "status": ["status"],
        "data_fields": ["data", "fields"],
        "data_quote": ["data", "quote", "000001.SZ"],
    }.items():
        times = []
        for _ in range(3):
            code, _, elapsed = invoke(*argv)
            assert code == 0, name
            times.append(round(elapsed, 4))
        timings[name] = times
    code, result, elapsed = invoke(
        "alpha",
        "run",
        expression,
        "--universe",
        "ALL",
        "--neutralize",
        "industry",
        "--chart",
        str(target.parent / "alpha.png"),
    )
    assert code == 0, "alpha run 失败；查看副本 cli_jobs，不输出原始行情或诊断"
    item = result["items"][0]
    # 任务书给出显示值；完整浮点指标及所有序列在下文与平台逐位核对。
    assert format(item["summary"]["is"]["sharpe"], ".3f") == "2.210"
    assert format(item["summary"]["validation"]["sharpe"], ".3f") == "2.281"
    with store() as database:
        actual = database.series(item["run"])
        saved = database.entry(item["entry"])
    holdings_matches = 0
    if reference_arrays:
        for part in ("is", "validation"):
            assert item["summary"][part] == json.loads(reference["summary"])[part]
        matches = same_arrays(actual, reference_arrays)
        archive = source / "holdings" / f"{reference['latest']}.npz"
        if archive.exists():
            copied = target / "holdings" / archive.name
            shutil.copy2(archive, copied)
            with (
                np.load(copied, allow_pickle=False) as expected,
                np.load(
                    target / "holdings" / f"{item['run']}.npz", allow_pickle=False
                ) as observed,
            ):
                holdings_matches = same_arrays(observed, expected)
    else:
        # 参考条目不存在时直接运行网页的公开计算入口；不能伪造既有参考。
        from ashare.cli.alpha import panel_for
        from ashare.platform.analysis import run_variant
        from ashare.platform.config import expand_settings
        from ashare.platform.holdings import archive_arrays

        variants = prepare(expression)[0]
        panel = panel_for(variants)
        settings = expand_settings({"universe": "ALL", "group_neutralize": "industry"})[
            0
        ]
        summary, reference_arrays = run_variant(variants[0].expression, panel, settings)
        for part in ("is", "validation"):
            assert item["summary"][part] == summary[part]
        expected_holdings = archive_arrays(reference_arrays)
        matches = same_arrays(actual, reference_arrays)
        with np.load(
            target / "holdings" / f"{item['run']}.npz", allow_pickle=False
        ) as observed:
            holdings_matches = same_arrays(observed, expected_holdings)
        del panel

    legacy = data / "research/alpha_try/test_views.jsonl"
    if legacy.exists():
        assert invoke("alpha", "import-views", str(legacy))[0] == 0
        # 即使源库缺少记录，也绝不通过执行真实 TEST 来验证拒绝行为。
        with store() as database:
            for expr in ("ts_ir(rank(close-open),20)", "-ts_std_dev(turnover,20)"):
                try:
                    reserve_test(database, prepare(expr)[0][0])
                except CLIError as error:
                    assert error.code == 3
                else:
                    raise AssertionError("缺少既有测试期预约")
    assert before == digest(source / "platform.sqlite3"), "真实结果库被改动"
    report = {
        "schema": "ashare.cli.real/1",
        "read_only_source_unchanged": True,
        "reference": "saved_platform_entry"
        if reference
        else "direct_platform_run_variant",
        "bitwise_arrays": matches,
        "bitwise_holdings_members": holdings_matches,
        "complete_metric_match": True,
        "is_sharpe": saved["summary"]["is"]["sharpe"],
        "validation_sharpe": saved["summary"]["validation"]["sharpe"],
        "alpha_run_seconds_with_chart": round(elapsed, 3),
        "cold_process_seconds": timings,
        "legacy_views_rejected": legacy.exists(),
        "chart": str((target.parent / "alpha.png").relative_to(ROOT)),
    }
    (ROOT / "bench/results/cli_real.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
