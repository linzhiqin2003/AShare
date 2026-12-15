"""港股合成库的故障注入测试。每次调用启动一轮独立的串行 pytest。"""

import hashlib
import json
import re
import resource
import sys
import tempfile
import time
from contextlib import redirect_stdout
from pathlib import Path

import pytest

TESTS = (
    "test_verify_fails_on_each_fault",
    "test_verify_panel_catches_each_field",
    "test_verify_panel_catches_gap_cash_and_dropped_events",
)


class Reports:
    def __init__(self):
        self.roots = {}

    def pytest_runtest_teardown(self, item):
        root = item.funcargs["tmp_path"] / "root" / "hk"
        self.roots[item.nodeid] = root

    def digest(self):
        # 报告里的时间和本轮随机快照号每次不同。仅替换标识本次同步的编号，
        # 故障写入的 other 及所有检查明细都参与摘要。
        records = {}
        for node, root in sorted(self.roots.items()):
            path = root / "reports" / "overseas_verify.json"
            report = json.loads(path.read_bytes())
            assert report["verdict"] == "fail"
            report.pop("generated_at")
            report.pop("elapsed_seconds")
            if node.endswith("[factor_snapshot]"):
                examples = report["checks"]["factor_snapshot"]["examples"]
                assert examples
                for example in examples:
                    values = example["snapshots"]
                    assert len(values) == 2 and "other" in values
                    for i, value in enumerate(values):
                        if value != "other":
                            assert re.fullmatch(r"\d{8}T\d{6}-[a-f0-9]{6}", value)
                            values[i] = "run"
            records[node] = report
        assert len(records) == 24
        return hashlib.sha256(
            json.dumps(records, ensure_ascii=False, separators=(",", ":")).encode()
        ).hexdigest()


def measure():
    Path("tmp").mkdir(exist_ok=True)
    reports = Reports()
    with tempfile.TemporaryDirectory(dir="tmp") as d:
        args = ["-q", "-p", "randomly", "--randomly-seed=174", f"--basetemp={d}/runs"]
        args.extend(f"test/data/test_hk_data.py::{t}" for t in TESTS)
        with redirect_stdout(sys.stderr):
            start, cpu = time.perf_counter_ns(), time.process_time_ns()
            rc = pytest.main(args, plugins=[reports])
            cpu_ms = (time.process_time_ns() - cpu) / 1e6
            ms = (time.perf_counter_ns() - start) / 1e6
        if rc != 0:
            raise SystemExit(rc)
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return dict(
            name="hk_faults",
            ms=ms,
            cpu_ms=cpu_ms,
            rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
            reports=len(reports.roots),
            sha256=reports.digest(),
        )


if __name__ == "__main__":
    print(json.dumps([measure()], allow_nan=False))
