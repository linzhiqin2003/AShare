"""港股合成面板的篡改测试。每次调用启动一轮独立的串行 pytest。"""

import argparse
import hashlib
import json
import resource
import sys
import tempfile
import time
from contextlib import redirect_stdout
from pathlib import Path

import pytest

TESTS = (
    "test_verify_panel_catches_each_field",
    "test_verify_panel_catches_gap_cash_and_dropped_events",
)


class Reports:
    def __init__(self):
        self.roots = {}

    def pytest_runtest_teardown(self, item):
        root = item.funcargs["tmp_path"] / "root" / "hk"
        self.roots[item.nodeid] = root

    def digest(self, expected):
        # 忽略本次执行的生成时间和耗时，核对完整的其余内容及顺序。
        records = {}
        for node, root in sorted(self.roots.items()):
            path = root / "reports" / "overseas_verify.json"
            report = json.loads(path.read_bytes())
            assert report["verdict"] == "fail"
            report.pop("generated_at")
            report.pop("elapsed_seconds")
            records[node] = report
        assert len(records) == expected
        return hashlib.sha256(
            json.dumps(records, ensure_ascii=False, separators=(",", ":")).encode()
        ).hexdigest()


def measure(single=False):
    Path("tmp").mkdir(exist_ok=True)
    reports = Reports()
    with tempfile.TemporaryDirectory(dir="tmp") as d:
        args = ["-q", "-p", "randomly", "--randomly-seed=174", f"--basetemp={d}/runs"]
        if single:
            args.append(f"test/data/test_hk_data.py::{TESTS[0]}[split]")
        else:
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
            name="hk_split" if single else "hk_faults",
            ms=ms,
            cpu_ms=cpu_ms,
            rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
            reports=len(reports.roots),
            sha256=reports.digest(1 if single else 16),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--single", action="store_true", help="只复现一次拆股字段篡改")
    print(json.dumps([measure(parser.parse_args().single)], allow_nan=False))
