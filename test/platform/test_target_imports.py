"""用新进程检查普通选股和权重导入没有初始化优化求解器。"""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CASES = {
    "platform": """
from ashare.platform.backtest.engine import build_targets
plan = build_targets(scores, mask, np.arange(2), 2, 2)
assert plan.days.tolist() == [1]
assert plan.cols.tolist() == [1, 2]
assert plan.weights.tolist() == [0.5, 0.5]
""",
    "paper": """
from ashare.paper.ops.strategy import target_weights
assert target_weights(scores[0], mask[0], 2, ("A", "B", "C")) == {"B": 0.5, "C": 0.5}
""",
    "weights": """
from types import SimpleNamespace
from ashare.cli.backtest import weights
from ashare.cli.core import CLIError

f = Path(sys.argv[2]) / "bad.npz"
np.savez(f, dates=["20250101"], symbols=["A", "B", "C"], weights=scores)
try:
    weights(SimpleNamespace(path=f))
except CLIError as exc:
    assert "weights[K,N]" in str(exc)
else:
    raise AssertionError("权重行数错误未拒绝")
""",
}
SETUP = """
import sys
from pathlib import Path
import numpy as np
import ashare

assert Path(ashare.__file__).resolve().is_relative_to(Path(sys.argv[1]))
scores = np.array([[1., 3., 2.], [4., 0., 1.]])
mask = np.ones_like(scores, dtype=bool)
"""
CHECK = """
assert "cvxpy" not in sys.modules
assert "ashare.portfolio.solvers" not in sys.modules
from ashare import portfolio
assert "cvxpy" in sys.modules
targets = portfolio.top_equal_targets(scores, mask, [0, 1], 2)
assert type(targets) is portfolio.SparseTargets
assert type(targets).__module__ == "ashare.portfolio.construction"
assert targets.arrays()[2].tolist() == [1, 2, 0, 2]
"""


@pytest.mark.parametrize("case", CASES)
def test_target_without_solver(case, tmp_path):
    result = subprocess.run(
        [sys.executable, "-c", SETUP + CASES[case] + CHECK, str(ROOT), str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
