"""全量 GPU CLI 的身份、因果边界、复核范围和最终名单。"""

import numpy as np
import pytest

from ashare.cli import sweep
from ashare.factor import Evaluator, groupbt
from ashare.factor.mining.gpu import GpuUnavailable, available, backend
from ashare.factor.mining.gpu.full import FullSweep
from test.cli.test_sweep import sweep as run_sweep

ok, why = available()
gpu = pytest.mark.skipif(not ok, reason=f"GPU 不可用 {why}")


@pytest.mark.parametrize(
    "opts",
    [
        ["--cpu-verify", "all"],
        ["--gpu", "--cpu-verify", "10"],
        ["--gpu-full", "--gpu"],
        ["--gpu-full", "--gpu-margin", ".5"],
        ["--gpu-full", "--gpu-top", "3"],
        ["--gpu-full", "--full"],
        *[["--gpu-full", "--cpu-verify", v] for v in ("-1", "1.5", "nan", "0", "")],
    ],
)
def test_reject_bad_options_before_panel(cli, monkeypatch, opts):
    monkeypatch.setattr(
        sweep, "PanelCache", lambda *a, **kw: pytest.fail("打开了真实面板")
    )
    code, out, err = cli("alpha", "sweep", "--expr", "close", *opts)
    assert code == 1 and out is None and err[-1]["error"] == "usage"


def test_unavailable_does_not_run_cpu(cli, monkeypatch):
    def fail():
        raise GpuUnavailable("测试设备缺失")

    monkeypatch.setattr(backend, "probe", fail)
    monkeypatch.setattr(
        sweep, "_simulate", lambda *a, **kw: pytest.fail("静默执行 CPU")
    )
    code, out, err = cli(
        "alpha", "sweep", "--expr", "close", "--gpu-full", "--cpu-verify", "all"
    )
    assert code == 2 and out is None and err[-1]["error"] == "gpu_unavailable"


def identity(row):
    return tuple(
        row[k] for k in ("expr", "universe", "neutralize", "decay", "rebalance")
    )


@gpu
@pytest.mark.parametrize("trade_at", ["open", "close"])
def test_complete_grid_no_cpu_and_no_lookahead(cli, monkeypatch, trade_at):
    opts = [
        "--expr",
        "-ts_std(turnover,[5,20])",
        "--expr",
        "rank(close)",
        "--universe",
        "TOP1800,TOP800,ALL",
        "--neutralize",
        "none,cap,industry,cap+industry",
        "--decay",
        "0,6",
        "--rebalance",
        "1,5",
        "--max-turnover",
        "5",
        "--trade-at",
        trade_at,
        "--top",
        "200",
    ]
    reference = run_sweep(cli, *opts)

    def forbidden(*a, **kw):
        pytest.fail("全量 GPU 不得调用 CPU 求值、回测或粗筛")

    for target, name in [
        (Evaluator, "evaluate_many"),
        (groupbt, "run_many"),
        (sweep, "_gpu_prefilter"),
        (sweep, "_simulate"),
    ]:
        monkeypatch.setattr(target, name, forbidden)
    orig = FullSweep.run_full

    def trace(self, *args, **kwargs):
        assert self.cut.dates[-1] < groupbt.IS[1]
        return orig(self, *args, **kwargs)

    monkeypatch.setattr(FullSweep, "run_full", trace)
    actual = run_sweep(cli, *opts, "--gpu-full")
    assert actual["gpu"]["gpu_backtested"] == actual["total_sims"] == 144
    assert actual["gpu"]["cpu_rechecked"] == 0
    assert actual["timing"]["evaluate"] == actual["timing"]["backtest"] == 0
    assert actual["passed_count"] == reference["passed_count"] > 0
    expected = {identity(r): r["is"] for r in reference["survivors"]}
    got = {identity(r): r["is"] for r in actual["survivors"]}
    assert expected.keys() == got.keys()
    for key, a in expected.items():
        assert a.keys() == got[key].keys()
        for metric, v in a.items():
            b = got[key][metric]
            if v is None:
                assert b is None
            elif metric in ("n_years", "pos_years"):
                assert b == v
            else:
                np.testing.assert_allclose(
                    b,
                    v,
                    atol=0.001 if metric != "margin" else 0.01,
                    rtol=0,
                    err_msg=str((key, metric)),
                )


@gpu
def test_review_all_uses_cpu_even_if_gpu_rejected_everything(cli, monkeypatch):
    opts = [
        "--expr",
        "-ts_std(turnover,[5,20])",
        "--max-corr",
        ".97",
        "--max-turnover",
        "2",
        "--top",
        "4",
        "--validate-top",
        "1",
    ]
    reference = run_sweep(cli, *opts)
    run = FullSweep.run_full

    def reject(self, variants, candidates):
        result = run(self, variants, candidates)
        for r in candidates:
            r["is"]["sharpe"] = None
        return result

    monkeypatch.setattr(FullSweep, "run_full", reject)
    actual = run_sweep(cli, *opts, "--gpu-full", "--cpu-verify", "all")
    assert actual["gpu"]["gpu_passed"] == 0
    comparison = actual["gpu"]["verification"]
    assert comparison["missing_mismatches"] == 12
    assert comparison["cpu_only_passed"] == reference["passed_count"]
    assert comparison["max_abs_sharpe"] is None
    assert comparison["selected_overlap"] == 0 and not comparison["same_order"]
    assert actual["gpu"]["cpu_rechecked"] == actual["total_sims"] == 12
    assert actual["passed_count"] == reference["passed_count"]
    assert actual["survivors"] == reference["survivors"] != []
    assert "validation" in actual["survivors"][0]


@gpu
def test_partial_review_caps_scope_and_reselects(cli):
    opts = [
        "--expr",
        "-ts_std(turnover,[5,20])",
        "--no-sub-universes",
        "--top",
        10,
        "--max-turnover",
        3,
    ]
    reference = run_sweep(cli, *opts)
    actual = run_sweep(cli, *opts, "--gpu-full", "--cpu-verify", "3")
    assert actual["gpu"]["gpu_backtested"] == 12
    assert actual["gpu"]["cpu_rechecked"] == actual["passed_count"] == 3
    assert actual["survivors"] == reference["survivors"][:3]
    assert all(r["is"]["sub_sharpe"] is None for r in actual["survivors"])


@gpu
def test_no_silent_fallback_for_unsafe_or_unsupported_signal(cli):
    for expr in ["close*1e8*1e8", "ts_std(turnover,3)+close*1e8*1e8"]:
        code, out, err = cli("alpha", "sweep", "--expr", expr, "--gpu-full")
        assert code == 4 and out is None and err[-1]["error"] == "calculation"
