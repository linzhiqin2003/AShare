"""`ashare alpha sweep --gpu` CLI 契约、隔离、错误处理、因果边界与 0-ULP 端到端回归测试。

无 GPU / 未装 MLX 的环境照常运行全部 CPU 与错误处理测试；仅实时 `--gpu` 执行测试在无 GPU 时 skip。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from ashare.factor import Evaluator, groupbt
from ashare.factor.mining.gpu import available

OK, WHY = available()
needs_gpu = pytest.mark.skipif(not OK, reason=f"GPU 不可用：{WHY}")

CONTRACTS = json.loads(Path(__file__).with_name("contracts.json").read_text())


def _sweep(cli, *args):
    code, output, errors = cli("alpha", "sweep", "--threads", 2, "--workers", 1, *args)
    assert code == 0, (errors, cli.failures)
    assert errors[0]["event"] == "job"
    assert output["data"]["job"] == errors[0]["id"]
    return output["data"]


# =====================================================================================
# 一、无需 GPU 也可运行的隔离、参数校验与故障不静默回退测试
# =====================================================================================


def test_default_gpu_off_never_imports_mlx_or_gpu_and_matches_contract(
    tmp_path, synthetic
):
    """默认关闭 `--gpu` 时，独立进程绝不导入 `mlx` 或 `ashare.factor.mining.gpu`，且输出键精确匹配契约。"""
    env = os.environ.copy()
    env["ASHARE_DATA_DIR"] = str(synthetic.root)
    env["ASHARE_PLATFORM_DIR"] = str(tmp_path / "platform")
    env["ASHARE_MINING_DIR"] = str(tmp_path / "mining")

    expected_keys = CONTRACTS["alpha sweep"]["keys"]
    script = (
        "import io, json, sys, contextlib\n"
        "from ashare.cli import main\n"
        "buf = io.StringIO()\n"
        "with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):\n"
        "    code = main(['alpha', 'sweep', '--expr', '-ts_std(turnover,[5,20])',\n"
        "                 '--workers', '1', '--threads', '2', '--json', '--foreground'])\n"
        "assert code == 0, code\n"
        "for mod in ('mlx', 'mlx.core', 'ashare.factor.mining.gpu', 'ashare.factor.mining.gpu.sweep'):\n"
        "    assert mod not in sys.modules, f'unexpectedly imported {mod}'\n"
        "payload = json.loads(buf.getvalue())\n"
        f"assert sorted(payload['data']) == {expected_keys!r}, sorted(payload['data'])\n"
        "assert 'gpu' not in payload['data']\n"
        "assert 'gpu_screen' not in payload['data']['timing']\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, (proc.stdout, proc.stderr)


@pytest.mark.parametrize(
    "options",
    [
        ["--gpu-top", "10"],
        ["--gpu-margin", "0.2"],
        ["--gpu-top", "10", "--gpu-margin", "0.2"],
        ["--gpu", "--gpu-top", "0"],
        ["--gpu", "--gpu-top", "-5"],
        ["--gpu", "--gpu-margin", "-0.01"],
        ["--gpu", "--gpu-margin", "-1"],
        ["--gpu", "--gpu-margin", "nan"],
        ["--gpu", "--gpu-margin", "inf"],
        ["--gpu", "--gpu-margin", "-inf"],
    ],
)
def test_invalid_gpu_options_fail_before_opening_panel_cache(cli, monkeypatch, options):
    """非法 GPU 参数必须在打开 PanelCache 与进入 GPU 粗筛之前以 exit code 1 失败。"""
    from ashare.cli import sweep as sweep_mod

    monkeypatch.setattr(
        sweep_mod, "PanelCache", lambda *a, **kw: pytest.fail("opened PanelCache")
    )
    monkeypatch.setattr(
        sweep_mod,
        "_gpu_prefilter",
        lambda *a, **kw: pytest.fail("entered GPU prefilter"),
    )
    code, out, errors = cli("alpha", "sweep", "--expr", "close", *options)
    assert code == 1 and out is None and errors[-1]["error"] == "usage"


def test_gpu_unavailable_exits_code_2_and_never_falls_back_to_cpu(cli, monkeypatch):
    """GPU 不可用时（无论发生在 probe 还是 screen 阶段），`--gpu` 均必须 exit code 2、error='gpu_unavailable'，绝不回退 CPU。"""
    from ashare.factor.mining.gpu import GpuUnavailable, backend
    from ashare.factor.mining.gpu import sweep as gpu_sweep_mod

    def broken_probe():
        raise GpuUnavailable("测试环境无可用 GPU")

    monkeypatch.setattr(backend, "probe", broken_probe)
    monkeypatch.setattr(
        groupbt,
        "run_many",
        lambda *a, **kw: pytest.fail("静默回退到了 CPU groupbt.run_many"),
    )
    code, out, errors = cli("alpha", "sweep", "--expr", "-ts_std(turnover,5)", "--gpu")
    assert code == 2
    assert out is None
    assert errors[-1]["error"] == "gpu_unavailable"
    assert "无可用 GPU" in errors[-1]["message"]

    # screen() 运行期抛出 GpuUnavailable 同样必须直接 exit code 2，绝不静默回退 CPU
    with monkeypatch.context() as mp:
        mp.setattr(
            gpu_sweep_mod.SweepScreener,
            "__init__",
            lambda self, *a, **kw: None,
        )
        mp.setattr(
            gpu_sweep_mod.SweepScreener,
            "screen",
            lambda self, *a, **kw: (_ for _ in ()).throw(
                GpuUnavailable("运行时 GPU 掉线")
            ),
        )
        code2, out2, errors2 = cli(
            "alpha", "sweep", "--expr", "-ts_std(turnover,5)", "--gpu"
        )
        assert code2 == 2
        assert out2 is None
        assert errors2[-1]["error"] == "gpu_unavailable"
        assert "运行时 GPU 掉线" in errors2[-1]["message"]


# =====================================================================================
# 二、实时 GPU 端到端：因果窗口隔离、0-ULP 逐位一致、过滤生效与确定性
# =====================================================================================


@needs_gpu
def test_gpu_is_only_causality_and_validate_top(cli, monkeypatch):
    """Stage 1 GPU 与 Stage 2 IS 均不得读 VALIDATION/TEST；冻结后的 `--validate-top` 与纯 CPU 一致。"""
    from ashare.factor.mining.gpu import sweep as gpu_sweep_mod
    from ashare.platform.runner import PanelCache

    gpu_cut_ends, eval_ends, bt_windows, ensure_ends = [], [], [], []
    orig_ensure = PanelCache.ensure
    orig_eval = Evaluator.evaluate_many
    orig_run = groupbt.run_many
    orig_init = gpu_sweep_mod.SweepScreener.__init__

    def spy_ensure(self, names):
        assert self.end < groupbt.VALIDATION[1]
        ensure_ends.append(self.end)
        return orig_ensure(self, names)

    def spy_gpu_init(self, cut, *a, **kw):
        assert cut.dates[-1] < groupbt.IS[1], (
            f"GPU 读到了 IS 之后的数据：{cut.dates[-1]}"
        )
        gpu_cut_ends.append(str(cut.dates[-1]))
        return orig_init(self, cut, *a, **kw)

    def spy_eval(self, nodes, panel, **kw):
        assert panel.dates[-1] < groupbt.VALIDATION[1]
        eval_ends.append(str(panel.dates[-1]))
        return orig_eval(self, nodes, panel, **kw)

    def spy_run(factors, panel, configs, **kw):
        windows = {c["window"] for c in configs}
        assert windows <= {groupbt.IS, groupbt.VALIDATION}
        bt_windows.append((len(configs), windows))
        return orig_run(factors, panel, configs, **kw)

    monkeypatch.setattr(PanelCache, "ensure", spy_ensure)
    monkeypatch.setattr(gpu_sweep_mod.SweepScreener, "__init__", spy_gpu_init)
    monkeypatch.setattr(Evaluator, "evaluate_many", spy_eval)
    monkeypatch.setattr(groupbt, "run_many", spy_run)

    common = (
        "--expr",
        "-ts_std(turnover,[5,20])",
        "--expr",
        "rank(close/open - 1)",
        "--max-turnover",
        "2",
        "--max-corr",
        "0.95",
        "--top",
        "4",
        "--validate-top",
        "1",
    )
    cpu = _sweep(cli, *common)
    gpu = _sweep(cli, *common, "--gpu", "--gpu-margin", "50", "--gpu-top", "1000")

    assert len(gpu_cut_ends) == 1 and gpu_cut_ends[0] < groupbt.IS[1]
    assert all(d < groupbt.VALIDATION[1] for d in ensure_ends)
    assert all(d < groupbt.VALIDATION[1] for d in eval_ends)
    # 最后一次回测是冻结前 1 名的 VALIDATION
    assert bt_windows[-1] == (1, {groupbt.VALIDATION})
    assert gpu["survivors"] == cpu["survivors"]
    assert gpu["passed_count"] == cpu["passed_count"]
    assert "validation" in gpu["survivors"][0]
    assert "validation" not in gpu["survivors"][1]


@needs_gpu
@pytest.mark.parametrize(
    "extra",
    [
        [
            "--trade-at",
            "open",
            "--universe",
            "TOP1800,ALL",
            "--neutralize",
            "none,industry,cap,cap+industry",
            "--decay",
            "0,6",
            "--rebalance",
            "1,5",
        ],
        [
            "--trade-at",
            "close",
            "--universe",
            "TOP800",
            "--neutralize",
            "cap+industry",
            "--decay",
            "0,12",
            "--rebalance",
            "1",
            "--no-sub-universes",
        ],
        [
            "--trade-at",
            "open",
            "--universe",
            "TOP1800",
            "--neutralize",
            "industry",
            "--decay",
            "6",
            "--rebalance",
            "1",
            "--full",
            "--max-corr",
            "0.75",
        ],
    ],
)
def test_gpu_generous_margin_is_bitwise_identical_to_cpu(cli, extra):
    """放宽安全边际不截断时，`--gpu` 的最终 `survivors` 与纯 CPU 逐位（0-ULP）完全相同。"""
    base = (
        "--expr",
        "-ts_std(turnover,[5,20])",
        "--expr",
        "rank(ts_rank(volume,10))",
        "--expr",
        "ts_product(close,5)",  # 不支持算子混入同批：必须走 fallback 并在 Stage 2 与 CPU 一致
        "--max-turnover",
        "2",
        "--top",
        "50",
        *extra,
    )
    cpu = _sweep(cli, *base)
    gpu = _sweep(cli, *base, "--gpu", "--gpu-margin", "50", "--gpu-top", "10000")

    assert gpu["total_sims"] == cpu["total_sims"]
    assert gpu["passed_count"] == cpu["passed_count"]
    assert gpu["survivors"] == cpu["survivors"]
    assert json.dumps(gpu["survivors"], sort_keys=True) == json.dumps(
        cpu["survivors"], sort_keys=True
    )
    assert "gpu" in gpu
    assert gpu["gpu"]["fallback_count"] > 0
    assert gpu["gpu"]["fallback_reasons"].get("unsupported", 0) > 0
    assert gpu["gpu"]["gpu_screened"] > 0
    assert gpu["timing"]["gpu_screen"] >= 0.0


@needs_gpu
def test_gpu_strict_gate_and_gpu_top_reduce_stage2_work(cli):
    """严格门槛与 `--gpu-top` 均能在一级过滤候选，且放行给 Stage 2 的指标仍精确等于 CPU。"""
    base = (
        "--expr",
        "-ts_std(turnover,[5,10,20])",
        "--expr",
        "ts_mean(turnover,[5,10,20])",
        "--universe",
        "TOP1800",
        "--neutralize",
        "industry,cap+industry",
        "--decay",
        "0,6,12",
        "--max-turnover",
        "2",
        "--top",
        "20",
    )
    # 1. 严格 min-sharpe 门槛：一级直接裁掉低夏普候选
    strict = _sweep(cli, *base, "--min-sharpe", "50", "--gpu", "--gpu-margin", "0.25")
    assert strict["total_sims"] == 36
    assert strict["gpu"]["gpu_dropped"] == 36
    assert strict["gpu"]["cpu_rechecked"] == 0
    assert strict["passed_count"] == 0 and strict["survivors"] == []

    # 2. --gpu-top 截断 + max-corr 多样性挑选：Stage 2 只精算 keep_top 条，且数值与纯 CPU 完全一致
    cpu = _sweep(cli, *base, "--max-corr", "0.8")
    capped = _sweep(cli, *base, "--max-corr", "0.8", "--gpu", "--gpu-top", "8")
    assert capped["gpu"]["keep_top"] == 8
    assert capped["gpu"]["cpu_rechecked"] == 8
    assert capped["gpu"]["gpu_dropped"] == 28
    # 检查 Stage 2 精算的每一条结果都不含 float32 误差（与纯 CPU 的同配置指标逐位相等）
    cpu_by_key = {
        (r["expr"], r["universe"], r["neutralize"], r["decay"], r["rebalance"]): r["is"]
        for r in _sweep(cli, *base, "--top", "100")["survivors"]
    }
    assert capped["survivors"]
    for row in capped["survivors"]:
        key = (
            row["expr"],
            row["universe"],
            row["neutralize"],
            row["decay"],
            row["rebalance"],
        )
        assert row["is"] == cpu_by_key[key]
    _ = cpu


@needs_gpu
def test_gpu_sweep_does_not_open_whole_history_actions(cli, monkeypatch):
    """开启 `--gpu` 同样不得读取跨 TEST 的全历史公司行为档案。"""
    from ashare.data import Data

    monkeypatch.setattr(
        Data,
        "_action_columns",
        property(lambda self: pytest.fail("GPU sweep 读了全历史公司行为")),
    )
    out = _sweep(
        cli,
        "--expr",
        "-ts_std(turnover,20)",
        "--validate-top",
        "1",
        "--gpu",
        "--gpu-margin",
        "50",
    )
    assert out["survivors"][0]["validation"]["n_years"] == 1


@needs_gpu
def test_gpu_sweep_cli_is_deterministic(cli):
    """同一 `--gpu` 命令连续跑两次，survivors、passed_count 与 gpu 计数完全一致。"""
    args = (
        "--expr",
        "-ts_std(turnover,[5,20])",
        "--expr",
        "rank(ts_rank(close,10))",
        "--max-turnover",
        "2",
        "--max-corr",
        "0.8",
        "--gpu",
        "--gpu-top",
        "10",
    )
    a = _sweep(cli, *args)
    b = _sweep(cli, *args)
    assert a["survivors"] == b["survivors"]
    assert a["passed_count"] == b["passed_count"]
    for key in (
        "device",
        "kernel",
        "margin",
        "keep_top",
        "total_candidates",
        "gpu_screened",
        "gpu_dropped",
        "cpu_rechecked",
        "fallback_count",
        "fallback_reasons",
    ):
        assert a["gpu"][key] == b["gpu"][key], key


@needs_gpu
def test_gpu_streaming_stage1_stage2_overlap_is_bitwise_identical_to_cpu(
    cli, monkeypatch
):
    """P5 仅门槛过滤模式（gpu_top=None + min_sharpe）流式重叠 Stage-1 GPU 与 Stage-2 Rust 复算，
    结果与纯 CPU 0-ULP 逐位一致且确实经由 `on_forwarded` 回调流式触发。"""
    from ashare.factor.mining.gpu.sweep import SweepScreener

    stream_chunks = []
    orig_screen = SweepScreener.screen

    def spy_screen(self, variants, candidates, args, config, *, on_forwarded=None):
        def wrapped(rows):
            stream_chunks.append(len(rows))
            if on_forwarded is not None:
                on_forwarded(rows)

        return orig_screen(
            self,
            variants,
            candidates,
            args,
            config,
            on_forwarded=wrapped if on_forwarded is not None else None,
        )

    monkeypatch.setattr(SweepScreener, "screen", spy_screen)

    base = (
        "--expr",
        "-ts_std(turnover,[5,10,20])",
        "--expr",
        "rank(close/open - 1)",
        "--expr",
        "ts_product(close,5)",  # 混入不支持算子：同样应走流式 fallback 并在 Stage-2 逐位一致
        "--min-sharpe",
        "-10",
        "--max-turnover",
        "2",
        "--top",
        "50",
    )
    cpu = _sweep(cli, *base)
    gpu = _sweep(cli, *base, "--gpu", "--gpu-margin", "0.25")

    assert sum(stream_chunks) > 0, "未触发 Stage-1/Stage-2 流式重叠回调"
    assert gpu["gpu"]["keep_top"] is None
    assert gpu["total_sims"] == cpu["total_sims"]
    assert gpu["passed_count"] == cpu["passed_count"]
    assert gpu["survivors"] == cpu["survivors"]
    assert json.dumps(gpu["survivors"], sort_keys=True) == json.dumps(
        cpu["survivors"], sort_keys=True
    )


@needs_gpu
def test_gpu_streaming_reuses_and_closes_groupbt_shared_cache(cli, monkeypatch):
    """`--gpu` 流式 Stage-2 多块回测共享同一 `SharedCache`，IS 结束后立即释放并与纯 CPU 逐位一致。"""
    from ashare.cli import sweep as sweep_mod

    seen = []
    orig_run = groupbt.run_many

    def spy_run(factors, panel, configs, **kwargs):
        seen.append((configs[0]["window"], kwargs.get("_shared")))
        return orig_run(factors, panel, configs, **kwargs)

    base = (
        "--expr",
        "-ts_std(turnover,[5,10,20])",
        "--expr",
        "rank(close/open - 1)",
        "--min-sharpe",
        "-10",
        "--max-turnover",
        "2",
        "--top",
        "20",
        "--validate-top",
        "1",
    )
    cpu = _sweep(cli, *base)

    monkeypatch.setattr(sweep_mod, "default_memory_limit", lambda: 1)
    monkeypatch.setattr(groupbt, "run_many", spy_run)
    gpu = _sweep(cli, *base, "--gpu", "--gpu-margin", "0.25")

    is_caches = [c for win, c in seen if win == groupbt.IS]
    val_caches = [c for win, c in seen if win == groupbt.VALIDATION]
    assert len(is_caches) >= 2
    assert all(isinstance(c, groupbt.SharedCache) for c in is_caches)
    assert len({id(c) for c in is_caches}) == 1
    is_cache = is_caches[0]
    assert is_cache._closed and is_cache._panel is None
    assert is_cache._entries == {} and is_cache._bound == {}
    assert len(val_caches) == 1 and val_caches[0] is not is_cache
    assert gpu["passed_count"] == cpu["passed_count"]
    assert gpu["survivors"] == cpu["survivors"]
