"""P-068 接线回归：窗口隔离、批量身份、筛选、权重书逐项对拍。"""

import io
import math
import sys

import numpy as np
import panelops
import pytest

from ashare.factor import Evaluator, groupbt
from ashare.platform.analysis import CutPanel

FIELDS = set(
    "sharpe fitness return turnover maxdrawdown margin pos_years n_years sub_sharpe coverage".split()
)


def sweep(cli, *args):
    code, output, errors = cli("alpha", "sweep", "--threads", 2, "--workers", 1, *args)
    assert code == 0, (errors, cli.failures)
    assert errors[0]["event"] == "job"
    assert output["data"]["job"] == errors[0]["id"]
    return output["data"]


def test_negative_coefficient_templates_match_stdin(cli, monkeypatch):
    # BRAIN 模板也常用 -1*...，argparse 曾将无空格的负系数表达式当作开关。
    template = "-1.0*ts_std_dev(turnover,[5,20])"
    check = cli("alpha", "check", template)
    assert check[0] == 0 and len(check[1]["data"]["variants"]) == 2
    direct = sweep(cli, "--expr", template)
    monkeypatch.setattr(sys, "stdin", io.StringIO(template))
    via_file = sweep(cli, "--file", "-")
    assert direct["total_sims"] == via_file["total_sims"] == 12
    assert direct["survivors"] == via_file["survivors"] != []


def test_grid_reuses_arrays_and_stops_before_evaluation(cli, cli_env, monkeypatch):
    from ashare.platform.runner import PanelCache

    windows, batches, fields = [], [], []
    evaluate, run, ensure = Evaluator.evaluate_many, groupbt.run_many, PanelCache.ensure

    def preload(self, names):
        fields.append(self.end)
        return ensure(self, names)

    def check(self, exprs, panel, **kwargs):
        assert isinstance(panel, CutPanel)
        assert panelops.get_num_threads() == 2
        windows.append((panel.dates[-1], len(exprs)))
        return evaluate(self, exprs, panel, **kwargs)

    def record(factors, panel, configurations, **kwargs):
        assert kwargs == dict(workers=1, weights_only=True)
        assert all(x.shape == panel.shape for x in factors)
        assert all(
            c["window"] == groupbt.IS and c["trade_at"] == "open"
            for c in configurations
        )
        batches.append((len(factors), len(set(map(id, factors)))))
        return run(factors, panel, configurations, **kwargs)

    monkeypatch.setattr(PanelCache, "ensure", preload)
    monkeypatch.setattr(Evaluator, "evaluate_many", check)
    monkeypatch.setattr(groupbt, "run_many", record)
    path = cli_env / "模板.txt"
    path.write_text(
        " # 忽略\n\n-ts_std_dev(turnover,[5,20,60]) # 低波\n", encoding="utf-8"
    )
    previous = panelops.get_num_threads()
    data = sweep(
        cli,
        "--expr",
        "rank(turnover)",
        "--expr",
        "-ts_std(turnover,5)",
        "--file",
        path,
        "--universe",
        "TOP1800,ALL",
        "--rebalance",
        "1,5",
        "--max-turnover",
        "2",
        "--top",
        "100",
    )
    assert panelops.get_num_threads() == previous
    assert len(windows) == 1 and windows[0][0] < groupbt.IS[1] and windows[0][1] == 4
    assert fields == [windows[0][0]]
    assert batches == [(96, 4)]
    assert data["total_sims"] == data["passed_count"] == len(data["survivors"]) == 96
    assert data["weights_only"] and all(t > 0 for t in data["timing"].values())
    assert {r["neutralize"] for r in data["survivors"]} == {"industry", "cap+industry"}
    assert {r["decay"] for r in data["survivors"]} == {0, 6, 12}
    for row in data["survivors"]:
        assert set(row["is"]) == FIELDS
        assert row["is"]["sub_sharpe"] is not None
        assert "validation" not in row and "[" not in row["expr"]
    assert cli("library", "list")[1]["data"]["total"] == 0


def test_frozen_selection_is_separate_and_never_sees_test(cli, monkeypatch):
    from ashare.platform.runner import PanelCache

    seen, calls = [], []
    evaluate, run = Evaluator.evaluate_many, groupbt.run_many
    original_ensure = PanelCache.ensure

    def ensure(self, names):
        assert self.end < groupbt.VALIDATION[1]
        return original_ensure(self, names)

    def check(self, nodes, panel, **kwargs):
        assert panel.dates[-1] < groupbt.VALIDATION[1]
        seen.append((len(nodes), panel.dates[-1]))
        return evaluate(self, nodes, panel, **kwargs)

    def record(factors, panel, configs, **kwargs):
        calls.append(configs)
        assert all(c["window"] in (groupbt.IS, groupbt.VALIDATION) for c in configs)
        return run(factors, panel, configs, **kwargs)

    monkeypatch.setattr(PanelCache, "ensure", ensure)
    monkeypatch.setattr(Evaluator, "evaluate_many", check)
    monkeypatch.setattr(groupbt, "run_many", record)
    options = (
        "--expr",
        "-ts_std(turnover,[5,20])",
        "--max-corr",
        "0.99",
        "--top",
        4,
        "--max-turnover",
        2,
    )
    original = sweep(cli, *options)["survivors"]
    actual = sweep(cli, *options, "--validate-top", 1)["survivors"]
    assert len(actual) == 4
    assert seen[0] == seen[1] and seen[0][1] < groupbt.IS[1]
    assert len(seen) == 3 and seen[-1][0] == 1 and seen[-1][1] >= groupbt.VALIDATION[0]
    assert len(calls) == 3 and len(calls[-1]) == 1
    config = calls[-1][0]
    assert config["window"] == groupbt.VALIDATION
    assert config["decay"] == original[0]["decay"]
    assert config["group_neutralize"] == original[0]["neutralize"]
    assert set(actual[0].pop("validation")) == FIELDS
    assert actual == original
    none = sweep(cli, *options, "--validate-top", 1, "--min-sharpe", 10000)
    assert none["passed_count"] == 0 and none["survivors"] == []
    assert len(calls) == 4 and calls[-1][0]["window"] == groupbt.IS


def test_stdin_full_and_fast_match_independent_weight_book(cli, monkeypatch, synthetic):
    from ashare.platform.language import parse
    from ashare.platform.runner import PanelCache

    opts = (
        "--file",
        "-",
        "--trade-at",
        "close",
        "--neutralize",
        "industry",
        "--decay",
        "6",
        "--rebalance",
        "5",
        "--no-sub-universes",
    )
    monkeypatch.setattr(
        sys, "stdin", io.StringIO("\n# 示例\n-ts_std_dev(turnover,20)\n")
    )
    fast = sweep(cli, *opts)
    monkeypatch.setattr(sys, "stdin", io.StringIO("-ts_std(turnover,20)"))
    full = sweep(cli, *opts, "--full")
    assert fast["weights_only"] is True and full["weights_only"] is False
    assert fast["survivors"] == full["survivors"]
    (row,) = fast["survivors"]
    panel = PanelCache(str(synthetic.root))
    panel.ensure({*groupbt.FIELDS, "turnover"})
    cut = CutPanel(panel, groupbt.IS[1])
    alpha = Evaluator().evaluate(parse("-ts_std(turnover,20)")[0].expression, cut)
    result = groupbt.run(
        alpha,
        cut,
        "TOP1800",
        trade_at="close",
        group_neutralize="industry",
        rebalance=5,
        decay=6,
        weights_portfolio=True,
        sub_universes=False,
    )
    *years, stats = result.table("weights").to_dicts()
    expected = {k: v for k, v in stats.items() if k != "period"}
    last = groupbt.universe_mask(cut, "TOP1800")[-1]
    expected.update(
        fitness=stats["sharpe"]
        * math.sqrt(abs(stats["return"]) / max(stats["turnover"], 0.125)),
        n_years=len(years),
        pos_years=sum(r["return"] > 0 for r in years),
        coverage=np.isfinite(alpha[-1, last]).mean(),
        sub_sharpe=None,
    )
    assert row["is"] == expected
    assert stats["sharpe"] != result.table("long_short").to_dicts()[-1]["sharpe"]


def test_negative_correlation_dedup_and_inclusive_filters(cli, monkeypatch):
    from ashare.cli import sweep as module

    # 强制每批一张，跨批去重必须使用绝对相关。
    monkeypatch.setattr(module, "default_memory_limit", lambda: 1)
    options = (
        "--expr",
        "ts_mean(turnover,10)",
        "--expr",
        "-ts_mean(turnover,10)",
        "--decay",
        6,
        "--neutralize",
        "industry",
    )
    data = sweep(cli, *options)
    first, second = data["survivors"]
    assert first["is"]["sharpe"] > second["is"]["sharpe"]
    assert first["max_self_corr"] is None and second["max_self_corr"] > 0.99
    limited = sweep(cli, *options, "--max-corr", 0.7)
    assert limited["passed_count"] == 2 and limited["survivors"] == [first]
    assert sweep(cli, *options, "--top", 1)["survivors"] == [first]
    for metric in ("sharpe", "fitness", "turnover", "sub_sharpe", "coverage"):
        flag = ("--max-" if metric == "turnover" else "--min-") + metric.replace(
            "_", "-"
        )
        threshold = first["is"][metric]
        assert first in sweep(cli, *options, flag, threshold)["survivors"]
        strict = threshold + (-1e-6 if metric == "turnover" else 1e-6)
        if metric == "coverage" and strict > 1:
            assert cli("alpha", "sweep", *options, flag, strict)[0] == 1
        else:
            assert first not in sweep(cli, *options, flag, strict)["survivors"]


@pytest.mark.parametrize(
    "options",
    [
        [],
        ["--expr", "ts_unknown(close,5)"],
        ["--workers", 0],
        ["--threads", 65],
        ["--max-corr", 1.01],
        ["--min-coverage", -1],
        ["--min-fitness", "nan"],
        ["--max-turnover", "inf"],
        ["--top", 0],
        ["--validate-top", -1],
        ["--decay", "1,-1"],
        ["--rebalance", "0"],
        ["--neutralize", "wrong"],
        ["--no-sub-universes", "--min-sub-sharpe", 0],
        ["--universe", "TOP10"],
    ],
)
def test_invalid_sweeps_never_open_data(cli, monkeypatch, options):
    from ashare.cli import sweep as module

    monkeypatch.setattr(
        module, "PanelCache", lambda *a, **kw: pytest.fail("opened data")
    )
    code, out, errors = cli(
        "alpha", "sweep", *(["--expr", "close"] if options else []), *options
    )
    assert code == 1 and out is None and errors[-1]["error"] == "usage"


def test_sweep_does_not_open_whole_history_actions(cli, monkeypatch):
    # PanelCache 连读取空字段元数据也会解压跨 TEST 的公司行为档案。分组研究只需复权因子。
    from ashare.data import Data

    monkeypatch.setattr(
        Data,
        "_action_columns",
        property(lambda self: pytest.fail("读了全历史公司行为")),
    )
    result = sweep(cli, "--expr", "-ts_std(turnover,20)", "--validate-top", "1")
    assert result["survivors"][0]["validation"]["n_years"] == 1


def test_multibatch_simulate_reuses_and_closes_shared_cache(cli, monkeypatch):
    """分批 `_simulate` 在多批回测间复用同一 `SharedCache`，结束后立即关闭释放且与单批逐位一致。"""
    from ashare.cli import sweep as sweep_mod

    opts = (
        "--expr",
        "-ts_std(turnover,[5,10,20,60])",
        "--max-turnover",
        "2",
        "--top",
        "20",
        "--validate-top",
        "1",
    )
    single_batch = sweep(cli, *opts)

    seen_shared = []
    orig_run = groupbt.run_many

    def spy_run(factors, panel, configs, **kwargs):
        seen_shared.append((configs[0]["window"], kwargs.get("_shared")))
        return orig_run(factors, panel, configs, **kwargs)

    # 强制按单表达式分批（4 个表达式 → 4 批 IS 回测），同时保留 VALIDATION 单批隔离
    monkeypatch.setattr(sweep_mod, "default_memory_limit", lambda: 1)
    monkeypatch.setattr(groupbt, "run_many", spy_run)
    multi_batch = sweep(cli, *opts)

    is_caches = [c for win, c in seen_shared if win == groupbt.IS]
    val_caches = [c for win, c in seen_shared if win == groupbt.VALIDATION]
    assert len(is_caches) == 4
    assert all(isinstance(c, groupbt.SharedCache) for c in is_caches)
    assert len({id(c) for c in is_caches}) == 1
    # 退出 _simulate 后必须已关闭并释放内部条目与价格缓存
    is_cache = is_caches[0]
    assert is_cache._closed and is_cache._panel is None
    assert is_cache._entries == {} and is_cache._bound == {}
    # VALIDATION 单独起批（1 个表达式，不复用 IS 缓存）
    assert len(val_caches) == 1 and val_caches[0] is not is_cache
    assert multi_batch["passed_count"] == single_batch["passed_count"]
    assert multi_batch["survivors"] == single_batch["survivors"]
