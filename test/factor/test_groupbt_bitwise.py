"""冻结 main 的全输出逐位回归；不依赖真实数据或外部路径。"""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from ashare.factor import groupbt
from ashare.factor.groupbt import metrics, weights
from bench.groupbt.common import cases, compare, snapshot, synthetic
from bench.groupbt.oracle import groupbt as oracle


@pytest.fixture(scope="module")
def panel_factor():
    return synthetic()


def test_main_oracle_sources_are_frozen():
    root = Path(__file__).resolve().parents[2] / "bench/groupbt/oracle"
    manifest = json.loads((root / "manifest.json").read_text())
    for name, digest in manifest["files"].items():
        source = root / name.removeprefix("src/ashare/factor/")
        assert hashlib.sha256(source.read_bytes()).hexdigest() == digest


@pytest.mark.parametrize("options", cases(long_windows=True))
def test_all_outputs_bitwise(panel_factor, options):
    panel, factor = panel_factor
    expected = snapshot(oracle.run(factor, panel, **options))
    actual = snapshot(groupbt.run(factor, panel, **options))
    compare(expected, actual)


def test_matrix_crosses_multiple_work_blocks(panel_factor):
    panel, _ = panel_factor
    lengths = {
        int(np.searchsorted(panel.dates, opt["window"][1]))
        - int(np.searchsorted(panel.dates, opt["window"][0]))
        for opt in cases(long_windows=True)[len(cases()) :]
    }
    assert lengths == {193, 300}


def test_retained_numpy_helpers_match_frozen_main_without_chunking():
    rng = np.random.default_rng(17)
    x = rng.normal(size=(97, 139))
    x[rng.random(x.shape) < 0.1] = np.nan
    groups = rng.integers(-1, 6, size=x.shape)
    universe = rng.random(x.shape) < 0.8
    risk = {"test": rng.normal(size=x.shape)}
    compare(
        {"groups": oracle.weights.group_demean(x, groups)},
        {"groups": weights.group_demean(x, groups)},
    )
    compare(
        oracle.metrics.risk_exposure(x, risk, universe),
        metrics.risk_exposure(x, risk, universe),
    )
    options = dict(industry=groups, group_neutralize="industry", decay=3)
    compare(
        oracle.weights.build_weights(x, universe, **options),
        weights.build_weights(x, universe, **options),
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(
    "window",
    [("20150101", "20260101"), ("20240101", "20250101"), ("20300101", "20400101")],
)
@pytest.mark.parametrize("limited", [False, True])
def test_vectors_and_boundary_windows(dtype, window, limited):
    panel, factor = synthetic(seed=283)
    for key, value in panel.arrays.items():
        if value.dtype.kind == "f":
            panel.arrays[key] = value.astype(dtype)
    vector = np.random.default_rng(57).normal(size=factor.shape)
    vector[266, :7] = np.nan
    # A second regression, ties, and missing vectors exercise compact dot order.
    options = dict(
        universe="ALL",
        group_neutralize="cap+industry",
        n_groups=5,
        vector_neut=[vector, vector[:, ::-1]],
        decay=400,
        weights_portfolio=True,
        trade_limitation=limited,
        window=window,
    )
    compare(
        snapshot(oracle.run(factor, panel, **options)),
        snapshot(groupbt.run(factor, panel, **options)),
    )


def test_failure_rows_match_frozen_main():
    panel, factor = synthetic()
    factor[260] = 1.0
    factor[274] = np.nan
    factor[274, :3] = [1.0, 2.0, 3.0]
    errors = []
    for implementation in (oracle, groupbt):
        with pytest.raises(ValueError) as caught:
            implementation.run(factor, panel, "ALL")
        errors.append(caught.value.rows)
    assert errors[0] == errors[1] == [260, 274]


def test_long_carry_history_and_negative_decay():
    panel, factor = synthetic()
    for key in ("open", "close"):
        panel.arrays[key][1:270, :3] = np.nan
    options = dict(universe="ALL", decay=-3, weights_portfolio=True)
    compare(
        snapshot(oracle.run(factor, panel, **options)),
        snapshot(groupbt.run(factor, panel, **options)),
    )


def test_wide_row_reduction_order():
    panel, factor = synthetic(n=9001)
    options = dict(
        universe="ALL",
        group_neutralize="industry",
        weights_portfolio=True,
        sub_universes=False,
        window=("20241101", "20241105"),
    )
    compare(
        snapshot(oracle.run(factor, panel, **options)),
        snapshot(groupbt.run(factor, panel, **options)),
    )


def test_window_before_history_is_empty():
    panel, factor = synthetic()
    options = dict(universe="ALL", window=("19000101", "19010101"))
    compare(
        snapshot(oracle.run(factor, panel, **options)),
        snapshot(groupbt.run(factor, panel, **options)),
    )


def test_threads_preserve_all_outputs():
    panel, factor = synthetic()
    options = [
        dict(
            universe="ALL",
            group_neutralize=mode,
            weights_portfolio=True,
            decay=3,
            window=("20150101", "20260101"),
        )
        for mode in (None, "industry", "cap", "cap+industry")
    ]
    expected = [snapshot(oracle.run(factor, panel, **opt)) for opt in options]

    def job(i):
        compare(expected[i % 4], snapshot(groupbt.run(factor, panel, **options[i % 4])))

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(job, range(8)))


@pytest.mark.parametrize("mode", [None, "industry", "cap", "cap+industry"])
def test_fortran_inputs(mode):
    panel, factor = synthetic()
    panel.arrays = {k: np.asfortranarray(v) for k, v in panel.arrays.items()}
    factor = np.asfortranarray(factor)
    options = dict(
        universe="ALL", group_neutralize=mode, weights_portfolio=np.bool_(True)
    )
    compare(
        snapshot(oracle.run(factor, panel, **options)),
        snapshot(groupbt.run(factor, panel, **options)),
    )


def test_all_negative_industries_are_missing():
    panel, factor = synthetic()
    panel.arrays["industry"] = np.full(factor.shape, -7, dtype=np.int64)
    options = dict(universe="ALL", group_neutralize="industry")
    compare(
        snapshot(oracle.run(factor, panel, **options)),
        snapshot(groupbt.run(factor, panel, **options)),
    )


@pytest.mark.parametrize("mode", ["industry", "cap+industry"])
@pytest.mark.parametrize("rebalance", [1, 5])
def test_three_decays_share_batch_and_weights_only_matches(
    monkeypatch, mode, rebalance
):
    import panelbt

    panel, factor = synthetic(n=303)
    base = dict(
        universe="TOP1800",
        group_neutralize=mode,
        rebalance=rebalance,
        window=("20150101", "20250101"),
    )
    configs = [
        dict(base, decay=d, weights_portfolio=True, record_holdings=True)
        for d in (0, 6, 12)
    ]
    expected = [groupbt.run(factor, panel, **c) for c in configs]
    calls = []
    native = panelbt.run_group_weights_batch

    def batch(*args, **kw):
        calls.append([v["decay"] for v in kw["variants"]])
        return native(*args, **kw)

    monkeypatch.setattr(panelbt, "run_group_weights_batch", batch)
    results = groupbt.run_many([factor] * 3, panel, configs)
    fast = groupbt.run_many(
        [factor] * 3,
        panel,
        [dict(base, decay=d) for d in (0, 6, 12)],
        weights_only=True,
    )
    assert calls == [[0, 6, 12]] * 2
    for reference, actual, only in zip(expected, results, fast, strict=True):
        compare(snapshot(reference), snapshot(actual))
        compare(reference.holdings, actual.holdings)
        assert list(only.subs) == ["TOP800"]
        for a, b in (
            (reference, only),
            (reference.subs["TOP800"], only.subs["TOP800"]),
        ):
            assert b.exposure == {} and set(b.pnl) == {"weights"}
            for key in ("pnl", "turnover"):
                assert (
                    getattr(a, key)["weights"].tobytes()
                    == getattr(b, key)["weights"].tobytes()
                )
            assert a.table("weights").to_dicts() == b.to_dict()["weights"]


def test_task_prices_not_reused_after_mutation_or_across_modes():
    panel, x = synthetic()
    panel.arrays["open"] = np.asfortranarray(panel["open"])
    signals = [x, -x, x, -x]
    configs = [
        dict(universe="TOP1800", weights_portfolio=True, weights_only=only, decay=3.0)
        for only in (False, False, True, True)
    ]
    before = groupbt.run_many(signals, panel, configs, workers=4)
    panel["open"][260] *= 1.125
    after = groupbt.run_many(signals, panel, configs, workers=4)
    assert before[0].pnl["weights"].tobytes() != after[0].pnl["weights"].tobytes()
    for signal, c, result in zip(signals, configs, after, strict=True):
        reference = groupbt.run(signal, panel, **c)
        assert reference.pnl["weights"].tobytes() == result.pnl["weights"].tobytes()
        assert (
            reference.turnover["weights"].tobytes()
            == result.turnover["weights"].tobytes()
        )
        assert bool(result.exposure) != c["weights_only"]
