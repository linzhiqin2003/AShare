"""深度学习因子融合（MLP / ISAB 注意力 / 因果 GRU）、因果滑窗、滚动集成与 CLI 组合闭环测试。"""

from __future__ import annotations

import json

import numpy as np
import pytest

import ashare.ml as ml
from ashare.ml.blend import blend_predictions, load_alpha_panel, save_alpha_panel
from ashare.ml.nn import (
    CrossSectionAttention,
    CrossSectionMLP,
    TemporalGRU,
    resolve_backend,
)
from test.ml.synthetic import make as make_synth


def _fd_check(loss_fn, params, grads, *, eps=1e-6, atol=1e-5, rtol=1e-4, max_coords=12):
    """抽样核对解析梯度与中心有限差分。"""
    rng = np.random.default_rng(42)
    for name, arr in params.items():
        g_ana = grads[name]
        assert g_ana.shape == arr.shape
        flat_size = arr.size
        indices = (
            range(flat_size)
            if flat_size <= max_coords
            else rng.choice(flat_size, size=max_coords, replace=False)
        )
        for flat_i in indices:
            idx = np.unravel_index(int(flat_i), arr.shape)
            orig = float(arr[idx])
            arr[idx] = orig + eps
            lp = loss_fn()
            arr[idx] = orig - eps
            lm = loss_fn()
            arr[idx] = orig
            g_num = (lp - lm) / (2.0 * eps)
            g_got = float(g_ana[idx])
            err = abs(g_got - g_num)
            tol = atol + rtol * max(abs(g_got), abs(g_num))
            assert err <= tol, (
                f"梯度不匹配 {name}{idx}: analytic={g_got:.8e}, numeric={g_num:.8e}, err={err:.3e}"
            )


@pytest.mark.parametrize("loss", ["ic", "mse"])
def test_mlp_analytical_gradients_match_finite_difference(loss):
    rng = np.random.default_rng(7)
    x = rng.normal(size=(24, 5)).astype(np.float64)
    y = rng.normal(size=(24,)).astype(np.float64)
    slices = [(0, 12), (12, 24)]
    model = CrossSectionMLP(hidden=(6, 6), loss=loss, dropout=0.0, seed=3)
    params = model._init_params(5, rng)

    _, grads = model._loss_and_grads_np(x, y, slices, params, training=False)
    _fd_check(
        lambda: model._loss_and_grads_np(x, y, slices, params, training=False)[0],
        params,
        grads,
    )


@pytest.mark.parametrize("loss", ["ic", "mse"])
def test_cs_attn_analytical_gradients_match_finite_difference(loss):
    rng = np.random.default_rng(11)
    x = rng.normal(size=(20, 4)).astype(np.float64)
    y = rng.normal(size=(20,)).astype(np.float64)
    slices = [(0, 10), (10, 20)]
    model = CrossSectionAttention(d_model=8, n_heads=2, n_anchors=3, loss=loss, seed=5)
    params = model._init_params(4, rng)

    _, grads = model._loss_and_grads_np(x, y, slices, params)
    _fd_check(
        lambda: model._loss_and_grads_np(x, y, slices, params)[0],
        params,
        grads,
    )


@pytest.mark.parametrize("loss", ["ic", "mse"])
def test_gru_analytical_gradients_match_finite_difference_with_mask(loss):
    rng = np.random.default_rng(19)
    x_seq = rng.normal(size=(16, 4, 3)).astype(np.float64)
    mask = np.ones((16, 4), dtype=bool)
    mask[:5, 0] = False
    mask[2:4, 1] = False
    y = rng.normal(size=(16,)).astype(np.float64)
    slices = [(0, 8), (8, 16)]
    model = TemporalGRU(lookback=4, hidden=6, loss=loss, seed=9)
    params = model._init_params(3, rng)

    _, grads = model._loss_and_grads_np(x_seq, mask, y, slices, params)
    _fd_check(
        lambda: model._loss_and_grads_np(x_seq, mask, y, slices, params)[0],
        params,
        grads,
    )


def test_mlx_vs_numpy_parity_and_cross_backend_save_load(tmp_path):
    try:
        resolved = resolve_backend("mlx")
    except RuntimeError:
        pytest.skip("当前环境未安装 MLX，跳过 GPU 后端对拍")
    assert resolved == "mlx"

    rng = np.random.default_rng(101)
    days = np.repeat(np.arange(15, dtype=np.int64), 12)
    cols = np.tile(np.arange(12, dtype=np.int64), 15)
    x = rng.normal(size=(len(days), 4)).astype(np.float32)
    y = (0.6 * x[:, 0] - 0.4 * x[:, 1] + 0.2 * rng.normal(size=len(days))).astype(
        np.float64
    )
    batch = ml.Batch.from_arrays(x, y, day=days, col=cols)

    for cls, extra in (
        (CrossSectionMLP, {"hidden": (16, 8), "dropout": 0.0}),
        (CrossSectionAttention, {"d_model": 8, "n_heads": 2, "n_anchors": 3}),
        (TemporalGRU, {"lookback": 4, "hidden": 8}),
    ):
        m_np = cls(
            loss="ic",
            lr=5e-3,
            epochs=4,
            day_batch_size=5,
            seed=7,
            backend="numpy",
            **extra,
        )
        m_mx = cls(
            loss="ic",
            lr=5e-3,
            epochs=4,
            day_batch_size=5,
            seed=7,
            backend="mlx",
            **extra,
        )
        m_np.fit(batch)
        m_mx.fit(batch)
        p_np = m_np.predict(batch)
        p_mx = m_mx.predict(batch)
        # 相同初始化与确定性小批在 float32 vs float64 下预测应高度一致
        corr = float(np.corrcoef(p_np, p_mx)[0, 1])
        assert corr > 0.99, (cls.__name__, corr)

        # MLX 训练权重导出为后端无关 .npz，可在 NumPy 加载逐位预测
        ckpt = tmp_path / cls.__name__
        ml.save_model(m_mx, ckpt)
        reloaded = ml.load_model(ckpt)
        np.testing.assert_allclose(reloaded.predict(batch), p_mx, rtol=1e-6, atol=1e-6)


def test_feature_store_sequence_window_strictly_causal():
    panel, _, _ = make_synth(t=40, n=10, seed=1)
    rng = np.random.default_rng(2)
    f1 = rng.normal(size=(40, 10))
    f2 = rng.normal(size=(40, 10))
    universe = np.ones((40, 10), dtype=bool)
    universe[5, 3] = False  # 人为制造一天停牌缺失

    store_orig = ml.build_store(
        {"f1": f1, "f2": f2},
        panel,
        universe,
        preprocess=ml.Preprocess(winsor=None, standardize=None),
        memory=True,
    )
    cutoff = 20
    sel = store_orig.samples(0, cutoff + 1)
    seq_orig, mask_orig = store_orig.sequence_window(sel, lookback=6)
    assert seq_orig.shape == (sel.stop - sel.start, 6, 2)
    assert mask_orig.shape == (sel.stop - sel.start, 6)

    # 验证第 0 天只有最后一步有效，前面 5 步填 0 且掩码为 False
    day0_idx = np.flatnonzero(store_orig.rows[: sel.stop] == 0)[0]
    assert not mask_orig[day0_idx, :-1].any() and mask_orig[day0_idx, -1]
    assert np.all(seq_orig[day0_idx, :-1] == 0.0)

    # 篡改所有 day > cutoff 的未来特征，day <= cutoff 的滑窗必须逐位不变
    f1_mut = f1.copy()
    f2_mut = f2.copy()
    f1_mut[cutoff + 1 :] = 999.0
    f2_mut[cutoff + 1 :] = -999.0
    store_mut = ml.build_store(
        {"f1": f1_mut, "f2": f2_mut},
        panel,
        universe,
        preprocess=ml.Preprocess(winsor=None, standardize=None),
        memory=True,
    )
    seq_mut, mask_mut = store_mut.sequence_window(sel, lookback=6)
    np.testing.assert_array_equal(seq_orig, seq_mut)
    np.testing.assert_array_equal(mask_orig, mask_mut)


@pytest.mark.parametrize("model_name", ["mlp", "cs_attn", "gru"])
def test_walk_forward_with_dl_models_and_save_alpha(tmp_path, model_name):
    panel, features, _ = make_synth(t=220, n=24, k=4, noise=0.4, seed=13)
    extra = {"epochs": 8, "lr": 5e-3, "backend": "numpy", "loss": "rank_ic"}
    if model_name == "mlp":
        extra["hidden"] = (16, 8)
    elif model_name == "cs_attn":
        extra.update(d_model=8, n_heads=2, n_anchors=3)
    elif model_name == "gru":
        extra.update(lookback=5, hidden=8)

    res = ml.walk_forward(
        features,
        "ret1",
        data=panel,
        model=model_name,
        params=extra,
        retrain="quarter",
        train_days=80,
        valid_days=20,
        start=130,
        root=tmp_path,
        ledger=False,
        cache=True,
    )
    assert res.check() is True
    assert np.isfinite(res.metrics["ic_mean"]) and res.metrics["ic_mean"] > 0.15
    assert res.models and len(res.models) == len(res.folds)
    imp = res.importance()
    assert imp is not None and len(imp["mean"]) == len(features)

    # 统一 Alpha 面板导出与回读对齐
    alpha_file = res.save_alpha(tmp_path / f"{model_name}.npz")
    dates, syms, mat, meta = load_alpha_panel(
        alpha_file, target_dates=panel.dates, target_symbols=panel.symbols
    )
    assert meta["source"] == "ashare.ml.walk_forward"
    assert meta["label"] == "ret1"
    np.testing.assert_allclose(mat, res.pred, equal_nan=True)


def test_heterogeneous_ensemble_with_linear_gbdt_and_mlp(tmp_path):
    panel, features, _ = make_synth(t=200, n=24, k=4, noise=0.4, seed=21)
    ens = ml.Ensemble(
        members=[
            ("ridge", {"alpha": 5.0}),
            ("lgbm", {"n_estimators": 10, "min_data_in_leaf": 10}),
            ("mlp", {"hidden": (12,), "epochs": 6, "lr": 5e-3, "backend": "numpy"}),
        ],
        seeds=(0,),
        combine="rank",
    )
    res = ml.walk_forward(
        features,
        "ret1",
        data=panel,
        model=ens,
        retrain="quarter",
        train_days=80,
        valid_days=20,
        start=130,
        root=tmp_path,
        ledger=False,
        cache=False,
    )
    assert res.check() is True
    assert np.isfinite(res.metrics["ic_mean"]) and res.metrics["ic_mean"] > 0.20


def test_blend_predictions_rank_icir_is_strictly_causal_and_favors_signal():
    rng = np.random.default_rng(77)
    t_len, n_cols = 90, 25
    fwd = rng.normal(0.0, 0.02, size=(t_len, n_cols))
    good = fwd + rng.normal(0.0, 0.01, size=(t_len, n_cols))
    noise = rng.normal(0.0, 1.0, size=(t_len, n_cols))

    res = blend_predictions(
        {"good": good, "noise": noise},
        method="rank_icir",
        forward_returns=fwd,
        lookback=30,
        min_periods=10,
        purge_lag=5,
    )
    assert res.alpha.shape == (t_len, n_cols)
    assert res.mean_weights["good"] > res.mean_weights["noise"]
    assert res.weights_by_day[-1, 0] > 0.75

    # 严格因果性：篡改第 check_day 及之后的未来收益与预测，第 check_day 的集成权重必须逐位不变
    check_day = 60
    fwd_mut = fwd.copy()
    fwd_mut[check_day - 4 :] = (
        -fwd_mut[check_day - 4 :] * 50.0
    )  # purge_lag=5，覆盖 t-4..T
    good_mut = good.copy()
    good_mut[check_day + 1 :] = 0.0
    res_mut = blend_predictions(
        {"good": good_mut, "noise": noise},
        method="rank_icir",
        forward_returns=fwd_mut,
        lookback=30,
        min_periods=10,
        purge_lag=5,
    )
    np.testing.assert_array_equal(
        res.weights_by_day[check_day], res_mut.weights_by_day[check_day]
    )


def test_save_and_load_alpha_panel_alignment_and_validation(tmp_path):
    dates = np.array(["20240102", "20240103", "20240104"])
    symbols = np.array(["000001.SZ", "000002.SZ"])
    alpha = np.array([[1.0, 2.0], [3.0, np.nan], [5.0, 6.0]])
    p = save_alpha_panel(tmp_path / "sig.npz", dates, symbols, alpha, meta={"k": "v"})

    td, ts, aligned, meta = load_alpha_panel(
        p,
        target_dates=["20240101", "20240103", "20240104"],
        target_symbols=["000002.SZ", "600000.SH", "000001.SZ"],
    )
    assert meta == {"k": "v"}
    assert aligned.shape == (3, 3)
    assert np.isnan(aligned[0]).all()
    assert aligned[2, 0] == 6.0 and aligned[2, 2] == 5.0 and np.isnan(aligned[2, 1])

    with pytest.raises(ValueError, match="没有交集"):
        load_alpha_panel(p, target_dates=["20990101"], target_symbols=symbols)


def test_cli_ml_fuse_to_portfolio_optimize_end_to_end(tmp_path, monkeypatch, capsys):
    from ashare.cli import main
    from test.fixtures.synthetic_datadir import cached_datadir

    synthetic = cached_datadir()
    monkeypatch.setenv("ASHARE_DATA_DIR", str(synthetic.root))
    monkeypatch.setenv("ASHARE_PLATFORM_DIR", str(tmp_path / "platform"))
    monkeypatch.setenv("ASHARE_MINING_DIR", str(tmp_path / "mining"))

    def run(*args):
        code = main([*map(str, args), "--json", "--foreground"])
        cap = capsys.readouterr()
        out = json.loads(cap.out) if cap.out.strip() else None
        err = [json.loads(line) for line in cap.err.splitlines() if line.strip()]
        return code, out, err, len(cap.out.encode("utf-8"))

    sig_path = tmp_path / "fused_alpha.npz"
    c1, o1, e1, b1 = run(
        "ml",
        "fuse",
        "--expr",
        "-ts_std(turnover, 20)",
        "--expr",
        "-rank(turnover)",
        "--expr",
        "rank(close / ts_delay(close, 5))",
        "--models",
        "ridge,mlp,cs_attn,gru",
        "--blend",
        "rank_icir",
        "--blend-lookback",
        "20",
        "--epochs",
        "3",
        "--lookback",
        "4",
        "--backend",
        "numpy",
        "--universe",
        "ALL",
        "--retrain",
        "halfyear",
        "--save-signal",
        str(sig_path),
        "--report",
        "--no-png",
    )
    assert c1 == 0, (o1, e1)
    assert b1 < 4096, f"ml fuse stdout 过大（{b1} B）"
    d1 = o1["data"]
    assert [m["model"] for m in d1["models"]] == ["ridge", "mlp", "cs_attn", "gru"]
    assert sig_path.is_file()
    assert d1["report_id"] and d1["report_id"].startswith("factor-")
    assert d1["is"]["sharpe"] is not None

    # 直接把统一 Alpha 面板送进风险约束组合优化 + 真实成本回测
    c2, o2, e2, b2 = run(
        "portfolio",
        "optimize",
        "--signal",
        str(sig_path),
        "--universe",
        "ALL",
        "--rebalance",
        "quarter",
        "--lots",
        "none",
        "--no-png",
    )
    assert c2 == 0, (o2, e2)
    assert b2 < 4096
    d2 = o2["data"]
    assert d2["report_id"] and d2["report_id"].startswith("backtest-")
    assert d2["optimization"]["rebalances"] >= 1
    assert d2["is"]["annual_return"] is not None

    # 报告中心同时登记了融合因子报告与组合优化回测 Tearsheet
    c3, o3, e3, _ = run("report", "list")
    assert c3 == 0, (o3, e3)
    assert o3["data"]["counts"]["factor"] >= 1
    assert o3["data"]["counts"]["backtest"] >= 1

    # 回归测试：--signal 与 --expr 同时传入必须被清晰拒绝（退出码 1）
    c4, o4, e4, _ = run(
        "portfolio",
        "optimize",
        "--signal",
        str(sig_path),
        "--expr",
        "-rank(turnover)",
    )
    assert c4 == 1 and o4 is None and e4[-1]["error"] == "usage"


def test_blend_predictions_equal_rank_mean_and_partial_nan():
    a = np.array([[1.0, 2.0, 3.0, 4.0], [10.0, 20.0, np.nan, 40.0]])
    b = np.array([[100.0, 200.0, 300.0, 400.0], [40.0, 30.0, 20.0, 10.0]])
    r_eq = blend_predictions({"a": a, "b": b}, method="equal")
    r_rm = blend_predictions({"a": a, "b": b}, method="rank_mean")
    assert r_eq.alpha.shape == (2, 4)
    assert r_rm.alpha.shape == (2, 4)
    # 第 2 行第 3 列仅 b 有效，不应因 a 缺失而被整格置 NaN
    assert np.isfinite(r_eq.alpha[1, 2])
    assert np.isfinite(r_rm.alpha[1, 2])
    assert r_rm.mean_weights == {"a": 0.5, "b": 0.5}
