"""逐笔对照冻结的 NumPy 模型，包含实际方向、再冻结和非调仓日。"""

from types import SimpleNamespace

import numpy as np
import pytest
from panelbt.reference_weights import simulate

from ashare.factor.groupbt.weights import decay_linear
from ashare.factor.mining.gpu import available
from ashare.factor.mining.gpu.backend import MLXBackend
from ashare.factor.mining.gpu.ledger import WeightLedger


@pytest.fixture(scope="module")
def ledger():
    ok, why = available()
    if not ok:
        pytest.skip(why)
    return WeightLedger(MLXBackend())


def oracle(w, ret, perm, decay, rebalance, first):
    targets = decay_linear(
        np.pad(w.astype(float), ((first, 0), (0, 0)), constant_values=np.nan), decay
    )[first:]
    # 仅调仓日传给逐日模拟器，之后按实际持仓补齐非调仓日。
    take = np.arange(0, len(w), rebalance)
    result = simulate(targets[take], ret[take], perm[take] & 1, perm[take] & 2)
    held = result["weights"][np.arange(len(w)) // rebalance]
    pnl = (held * np.nan_to_num(ret)).sum(axis=1)
    turn = np.zeros(len(w))
    turn[take] = result["turnover"]
    return held, np.stack((pnl, turn), axis=1)


def test_dispatch_contract_without_gpu():
    # 无 GPU 主机同样执行输入校验与两种后端源码生成。
    for name in ("metal", "cuda"):
        kernels = []
        mx = SimpleNamespace(
            float32=np.float32,
            uint8=np.uint8,
            fast=SimpleNamespace(
                metal_kernel=lambda out=kernels, **kw: out.append(kw),
                cuda_kernel=lambda out=kernels, **kw: out.append(kw),
            ),
        )
        runner = WeightLedger(SimpleNamespace(mx=mx, stream=None, platform=name))
        assert len(kernels) == 1
        for token in ("REDUCE_SIDES", "TG_SHARED", "SIMD_SUM", "BARRIER", "GROUP_ID"):
            assert token not in kernels[0]["source"]
        w = np.zeros((1, 3, 10), np.float32)
        r = w[0]
        flags = r.astype(np.uint8)
        for bad in [(), ((-1, 1),), ((0, 0),)]:
            with pytest.raises(ValueError):
                runner.run(w, r, flags, bad)
        for bad in [
            (w[0], r, flags),
            (w, r, flags[:, 1:]),
            (w, r.astype(float), flags),
            (w, r, flags.astype(bool)),
            (w[:, :, :0], r[:, :0], flags[:, :0]),
        ]:
            with pytest.raises(ValueError):
                runner.run(*bad, [(0, 1)])


def test_rescale_can_freeze_another_column(ledger):
    # 第二日第 0 列买入受阻。余量转移后第 1 列由减仓变增仓，再次被冻结。
    w = np.array(
        [
            [
                [0, 0.25, 0.25, -0.5],
                [0.35, 0.11, 0.04, -0.5],
                [np.nan, np.nan, 0.5, -0.5],
                [0.5, 0, 0, -0.5],
                [0, 0, 0, 0],
            ]
        ],
        dtype=np.float32,
    )
    perm = np.full(w.shape[1:], 3, np.uint8)
    perm[1, :2] = 2
    perm[2, 1] = 0
    perm[3, 3] = 1
    ret = np.ones(perm.shape, dtype=np.float32) * 0.01
    ret[2, 1] = 0.33
    out, held = ledger.run(*map(ledger.mx.array, (w, ret, perm)), [(0, 1)], record=True)
    ref, stats = oracle(w[0], ret, perm, 0, 1, 0)
    np.testing.assert_allclose(held[0, 0], ref, atol=1e-7)
    np.testing.assert_allclose(out[0, 0], stats, atol=1e-7)
    assert np.asarray(held)[0, 0, 2, 1] == 0.25
    assert np.asarray(held)[0, 0, 1, 1] == 0.25


@pytest.mark.parametrize(
    "cols,first", [(1, 0), (33, 7), (129, 0), (1025, 31), (5929, 0), (8192, 4)]
)
def test_against_independent_books(ledger, cols, first):
    t = 29
    rng = np.random.default_rng(159 + cols)
    w = rng.standard_normal((2, t, cols), dtype=np.float32)
    w /= np.abs(w).sum(2, keepdims=True)
    w[rng.random(w.shape) < 0.27] = np.nan
    w[:, 9] = np.nan
    ret = rng.standard_normal((t, cols), dtype=np.float32) * 0.02
    ret[3] = np.nan
    perm = rng.choice(
        np.arange(4, dtype=np.uint8), ret.shape, p=[0.13, 0.09, 0.1, 0.68]
    )
    perm[4] = 0
    cfg = [(0, 1), (1, 3), (6, 1), (12, 5), (87, 7), (2, 60)]
    args = (*map(ledger.mx.array, (w, ret, perm)), cfg)
    out, held = ledger.run(*args, first=first, record=True)
    out, held = np.asarray(out), np.asarray(held)
    again, empty = ledger.run(*args, first=first)
    assert empty is None
    np.testing.assert_array_equal(again, out)
    for i, weights in enumerate(w):
        for k, (decay, rebalance) in enumerate(cfg):
            positions, metrics = oracle(weights, ret, perm, decay, rebalance, first)
            current = held[i, k]
            changes = np.diff(current.astype(float), axis=0, prepend=0.0)
            assert not np.any((changes > 1e-12) & ((perm & 1) == 0))
            assert not np.any((changes < -1e-12) & ((perm & 2) == 0))
            assert not np.any(changes[np.arange(t) % rebalance != 0])
            np.testing.assert_allclose(current, positions, atol=3e-7, rtol=3e-6)
            np.testing.assert_allclose(out[i, k], metrics, atol=5e-7, rtol=3e-6)
