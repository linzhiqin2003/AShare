"""模板预筛按需读取相关性。覆盖顺序、边界、缓存生命周期和设备规约。"""

from types import SimpleNamespace

import numpy as np
import pytest

from ashare.factor.mining.gpu import available, sweep


def _selector(backend):
    return SimpleNamespace(
        backend=backend, mx=backend.mx, stream=backend.stream, device=backend.device
    )


def _numpy_backend():
    # 只给无 GPU 的 CI 提供归一化和矩阵乘法。双向不对称另用构造值验证。
    def adapt(op):
        return lambda *args, stream=None, **kw: op(*args, **kw)

    mx = SimpleNamespace(
        **{
            name: adapt(getattr(np, name))
            for name in (
                "array",
                "mean",
                "sqrt",
                "sum",
                "where",
                "matmul",
                "transpose",
                "abs",
            )
        }
    )
    return SimpleNamespace(
        mx=mx, stream=None, device="metal:mock", evaluate=lambda *args: None
    )


def test_lazy_rounds_and_last_row(monkeypatch):
    monkeypatch.setattr(sweep, "_CORR_BLOCK_MIN", 4)
    monkeypatch.setattr(sweep, "_CORR_BLOCK_ROWS", 4)
    sc = _selector(_numpy_backend())
    calls = []

    # 首行屏蔽 1..7，8 是单行尾块。第二轮重新开放被屏蔽的行。
    def fake(backend, pn, start, rows):
        calls.append((start, rows))
        corr = np.zeros((9, 9), dtype=np.float32)
        corr[0, 1:8] = 1.0
        corr[1, 2] = 0.5
        corr[1, 3] = np.nextafter(np.float32(0.5), np.float32(1.0))
        return corr[start : start + rows]

    monkeypatch.setattr(sweep, "_correlation_block", fake)
    # 同分按输入顺序，阈值恰为 0.5，等于时不拦截，高一个 ULP 时拦截。
    gated = [(i, {"sharpe": 0.0}, np.arange(3)) for i in range(9)]
    for _ in range(2):
        calls.clear()
        kept, dropped = sweep.SweepScreener._select_top(sc, gated, 5, 0.42)
        assert (kept, dropped) == ([0, 8, 1, 2, 4], 4)
        assert calls == [(0, 4), (5, 4)]


@pytest.mark.parametrize(
    "limit,keep", [(None, 3), (1.0, 3), (0.92, 3), (0.919999999, 3), (0.5, 1)]
)
def test_no_correlation_work_without_exclusions(limit, keep):
    gated = [(i, {"sharpe": s}, None) for i, s in enumerate((1, 2, 3, 2))]
    assert sweep.SweepScreener._select_top(None, gated, keep, limit) == (
        [2, 1, 3][:keep],
        4 - keep,
    )


def test_both_directions_and_nan_propagation():
    backend = _numpy_backend()
    inputs = np.array(
        [[0.4, -0.7, 0.8], [-0.6, 1.0, 0.0], [np.nan, -0.2, 1.0]], np.float32
    )

    def multiply(left, right, stream):
        return inputs[left[:, 0], :][:, right[0]]

    backend.mx.matmul = multiply
    pn = np.arange(3)[:, None]
    expected = np.maximum(abs(inputs), abs(inputs.T))
    for start, rows in ((0, 3), (0, 2), (1, 2)):
        np.testing.assert_array_equal(
            sweep._correlation_block(backend, pn, start, rows),
            expected[start : start + rows],
        )


@pytest.mark.parametrize("count,days", [(2048, 17), (2049, 513), (2401, 2186)])
def test_matches_dense_gpu_at_actual_width(count, days, monkeypatch):
    ok, why = available()
    if not ok:
        pytest.skip(why)
    from ashare.factor.mining.gpu.backend import MLXBackend

    be = MLXBackend()
    sc = _selector(be)
    gen = np.random.default_rng(109)
    # 刻意让同族连排，连续多轮和尾块都需访问。
    data = gen.normal(size=(count, days))
    data[:501] = -data[501]
    data[1, :3] = np.nan
    data[-2] = 0
    data[-1] = np.nan
    gated = [(i, {"sharpe": -(i // 3)}, row) for i, row in enumerate(data)]
    select = sweep.SweepScreener._select_top
    actual = select(sc, gated.copy(), 60, 0.7, target_top=5)
    monkeypatch.setattr(sweep, "_CORR_BLOCK_MIN", count + 1)
    assert actual == select(sc, gated.copy(), 60, 0.7, target_top=5)
    if not be.device.startswith("metal:"):
        return
    # 此处直接比每个相关值的位模式，防止仅比较远离阈值的名单漏掉规约差异。
    pn = be.mx.array(np.nan_to_num(data).astype(np.float32))
    full = sweep._correlation_block(be, pn, 0, count)
    block = sweep._CORR_BLOCK_ROWS
    for i in (0, block, count - block):
        tile = sweep._correlation_block(be, pn, i, block)
        np.testing.assert_array_equal(tile.view("u4"), full[i : i + block].view("u4"))


def test_full_matrix_path_skips_packbits_on_cuda(monkeypatch):
    """P1 回归：非 Metal（CUDA）整矩阵路径不得对全矩阵执行 np.packbits，且只计算一次全矩阵。"""
    monkeypatch.setattr(sweep, "_CORR_BLOCK_MIN", 4)
    monkeypatch.setattr(sweep, "_CORR_BLOCK_ROWS", 4)
    be = _numpy_backend()
    be.device = "cuda:mock"
    sc = _selector(be)
    calls = []

    def fake(backend, pn, start, rows):
        calls.append((start, rows))
        corr = np.zeros((9, 9), dtype=np.float32)
        corr[0, 1:8] = 1.0
        corr[1, 2] = 0.5
        corr[1, 3] = np.nextafter(np.float32(0.5), np.float32(1.0))
        return corr[start : start + rows]

    monkeypatch.setattr(sweep, "_correlation_block", fake)
    monkeypatch.setattr(
        np,
        "packbits",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("no packbits")),
    )
    gated = [(i, {"sharpe": 0.0}, np.arange(3)) for i in range(9)]
    kept, dropped = sweep.SweepScreener._select_top(sc, gated, 5, 0.42)
    assert (kept, dropped) == ([0, 8, 1, 2, 4], 4)
    assert calls == [(0, 9)]
