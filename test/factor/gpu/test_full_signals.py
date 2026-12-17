"""全量 GPU 信号与 CPU 参考。覆盖误差最易改变离散决策的输入。"""

from types import SimpleNamespace

import numpy as np
import pytest

from ashare.cli import expressions
from ashare.factor import Evaluator, field
from ashare.factor.mining.gpu import available
from ashare.factor.mining.gpu.backend import MLXBackend
from ashare.factor.mining.gpu.full_signals import FullSignals
from ashare.factor.mining.gpu.order_keys import OrderKeys, _relative, _threshold
from ashare.factor.mining.gpu.sweep import _Lowerer
from test.factor.gpu.test_gpu_sweep import _make_market_cut


@pytest.fixture(scope="module")
def backend():
    ok, reason = available()
    if not ok:
        pytest.skip(reason)
    return MLXBackend()


def formula(text):
    return expressions.prepare(text)[0][0].expression


def test_discrete_pattern_is_bounded():
    lower = _Lowerer().lower
    assert _relative(lower(formula("1 - close / vwap")))
    assert _threshold(lower(formula("returns > 0.05")))
    assert not _threshold(lower(formula("returns > 1.5")))
    assert not _relative(lower(formula("close - 1")))
    assert not _relative(lower(formula("1 - ts_mean(close, 10) / vwap")))


@pytest.mark.parametrize("op", ["multiply", "divide", "add", "subtract"])
def test_device_price_keys_match_rounded_double(backend, op):
    rng = np.random.default_rng(8152)
    a, b = rng.normal(size=(2, 29, 257)) * 33
    a[:, :3] = [1.0, -1.0, 0.0]
    b[:, :3] = 1.0
    keys = OrderKeys(backend, {"close": a, "open": b}, 0)
    expr = SimpleNamespace(op=op, args=(field("close"), field("open")))
    expected = getattr(np, op)(a, b)
    np.testing.assert_array_equal(np.asarray(keys.bits(expr)), expected.view(np.uint64))


def test_signed_ties_raw_and_normalized(backend):
    keys = OrderKeys(backend, {}, 0)
    raw = np.array([[1.0, np.nextafter(1.0, 2.0), -2.0, -0.0, 0.0, np.nan, 1.0, -3.0]])
    bits = backend.mx.array(raw.view(np.uint64))
    values = backend.mx.array(raw.astype(np.float32))
    expected = np.array([[5.5, 7, 2, 3.5, 3.5, np.nan, 5.5, 1]])
    for pct, norm, ref in [
        (False, False, expected),
        (True, False, expected / 7),
        (False, True, (expected - 1) / 6),
    ]:
        got = keys.rank(bits, values, pct=pct, normalize=norm)
        np.testing.assert_allclose(np.asarray(got), ref, rtol=1e-7)


def signals(backend, cut, formulas, first=0):
    engine = FullSignals(
        cut, first, ["ALL"], ["none"], backend=backend, sub_universes=False
    )
    nodes = {text: formula(text) for text in formulas}
    variants = {k: SimpleNamespace(expression=v) for k, v in nodes.items()}
    cpu = dict(Evaluator().evaluate_many(nodes, cut))
    for name, (x, flag) in zip(nodes, engine._signals(variants), strict=True):
        assert not flag.item(), name
        yield name, cpu[name][first:], np.asarray(x)


def test_boundary_returns_and_low_mantissa_ranks(backend):
    # 价格比先变成 float32 会将这三个不同的值合并。
    cut = _make_market_cut()
    q = 1.05
    cut["previous_close"][:] = 1.0
    cut["close"][:] = np.resize(
        [q, np.nextafter(q, 0.0), np.nextafter(q, 2.0)], cut.shape
    )
    cut["close"][:, 9] = np.nan
    texts = [f"returns {op} 0.05" for op in [">", ">=", "<", "<="]]
    texts += ["rank(returns)", "rank(close)", "rank(close/vwap)"]
    for name, ref, x in signals(backend, cut, texts, first=2):
        np.testing.assert_allclose(x, ref, atol=5e-8, rtol=0, err_msg=name)


def test_short_series_precision_and_cse(backend):
    cut = _make_market_cut()
    # 接近均值的二进制报价。float32 原地求和会抹掉最后一格与均值之差。
    raw = cut["turnover"]
    raw[:, :4] = np.float32(0.2)
    raw[::3, 0] = np.nextafter(np.float32(0.2), np.float32(0.1))
    cut["vwap"][15:25, 1] = np.nextafter(cut["close"][15:25, 1], np.inf)
    texts = [
        "turnover > ts_mean(turnover, 3)",
        "ts_corr(rank(close), rank(volume), 3)",
        "ts_cov(close/open - 1, turnover, 5)",
        "ts_std(vwap/close - 1, 5)",
        "ts_corr(turnover, turnover, 3)",
        "close/open-1",
        "(close/open-1)*(close/open-1)",
    ]
    for name, ref, x in signals(backend, cut, texts):
        np.testing.assert_allclose(x, ref, atol=5e-6, rtol=1e-5, err_msg=name)


def test_range_exceptions_are_propagated(backend):
    cut = _make_market_cut()
    bad = FullSignals(cut, 0, ["ALL"], ["none"], backend=backend, sub_universes=False)
    variants = {1: SimpleNamespace(expression=formula("close * 1e8 * 1e8"))}
    assert next(bad._signals(variants))[1].item()


def test_short_ir_keeps_adjacent_prices_and_subnormal_squares(backend):
    # 三天浮点报价相差几个有效位。离差直接平方会在 GPU 上丢失。
    cut = _make_market_cut()
    tiny = 7e-15
    high = np.nextafter(0.125, 1.0)
    cut["turnover"][:, :3] = np.resize(
        [[tiny, 0.125, 1.0], [tiny + 1.7e-19, high, 1.0], [tiny + 1.7e-19, high, 1.0]],
        (len(cut.dates), 3),
    )
    for name, ref, x in signals(backend, cut, ["-ts_ir(turnover,3)"]):
        assert np.isfinite(ref[2:, :2]).all() and np.isnan(ref[:, 2]).all()
        np.testing.assert_allclose(
            x[2:, :3], ref[2:, :3], rtol=2e-6, atol=0.0, err_msg=name
        )


def test_key_windows_match_ranks_with_ties_and_price_gaps(backend):
    cut = _make_market_cut()
    q = np.array([1.05, np.nextafter(1.05, 0), np.nextafter(1.05, 2)])
    cut["close"][:, :3] = np.resize(q, (len(cut.dates), 3))
    cut["open"][:, :3] = np.resize([q[0], q[1], q[2], q[1]], (len(cut.dates), 3))
    cut["vwap"][:, :3] = 1.0
    cut["high"][:, :3] = 1.35
    cut["low"][:, :3] = 1.0
    cut["open"][18, 1] = np.nan
    texts = [
        "ts_rank(open / ts_delay(vwap,1) - 1, 5)",
        "ts_rank((high-low)/close, 3)",
        "ts_rank(rank(returns)-rank(turnover), 3)",
        "ts_rank((2*close-high-low)/(high-low+0.0001*close),10)",
    ]
    for name, ref, x in signals(backend, cut, texts):
        np.testing.assert_allclose(x, ref, rtol=1e-7, atol=0, err_msg=name)


def test_unavailable_syntax_never_disappears(backend):
    from ashare.factor import constant

    engine = FullSignals(_make_market_cut(), 0, ["ALL"], ["none"], backend=backend)
    variants = {1: SimpleNamespace(expression=constant(2.0))}
    with pytest.raises(ValueError, match="constant root"):
        list(engine._signals(variants))


def test_log_spread_survives_large_common_offset(backend):
    cut = _make_market_cut()
    cut["amount"][:, :2] = np.resize(
        [[1e9, 1e9], [1e9 + 2, 1e9], [1e9 + 1, 1e9]], (len(cut.dates), 2)
    )
    for name, ref, x in signals(
        backend,
        cut,
        [
            "ts_corr(log(amount), returns, 3)",
            "ts_ir(log(amount), 3)",
            "ts_rank(log(amount),3)",
        ],
    ):
        assert np.isfinite(ref[3:, 0]).all()
        if name.startswith("ts_rank"):
            np.testing.assert_allclose(x[2:, 1], 2 / 3, rtol=1e-7)
        else:
            assert np.isnan(x[:, 1]).all()
        np.testing.assert_allclose(
            x[3:, 0], ref[3:, 0], rtol=6e-6, atol=3e-6, err_msg=name
        )


def test_absolute_return_keys_preserve_tiny_changes(backend):
    cut = _make_market_cut()
    cut["previous_close"][:, :2] = 1.0
    cut["close"][:, :2] = np.resize(
        [[0.9, 1.1], [np.nextafter(0.9, 0.0), np.nextafter(1.1, 0.0)], [0.9, 1.1]],
        (len(cut.dates), 2),
    )
    cut["turnover"][:, :2] = 0.25
    for name, ref, x in signals(
        backend,
        cut,
        [
            "ts_rank(abs(returns)*turnover,3)",
            "ts_corr(abs(returns)*turnover,returns,3)",
        ],
    ):
        assert np.isfinite(ref[3:, :2]).all()
        np.testing.assert_allclose(
            x[3:, :2], ref[3:, :2], atol=2e-6, rtol=0, err_msg=name
        )


def test_both_kernel_templates_expand_without_hardware():
    from ashare.factor.mining.gpu.key_windows import KeyWindows

    for name in ("metal", "cuda"):
        generated = []

        def capture(target=generated, **kw):
            target.append(kw["source"])

        fast = SimpleNamespace(metal_kernel=capture, cuda_kernel=capture)
        backend = SimpleNamespace(
            mx=SimpleNamespace(fast=fast), stream=None, platform=name
        )
        keys = OrderKeys(backend, {}, 0)
        KeyWindows(backend, keys)
        assert len(generated) == 3
        for code in generated:
            for token in (
                "U64",
                "I64",
                "COL_INDEX",
                "DIST_X",
                "DIST_Y",
                "AS_FLOAT",
                "IS_FINITE",
                "LOGF",
                "NAN_F",
            ):
                assert token not in code
            if name == "cuda":
                assert "metal::" not in code


def test_key_window_ts_rank_treats_signed_zeros_as_ties(backend):
    # 回归测试（来源：PR #113 独立审计）：KeyWindows 的 ts_rank 必须把 -0.0 与 +0.0 归并为同一秩键。
    cut = _make_market_cut()
    cut["turnover"][:, 0] = np.resize([-0.0, 0.0, 0.0, 1.0], len(cut.dates))
    for name, ref, x in signals(backend, cut, ["ts_rank(ts_delay(turnover, 1), 4)"]):
        np.testing.assert_allclose(x[:, 0], ref[:, 0], rtol=1e-7, atol=0, err_msg=name)


def test_order_keys_add_sub_guards_exponent_bounds(backend):
    # 回归测试（来源：PR #113 独立审计）：_ARITH 加减法指数上下溢须返回 invalid，不得回绕成正常数位型。
    invalid = np.uint64(2047 << 52)
    a = np.array([1e308, -1e308, 2.5e-308], dtype=np.float64)
    b = np.array([1e308, -1e308, -2.499999999999e-308], dtype=np.float64)
    keys = OrderKeys(backend, {"close": a.reshape(1, -1)}, 0)
    mx = backend.mx
    got = np.asarray(
        keys.arithmetic("add", mx.array(a.view(np.uint64)), mx.array(b.view(np.uint64)))
    )
    np.testing.assert_array_equal(got, np.full(len(a), invalid, dtype=np.uint64))
