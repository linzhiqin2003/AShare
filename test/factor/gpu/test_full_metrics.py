"""GPU 日序列、起算日与共同样本统计的逐项参考。"""

from types import SimpleNamespace

import numpy as np
import pytest

from ashare.factor import field, groupbt
from ashare.factor.mining.gpu import available
from ashare.factor.mining.gpu.backend import MLXBackend
from ashare.factor.mining.gpu.full import FullSweep
from ashare.factor.mining.gpu.full_metrics import _CORRELATION, _OPEN, Statistics
from ashare.factor.mining.gpu.sweep_kernels import sweep_source
from test.factor.gpu.test_gpu_sweep import _make_market_cut


@pytest.fixture(scope="module")
def backend():
    ok, why = available()
    if not ok:
        pytest.skip(why)
    return MLXBackend()


def test_kernel_expansion_and_grid_check():
    for target in ("metal", "cuda"):
        for body in (_OPEN, _CORRELATION):
            code = sweep_source(body, target)
            for token in (
                "GROUP_ID",
                "TID",
                "SIMD_SUM",
                "IS_FINITE",
                "AS_UINT",
                "SIMD_IMIN",
                "SIMD_IMAX",
                "NAN_F",
            ):
                assert token not in code
    row = dict(universe="ALL", neutralize="none", decay=0, rebalance=1)
    with pytest.raises(ValueError, match="网格"):
        FullSweep(None, 0, [row, row])


def test_common_dates_and_constants(backend):
    stats = Statistics(backend, ["20240102", "20240103", "20240104"], [(0, 1)])
    rows = np.random.default_rng(373).normal(size=(27, 2185)).astype(np.float32)
    rows[3:7, :40] = np.nan
    rows[0, ::13] = np.nan
    rows[1, :] = 0.1
    rows[2, 2:] = np.nan
    rows[7] = rows[0] * -2
    rows[-1, ::4] = np.nan
    got = stats.correlations(
        backend.mx.array(rows), 0, np.arange(1, len(rows), dtype=np.int32)
    )
    assert np.isnan(got[:2]).all()
    for i in range(3, len(rows)):
        both = np.isfinite(rows[0]) & np.isfinite(rows[i])
        expected = abs(np.corrcoef(rows[0, both], rows[i, both])[0, 1])
        np.testing.assert_allclose(got[i - 1], expected, rtol=0, atol=2e-6)


def test_opening_uses_original_order_and_scheduled_days(backend):
    stats = Statistics(
        backend, ["20240102", "20240103", "20240104", "20240105"], [(0, 1), (6, 2)]
    )
    # 10 个同分，原始列 0 可买或列 9 可卖才可开仓。压缩列序完全反转。
    mx = backend.mx
    cols = mx.array(np.arange(9, -1, -1, dtype=np.int32))
    scores = mx.ones((1, 4, 10))
    mask = mx.ones((4, 10), dtype=mx.bool_)
    flags = np.zeros((4, 10), np.uint8)
    flags[0, 0] = 1
    flags[0, 9] = 2
    flags[1, 0] = 2
    flags[2, 9] = 1
    got = stats.start(scores, mask, mx.array(flags), cols)
    np.testing.assert_array_equal(np.asarray(got), [[1, 2]])
    flags[:] = 0
    np.testing.assert_array_equal(
        np.asarray(stats.start(scores, mask, mx.array(flags), cols)), [[4, 4]]
    )


@pytest.mark.parametrize("trade_at", ["open", "close"])
def test_main_and_nested_daily_against_cpu(backend, trade_at):
    cut = _make_market_cut(t=97, n=133)
    first = 7
    # 首日两边都无法开仓。随后有轮换的涨停、跌停、停牌及长期无法平仓。
    cut["can_buy_open"][first + 1 : first + 5] = False
    cut["can_sell_open"][first + 1 : first + 5] = False
    cut["can_sell_open"][20:48, 4:16] = False
    cut["can_buy_open"][15:37, 60:78] = False
    cut["upper_limit"][15:37, 60:78] = cut["close"][15:37, 60:78]
    cut["lower_limit"][20:48, 4:16] = cut["close"][20:48, 4:16]
    cut["member_csi300"][25:41, 4:16] = False
    grid = [
        dict(universe="TOP1800", neutralize="none", decay=d, rebalance=r)
        for d, r in ((0, 1), (6, 2), (12, 5))
    ]
    engine = FullSweep(cut, first, grid, trade_at=trade_at, backend=backend)
    seen = []

    def audit(i, row, daily):
        result = groupbt.run(
            cut["turnover"],
            cut,
            "TOP1800",
            trade_at=trade_at,
            weights_only=True,
            weights_portfolio=True,
            decay=row["decay"],
            rebalance=row["rebalance"],
            window=(cut.dates[first], "20250101"),
        )
        for (pnl, turnover), ref in zip(
            daily, [result, *result.subs.values()], strict=True
        ):
            expected = ref.pnl["weights"][first + 1 : -1]
            np.testing.assert_allclose(pnl, expected, rtol=0, atol=1e-7, equal_nan=True)
            np.testing.assert_allclose(
                turnover,
                ref.turnover["weights"][first + 1 : -1],
                rtol=0,
                atol=2e-5,
                equal_nan=True,
            )
        seen.append(i)

    engine.run_full(
        {"t": SimpleNamespace(expression=field("turnover"))},
        [r.copy() for r in grid],
        audit=audit,
    )
    assert seen == [0, 1, 2]
