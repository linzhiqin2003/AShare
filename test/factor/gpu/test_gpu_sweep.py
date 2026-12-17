"""`ashare alpha sweep --gpu` 一级粗筛（`SweepScreener` / `sweep_kernels`）差分、边界与确定性测试。

验证范围：
1. 配置参数校验、早期衰减分母公式（含 `first < decay` 与 `decay > T_is`）、算子白名单与 CUDA 模板展开
   （无需 GPU，CPU-only CI 环境同样运行）；
2. `sweep.py` 扩展算子（`sqrt`、`power`、`signed_power`、比较/逻辑、`where`、`is_nan`、`not_`、`and_`、
   `or_`、`fill_nan`、`cs_scale`、`ts_sum(min_periods<w)`、`ts_count`、`ts_sumif`、`ts_cov` 及
   `cs_pct_rank` / `ts_pct_rank` 表达式改写）相对 `panelops` float64 的缺失一致性与数值精度；
3. `_MarketState` 及 `sweep_kernels.py` 融合内核（行业/市值/市值+行业中性化、抽池归一化、线性衰减、
   多 `(decay, rebalance)` 无交易限制权重回测、快速 `cs_rank`）对 `groupbt.weights` 与
   `groupbt.run(..., trade_limitation=False, weights_only=True)` 的全网格差分测试；
4. 恶劣边界：无行业（`<= 0`）、单股行业、>64 行业、全缺失行、前导缺失行（`first_live > 0`）、
   常数因子行、零方差 `logcap`、float32 范围溢出（`> 1e15` / `< 1e-15`）、不支持算子、常量根、
   显存受限分批与重复运行逐位确定性。
"""

from __future__ import annotations

import math
import re
from types import SimpleNamespace

import numpy as np
import panelops
import pytest

from ashare.factor import Evaluator, call, constant, field, groupbt
from ashare.factor.formula import dsl, ops
from ashare.factor.groupbt import weights as gb_weights
from ashare.factor.mining.gpu import available
from ashare.factor.mining.gpu.kernels import BODIES as CORE_BODIES
from ashare.factor.mining.gpu.kernels import source as render_kernel_source
from ashare.factor.mining.gpu.sweep import (
    SweepGpuConfig,
    SweepScreener,
    _fast_forward_exec,
    _fast_industry_codes,
    _Lowerer,
    _MarketState,
    _row_decay_denom,
    _sweep_supported_node,
)
from ashare.factor.mining.gpu.sweep_kernels import (
    SWEEP_BODIES,
    SWEEP_BT_MAX_CONFIGS,
    SWEEP_BT_MAX_RING,
    SWEEP_CS_RANK_MAX_N,
    SWEEP_ELEM_OPS,
    SWEEP_GROUP_MAX_G,
    SWEEP_KERNEL_ID,
    SweepKernelSuite,
    sweep_source,
)

OK, WHY = available()
needs_gpu = pytest.mark.skipif(not OK, reason=f"GPU 不可用：{WHY}")

MEAN_TOL = 1e-5
SPREAD_TOL = 1e-3
WEIGHT_TOL = 2e-4
PNL_TOL = 2e-4
METRIC_SHARPE_TOL = 2e-2
METRIC_TURNOVER_TOL = 2e-3
RANK_CELLS = 1e-3

T_OP, N_OP = 160, 67  # 非 32 / 256 倍数，覆盖线程组边界

# Metal 专属标识符与未展开占位符：CUDA 模板展开后绝对不能残留
_METAL_ONLY_TOKENS = (
    "thread_position_in_grid",
    "threadgroup_position_in_grid",
    "thread_position_in_threadgroup",
    "thread_index_in_simdgroup",
    "threadgroup_barrier",
    "metal::",
    "simd_sum",
    "simd_prefix_inclusive_sum",
    "simd_shuffle_xor",
    "simd_shuffle",
    "simd_ballot",
    "simd_any",
    "as_type<",
    "mem_flags",
)
_UNEXPANDED_MACROS = (
    "COL_INDEX",
    "ROW_ID",
    "LANE_ID",
    "SIMD_SUM",
    "SIMD_PREFIX",
    "SHFL_XOR",
    "SIMD_ANY",
    "SIMD_BALLOT",
    "SHFL_IDX_U32",
    "CTZ32",
    "POPC32",
    "AS_UINT",
    "AS_FLOAT",
    "POWF",
    "WARP_SYNC",
    "SWEEP_STACK",
    "LOGF",
    "IS_FINITE",
    "SQRT",
    "NAN_F",
    "INF_F",
    "TG_SHARED",
    "BARRIER",
    "GROUP_ID",
    "TID",
)


def _compare(gpu, cpu):
    g, c = np.asarray(gpu, np.float64), np.asarray(cpu, np.float64)
    gf, cf = np.isfinite(g), np.isfinite(c)
    out = {"missing": int((gf != cf).sum()), "rel": 0.0, "abs": 0.0, "differ": 0.0}
    both = gf & cf
    if both.any():
        d = np.abs(g[both] - c[both])
        scale = float(np.median(np.abs(c[both]))) or 1.0
        out["abs"] = float(d.max())
        out["rel"] = float((d / np.maximum(np.abs(c[both]), scale)).max())
        out["differ"] = float((d > 1e-3 * max(scale, 1.0)).mean())
    return out


def _adversarial_panels(t=T_OP, n=N_OP, seed=17):
    """含 NaN、0、负数、大量并列、常数窗口、±inf 的恶劣面板三元组。"""
    rng = np.random.default_rng(seed)
    x = 15.0 * np.exp(np.cumsum(rng.normal(0.0, 0.02, (t, n)), axis=0))
    y = rng.normal(0.0, 1.5, (t, n))
    cond = rng.choice([-2.0, 0.0, 0.0, 1.0, 3.5], size=(t, n)).astype(np.float64)

    x[rng.random((t, n)) < 0.04] = np.nan
    y[rng.random((t, n)) < 0.04] = np.nan
    cond[rng.random((t, n)) < 0.05] = np.nan

    # 停牌段 / 上市前 / 退市后
    x[40:52, 5] = np.nan
    x[:25, 6] = np.nan
    x[120:, 7] = np.nan

    # 常数窗口与全零列段
    x[60:90, 8] = 11.25
    y[60:90, 8] = -0.75
    y[60:90, 9] = 0.0
    cond[60:90, 8] = 0.0
    cond[60:90, 9] = 1.0

    # 大量并列
    x[:, 10:16] = np.round(x[:, 10:16])
    y[:, 10:16] = np.round(y[:, 10:16])

    # 非有限极值与零边界
    x[100, 16] = np.inf
    x[101, 17] = -np.inf
    y[102, 18] = np.inf
    y[103, 19] = -np.inf
    cond[104, 20] = np.inf
    cond[105, 21] = -np.inf
    y[70:76, 22] = 0.0
    y[70:76, 23] = -0.0
    x[70:76, 24] = 0.0

    # 整行全缺失 / 整行常数 / 整行仅 1 个有效值
    x[10, :] = np.nan
    y[10, :] = np.nan
    x[11, :] = 4.0
    y[11, :] = 0.0
    x[12, :] = np.nan
    x[12, 3] = 9.5
    y[12, :] = np.nan
    y[12, 3] = -2.5

    return (
        np.ascontiguousarray(x, dtype=np.float64),
        np.ascontiguousarray(y, dtype=np.float64),
        np.ascontiguousarray(cond, dtype=np.float64),
    )


class _DummyCut:
    """实现 SweepScreener 与 groupbt.run 所需的最小面板协议（无磁盘 IO）。"""

    def __init__(self, arrays, dates, symbols, version="test-gpu-sweep"):
        self._arrays = arrays
        self.dates = np.asarray(dates, dtype=str)
        self.symbols = np.asarray(symbols, dtype=str)
        self.stop = len(self.dates)
        self.shape = (len(self.dates), len(self.symbols))
        self.version = version

    def __getitem__(self, name):
        return self._arrays[name]


def _make_market_cut(
    t=90,
    n=67,
    *,
    start_date="20180102",
    seed=23,
    n_industries=12,
    bad_industry_cols=(),
    singleton_industry_col=None,
    zero_var_logcap_rows=(),
    all_zero_industry=False,
):
    """构造带完整 groupbt 字段的合成面板，精确控制行业、市值、成分、停牌边界。"""
    rng = np.random.default_rng(seed)
    base = np.datetime64(f"{start_date[:4]}-{start_date[4:6]}-{start_date[6:]}")
    dates = []
    cur = base
    while len(dates) < t:
        if np.is_busday(cur):
            dates.append(str(cur).replace("-", ""))
        cur += np.timedelta64(1, "D")
    symbols = [f"{600000 + j:06d}.SH" for j in range(n)]

    rets = rng.normal(0.0003, 0.02, (t, n))
    close = 15.0 * np.exp(np.cumsum(rets, axis=0))
    open_ = close * np.exp(rng.normal(0.0, 0.005, (t, n)))
    high = np.maximum(open_, close) * (1.0 + rng.uniform(0.001, 0.02, (t, n)))
    low = np.minimum(open_, close) * (1.0 - rng.uniform(0.001, 0.02, (t, n)))
    adj = np.ones((t, n), dtype=np.float64)
    volume = rng.uniform(1e5, 5e6, (t, n))
    amount = volume * close
    turnover = rng.uniform(0.005, 0.08, (t, n))
    mv = np.exp(rng.normal(np.log(1e10), 1.1, (t, n)))
    for row in zero_var_logcap_rows:
        mv[row, :] = 2.5e10

    is_listed = np.ones((t, n), dtype=bool)
    is_listed[:10, n - 1] = False
    is_listed[t - 8 :, n - 2] = False
    is_suspended = np.zeros((t, n), dtype=bool)
    is_suspended[20:25, 3] = True
    has_quote = is_listed & ~is_suspended

    # 停牌 / 未上市位置置 NaN 价格
    for arr in (open_, close, high, low, volume, amount, turnover):
        arr[~has_quote] = np.nan
    mv[~is_listed] = np.nan

    if all_zero_industry:
        industry = np.zeros((t, n), dtype=np.int64)
    else:
        codes = np.array([101 + (j % n_industries) for j in range(n)], dtype=np.int64)
        industry = np.broadcast_to(codes, (t, n)).copy()
        for col in bad_industry_cols:
            industry[:, col] = 0 if col % 2 == 0 else -1
        if singleton_industry_col is not None:
            industry[:, singleton_industry_col] = 999999

    # 构造嵌套指数成分（保证 CSI300 / CSI500 / CSI1000 每天都有成分）
    c1 = max(2, n // 4)
    c2 = max(c1 + 2, n // 2)
    c3 = max(c2 + 2, (3 * n) // 4)
    csi300 = np.zeros((t, n), dtype=bool)
    csi500 = np.zeros((t, n), dtype=bool)
    csi1000 = np.zeros((t, n), dtype=bool)
    csi300[:, :c1] = True
    csi500[:, c1:c2] = True
    csi1000[:, c2:c3] = True

    upper_limit = close * 1.1
    lower_limit = close * 0.9
    can_buy_open = has_quote.copy()
    can_sell_open = has_quote.copy()

    arrays = {
        "open": np.ascontiguousarray(open_),
        "close": np.ascontiguousarray(close),
        "high": np.ascontiguousarray(high),
        "low": np.ascontiguousarray(low),
        "vwap": np.ascontiguousarray((open_ + close) * 0.5),
        "volume": np.ascontiguousarray(volume),
        "amount": np.ascontiguousarray(amount),
        "turnover": np.ascontiguousarray(turnover),
        "adj_factor": np.ascontiguousarray(adj),
        "previous_close": np.ascontiguousarray(
            np.vstack([np.full((1, n), np.nan), close[:-1]])
        ),
        "listing_age": np.ascontiguousarray(
            np.broadcast_to(np.arange(1, t + 1, dtype=np.float64)[:, None], (t, n))
        ),
        "upper_limit": np.ascontiguousarray(upper_limit),
        "lower_limit": np.ascontiguousarray(lower_limit),
        "total_market_cap": np.ascontiguousarray(mv),
        "industry": np.ascontiguousarray(industry),
        "is_listed": np.ascontiguousarray(is_listed),
        "is_suspended": np.ascontiguousarray(is_suspended),
        "has_quote": np.ascontiguousarray(has_quote),
        "can_buy_open": np.ascontiguousarray(can_buy_open),
        "can_sell_open": np.ascontiguousarray(can_sell_open),
        "member_csi300": np.ascontiguousarray(csi300),
        "member_csi500": np.ascontiguousarray(csi500),
        "member_csi1000": np.ascontiguousarray(csi1000),
    }
    return _DummyCut(arrays, dates, symbols)


def _sweep_args(**overrides):
    defaults = dict(
        min_sharpe=None,
        min_fitness=None,
        max_turnover=10.0,
        min_sub_sharpe=None,
        min_coverage=None,
        max_corr=None,
        top=20,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


# =====================================================================================
# 一、无 GPU 也可运行的合约、公式与 CUDA 模板静态检查
# =====================================================================================


def test_sweep_gpu_config_validation():
    cfg = SweepGpuConfig(margin=0.0, keep_top=1, memory_limit=1024)
    assert cfg.margin == 0.0 and cfg.keep_top == 1 and cfg.memory_limit == 1024
    for bad in (
        {"margin": -0.01},
        {"margin": math.nan},
        {"margin": math.inf},
        {"margin": -math.inf},
        {"margin": True},
        {"margin": "0.25"},
        {"keep_top": 0},
        {"keep_top": -3},
        {"keep_top": True},
        {"keep_top": 1.5},
        {"memory_limit": 0},
        {"memory_limit": -10},
        {"memory_limit": True},
        {"memory_limit": 1.5},
    ):
        with pytest.raises(ValueError):
            SweepGpuConfig(**bad)


@pytest.mark.parametrize(
    ("first", "length", "decay"),
    [
        (0, 20, 6),
        (2, 20, 12),  # 0 < first < decay：早期行分母必须用 first + s，而非 s 或满窗口
        (5, 8, 12),  # decay > length 且 first < decay
        (20, 15, 6),  # first >= decay：每行都是满窗口分母 d*(d+1)/2
        (0, 5, 12),  # first == 0 且 decay > length
    ],
)
def test_row_decay_denom_matches_panelbt_convention(first, length, decay):
    """验证早期行衰减分母 kk = min(decay - 1, first + s) 与 groupbt / panelbt 同口径。"""
    got = _row_decay_denom(first, length, decay).reshape(-1).astype(np.float64)
    # 独立参考：构造长度 first + length 的全 1 历史，取 [first:] 段
    full_ones = np.ones((first + length, 1), dtype=np.float64)
    # 若每行输入都是 1，分子在 [first:] 上实际只有 [first:] 内的过去项，而分母按总行号 first + s 计：
    want = []
    for s in range(length):
        kk = min(decay - 1, first + s)
        want.append((kk + 1) * decay - kk * (kk + 1) / 2.0)
    np.testing.assert_allclose(got, want, rtol=0.0, atol=1e-6)
    # 特别检验 first == 0 时与 groupbt.weights.decay_linear 对全 1 序列的比值一致
    if first == 0:
        dec = gb_weights.decay_linear(full_ones, decay).reshape(-1)
        np.testing.assert_allclose(dec, np.ones(length), rtol=0.0, atol=1e-12)


def test_sweep_supported_node_whitelist():
    for op, params in (
        ("sqrt", {}),
        ("power", {}),
        ("signed_power", {}),
        ("where", {}),
        ("is_nan", {}),
        ("not_", {}),
        ("and_", {}),
        ("or_", {}),
        ("fill_nan", {}),
        ("lt", {}),
        ("le", {}),
        ("gt", {}),
        ("ge", {}),
        ("eq", {}),
        ("ne", {}),
        ("cs_scale", {"scale": 2.0}),
        ("ts_sum", {"window": 10, "min_periods": 1}),
        ("ts_sum", {"window": 10, "min_periods": 5}),
        ("ts_count", {"window": 10, "min_periods": 10}),
        ("ts_sumif", {"window": 10, "min_periods": 10}),
        ("ts_cov", {"window": 10, "min_periods": 10, "ddof": 1}),
    ):
        assert _sweep_supported_node(op, params), (op, params)

    for op, params in (
        ("ts_product", {"window": 5, "min_periods": 5}),
        ("ts_median", {"window": 5, "min_periods": 5}),
        ("ts_cov", {"window": 10, "min_periods": 10, "ddof": 0}),
        ("ts_count", {"window": 10, "min_periods": 5}),
        ("ts_sumif", {"window": 10, "min_periods": 5}),
        ("ts_sum", {"window": 10, "min_periods": 0}),
        ("ts_sum", {"window": 10, "min_periods": 11}),
        ("sqrt", {"unknown_param": 1}),
    ):
        assert not _sweep_supported_node(op, params), (op, params)


def _iter_kernel_bodies():
    """收集 kernels.py 与 sweep_kernels.py 的全部内核正文。"""
    bodies = {f"kernels.{name}": spec[0] for name, spec in CORE_BODIES.items()}
    for name, spec in SWEEP_BODIES.items():
        bodies[f"sweep_kernels.{name}"] = spec[0]
    return bodies


def test_cuda_kernel_templates_clean_expansion():
    """所有内核（含 sweep_kernels.py 全部 19 个内核）展开为 CUDA 后不得残留 Metal 标识或占位符。"""
    bodies = _iter_kernel_bodies()
    assert len(SWEEP_BODIES) == 19
    assert isinstance(SWEEP_KERNEL_ID, str) and len(SWEEP_KERNEL_ID) == 16
    for name, body in bodies.items():
        render = (
            sweep_source if name.startswith("sweep_kernels.") else render_kernel_source
        )
        cuda_src = render(body, "cuda")
        metal_src = render(body, "metal")
        for metal_tok in _METAL_ONLY_TOKENS:
            assert metal_tok not in cuda_src, (name, metal_tok)
        assert not re.search(r"\bthreadgroup\b", cuda_src), (name, "threadgroup")
        for macro in _UNEXPANDED_MACROS:
            assert not re.search(rf"\b{macro}\b", cuda_src), (name, macro)
            assert not re.search(rf"\b{macro}\b", metal_src), (name, macro)
        # 检查 CUDA 静态共享内存声明不超 48 KB（若声明了固定数字大小）
        for m in re.finditer(
            r"__shared__\s+(float|int|unsigned\s+int|unsigned\s+short)\s+\w+\[(\d+)\]",
            cuda_src,
        ):
            elem_bytes = 2 if "short" in m.group(1) else 4
            elems = int(m.group(2))
            assert elems * elem_bytes <= 48 * 1024, (name, elems, elem_bytes)

    # 验证各融合内核常量均遵守 CUDA 48 KB 共享内存与 256 线程组资源上限
    assert SWEEP_GROUP_MAX_G <= 64
    assert SWEEP_CS_RANK_MAX_N <= 8192
    assert SWEEP_BT_MAX_CONFIGS <= 16
    assert SWEEP_BT_MAX_RING <= 64


def test_fast_forward_exec_handles_long_suspension_across_seed_blocks():
    """停牌超过 256 个交易日并跨越 first+1 时，分块回溯前填与全历史 groupbt._adjusted 逐位一致。"""
    t, n, first = 340, 12, 300
    cut = _make_market_cut(t=t, n=n, seed=211, n_industries=4)
    # 列 2 在 [10 : 312] 连续停牌 302 天（跨越 256 行回溯块边界），最后有效价在第 9 行
    cut._arrays["open"][10:312, 2] = np.nan
    cut._arrays["close"][10:312, 2] = np.nan
    # 列 5 在 [0 : 320] 从未上市（无历史有效价）
    cut._arrays["open"][:320, 5] = np.nan
    cut._arrays["close"][:320, 5] = np.nan
    # 列 7 在 [280 : 305] 停牌（单块回溯内）
    cut._arrays["open"][280:305, 7] = np.nan
    cut._arrays["close"][280:305, 7] = np.nan
    # 制造除权复权因子跳变，检验复权价乘法口径
    cut._arrays["adj_factor"][100:, :] = 1.5

    for trade_at in ("open", "close"):
        got = _fast_forward_exec(cut, trade_at, first)
        from ashare.factor.groupbt import api as gb_api

        full_fwd = gb_api._forward_return(gb_api._adjusted(cut, trade_at))
        want = full_fwd[first + 1 : cut.stop - 1]
        want = np.where(np.isfinite(want), want, 0.0).astype(np.float32)
        np.testing.assert_array_equal(got, want)


def test_fast_industry_codes_dtypes_and_boundaries():
    """覆盖无符号整数、含 <=0 负值、超 LUT 上限 (>2_000_000)、全 0 与空数组。"""
    # 1. uint32 含 0
    u = np.array([[0, 101, 205, 101], [205, 0, 101, 309]], dtype=np.uint32)
    codes, g = _fast_industry_codes(u)
    assert g == 3 and codes.dtype == np.int32
    np.testing.assert_array_equal(codes, [[-1, 0, 1, 0], [1, -1, 0, 2]])

    # 2. 有符号含负数与 0
    s = np.array([[-5, 0, 801010, 801780], [801780, -1, 0, 801010]], dtype=np.int64)
    codes, g = _fast_industry_codes(s)
    assert g == 2
    np.testing.assert_array_equal(codes, [[-1, -1, 0, 1], [1, -1, -1, 0]])

    # 3. 超过 _IND_LUT_MAX_CODE（走 np.unique + searchsorted 分支）
    big = np.array([[0, 5_000_001, -1, 9_999_999]], dtype=np.int64)
    codes, g = _fast_industry_codes(big)
    assert g == 2
    np.testing.assert_array_equal(codes, [[-1, 0, -1, 1]])

    big_u = np.array([[0, 5_000_001, 9_999_999]], dtype=np.uint32)
    codes, g = _fast_industry_codes(big_u)
    assert g == 2
    np.testing.assert_array_equal(codes, [[-1, 0, 1]])

    # 4. 全 <= 0 / 空数组
    assert _fast_industry_codes(np.zeros((4, 5), dtype=np.int64)) == (None, 0)
    assert _fast_industry_codes(np.zeros((4, 5), dtype=np.uint32)) == (None, 0)
    assert _fast_industry_codes(np.empty((0, 5), dtype=np.int64)) == (None, 0)


def test_lowerer_ast_peephole_structure():
    """验证 _Lowerer 对 cs_pct_rank / cs_valid_count / ts_pct_rank / valid 的精确降阶。"""
    low = _Lowerer()
    fx = field("close")

    # dsl.rank(x) -> 单节点 gpu_cs_pct_rank(x)（彻底消除 cs_rank(x*0+1)）
    r_node = low.lower(dsl.rank(fx))
    assert r_node.op == "gpu_cs_pct_rank" and r_node.args[0].op == "field"

    # ops.cs_valid_count(x) -> 单节点 gpu_cs_valid_count(x)
    vc_node = low.lower(ops.cs_valid_count(fx))
    assert vc_node.op == "gpu_cs_valid_count" and vc_node.args[0].op == "field"

    # dsl.ts_rank(x, 10) -> divide(ts_rank(x, 10), 10.0)（彻底消除 ts_sum/is_nan/not_）
    tr10 = low.lower(dsl.ts_rank(fx, 10))
    assert tr10.op == "divide"
    assert tr10.args[0].op == "ts_rank"
    assert tr10.args[1].op == "constant" and dict(tr10.args[1].params)["value"] == 10.0

    # dsl.ts_rank(x, 1) -> 直接返回 ts_rank(x, 1)
    tr1 = low.lower(dsl.ts_rank(fx, 1))
    assert tr1.op == "ts_rank"

    # 非满窗 ops.ts_pct_rank(x, 10, 1) 绝不得误改写为除以常数 10
    tr_mp1 = low.lower(ops.ts_pct_rank(fx, 10, 1))
    assert tr_mp1.op == "divide" and tr_mp1.args[1].op == "ts_sum"


# =====================================================================================
# 二、GPU Sweep 扩展算子 & AST 改写差分测试（vs panelops float64）
# =====================================================================================


@pytest.fixture(scope="module")
def gpu_be():
    from ashare.factor.mining.gpu.backend import MLXBackend

    return MLXBackend()


@pytest.fixture(scope="module")
def op_screener(gpu_be):
    x, y, cond = _adversarial_panels()
    cut = _make_market_cut(t=T_OP, n=N_OP, seed=31)
    cut._arrays["adv_x"] = x
    cut._arrays["adv_y"] = y
    cut._arrays["adv_cond"] = cond
    sc = SweepScreener(
        cut,
        first=0,
        universes=["ALL"],
        neutralizations=["none"],
        sub_universes=False,
        backend=gpu_be,
    )
    return sc, cut, x, y, cond


def _eval_gpu_expr(screener: SweepScreener, expr, *, lower=True):
    """经 SweepScreener 完整 DAG 规划与求值路径计算表达式，返回 float64 numpy 矩阵。"""
    root = screener._lower(expr) if lower else expr
    order, uses = _eval_schedule([root])
    uses[root.digest] += 1
    want = {root.digest: 1}
    inline, refs = screener._plan(order, uses, want)
    memo = {}
    for node in order:
        d = node.digest
        if d in inline:
            continue
        params = dict(node.params)
        if node.op == "field":
            val = screener._field(params["value"])
        elif node.op == "constant":
            continue
        else:
            leaves = refs[d]
            nargs = [memo[k] for k in leaves]
            val = screener._compute_node(node, params, inline, leaves, nargs)
        memo[d] = val
    arr, _flag = memo[root.digest]
    return screener.backend.to_host(arr)


def _eval_schedule(roots):
    from ashare.factor.engine import _schedule

    return _schedule(roots)


def _eval_cpu_expr(cut, expr):
    return Evaluator().evaluate(expr, cut)


@needs_gpu
@pytest.mark.parametrize("op", ["sqrt", "is_nan", "not_"])
@pytest.mark.parametrize("fname", ["adv_x", "adv_y", "adv_cond"])
def test_extra_unary_ops_match_panelops(op_screener, op, fname):
    sc, cut, _, _, _ = op_screener
    expr = call(op, field(fname))
    assert sc.unsupported(expr) is None
    got = _eval_gpu_expr(sc, expr)
    want = _eval_cpu_expr(cut, expr)
    r = _compare(got, want)
    assert r["missing"] == 0, (op, fname, r)
    assert r["rel"] <= MEAN_TOL, (op, fname, r)


@needs_gpu
@pytest.mark.parametrize(
    "expr_fn",
    [
        lambda x, y: call("power", x, 2.0),
        lambda x, y: call("power", y, 2.0),  # 负数偶次幂
        lambda x, y: call("power", y, 3.0),  # 负数奇次幂
        lambda x, y: call("power", y, 0.5),  # 负数分数次幂 -> NaN
        lambda x, y: call("power", y, 0.0),  # 0^0 == 1
        lambda x, y: call("power", y, -1.0),  # 0^-1 -> NaN
        lambda x, y: call("power", x, call("minimum", call("maximum", y, -1.5), 1.5)),
        lambda x, y: call("power", 2.0, call("minimum", call("maximum", y, -3.0), 3.0)),
        lambda x, y: call("signed_power", y, 0.5),
        lambda x, y: call("signed_power", y, 2.0),
        lambda x, y: call("signed_power", y, 0.0),
        lambda x, y: call("signed_power", y, -1.0),
        lambda x, y: call("signed_power", y, call("minimum", call("abs", y), 2.0)),
        lambda x, y: call("signed_power", -2.5, call("minimum", call("abs", y), 2.0)),
    ],
    ids=lambda f: f(field("x"), field("y")).op,
)
def test_power_and_signed_power_match_panelops(op_screener, expr_fn):
    sc, cut, _, _, _ = op_screener
    expr = expr_fn(field("adv_x"), field("adv_y"))
    assert sc.unsupported(expr) is None
    got = _eval_gpu_expr(sc, expr)
    want = _eval_cpu_expr(cut, expr)
    r = _compare(got, want)
    assert r["missing"] == 0, (expr, r)
    assert r["rel"] <= SPREAD_TOL, (expr, r)


@needs_gpu
@pytest.mark.parametrize("op", ["lt", "le", "gt", "ge", "eq", "ne"])
@pytest.mark.parametrize("mode", ["pp", "ps", "sp", "self"])
def test_comparison_ops_match_panelops(op_screener, op, mode):
    sc, cut, _, _, _ = op_screener
    fx, fy = field("adv_x"), field("adv_y")
    if mode == "pp":
        expr = call(op, fx, fy)
    elif mode == "ps":
        expr = call(op, fy, 0.0)
    elif mode == "sp":
        expr = call(op, 0.0, fy)
    else:
        expr = call(op, fx, fx)
    assert sc.unsupported(expr) is None
    got = _eval_gpu_expr(sc, expr)
    want = _eval_cpu_expr(cut, expr)
    r = _compare(got, want)
    assert r["missing"] == 0, (op, mode, r)
    assert r["abs"] == 0.0, (op, mode, r)


@needs_gpu
@pytest.mark.parametrize("op", ["and_", "or_"])
@pytest.mark.parametrize("mode", ["pp", "ps0", "ps1", "sp0", "sp1"])
def test_logical_ops_match_panelops(op_screener, op, mode):
    sc, cut, _, _, _ = op_screener
    fc, fy = field("adv_cond"), field("adv_y")
    if mode == "pp":
        expr = call(op, fc, fy)
    elif mode == "ps0":
        expr = call(op, fc, 0.0)
    elif mode == "ps1":
        expr = call(op, fc, 1.0)
    elif mode == "sp0":
        expr = call(op, 0.0, fc)
    else:
        expr = call(op, 1.0, fc)
    assert sc.unsupported(expr) is None
    got = _eval_gpu_expr(sc, expr)
    want = _eval_cpu_expr(cut, expr)
    r = _compare(got, want)
    assert r["missing"] == 0, (op, mode, r)
    assert r["abs"] == 0.0, (op, mode, r)


@needs_gpu
@pytest.mark.parametrize("mode", ["ppp", "psp", "pps", "pss", "s1pp", "s0pp"])
def test_where_matches_panelops(op_screener, mode):
    sc, cut, _, _, _ = op_screener
    fc, fx, fy = field("adv_cond"), field("adv_x"), field("adv_y")
    mapping = {
        "ppp": call("where", fc, fx, fy),
        "psp": call("where", fc, 3.5, fy),
        "pps": call("where", fc, fx, -2.0),
        "pss": call("where", fc, 1.0, -1.0),
        "s1pp": call("where", 1.0, fx, fy),
        "s0pp": call("where", 0.0, fx, fy),
    }
    expr = mapping[mode]
    assert sc.unsupported(expr) is None
    got = _eval_gpu_expr(sc, expr)
    want = _eval_cpu_expr(cut, expr)
    r = _compare(got, want)
    assert r["missing"] == 0, (mode, r)
    assert r["rel"] <= MEAN_TOL, (mode, r)


@needs_gpu
@pytest.mark.parametrize("mode", ["scalar_zero", "scalar_neg", "panel", "scalar_x"])
def test_fill_nan_matches_panelops(op_screener, mode):
    sc, cut, _, _, _ = op_screener
    fx, fy = field("adv_x"), field("adv_y")
    mapping = {
        "scalar_zero": call("fill_nan", fx, 0.0),
        "scalar_neg": call("fill_nan", fy, -7.25),
        "panel": call("fill_nan", fx, fy),
        "scalar_x": call("fill_nan", fy, fx),
    }
    expr = mapping[mode]
    assert sc.unsupported(expr) is None
    got = _eval_gpu_expr(sc, expr)
    want = _eval_cpu_expr(cut, expr)
    r = _compare(got, want)
    assert r["missing"] == 0, (mode, r)
    assert r["rel"] <= MEAN_TOL, (mode, r)


@needs_gpu
@pytest.mark.parametrize("fname", ["adv_x", "adv_y"])
def test_cs_scale_matches_panelops(op_screener, fname):
    """`panelops.cs_scale` 共享截面签名（默认 scale=3.0 仅给 cs_winsor_mad 用），
    实际语义恒为 x / sum(|x|)，不乘 params['scale']。同时验证 dsl.scale(x) 与组合项。"""
    sc, cut, _, _, _ = op_screener
    for expr in (
        dsl.scale(field(fname)),
        call("cs_scale", field(fname), scale=1.0),
        call("cs_scale", field(fname), scale=2.5),
        dsl.scale(field("adv_x")) + dsl.rank(field("adv_y")),
    ):
        assert sc.unsupported(expr) is None
        got = _eval_gpu_expr(sc, expr)
        want = _eval_cpu_expr(cut, expr)
        r = _compare(got, want)
        assert r["missing"] == 0, (expr, r)
        assert r["rel"] <= MEAN_TOL, (expr, r)


@needs_gpu
@pytest.mark.parametrize(
    ("window", "min_periods"),
    [(5, 1), (10, 1), (10, 4), (20, 1), (200, 1), (200, 180)],
)
def test_ts_sum_min_periods_matches_panelops(op_screener, window, min_periods):
    sc, cut, _, _, _ = op_screener
    for fname in ("adv_x", "adv_y"):
        expr = call("ts_sum", field(fname), window=window, min_periods=min_periods)
        assert sc.unsupported(expr) is None
        got = _eval_gpu_expr(sc, expr)
        want = _eval_cpu_expr(cut, expr)
        r = _compare(got, want)
        assert r["missing"] == 0, (fname, window, min_periods, r)
        assert r["rel"] <= SPREAD_TOL, (fname, window, min_periods, r)


@needs_gpu
@pytest.mark.parametrize("window", [1, 5, 20, 200])
def test_ts_count_and_ts_sumif_match_panelops(op_screener, window):
    sc, cut, _, _, _ = op_screener
    fx, fy, fc = field("adv_x"), field("adv_y"), field("adv_cond")
    for expr in (
        call("ts_count", fc, window=window, min_periods=window),
        call("ts_count", fy, window=window, min_periods=window),
        call("ts_sumif", fx, fc, window=window, min_periods=window),
        call("ts_sumif", fy, fc, window=window, min_periods=window),
    ):
        assert sc.unsupported(expr) is None
        got = _eval_gpu_expr(sc, expr)
        want = _eval_cpu_expr(cut, expr)
        r = _compare(got, want)
        assert r["missing"] == 0, (expr.op, window, r)
        assert r["rel"] <= SPREAD_TOL, (expr.op, window, r)


@needs_gpu
@pytest.mark.parametrize("window", [1, 2, 5, 20, 200])
def test_ts_cov_matches_panelops(op_screener, window):
    sc, cut, _, _, _ = op_screener
    fx, fy = field("adv_x"), field("adv_y")
    for expr in (
        call("ts_cov", fx, fy, window=window, min_periods=window, ddof=1),
        call("ts_cov", fx, fx, window=window, min_periods=window, ddof=1),
    ):
        assert sc.unsupported(expr) is None
        got = _eval_gpu_expr(sc, expr)
        want = _eval_cpu_expr(cut, expr)
        r = _compare(got, want)
        assert r["missing"] == 0, (window, r)
        assert r["rel"] <= SPREAD_TOL, (window, r)
        # 常数窗口 (row 75, col 8)：window >= 2 时方差为 0，ts_cov 必须精确为 0.0 而非 NaN
        if 2 <= window <= 15:
            assert got[75, 8] == 0.0 and want[75, 8] == 0.0


@needs_gpu
@pytest.mark.parametrize("lower", [True, False])
def test_cs_pct_rank_and_ts_pct_rank_match_panelops(op_screener, lower):
    """覆盖 ops.cs_pct_rank（dsl.rank）、ops.cs_valid_count 与 ops.ts_pct_rank（dsl.ts_rank），
    同时验证 _Lowerer 降阶前后与 panelops float64 一致。"""
    sc, cut, _, _, _ = op_screener
    fx, fy = field("adv_x"), field("adv_y")

    # cs_valid_count & cs_pct_rank：含全缺失行、单股有效行（应得 1.0）、大量并列行
    for base in (fx, fy, fx - fy):
        vc = ops.cs_valid_count(base)
        r_vc = _compare(_eval_gpu_expr(sc, vc, lower=lower), _eval_cpu_expr(cut, vc))
        assert r_vc["missing"] == 0 and r_vc["abs"] == 0.0, (lower, r_vc)

        expr = ops.cs_pct_rank(base)
        assert sc.unsupported(expr) is None
        got = _eval_gpu_expr(sc, expr, lower=lower)
        want = _eval_cpu_expr(cut, expr)
        r = _compare(got, want)
        assert r["missing"] == 0, (lower, r)
        assert r["differ"] <= RANK_CELLS, (lower, r)
        # 单有效值行 row 12, col 3：rank = 1 / 1 = 1.0
        if np.isfinite(want[12, 3]):
            assert got[12, 3] == pytest.approx(1.0, abs=1e-5)

    # ts_pct_rank：w=1, 5, 20, 200（含窗口不满、含 NaN、含常数窗口）
    for w in (1, 5, 20, 200):
        for base in (fx, fy):
            expr = ops.ts_pct_rank(base, w, w)
            assert sc.unsupported(expr) is None
            got = _eval_gpu_expr(sc, expr, lower=lower)
            want = _eval_cpu_expr(cut, expr)
            r = _compare(got, want)
            assert r["missing"] == 0, (lower, w, r)
            assert r["differ"] <= RANK_CELLS, (lower, w, r)

    # 复合 BRAIN 表达式（验证 peephole 改写与通用 DAG 共享子树无冲突）
    inner = ops.ts_pct_rank(fx, 10, 10) - ops.cs_pct_rank(fy)
    assert sc.unsupported(inner) is None
    r_inner = _compare(
        _eval_gpu_expr(sc, inner, lower=lower), _eval_cpu_expr(cut, inner)
    )
    assert r_inner["missing"] == 0 and r_inner["abs"] <= MEAN_TOL, r_inner

    combo = ops.cs_pct_rank(inner)
    assert sc.unsupported(combo) is None
    r = _compare(_eval_gpu_expr(sc, combo, lower=lower), _eval_cpu_expr(cut, combo))
    assert r["missing"] == 0, r
    # 使用与有效截面数互质的窗口 w=7（避免 k/10 - m/66 人工有理数并列），验证二次排名漂移 <= RANK_CELLS
    cont = ops.cs_pct_rank(
        ops.ts_pct_rank(field("close"), 7, 7) - ops.cs_pct_rank(field("volume"))
    )
    r_cont = _compare(_eval_gpu_expr(sc, cont, lower=lower), _eval_cpu_expr(cut, cont))
    assert r_cont["missing"] == 0 and r_cont["differ"] <= RANK_CELLS, (lower, r_cont)


# =====================================================================================
# 三、_MarketState / 融合内核 vs groupbt.weights 与 groupbt.run 差分测试
# =====================================================================================


@needs_gpu
@pytest.mark.parametrize("n_stocks,n_ind", [(67, 12), (257, 31), (1025, 70)])
def test_market_state_neutralization_and_pool_ops_match_groupbt_weights(
    gpu_be, n_stocks, n_ind
):
    """验证 group_demean（含 >64 行业回退、industry<=0、单股行业）、vector_neut（含零方差 logcap）、
    cap 十分位、cap+industry、normalize_pool、decay_weights 与 groupbt.weights 精确一致。"""
    t = 45
    cut = _make_market_cut(
        t=t,
        n=n_stocks,
        seed=40 + n_stocks,
        n_industries=n_ind,
        bad_industry_cols=(0, 1, 2),
        singleton_industry_col=4,
        zero_var_logcap_rows=(5, 18),
    )
    rng = np.random.default_rng(100 + n_stocks)
    factor = rng.normal(0.0, 2.0, (t, n_stocks))
    factor[rng.random((t, n_stocks)) < 0.05] = np.nan
    factor[3, :] = np.nan  # 全缺失行
    factor[4, :] = 2.5  # 常数因子行
    factor[6, :] = np.nan
    factor[6, 10] = 3.0  # 仅 1 个有效值
    factor[7, 11] = np.inf
    factor[7, 12] = -np.inf

    first = 4  # 故意设 first < decay 检验分母截断
    mkt = _MarketState(
        gpu_be,
        cut,
        first,
        universes=["TOP1800", "ALL"],
        neutralizations=["none", "industry", "cap", "cap+industry"],
        trade_at="open",
        sub_universes=True,
    )
    fac_is = factor[first:]
    # groupbt.run (Rust) 和 GPU upload 均先把 ±inf 清洗为 NaN 再进中性化；
    # Python 参考函数 groupbt.weights.group_demean 只检查 ~np.isnan，故先对齐清洗。
    fac_is_clean = np.where(np.isfinite(fac_is), fac_is, np.nan)
    g_fac = gpu_be.upload(fac_is)

    # 1. industry group_demean
    ind_raw = np.asarray(cut["industry"][first:], dtype=np.int64)
    ind_groups = np.where(ind_raw > 0, ind_raw, -1)
    want_ind = gb_weights.group_demean(fac_is_clean, ind_groups)
    got_ind = gpu_be.to_host(mkt.group_demean(g_fac, mkt.ind_state))
    r = _compare(got_ind, want_ind)
    assert r["missing"] == 0, ("industry", n_stocks, n_ind, r)
    assert r["abs"] <= WEIGHT_TOL, ("industry", n_stocks, n_ind, r)
    # 单股行业列 4 在有效行上必为 0.0
    valid_s = np.isfinite(want_ind[:, 4])
    assert np.allclose(got_ind[valid_s, 4], 0.0, atol=1e-6)
    # industry <= 0 列必全为 NaN
    for col in (0, 1, 2):
        assert np.isnan(got_ind[:, col]).all()

    # 2. cap decile group_demean
    mv = np.asarray(cut["total_market_cap"][first:], dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        lc = np.where(mv > 0, np.log(mv), np.nan)
    want_cap = gb_weights.group_demean(fac_is_clean, gb_weights.cap_buckets(lc, 10))
    got_cap = gpu_be.to_host(mkt.group_demean(g_fac, mkt.cap_state))
    r = _compare(got_cap, want_cap)
    assert r["missing"] == 0, ("cap", r)
    assert r["abs"] <= WEIGHT_TOL, ("cap", r)

    # 3. cap+industry (vector_neut after industry demean)，含零方差 logcap 行 (5-first=1, 18-first=14)
    want_ci = gb_weights.vector_neut(want_ind, lc)
    got_ci = gpu_be.to_host(
        mkt.vector_neut(mkt.group_demean(g_fac, mkt.ind_state), mkt.logcap)
    )
    r = _compare(got_ci, want_ci)
    assert r["missing"] == 0, ("cap+industry", r)
    assert r["abs"] <= WEIGHT_TOL, ("cap+industry", r)

    # 4. normalize_pool + decay_weights
    ps = mkt.pool_start_for["TOP1800"]
    pinfo = mkt.pools[("TOP1800", ps)]
    mask_full = groupbt.universe_mask(cut, "TOP1800", ps)[first:]
    cols = np.asarray(pinfo["cols"], dtype=np.int64)
    want_norm = gb_weights.normalize(np.where(mask_full, want_ci, np.nan))[:, cols]
    g_norm = mkt.normalize_pool(gpu_be.upload(want_ci), pinfo)
    got_norm = gpu_be.to_host(g_norm)
    r = _compare(got_norm, want_norm)
    assert r["missing"] == 0, ("normalize_pool", r)
    assert r["abs"] <= WEIGHT_TOL, ("normalize_pool", r)

    # 5. decay_weights：覆盖 decay=0, 1, 3, 6, 12 以及 decay > T_is
    for decay in (0, 1, 3, 6, 12, (t - first) + 7):
        got_dec = gpu_be.to_host(mkt.decay_weights(g_norm, decay))
        # 按 panelbt 同口径（分母用 first + s，分子只累加窗口 [0..s] 内历史）算参考
        if decay <= 1:
            want_dec = want_norm.copy()
        else:
            w0 = np.where(np.isnan(want_norm), 0.0, want_norm)
            num = np.zeros_like(w0)
            for k in range(min(decay, w0.shape[0])):
                num[k:] += (decay - k) * w0[: w0.shape[0] - k]
            den = _row_decay_denom(first, w0.shape[0], decay).astype(np.float64)
            want_dec = np.where(np.isnan(want_norm), np.nan, num / den)
        r = _compare(got_dec, want_dec)
        assert r["missing"] == 0, ("decay", decay, r)
        assert r["abs"] <= WEIGHT_TOL, ("decay", decay, r)


@needs_gpu
def test_all_zero_industry_yields_all_nan_neutralization(gpu_be):
    """全部股票 industry <= 0 时中性化返回全 NaN，并在 SweepScreener 中安全回退至 CPU。"""
    cut = _make_market_cut(t=40, n=32, all_zero_industry=True, seed=55)
    mkt = _MarketState(
        gpu_be,
        cut,
        first=0,
        universes=["ALL"],
        neutralizations=["industry", "cap+industry"],
        sub_universes=False,
    )
    x = gpu_be.upload(np.asarray(cut["turnover"], dtype=np.float64))
    out = gpu_be.to_host(mkt.group_demean(x, mkt.ind_state))
    assert np.isnan(out).all()


@needs_gpu
@pytest.mark.parametrize("trade_at", ["open", "close"])
@pytest.mark.parametrize("universe", ["TOP800", "TOP1800", "ALL"])
@pytest.mark.parametrize("sub_universes", [True, False])
def test_gpu_backtest_grid_matches_groupbt_no_limit(
    gpu_be, trade_at, universe, sub_universes
):
    """全网格对拍：4 种中性化 × decay (0,1,3,6,12) × rebalance (1,5,20) × trade_at × universe
    与 `groupbt.run(..., trade_limitation=False, weights_only=True)` 精确对齐。"""
    cut = _make_market_cut(t=85, n=64, seed=71, n_industries=8, bad_industry_cols=(0,))
    first = 5  # 0 < first < decay=6,12，同时覆盖早期分母逻辑
    window = (str(cut.dates[first]), "20990101")
    expr = -dsl.stddev(field("turnover"), 5)
    alpha_cpu = Evaluator().evaluate(expr, cut)

    neuts = ["none", "industry", "cap", "cap+industry"]
    decays = [0, 1, 3, 6, 12]
    rebalances = [1, 5, 20]

    sc = SweepScreener(
        cut,
        first=first,
        universes=[universe],
        neutralizations=neuts,
        trade_at=trade_at,
        sub_universes=sub_universes,
        backend=gpu_be,
    )
    sig_gpu = gpu_be.upload(alpha_cpu)
    flag = gpu_be.range_flag(sig_gpu)
    rows = [
        dict(universe=universe, neutralize=n, decay=d, rebalance=r)
        for n in neuts
        for d in decays
        for r in rebalances
    ]
    scores_map, fail_reason = sc._score_signal((sig_gpu, flag), rows)
    assert fail_reason is None

    # 抽样组合覆盖全部 4 中性化 × 全部 5 decay × 全部 3 rebalance（60 组全核对）
    for row in rows:
        gpu_m, gpu_pnl = scores_map[id(row)]
        res = groupbt.run(
            alpha_cpu,
            cut,
            universe,
            trade_at=trade_at,
            trade_limitation=False,
            group_neutralize=None if row["neutralize"] == "none" else row["neutralize"],
            decay=row["decay"],
            rebalance=row["rebalance"],
            weights_portfolio=True,
            weights_only=True,
            sub_universes=sub_universes,
            window=window,
        )
        # groupbt.run 返回 [first:] 对应 [first..stop-1]，执行日为 first+1..stop-2（共 t_is-2 天）
        cpu_pnl_full = res.pnl["weights"][first + 1 : cut.stop - 1]
        cpu_to_full = res.turnover["weights"][first + 1 : cut.stop - 1]
        assert np.array_equal(np.isfinite(gpu_pnl), np.isfinite(cpu_pnl_full)), row
        ok = np.isfinite(cpu_pnl_full)
        assert ok.any(), row
        assert np.abs(gpu_pnl[ok] - cpu_pnl_full[ok]).max() <= PNL_TOL, row

        from ashare.factor.groupbt.metrics import performance

        cpu_perf = performance(
            res.pnl["weights"][first:], res.turnover["weights"][first:]
        )
        assert gpu_m["sharpe"] is not None
        assert abs(gpu_m["sharpe"] - cpu_perf["sharpe"]) <= METRIC_SHARPE_TOL, (
            row,
            gpu_m["sharpe"],
            cpu_perf["sharpe"],
        )
        assert abs(gpu_m["turnover"] - cpu_perf["turnover"]) <= METRIC_TURNOVER_TOL, (
            row,
            gpu_m["turnover"],
            cpu_perf["turnover"],
        )
        assert abs(gpu_m["return_"] - cpu_perf["return"]) <= 5e-3, (
            row,
            gpu_m["return_"],
            cpu_perf["return"],
        )
        # sub_sharpe 对拍
        if sub_universes and res.subs:
            cpu_subs = [
                performance(
                    sub.pnl["weights"][first:], sub.turnover["weights"][first:]
                )["sharpe"]
                for sub in res.subs.values()
            ]
            assert gpu_m["sub_sharpe"] is not None
            assert abs(gpu_m["sub_sharpe"] - min(cpu_subs)) <= METRIC_SHARPE_TOL, (
                row,
                gpu_m["sub_sharpe"],
                min(cpu_subs),
            )
        else:
            assert gpu_m["sub_sharpe"] is None
        # coverage 精确一致
        last_mask = groupbt.universe_mask(
            cut, universe, sc.market.pool_start_for[universe]
        )[-1]
        cpu_cov = float(np.isfinite(alpha_cpu[-1, last_mask]).mean())
        assert gpu_m["coverage"] == pytest.approx(cpu_cov, abs=1e-6)
        _ = cpu_to_full


@needs_gpu
@pytest.mark.parametrize("first", [0, 3, 15])
@pytest.mark.parametrize("decay", [6, 30])
def test_gpu_backtest_early_row_decay_and_decay_gt_t_is(gpu_be, first, decay):
    """专门检验 first == 0、0 < first < decay、first > decay 以及 decay > T_is 边界。"""
    t_total = first + 22  # T_is = 22，故 decay=30 > T_is
    cut = _make_market_cut(t=t_total, n=40, seed=89, n_industries=6)
    window = (str(cut.dates[first]), "20990101")
    rng = np.random.default_rng(19)
    alpha = rng.normal(0.0, 1.0, (t_total, 40))

    sc = SweepScreener(
        cut,
        first=first,
        universes=["ALL"],
        neutralizations=["industry"],
        sub_universes=False,
        backend=gpu_be,
    )
    sig_gpu = gpu_be.upload(alpha)
    flag = gpu_be.range_flag(sig_gpu)
    rows = [
        dict(universe="ALL", neutralize="industry", decay=decay, rebalance=r)
        for r in (1, 5)
    ]
    scores_map, fail = sc._score_signal((sig_gpu, flag), rows)
    assert fail is None

    for row in rows:
        gpu_m, gpu_pnl = scores_map[id(row)]
        res = groupbt.run(
            alpha,
            cut,
            "ALL",
            trade_at="open",
            trade_limitation=False,
            group_neutralize="industry",
            decay=decay,
            rebalance=row["rebalance"],
            weights_portfolio=True,
            weights_only=True,
            sub_universes=False,
            window=window,
        )
        cpu_pnl = res.pnl["weights"][first + 1 : cut.stop - 1]
        assert np.array_equal(np.isfinite(gpu_pnl), np.isfinite(cpu_pnl)), (
            first,
            decay,
            row,
        )
        ok = np.isfinite(cpu_pnl)
        assert np.abs(gpu_pnl[ok] - cpu_pnl[ok]).max() <= PNL_TOL, (first, decay, row)
        from ashare.factor.groupbt.metrics import performance

        cpu_perf = performance(
            res.pnl["weights"][first:], res.turnover["weights"][first:]
        )
        assert abs(gpu_m["sharpe"] - cpu_perf["sharpe"]) <= METRIC_SHARPE_TOL


@needs_gpu
def test_leading_nan_rows_first_live_and_all_nan_middle_rows(gpu_be):
    """前导全 NaN 行（first_live > 0）与中间全 NaN 行在 rebalance=1,5、decay=0,6 下与 CPU 一致。"""
    cut = _make_market_cut(t=70, n=48, seed=97, n_industries=6)
    first = 4
    window = (str(cut.dates[first]), "20990101")
    rng = np.random.default_rng(101)
    alpha = rng.normal(0.0, 1.0, (70, 48))
    alpha[: first + 13, :] = np.nan  # 前 13 个 IS 交易日全 NaN -> first_live > 0
    alpha[first + 30, :] = np.nan  # 中间某日全 NaN

    sc = SweepScreener(
        cut,
        first=first,
        universes=["TOP1800"],
        neutralizations=["cap+industry"],
        sub_universes=False,
        backend=gpu_be,
    )
    sig_gpu = gpu_be.upload(alpha)
    rows = [
        dict(universe="TOP1800", neutralize="cap+industry", decay=d, rebalance=r)
        for d in (0, 6)
        for r in (1, 5)
    ]
    scores_map, fail = sc._score_signal((sig_gpu, gpu_be.range_flag(sig_gpu)), rows)
    assert fail is None
    for row in rows:
        gpu_m, gpu_pnl = scores_map[id(row)]
        res = groupbt.run(
            alpha,
            cut,
            "TOP1800",
            trade_at="open",
            trade_limitation=False,
            group_neutralize="cap+industry",
            decay=row["decay"],
            rebalance=row["rebalance"],
            weights_portfolio=True,
            weights_only=True,
            sub_universes=False,
            window=window,
        )
        cpu_pnl = res.pnl["weights"][first + 1 : cut.stop - 1]
        assert np.array_equal(np.isfinite(gpu_pnl), np.isfinite(cpu_pnl)), row
        ok = np.isfinite(cpu_pnl)
        assert ok.any()
        assert np.abs(gpu_pnl[ok] - cpu_pnl[ok]).max() <= PNL_TOL, row
        assert gpu_m["sharpe"] is not None


# =====================================================================================
# 四、SweepScreener 端到端边界、回退、分批与确定性
# =====================================================================================


@needs_gpu
def test_fallback_reasons_unsupported_constant_overflow_and_nonfinite(gpu_be):
    """验证不支持算子、常量根、float32 上/下溢（含包在 rank/ts_rank 内的溢出）、
    不支持的 min_periods、全常数信号一律放行给 Stage 2 CPU，绝不误丢。"""
    cut = _make_market_cut(t=60, n=40, seed=113, n_industries=6)
    e_ok = -dsl.stddev(field("turnover"), 5)
    e_unsup = call("ts_product", field("close"), window=5, min_periods=5)
    e_unsup_ts_pct = ops.ts_pct_rank(
        field("close"), 10, 1
    )  # min_periods=1 != w -> 不支持
    e_const_root = constant(1.0)
    e_big = field("amount") * field("amount") * field("amount")  # > 1e15
    e_big_ranked = dsl.rank(
        e_big
    )  # 外层 rank 结果在 (0,1]，但子树溢出标记绝不能被 AST 改写吞掉
    e_big_ts_ranked = dsl.ts_rank(
        e_big, 5
    )  # 同上，检验 ts_pct_rank 改写保留子树 range_flag
    e_tiny = field("turnover") * 1e-16  # 0 < |x| < 1e-15
    e_const_sig = field("turnover") * 0.0 + 3.0  # 全常数 -> 归一化全 NaN -> nonfinite

    all_exprs = (
        e_ok,
        e_unsup,
        e_unsup_ts_pct,
        e_const_root,
        e_big,
        e_big_ranked,
        e_big_ts_ranked,
        e_tiny,
        e_const_sig,
    )
    variants = {
        e.digest: SimpleNamespace(source=f"e_{i}", expression=e)
        for i, e in enumerate(all_exprs)
    }
    candidates = [
        dict(
            digest=key,
            expr=v.source,
            universe="ALL",
            neutralize="industry",
            decay=0,
            rebalance=1,
        )
        for key, v in variants.items()
    ]
    sc = SweepScreener(
        cut,
        first=0,
        universes=["ALL"],
        neutralizations=["industry"],
        sub_universes=False,
        backend=gpu_be,
    )
    # 设一个极高 min_sharpe=100 迫使正常信号被 GPU 过滤掉，而所有异常/不支持信号仍必须放行！
    args = _sweep_args(min_sharpe=100.0)
    forwarded, summary = sc.screen(
        variants, candidates, args, SweepGpuConfig(margin=0.25)
    )

    fwd_digests = {r["digest"] for r in forwarded}
    assert e_ok.digest not in fwd_digests  # 正常低夏普被过滤
    for must_keep in all_exprs[1:]:
        assert must_keep.digest in fwd_digests, must_keep

    reasons = summary["fallback_reasons"]
    assert reasons.get("unsupported", 0) == 3
    assert reasons.get("float32 range", 0) == 4
    assert reasons.get("nonfinite", 0) == 1
    assert summary["fallback_count"] == 8
    assert summary["gpu_screened"] == 1
    assert summary["gpu_dropped"] == 1
    assert summary["cpu_rechecked"] == 8


@needs_gpu
def test_decay_reentry_nan_hole_and_rebalance_interaction(gpu_be):
    """股票在 decay 窗口内缺席（NaN）后重入，以及 decay>1 × rebalance>1 交互：
    - 缺席当天衰减权重必为 NaN（持仓 0），不得把前一天衰减值漏到缺席日；
    - 重入日必须把缺席前的历史权重按正确距离计入分子；
    - 非调仓日保持上一调仓日权重，而下一调仓日的衰减分子必须纳入所有中间日 w_norm。"""
    t, n, first = 60, 40, 3
    cut = _make_market_cut(t=t, n=n, seed=139, n_industries=6)
    window = (str(cut.dates[first]), "20990101")
    rng = np.random.default_rng(141)
    alpha = rng.normal(0.0, 1.0, (t, n))
    # 故意在股票 5..12 制造 2 天 NaN 洞后重入，以及在调仓日 s=10 制造单日全 NaN 强平
    alpha[first + 6 : first + 8, 5:13] = np.nan
    alpha[first + 10, :] = np.nan
    alpha[first + 22 : first + 24, 15:22] = np.nan

    sc = SweepScreener(
        cut,
        first=first,
        universes=["ALL"],
        neutralizations=["industry", "cap+industry"],
        sub_universes=False,
        backend=gpu_be,
    )
    sig_gpu = gpu_be.upload(alpha)
    rows = [
        dict(universe="ALL", neutralize=neut, decay=d, rebalance=r)
        for neut in ("industry", "cap+industry")
        for d in (3, 6, 12)
        for r in (1, 5)
    ]
    scores_map, fail = sc._score_signal((sig_gpu, gpu_be.range_flag(sig_gpu)), rows)
    assert fail is None
    for row in rows:
        gpu_m, gpu_pnl = scores_map[id(row)]
        res = groupbt.run(
            alpha,
            cut,
            "ALL",
            trade_at="open",
            trade_limitation=False,
            group_neutralize=row["neutralize"],
            decay=row["decay"],
            rebalance=row["rebalance"],
            weights_portfolio=True,
            weights_only=True,
            sub_universes=False,
            window=window,
        )
        cpu_pnl = res.pnl["weights"][first + 1 : cut.stop - 1]
        assert np.array_equal(np.isfinite(gpu_pnl), np.isfinite(cpu_pnl)), row
        ok = np.isfinite(cpu_pnl)
        assert np.abs(gpu_pnl[ok] - cpu_pnl[ok]).max() <= PNL_TOL, row
        from ashare.factor.groupbt.metrics import performance

        cpu_perf = performance(
            res.pnl["weights"][first:], res.turnover["weights"][first:]
        )
        assert abs(gpu_m["sharpe"] - cpu_perf["sharpe"]) <= METRIC_SHARPE_TOL, row
        assert abs(gpu_m["turnover"] - cpu_perf["turnover"]) <= METRIC_TURNOVER_TOL, row


@needs_gpu
def test_eval_start_warmup_matches_full_history(gpu_be):
    """带有限回看预热的 eval_start > 0 与 eval_start == 0 在 IS 段给出逐位一致的筛选结果。"""
    cut = _make_market_cut(t=80, n=48, seed=151, n_industries=6)
    first = 30
    exprs = [
        -dsl.stddev(field("turnover"), 10),
        dsl.rank(dsl.ts_rank(field("close"), 10)),
        dsl.scale(field("close") / field("open") - 1.0),
    ]
    variants = {
        e.digest: SimpleNamespace(source=f"w_{i}", expression=e)
        for i, e in enumerate(exprs)
    }
    candidates = [
        dict(
            digest=k,
            expr=v.source,
            universe="TOP1800",
            neutralize="cap+industry",
            decay=6,
            rebalance=1,
        )
        for k, v in variants.items()
    ]
    max_lb = max(e.lookback for e in exprs)
    eval_start = max(0, first - max_lb)
    assert eval_start > 0

    args = _sweep_args(max_turnover=2.0, top=10)
    cfg = SweepGpuConfig(margin=0.25)

    sc_full = SweepScreener(
        cut,
        first=first,
        universes=["TOP1800"],
        neutralizations=["cap+industry"],
        eval_start=0,
        backend=gpu_be,
    )
    sc_warm = SweepScreener(
        cut,
        first=first,
        universes=["TOP1800"],
        neutralizations=["cap+industry"],
        eval_start=eval_start,
        backend=gpu_be,
    )
    fwd_full, sum_full = sc_full.screen(variants, candidates, args, cfg)
    fwd_warm, sum_warm = sc_warm.screen(variants, candidates, args, cfg)
    assert [r["digest"] for r in fwd_full] == [r["digest"] for r in fwd_warm]
    for k in ("gpu_screened", "gpu_dropped", "cpu_rechecked", "fallback_count"):
        assert sum_full[k] == sum_warm[k], k


@needs_gpu
def test_cap_ind_logcap_nan_does_not_corrupt_industry_only_output(gpu_be):
    """部分股票总市值 NaN 但行业有效时：industry 中性化输出必须有限，cap+industry 对应格必为 NaN。"""
    cut = _make_market_cut(t=35, n=67, seed=163, n_industries=10)
    # 故意把列 5..14 的 total_market_cap 置为 NaN（但行业编码仍然有效）
    cut._arrays["total_market_cap"][:, 5:15] = np.nan
    rng = np.random.default_rng(167)
    fac = rng.normal(0.0, 1.0, (35, 67))
    mkt = _MarketState(
        gpu_be,
        cut,
        first=0,
        universes=["ALL"],
        neutralizations=["industry", "cap+industry"],
        sub_universes=False,
    )
    g_fac = gpu_be.upload(fac)
    ind_out = gpu_be.to_host(mkt.group_demean(g_fac, mkt.ind_state))
    ci_out = gpu_be.to_host(
        mkt.vector_neut(mkt.group_demean(g_fac, mkt.ind_state), mkt.logcap)
    )

    ind_groups = np.where(cut["industry"] > 0, cut["industry"], -1)
    want_ind = gb_weights.group_demean(fac, ind_groups)
    with np.errstate(invalid="ignore", divide="ignore"):
        lc = np.where(
            cut["total_market_cap"] > 0, np.log(cut["total_market_cap"]), np.nan
        )
    want_ci = gb_weights.vector_neut(want_ind, lc)

    assert np.isfinite(ind_out[:, 5:15]).all()
    assert np.isnan(ci_out[:, 5:15]).all()
    assert _compare(ind_out, want_ind)["missing"] == 0
    assert _compare(ci_out, want_ci)["missing"] == 0
    assert _compare(ind_out, want_ind)["abs"] <= WEIGHT_TOL
    assert _compare(ci_out, want_ci)["abs"] <= WEIGHT_TOL


@needs_gpu
def test_gpu_sweep_determinism_and_memory_batch_invariance(gpu_be):
    """重复运行（新实例）与显存强制单条分批，均产出逐位一致的 GPU 筛选摘要与放行名单。"""
    cut = _make_market_cut(t=75, n=52, seed=127, n_industries=8)
    exprs = [
        -dsl.stddev(field("turnover"), 5),
        -dsl.stddev(field("turnover"), 20),
        dsl.rank(field("close") / field("open") - 1.0),
        dsl.ts_rank(field("volume"), 10),
        dsl.decay_linear(field("turnover"), 6),
        call(
            "ts_cov", field("close"), field("volume"), window=10, min_periods=10, ddof=1
        ),
        call(
            "ts_sumif",
            field("volume"),
            call("gt", field("close"), field("open")),
            window=10,
            min_periods=10,
        ),
        call(
            "ts_count",
            call("gt", field("close"), field("open")),
            window=10,
            min_periods=10,
        ),
    ]
    variants = {
        e.digest: SimpleNamespace(source=f"expr_{i}", expression=e)
        for i, e in enumerate(exprs)
    }
    candidates = [
        dict(
            digest=key,
            expr=v.source,
            universe="TOP1800",
            neutralize=n,
            decay=d,
            rebalance=r,
        )
        for key, v in variants.items()
        for n in ("industry", "cap+industry")
        for d in (0, 6)
        for r in (1, 5)
    ]
    args = _sweep_args(max_turnover=2.0, max_corr=0.7, top=5)
    cfg = SweepGpuConfig(margin=0.25, keep_top=12)

    def run_once(memory_limit=None):
        sc = SweepScreener(
            cut,
            first=5,
            universes=["TOP1800"],
            neutralizations=["industry", "cap+industry"],
            sub_universes=True,
            backend=gpu_be,
            memory_limit=memory_limit,
        )
        fwd, summary = sc.screen(variants, candidates, args, cfg)
        summary_stable = {
            k: v
            for k, v in summary.items()
            if k not in ("timing", "peak_memory_bytes", "batches")
        }
        return (
            [
                (
                    r["digest"],
                    r["universe"],
                    r["neutralize"],
                    r["decay"],
                    r["rebalance"],
                )
                for r in fwd
            ],
            summary_stable,
            summary["batches"],
        )

    fwd1, sum1, b1 = run_once()
    fwd2, sum2, b2 = run_once()
    fwd_split, sum_split, b_split = run_once(memory_limit=1)

    assert fwd1 == fwd2 == fwd_split
    assert sum1 == sum2 == sum_split
    assert b1 == b2 == 1
    assert b_split == len(exprs)
    assert len(fwd1) == 12


# =====================================================================================
# 五、sweep_kernels.py 全部 12 个融合内核直测与边界验证
# =====================================================================================


@pytest.fixture(scope="module")
def kernel_suite(gpu_be):
    return SweepKernelSuite(gpu_be)


@needs_gpu
@pytest.mark.parametrize(
    ("n_stocks", "n_groups", "code_dtype"),
    [
        (1, 1, np.int8),
        (31, 10, np.int8),
        (67, 16, np.int8),  # tier 1 边界 G == 16
        (67, 17, np.int8),  # tier 2 下界 G == 17
        (257, 32, np.int8),  # tier 2 边界 G == 32
        (257, 33, np.int16),  # tier 3 下界 G == 33
        (257, 64, np.int16),  # SWEEP_GROUP_MAX_G 边界 G == 64
        (300, 65, np.int16),  # 超过 64：验证多趟分块
        (300, 256, np.int16),  # _APPLY_GM_SHM_MAX 边界 G == 256 (USE_SHM=1)
        (320, 257, np.int16),  # 超过 256：验证 USE_SHM=0 全局 gmean 路径
        (350, 300, np.int32),  # 300 组 int32
    ],
)
def test_sweep_kernels_neutralization_all_tiers_and_dtypes(
    gpu_be, kernel_suite, n_stocks, n_groups, code_dtype
):
    """直测 group_demean、vector_neut、cap_ind_neut、neut_ind_and_cap 跨全部分组档位、
    代码 dtype（int8/int16/int32）、空组、单股组、越界组号、零方差与缺失 logcap。"""
    t = 18
    rng = np.random.default_rng(400 + n_stocks + n_groups)
    x = rng.normal(0.0, 2.0, (t, n_stocks))
    y = rng.normal(22.0, 1.2, (t, n_stocks))
    x[rng.random((t, n_stocks)) < 0.06] = np.nan
    y[rng.random((t, n_stocks)) < 0.05] = np.nan

    codes = np.array(
        [[(j + r) % n_groups for j in range(n_stocks)] for r in range(t)],
        dtype=np.int64,
    )
    if n_stocks >= 10:
        codes[:, 0] = -1  # 负组号 -> NaN
        codes[:, 1] = n_groups  # >= G 越界组号 -> NaN，不得越界写共享内存
        if n_groups >= 3:
            # 刻意留空一个组（组 2 整行无股票），检查不除零
            codes[codes == 2] = 0
        # 制造常数 logcap 行、全缺失行、单有效值行、仅有 industry 无 logcap 的列
        y[2, :] = 23.0
        x[3, :] = np.nan
        x[4, :] = np.nan
        x[4, 3] = 4.2
        y[:, 5] = np.nan

    x_clean = np.where(np.isfinite(x), x, np.nan)
    codes_ref = np.where((codes >= 0) & (codes < n_groups), codes, -1)
    want_ind = gb_weights.group_demean(x_clean, codes_ref)
    want_vn = gb_weights.vector_neut(x_clean, y)
    want_ci = gb_weights.vector_neut(want_ind, y)

    gx = gpu_be.upload(x)
    gy = gpu_be.upload(y)
    gcodes = gpu_be.mx.array(np.ascontiguousarray(codes, dtype=code_dtype))

    got_ind = gpu_be.to_host(kernel_suite.group_demean(gx, gcodes, n_groups))
    got_vn = gpu_be.to_host(kernel_suite.vector_neut(gx, gy))
    got_ci = gpu_be.to_host(kernel_suite.cap_ind_neut(gx, gcodes, gy, n_groups))
    dual_ind_g, dual_ci_g = kernel_suite.neut_ind_and_cap(gx, gcodes, gy, n_groups)
    dual_ind = gpu_be.to_host(dual_ind_g)
    dual_ci = gpu_be.to_host(dual_ci_g)

    for tag, got, want in (
        ("group_demean", got_ind, want_ind),
        ("vector_neut", got_vn, want_vn),
        ("cap_ind_neut", got_ci, want_ci),
        ("dual_ind", dual_ind, want_ind),
        ("dual_ci", dual_ci, want_ci),
    ):
        r = _compare(got, want)
        assert r["missing"] == 0, (tag, n_stocks, n_groups, code_dtype, r)
        assert r["abs"] <= WEIGHT_TOL, (tag, n_stocks, n_groups, code_dtype, r)

    # 验证单次融合双输出与两次独立内核逐格一致
    assert np.allclose(dual_ind, got_ind, atol=1e-6, equal_nan=True)
    assert np.allclose(dual_ci, got_ci, atol=2e-4, equal_nan=True)

    # n_groups == 0 边界返回全 NaN
    empty_ind, empty_ci = kernel_suite.neut_ind_and_cap(gx, gcodes, gy, 0)
    assert np.isnan(gpu_be.to_host(empty_ind)).all()
    assert np.isnan(gpu_be.to_host(empty_ci)).all()
    assert np.isnan(gpu_be.to_host(kernel_suite.group_demean(gx, gcodes, 0))).all()
    assert np.isnan(gpu_be.to_host(kernel_suite.cap_ind_neut(gx, gcodes, gy, 0))).all()


@needs_gpu
@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("m_active", [0, 1, 31, 67, 260])
def test_sweep_kernels_normalize_pool_2d_and_3d(
    gpu_be, kernel_suite, batched, m_active
):
    """直测 ash_sweep_pool_norm 的 2D / 3D 批量输入、全缺失行、常数行、单有效值行与空池。"""
    b, t, n = 3, 20, 300
    rng = np.random.default_rng(500 + m_active)
    x = rng.normal(0.0, 2.0, (b, t, n) if batched else (t, n))
    x[rng.random(x.shape) < 0.05] = np.nan
    if batched:
        x[:, 2, :] = np.nan
        x[:, 3, :] = 7.0  # 常数行 -> total == 0 -> NaN
        x[:, 4, :] = np.nan
        x[:, 4, 0] = 2.0  # 仅 1 个有效值 -> NaN
    else:
        x[2, :] = np.nan
        x[3, :] = 7.0
        x[4, :] = np.nan
        x[4, 0] = 2.0

    cols = np.sort(rng.choice(n, size=m_active, replace=False)).astype(np.int32)
    mask = rng.random((t, m_active)) > 0.15
    if m_active > 0:
        mask[5, :] = False  # 某日全不在池内 -> NaN
        mask[4, 0] = True

    gx = gpu_be.upload(x)
    gcols = gpu_be.mx.array(cols)
    gmask = gpu_be.mx.array(mask, dtype=gpu_be.mx.bool_)
    got = gpu_be.to_host(kernel_suite.normalize_pool(gx, gcols, gmask))

    if m_active == 0:
        assert got.shape == ((b, t, 0) if batched else (t, 0))
        return

    if batched:
        for bi in range(b):
            sub = np.where(mask, x[bi][:, cols], np.nan)
            want = gb_weights.normalize(sub)
            r = _compare(got[bi], want)
            assert r["missing"] == 0, (m_active, bi, r)
            assert r["abs"] <= WEIGHT_TOL, (m_active, bi, r)
    else:
        want = gb_weights.normalize(np.where(mask, x[:, cols], np.nan))
        r = _compare(got, want)
        assert r["missing"] == 0, (m_active, r)
        assert r["abs"] <= WEIGHT_TOL, (m_active, r)


def _cpu_weight_bt_ref(w_norm, r_exec, configs, first):
    """独立 float64 参考实现，严格对照 groupbt / panelbt 理想无限制权重回测。"""
    t_is, m = w_norm.shape
    t_live = r_exec.shape[0]
    r_clean = np.where(np.isfinite(r_exec), r_exec, 0.0)
    w_fin = np.isfinite(w_norm)
    w0 = np.where(w_fin, w_norm, 0.0)
    pnls, tos, acts = [], [], []
    for decay, rebalance in configs:
        if decay <= 1:
            w_dec = w_norm[:t_live].copy()
        else:
            num = np.zeros((t_live, m), dtype=np.float64)
            for s in range(t_live):
                kmax = min(decay - 1, s)
                for k in range(kmax + 1):
                    num[s] += (decay - k) * w0[s - k]
            den = _row_decay_denom(first, t_live, decay).astype(np.float64)
            w_dec = np.where(w_fin[:t_live], num / den, np.nan)
        w_live = np.where(np.isfinite(w_dec), w_dec, 0.0)
        if rebalance > 1:
            idx = (np.arange(t_live) // rebalance) * rebalance
            w_hold = w_live[idx]
        else:
            w_hold = w_live
        act = np.any(w_hold != 0.0, axis=1)
        pnl = np.sum(w_hold * r_clean, axis=1)
        w_prev = np.vstack([np.zeros((1, m)), w_hold[:-1]])
        to = np.sum(np.abs(w_hold - w_prev), axis=1)
        pnls.append(pnl)
        tos.append(to)
        acts.append(act)
    return np.stack(pnls), np.stack(tos), np.stack(acts)


@needs_gpu
@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("first", [0, 3, 25])
def test_sweep_kernels_weight_backtest_o1_ring_multitile_and_chunking(
    gpu_be, kernel_suite, batched, first
):
    """直测 ash_sweep_weight_bt（纯 O(1) 环形缓冲路径，全部 d <= 64）：
    - T_live = 160 -> BT = 64，跨 3 个时间块（验证 halo 与 s_begin=64,128 持仓恢复）；
    - M = 195 -> 跨多股票块 NM > 1；
    - 18 组配置 > SWEEP_BT_MAX_CONFIGS (16) 且全部 d <= 64，确保两块都真正走 O(1) 环形内核；
    - 覆盖 d == RING (2,4,8,16,32,64) 与 rebalance=1,5,20,75（bp < h_start 跨块回溯）、
      前导 NaN、中间 NaN 洞重入、时间块边界全 NaN 调仓日强平与非有限 r_exec。"""
    b, t_is, m = 2, 162, 195
    t_live = t_is - 2
    rng = np.random.default_rng(600 + first + int(batched))
    raw = rng.normal(0.0, 1.0, (b, t_is, m) if batched else (t_is, m))
    raw[rng.random(raw.shape) < 0.08] = np.nan
    if batched:
        raw[:, :6, :] = np.nan
        raw[:, 64, :] = np.nan
        raw[:, 70:72, 10:40] = np.nan
        w_norm = np.stack([gb_weights.normalize(raw[bi]) for bi in range(b)])
    else:
        raw[:6, :] = np.nan
        raw[64, :] = np.nan
        raw[70:72, 10:40] = np.nan
        w_norm = gb_weights.normalize(raw)

    r_exec = rng.normal(0.0002, 0.02, (t_live, m))
    r_exec[rng.random((t_live, m)) < 0.03] = np.nan
    r_exec[15, 7] = np.inf

    # 全部 d <= 64，共 18 组 > SWEEP_BT_MAX_CONFIGS (16)，保证两个分块都命中 O(1) 环形内核
    configs = [
        (0, 1),
        (1, 1),
        (2, 1),
        (4, 1),
        (8, 1),
        (16, 1),
        (32, 1),
        (64, 1),
        (0, 5),
        (3, 5),
        (6, 5),
        (12, 5),
        (64, 5),
        (0, 20),
        (6, 20),
        (12, 20),
        (6, 75),
        (64, 75),
    ]
    assert len(configs) > SWEEP_BT_MAX_CONFIGS
    assert max(d for d, _ in configs) <= SWEEP_BT_MAX_RING

    gw = gpu_be.upload(w_norm)
    gr = gpu_be.upload(r_exec)
    gpnl, gto, gact = kernel_suite.weight_backtest(gw, gr, configs, first=first)
    pnl_np = gpu_be.to_host(gpnl)
    to_np = gpu_be.to_host(gto)
    act_np = np.asarray(gact, dtype=bool)

    if batched:
        assert pnl_np.shape == (b, len(configs), t_live)
        for bi in range(b):
            wp, wt, wa = _cpu_weight_bt_ref(w_norm[bi], r_exec, configs, first)
            assert np.array_equal(act_np[bi], wa), (first, bi)
            assert np.abs(pnl_np[bi] - wp).max() <= PNL_TOL, (first, bi)
            assert np.abs(to_np[bi] - wt).max() <= 5e-4, (first, bi)
    else:
        wp, wt, wa = _cpu_weight_bt_ref(w_norm, r_exec, configs, first)
        assert np.array_equal(act_np, wa), first
        assert np.abs(pnl_np - wp).max() <= PNL_TOL, first
        assert np.abs(to_np - wt).max() <= 5e-4, first

    # 边界输入与参数校验
    with pytest.raises(ValueError):
        kernel_suite.weight_backtest(gw, gr, [(-1, 1)], first=0)
    with pytest.raises(ValueError):
        kernel_suite.weight_backtest(gw, gr, [(0, 0)], first=0)
    empty_p, empty_t, empty_a = kernel_suite.weight_backtest(gw, gr, [], first=0)
    assert empty_p.shape[-2] == 0 and empty_t.shape[-2] == 0 and empty_a.shape[-2] == 0


@needs_gpu
@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("first", [0, 3, 25])
def test_sweep_kernels_weight_backtest_direct_large_decay_multitile(
    gpu_be, kernel_suite, batched, first
):
    """直测 ash_sweep_weight_bt_direct（d > SWEEP_BT_MAX_RING，含 d > T_is）多时间块路径。"""
    b, t_is, m = 2, 162, 140
    t_live = t_is - 2
    rng = np.random.default_rng(700 + first + int(batched))
    raw = rng.normal(0.0, 1.0, (b, t_is, m) if batched else (t_is, m))
    raw[rng.random(raw.shape) < 0.06] = np.nan
    if batched:
        raw[:, :5, :] = np.nan
        w_norm = np.stack([gb_weights.normalize(raw[bi]) for bi in range(b)])
    else:
        raw[:5, :] = np.nan
        w_norm = gb_weights.normalize(raw)
    r_exec = rng.normal(0.0001, 0.02, (t_live, m))
    configs = [(0, 1), (6, 5), (65, 1), (72, 5), (72, 20), (180, 1), (180, 75)]
    assert max(d for d, _ in configs) > SWEEP_BT_MAX_RING

    gw = gpu_be.upload(w_norm)
    gr = gpu_be.upload(r_exec)
    gpnl, gto, gact = kernel_suite.weight_backtest(gw, gr, configs, first=first)
    pnl_np = gpu_be.to_host(gpnl)
    to_np = gpu_be.to_host(gto)
    act_np = np.asarray(gact, dtype=bool)

    if batched:
        for bi in range(b):
            wp, wt, wa = _cpu_weight_bt_ref(w_norm[bi], r_exec, configs, first)
            assert np.array_equal(act_np[bi], wa), (first, bi)
            assert np.abs(pnl_np[bi] - wp).max() <= PNL_TOL, (first, bi)
            assert np.abs(to_np[bi] - wt).max() <= 5e-4, (first, bi)
    else:
        wp, wt, wa = _cpu_weight_bt_ref(w_norm, r_exec, configs, first)
        assert np.array_equal(act_np, wa), first
        assert np.abs(pnl_np - wp).max() <= PNL_TOL, first
        assert np.abs(to_np - wt).max() <= 5e-4, first


@needs_gpu
@pytest.mark.parametrize("group", [None, 256, 64])
@pytest.mark.parametrize("mode", ["raw", "normalize", "pct"])
def test_sweep_kernels_fast_cs_rank_widths_and_modes(
    gpu_be, kernel_suite, mode, group, monkeypatch
):
    """直测 ash_sweep_cs_rank 的三种模式（raw / normalize / pct）、全宽度（含 8192/8193）
    以及模拟 CUDA rank_group=256/64 的多元素双调排序路径。"""
    if group is not None:
        monkeypatch.setattr(gpu_be, "rank_group", group)

    with pytest.raises(ValueError):
        kernel_suite.cs_rank(gpu_be.upload(np.ones((2, 4))), normalize=True, pct=True)

    widths = (
        (1, 31, 32, 33, 67, 256, 1025, 4097, 8192, 8193)
        if group is None
        else (1, 33, 257, 1025)
    )
    for n in widths:
        rng = np.random.default_rng(300 + n)
        t = 8
        x = rng.normal(size=(t, n))
        x[:, ::7] = np.round(x[:, ::7], 1)  # 并列
        x[rng.random((t, n)) < 0.08] = np.nan
        x[1, :] = np.nan  # 全缺失行
        x[2, :] = 5.0  # 常数行
        x[3, :] = np.nan
        x[3, 0] = -1.5  # 单有效值行

        gx = gpu_be.upload(x)
        if mode == "raw":
            got = gpu_be.to_host(kernel_suite.cs_rank(gx))
            want = panelops.cs_rank(np.ascontiguousarray(x))
        elif mode == "normalize":
            got = gpu_be.to_host(kernel_suite.cs_rank(gx, normalize=True))
            want = panelops.cs_rank(np.ascontiguousarray(x), normalize=True)
        else:
            got = gpu_be.to_host(kernel_suite.cs_rank(gx, pct=True))
            raw_r = panelops.cs_rank(np.ascontiguousarray(x))
            cnt = np.isfinite(x).sum(axis=1, keepdims=True)
            want = np.where(np.isfinite(raw_r), raw_r / np.maximum(cnt, 1), np.nan)

        r = _compare(got, want)
        assert r["missing"] == 0, (mode, group, n, r)
        assert r["differ"] <= RANK_CELLS, (mode, group, n, r)


@needs_gpu
def test_sweep_kernels_extra_ops_direct_differential(gpu_be, kernel_suite):
    """直测 cs_scale（含 sum(|x|) 溢出到 +inf 返回全 NaN）、ts_cov、ts_sum、ts_count、ts_sumif。"""
    x, y, cond = _adversarial_panels()
    gx, gy, gcond = gpu_be.upload(x), gpu_be.upload(y), gpu_be.upload(cond)

    # 1. cs_scale：常规 + 溢出 sum(|x|) -> +inf 行必须全 NaN（不能是 0.0）
    x_ov = x.copy()
    x_ov[5, :] = 1e38  # float32 有限，但 67 * 1e38 溢出至 +inf
    got_sc = gpu_be.to_host(kernel_suite.cs_scale(gpu_be.upload(x_ov)))
    want_sc = panelops.cs_scale(x)
    assert np.isnan(got_sc[5, :]).all()
    r = _compare(np.delete(got_sc, 5, axis=0), np.delete(want_sc, 5, axis=0))
    assert r["missing"] == 0 and r["rel"] <= MEAN_TOL, r

    # 2. ts_cov：覆盖 ddof=0, 1 与 w=1, 2, 5, 11（cell）及 12, 20, 60, 200（tiled）
    for ddof in (0, 1):
        for w in (1, 2, 5, 11, 12, 20, 60, 200):
            got = gpu_be.to_host(kernel_suite.ts_cov(gx, gy, w, ddof=ddof))
            want = panelops.ts_cov(x, y, window=w, min_periods=w, ddof=ddof)
            r = _compare(got, want)
            assert r["missing"] == 0 and r["rel"] <= SPREAD_TOL, ("ts_cov", w, ddof, r)

    # 3. ts_sum / ts_count / ts_sumif：含 cell (<12) 与 tiled (>=12) 两条路径及 min_periods < w
    for w, mp in (
        (1, 1),
        (5, 1),
        (11, 4),
        (11, 11),
        (12, 1),
        (12, 12),
        (20, 5),
        (60, 1),
        (60, 60),
        (200, 1),
        (200, 180),
    ):
        got_s = gpu_be.to_host(kernel_suite.ts_sum(gy, w, mp))
        want_s = panelops.ts_sum(y, window=w, min_periods=mp)
        rs = _compare(got_s, want_s)
        assert rs["missing"] == 0 and rs["rel"] <= SPREAD_TOL, ("ts_sum", w, mp, rs)

        got_c = gpu_be.to_host(kernel_suite.ts_count(gcond, w, mp))
        want_c = panelops.ts_count(cond, window=w, min_periods=mp)
        rc = _compare(got_c, want_c)
        assert rc["missing"] == 0 and rc["abs"] == 0.0, ("ts_count", w, mp, rc)

        got_si = gpu_be.to_host(kernel_suite.ts_sumif(gy, gcond, w, mp))
        want_si = panelops.ts_sumif(y, cond, window=w, min_periods=mp)
        rsi = _compare(got_si, want_si)
        assert rsi["missing"] == 0 and rsi["rel"] <= SPREAD_TOL, (
            "ts_sumif",
            w,
            mp,
            rsi,
        )


@needs_gpu
def test_weight_backtest_exact_zero_reset_after_spikes(gpu_be, kernel_suite):
    """±0.5 权重尖峰离开衰减窗口后，O(1) 滑动必须经 nz_cnt==0 精确归零，不得因浮点残留误把 active 置 True。"""
    t_is, m = 90, 40
    t_live = t_is - 2
    w_norm = np.zeros((t_is, m), dtype=np.float64)
    # 前 10 天放交替 ±0.5 尖峰，之后全部置 0（不是 NaN！）
    w_norm[2:10:2, 0] = 0.5
    w_norm[2:10:2, 1] = -0.5
    w_norm[3:10:2, 0] = -0.5
    w_norm[3:10:2, 1] = 0.5
    r_exec = np.full((t_live, m), 0.01, dtype=np.float64)
    configs = [(2, 1), (4, 1), (6, 1), (12, 1), (16, 1), (6, 5)]
    gpnl, gto, gact = kernel_suite.weight_backtest(
        gpu_be.upload(w_norm), gpu_be.upload(r_exec), configs, first=0
    )
    pnl_np = gpu_be.to_host(gpnl)
    to_np = gpu_be.to_host(gto)
    act_np = np.asarray(gact, dtype=bool)
    wp, wt, wa = _cpu_weight_bt_ref(w_norm, r_exec, configs, first=0)
    assert np.array_equal(act_np, wa)
    assert np.abs(pnl_np - wp).max() <= 1e-6
    assert np.abs(to_np - wt).max() <= 1e-6
    # 所有窗口完全离开后（第 40 天起），active 必须全 False、pnl/to 精确为 0
    assert not act_np[:, 40:].any()
    assert (pnl_np[:, 40:] == 0.0).all()
    assert (to_np[:, 40:] == 0.0).all()


@needs_gpu
def test_negate_dedup_and_mixed_batch_isolation(gpu_be):
    """验证顶层 negate 剥离复用（+E / -E / --E 同批筛选）及同批溢出/异常不影响健康兄弟表达式。"""
    cut = _make_market_cut(t=70, n=48, seed=181, n_industries=6)
    e_pos = dsl.stddev(field("turnover"), 5)
    e_neg = -e_pos
    e_dbl = -e_neg
    e_big = field("amount") * field("amount") * field("amount")

    variants = {
        e_pos.digest: SimpleNamespace(source="pos", expression=e_pos),
        e_neg.digest: SimpleNamespace(source="neg", expression=e_neg),
        e_dbl.digest: SimpleNamespace(source="dbl", expression=e_dbl),
        e_big.digest: SimpleNamespace(source="big", expression=e_big),
    }
    candidates = [
        dict(
            digest=k,
            expr=v.source,
            universe="TOP1800",
            neutralize=n,
            decay=d,
            rebalance=1,
        )
        for k, v in variants.items()
        for n in ("industry", "cap+industry")
        for d in (0, 6)
    ]
    sc = SweepScreener(
        cut,
        first=4,
        universes=["TOP1800"],
        neutralizations=["industry", "cap+industry"],
        sub_universes=True,
        backend=gpu_be,
    )
    # 设 min_sharpe=0.0：+E 与 -E 的夏普精确相反，必然恰有一侧 >=0、另一侧相反（除非恰为 0）
    args = _sweep_args(min_sharpe=0.0, max_turnover=2.0, top=50)
    fwd, summary = sc.screen(variants, candidates, args, SweepGpuConfig(margin=0.0))

    # e_big 的全部 4 条必须以 float32 range 回退，且不得影响其余表达式
    assert summary["fallback_reasons"].get("float32 range", 0) == 4
    # 同批 +E 和 -E 分开单独跑应得到完全相同的过滤决策
    for e_single in (e_pos, e_neg):
        sub_v = {e_single.digest: variants[e_single.digest]}
        sub_c = [dict(r) for r in candidates if r["digest"] == e_single.digest]
        sc_one = SweepScreener(
            cut,
            first=4,
            universes=["TOP1800"],
            neutralizations=["industry", "cap+industry"],
            sub_universes=True,
            backend=gpu_be,
        )
        fwd_one, _ = sc_one.screen(sub_v, sub_c, args, SweepGpuConfig(margin=0.0))
        got_keys = {
            (r["neutralize"], r["decay"]) for r in fwd if r["digest"] == e_single.digest
        }
        want_keys = {(r["neutralize"], r["decay"]) for r in fwd_one}
        assert got_keys == want_keys, e_single.digest


# =====================================================================================
# 六、独立 Codex (gpt-6.3-astra) 对抗审计回归测试
# =====================================================================================


def test_host_metrics_rejects_nonfinite_pnl_or_turnover():
    """Codex #6：活跃期 PnL 或 turnover 含 ±inf/NaN 或样本不足时必须返回 None，且次级非有限指标进 fallback。"""
    from ashare.factor.mining.gpu.sweep import _host_metrics, _needs_nonfinite_fallback

    m, _ = _host_metrics(
        np.array([1.0, np.inf, 2.0]),
        np.array([np.inf, 1.0, 0.0]),
        np.ones(3, dtype=bool),
    )
    assert m["sharpe"] is None and m["turnover"] is None
    m2, _ = _host_metrics(
        np.array([0.01, 0.02, 0.03]),
        np.array([0.1, np.inf, 0.2]),
        np.ones(3, dtype=bool),
    )
    assert m2["sharpe"] is None
    # 活跃期内含 NaN 或仅 1 天活跃（n < 2）
    m3, _ = _host_metrics(
        np.array([0.01, np.nan, 0.03]),
        np.array([0.1, 0.1, 0.1]),
        np.ones(3, dtype=bool),
    )
    assert m3["sharpe"] is None
    m4, _ = _host_metrics(
        np.array([0.0, 0.0, 0.02]),
        np.array([0.0, 0.0, 0.5]),
        np.array([False, False, True]),
    )
    assert m4["sharpe"] is None

    # 次级非有限指标路由逻辑：sharpe/turnover 非有限必回退；仅在对应门槛开启时次级 None/inf 才回退
    base_m = {
        "sharpe": 1.5,
        "turnover": 0.3,
        "fitness": 1.0,
        "sub_sharpe": 0.8,
        "coverage": 0.9,
    }
    assert not _needs_nonfinite_fallback(base_m, _sweep_args())
    assert _needs_nonfinite_fallback({**base_m, "sharpe": None}, _sweep_args())
    assert _needs_nonfinite_fallback({**base_m, "sharpe": math.inf}, _sweep_args())
    assert _needs_nonfinite_fallback({**base_m, "turnover": None}, _sweep_args())
    assert _needs_nonfinite_fallback({**base_m, "turnover": math.nan}, _sweep_args())
    assert not _needs_nonfinite_fallback({**base_m, "fitness": None}, _sweep_args())
    assert _needs_nonfinite_fallback(
        {**base_m, "fitness": None}, _sweep_args(min_fitness=0.5)
    )
    assert _needs_nonfinite_fallback(
        {**base_m, "fitness": math.inf}, _sweep_args(min_fitness=0.5)
    )
    assert not _needs_nonfinite_fallback({**base_m, "sub_sharpe": None}, _sweep_args())
    assert _needs_nonfinite_fallback(
        {**base_m, "sub_sharpe": None}, _sweep_args(min_sub_sharpe=0.2)
    )
    assert not _needs_nonfinite_fallback({**base_m, "coverage": None}, _sweep_args())
    assert _needs_nonfinite_fallback(
        {**base_m, "coverage": None}, _sweep_args(min_coverage=0.5)
    )


def test_gpu_passes_margin_directions_and_boundaries():
    """验证 `_gpu_passes` 的放宽安全边际方向（绝不可反向收紧导致漏召回）。"""
    from ashare.factor.mining.gpu.sweep import (
        DEFAULT_COVERAGE_MARGIN,
        DEFAULT_TURNOVER_MARGIN,
        _gpu_passes,
    )

    m = {
        "sharpe": 0.85,
        "turnover": 0.73,
        "fitness": 0.42,
        "sub_sharpe": 0.30,
        "coverage": 0.79,
    }
    # min_sharpe=1.0, margin=0.25 -> 放宽至 0.75，0.85 必须放行；margin=0.10 -> 放宽至 0.90，0.85 拒绝
    assert _gpu_passes(m, _sweep_args(min_sharpe=1.0, max_turnover=2.0), margin=0.25)
    assert not _gpu_passes(
        m, _sweep_args(min_sharpe=1.0, max_turnover=2.0), margin=0.10
    )
    # max_turnover=0.70 + DEFAULT_TURNOVER_MARGIN(0.05) = 0.75 -> 0.73 必须放行；0.76 拒绝
    assert _gpu_passes(m, _sweep_args(max_turnover=0.70), margin=0.25)
    assert not _gpu_passes(
        {**m, "turnover": 0.70 + DEFAULT_TURNOVER_MARGIN + 0.01},
        _sweep_args(max_turnover=0.70),
        margin=0.25,
    )
    # min_fitness=0.50 - 0.5*0.25 = 0.375 -> 0.42 必须放行；0.30 拒绝
    assert _gpu_passes(m, _sweep_args(min_fitness=0.50, max_turnover=2.0), margin=0.25)
    assert not _gpu_passes(
        {**m, "fitness": 0.30},
        _sweep_args(min_fitness=0.50, max_turnover=2.0),
        margin=0.25,
    )
    # min_sub_sharpe=0.50 - 0.25 = 0.25 -> 0.30 必须放行；0.20 拒绝
    assert _gpu_passes(
        m, _sweep_args(min_sub_sharpe=0.50, max_turnover=2.0), margin=0.25
    )
    assert not _gpu_passes(
        {**m, "sub_sharpe": 0.20},
        _sweep_args(min_sub_sharpe=0.50, max_turnover=2.0),
        margin=0.25,
    )
    # min_coverage=0.80 - DEFAULT_COVERAGE_MARGIN(0.02) = 0.78 -> 0.79 必须放行；0.77 拒绝
    assert _gpu_passes(m, _sweep_args(min_coverage=0.80, max_turnover=2.0), margin=0.25)
    assert not _gpu_passes(
        {**m, "coverage": 0.80 - DEFAULT_COVERAGE_MARGIN - 0.01},
        _sweep_args(min_coverage=0.80, max_turnover=2.0),
        margin=0.25,
    )


def test_fast_industry_codes_handles_float_and_large_uint64():
    """Codex #17：兼容浮点（含 NaN/±inf/<=0）与大小 uint64 编码，不因 LUT 下标抛异常。"""
    codes, g = _fast_industry_codes(
        np.array([[1.0, 2.0, 0.0, np.nan], [2.0, -1.0, 1.0, np.inf]], dtype=np.float64)
    )
    assert g == 2 and codes.dtype == np.int32
    np.testing.assert_array_equal(codes, [[0, 1, -1, -1], [1, -1, 0, -1]])

    # uint64 小编码（走 LUT）与超大编码 > 2^63（走 unique + searchsorted）
    u_small = np.array([[0, 101, 205, 101]], dtype=np.uint64)
    cs, gs = _fast_industry_codes(u_small)
    assert gs == 2 and cs.dtype == np.int32
    np.testing.assert_array_equal(cs, [[-1, 0, 1, 0]])

    u_huge = np.array([[0, 2**63 + 10, 2**63 + 20, 2**63 + 10]], dtype=np.uint64)
    ch, gh = _fast_industry_codes(u_huge)
    assert gh == 2 and ch.dtype == np.int32
    np.testing.assert_array_equal(ch, [[-1, 0, 1, 0]])


@needs_gpu
def test_codex_shifted_centering_and_constant_group_accuracy(gpu_be, kernel_suite):
    """Codex #7 / #9 / #10：
    - 大基数相邻值 [16777216, 16777218] 经 normalize_pool / vector_neut / cap_ind_neut / neut_ind_and_cap 精确居中；
    - 不同大小常数行业 [12345678]*4 与跨 N>256 混合量级行（col 0 = 1e12 / 0, col >= 260 = 小值/常数/大偏置）精确去均值；
    - ts_cov([16777216, 16777218]) 在 cell/tiled 与 ddof=0/1 及常数大偏置窗口下均无灾难性抵消。"""
    mx = gpu_be.mx
    # 1. normalize_pool：市场中性 [-0.5, +0.5]
    x_shift = np.array([[16777216.0, 16777218.0]], dtype=np.float64)
    cols = mx.array(np.array([0, 1], dtype=np.int32))
    mask = mx.array(np.array([[True, True]], dtype=bool), dtype=mx.bool_)
    w = gpu_be.to_host(kernel_suite.normalize_pool(gpu_be.upload(x_shift), cols, mask))
    np.testing.assert_allclose(w, [[-0.5, 0.5]], atol=1e-5)

    # 2. vector_neut：完全共线 [16777216, 16777218] 对 [16777218, 16777216] 残差必为 [0, 0]
    y_shift = np.array([[16777218.0, 16777216.0]], dtype=np.float64)
    vn = gpu_be.to_host(
        kernel_suite.vector_neut(gpu_be.upload(x_shift), gpu_be.upload(y_shift))
    )
    np.testing.assert_allclose(vn, [[0.0, 0.0]], atol=1e-5)

    # 3. 常数行业去均值精确全 0 + cap_ind_neut / neut_ind_and_cap 大偏置精确居中
    x_cg = np.array([[12345678.0] * 4], dtype=np.float64)
    c_cg = mx.array(np.array([[0, 0, 0, 1]], dtype=np.int8))
    gd = gpu_be.to_host(kernel_suite.group_demean(gpu_be.upload(x_cg), c_cg, 2))
    np.testing.assert_array_equal(gd, np.zeros((1, 4)))

    x_s4 = np.array(
        [[16777216.0, 16777218.0, 16777216.0, 16777218.0]], dtype=np.float64
    )
    y_s4 = np.array(
        [[16777218.0, 16777216.0, 16777218.0, 16777216.0]], dtype=np.float64
    )
    c_s4 = mx.array(np.array([[0, 0, 1, 1]], dtype=np.int8))
    ci_s = gpu_be.to_host(
        kernel_suite.cap_ind_neut(gpu_be.upload(x_s4), c_s4, gpu_be.upload(y_s4), 2)
    )
    di_s, dci_s = kernel_suite.neut_ind_and_cap(
        gpu_be.upload(x_s4), c_s4, gpu_be.upload(y_s4), 2
    )
    np.testing.assert_allclose(
        gpu_be.to_host(di_s), [[-1.0, 1.0, -1.0, 1.0]], atol=1e-5
    )
    np.testing.assert_allclose(ci_s, [[0.0, 0.0, 0.0, 0.0]], atol=1e-5)
    np.testing.assert_allclose(gpu_be.to_host(dci_s), [[0.0, 0.0, 0.0, 0.0]], atol=1e-5)

    # 3b. 混合量级行 & N > 256（验证任意列位置的组均使用组自身参考值，不得受前 256 列限制或 row_ref 污染）
    n_wide = 300
    x_mix = np.full((3, n_wide), np.nan, dtype=np.float64)
    c_mix = np.full((3, n_wide), -1, dtype=np.int8)
    # 行 0：组 0 在 col 0 值为 1e12，组 1 在 col 260..261 值为 [1, 2] -> 必得 [-0.5, +0.5]，绝不可被抹成 [0, 0]
    x_mix[0, 0] = 1e12
    c_mix[0, 0] = 0
    x_mix[0, 260:262] = [1.0, 2.0]
    c_mix[0, 260:262] = 1
    # 行 1：组 0 在 col 0 为 0，组 1 在 col 260..262 为常数 12345678 -> 精确 [0, 0, 0]
    x_mix[1, 0] = 0.0
    c_mix[1, 0] = 0
    x_mix[1, 260:263] = 12345678.0
    c_mix[1, 260:263] = 1
    # 行 2：组 0 在 col 0 为 0，组 1 在 col 260..261 为 [16777216, 16777218] -> 精确 [-1, +1]
    x_mix[2, 0] = 0.0
    c_mix[2, 0] = 0
    x_mix[2, 260:262] = [16777216.0, 16777218.0]
    c_mix[2, 260:262] = 1
    gd_mix = gpu_be.to_host(
        kernel_suite.group_demean(gpu_be.upload(x_mix), mx.array(c_mix), 2)
    )
    np.testing.assert_allclose(gd_mix[0, 260:262], [-0.5, 0.5], atol=1e-5)
    np.testing.assert_array_equal(gd_mix[1, 260:263], [0.0, 0.0, 0.0])
    np.testing.assert_allclose(gd_mix[2, 260:262], [-1.0, 1.0], atol=1e-5)

    # 4. ts_cov 平移稳定性（cell w=2 与 tiled w=12，ddof=0/1 及大偏置常数窗口）
    xc = np.array([[16777216.0], [16777218.0]], dtype=np.float64)
    yc = np.array([[16777218.0], [16777216.0]], dtype=np.float64)
    cov_xx = gpu_be.to_host(
        kernel_suite.ts_cov(gpu_be.upload(xc), gpu_be.upload(xc), 2, ddof=1)
    )
    cov_xy = gpu_be.to_host(
        kernel_suite.ts_cov(gpu_be.upload(xc), gpu_be.upload(yc), 2, ddof=1)
    )
    cov_d0 = gpu_be.to_host(
        kernel_suite.ts_cov(gpu_be.upload(xc), gpu_be.upload(xc), 2, ddof=0)
    )
    assert cov_xx[1, 0] == pytest.approx(2.0, abs=1e-5)
    assert cov_xy[1, 0] == pytest.approx(-2.0, abs=1e-5)
    assert cov_d0[1, 0] == pytest.approx(1.0, abs=1e-5)
    x_const = np.full((4, 1), 16777216.0, dtype=np.float64)
    cov_c = gpu_be.to_host(
        kernel_suite.ts_cov(gpu_be.upload(x_const), gpu_be.upload(x_const), 3, ddof=1)
    )
    assert cov_c[2, 0] == 0.0 and cov_c[3, 0] == 0.0

    # tiled 路径 (T >= 128, W = 12)
    t_big = 140
    alt_x = np.where(np.arange(t_big) % 2 == 0, 16777216.0, 16777218.0)[:, None]
    alt_y = np.where(np.arange(t_big) % 2 == 0, 16777218.0, 16777216.0)[:, None]
    cov_t = gpu_be.to_host(
        kernel_suite.ts_cov(gpu_be.upload(alt_x), gpu_be.upload(alt_y), 12, ddof=1)
    )
    want_t = panelops.ts_cov(
        np.ascontiguousarray(alt_x),
        np.ascontiguousarray(alt_y),
        window=12,
        min_periods=12,
        ddof=1,
    )
    assert _compare(cov_t, want_t)["abs"] <= 1e-4


@needs_gpu
def test_codex_upload_power_and_window_range_overflow_always_fallback(gpu_be):
    """Codex #3 / #4 / #5：
    - float64 / int64 / uint64 / float32 含超范围字段均必须触发 float32 range；
    - power / signed_power 中间上溢与非零底数下溢必须在 _clean 前被捕获（且 0**-1 与 0**2 不误报）；
    - ts_delta / ts_std / ts_slope / ts_sum / ts_cov、非 _ELEM 常量与 _ELEM 常量/加减溢出均必须回退。"""
    t, n = 24, 16
    cut = _make_market_cut(t=t, n=n, seed=223, n_industries=4)
    cut._arrays["f_ov"] = np.full((t, n), 1.0, dtype=np.float64)
    cut._arrays["f_ov"][:, 0] = 1e50  # float32 上溢
    cut._arrays["f_uf"] = np.full((t, n), 1.0, dtype=np.float64)
    cut._arrays["f_uf"][:, 0] = 1e-60  # float32 下溢
    cut._arrays["f_i64"] = np.ones((t, n), dtype=np.int64)
    cut._arrays["f_i64"][-1, -1] = -(10**16)
    cut._arrays["f_u64"] = np.ones((t, n), dtype=np.uint64)
    cut._arrays["f_u64"][-1, -1] = 10**16
    cut._arrays["f_f32_ov"] = np.ones((t, n), dtype=np.float32)
    cut._arrays["f_f32_ov"][0, 0] = np.float32(
        1e20
    )  # host 跳过 f32，由 GPU range_flag 捕获
    cut._arrays["f_pow_hi"] = np.tile(
        np.linspace(1.0, 2.0, n, dtype=np.float64), (t, 1)
    )
    cut._arrays["f_pow_hi"][:, -1] = 1e5  # 1e5 ** 10 == 1e50 -> inf -> NaN
    cut._arrays["f_pow_lo"] = np.full(
        (t, n), 0.001, dtype=np.float64
    )  # 0.001 ** 20 == 1e-60 -> 0
    alt = np.where(
        (np.arange(t)[:, None] + np.arange(n)[None, :]) % 2 == 0, 9e14, -9e14
    )
    cut._arrays["f_alt"] = np.ascontiguousarray(alt, dtype=np.float64)
    # 含 0 列用于检验 0**-1 与 0**2 绝不误触发 float32 range
    z_col = cut._arrays["turnover"].copy()
    z_col[:, 0] = 0.0
    cut._arrays["f_with_zero"] = z_col

    must_oob = [
        dsl.rank(field("f_ov")),
        dsl.rank(field("f_uf")),
        dsl.rank(field("f_i64")),
        dsl.rank(field("f_u64")),
        dsl.rank(field("f_f32_ov")),
        dsl.rank(call("power", field("f_pow_hi"), 10.0)),
        dsl.rank(call("power", field("f_pow_lo"), 20.0)),
        dsl.rank(call("signed_power", -field("f_pow_hi"), 10.0)),
        dsl.rank(call("signed_power", -field("f_pow_lo"), 20.0)),
        dsl.rank(call("ts_delta", field("f_alt"), periods=1)),
        dsl.rank(call("ts_std", field("f_alt"), window=2, min_periods=2, ddof=1)),
        dsl.rank(call("ts_slope", field("f_alt"), window=2, min_periods=2)),
        dsl.rank(call("ts_sum", call("abs", field("f_alt")), window=4, min_periods=4)),
        dsl.rank(
            call(
                "ts_cov",
                field("f_alt"),
                field("f_alt"),
                window=3,
                min_periods=3,
                ddof=1,
            )
        ),
        dsl.rank(
            call("where", call("gt", field("turnover"), 1e-55), field("turnover"), 0.0)
        ),
        dsl.rank(call("fill_nan", field("turnover") * 1e50, field("close"))),
        dsl.rank(call("fill_nan", field("turnover") / 1e-60, field("close"))),
        dsl.rank(
            call(
                "where",
                call("gt", field("close"), 15.0),
                field("turnover") + 1e20,
                field("open"),
            )
        ),
        dsl.rank(field("f_alt") + field("f_alt")),
        dsl.rank(field("f_alt") - (-field("f_alt"))),
    ]
    must_not_oob = [
        dsl.rank(call("power", field("f_with_zero"), -1.0)),
        dsl.rank(call("power", field("f_with_zero"), 2.0)),
        dsl.rank(call("signed_power", field("f_with_zero"), -1.0)),
    ]
    all_exprs = must_oob + must_not_oob
    variants = {
        e.digest: SimpleNamespace(source=f"ov_{i}", expression=e)
        for i, e in enumerate(all_exprs)
    }
    candidates = [
        dict(
            digest=k,
            expr=v.source,
            universe="ALL",
            neutralize="none",
            decay=0,
            rebalance=1,
        )
        for k, v in variants.items()
    ]
    sc = SweepScreener(
        cut,
        first=0,
        universes=["ALL"],
        neutralizations=["none"],
        sub_universes=False,
        backend=gpu_be,
    )
    fwd, summary = sc.screen(
        variants, candidates, _sweep_args(min_sharpe=100.0), SweepGpuConfig(margin=0.25)
    )
    fwd_digests = {r["digest"] for r in fwd}
    for e in must_oob:
        assert e.digest in fwd_digests, e
    for e in must_not_oob:
        assert e.digest not in fwd_digests, e
    assert summary["fallback_reasons"].get("float32 range", 0) == len(must_oob), summary
    assert summary["gpu_screened"] == len(must_not_oob), summary


@needs_gpu
def test_codex_r_exec_overflow_and_parallel_upload_pool(gpu_be):
    """Codex #1 & #41：
    - 前向执行收益 |r_exec| > RANGE_HIGH 时全部候选必须以 float32 range 回退至 CPU；
    - 大面板 (>=200k 格) 且 >4 字段时触发 ThreadPoolExecutor 分块并发上传，正常与超范围字段结果正确。"""
    # 1. r_exec 溢出 -> 全量回退
    cut_r = _make_market_cut(t=24, n=16, seed=307, n_industries=4)
    cut_r._arrays["open"][10, 0] = 1e-10
    cut_r._arrays["open"][11, 0] = 1e10  # 复权日收益 ~1e20 > RANGE_HIGH
    sc_r = SweepScreener(
        cut_r,
        first=0,
        universes=["ALL"],
        neutralizations=["none"],
        sub_universes=False,
        backend=gpu_be,
    )
    assert sc_r.market.r_exec_overflow is True
    e_ok = -dsl.stddev(field("turnover"), 5)
    v_r = {e_ok.digest: SimpleNamespace(source="ok", expression=e_ok)}
    c_r = [
        dict(
            digest=e_ok.digest,
            expr="ok",
            universe="ALL",
            neutralize="none",
            decay=0,
            rebalance=1,
        )
    ]
    fwd_r, sum_r = sc_r.screen(
        v_r, c_r, _sweep_args(min_sharpe=100.0), SweepGpuConfig()
    )
    assert len(fwd_r) == 1
    assert sum_r["gpu_screened"] == 0
    assert sum_r["fallback_reasons"] == {"float32 range": 1}

    # 2. 触发并发分块上传路径 (T * N >= 200_000 且超过 _UPLOAD_CHUNK=4 个字段)
    t_big, n_big = 400, 520
    cut_p = _make_market_cut(t=t_big, n=n_big, seed=311, n_industries=8)
    cut_p._arrays["f_big_i64"] = np.ones((t_big, n_big), dtype=np.int64)
    cut_p._arrays["f_big_i64"][399, 519] = 10**16
    e_multi = (
        dsl.rank(field("close") / field("open") - 1.0)
        + dsl.rank(field("high") / field("low") - 1.0)
        + dsl.rank(field("volume"))
    )
    e_oob = dsl.rank(field("f_big_i64"))
    v_p = {
        e_multi.digest: SimpleNamespace(source="multi", expression=e_multi),
        e_oob.digest: SimpleNamespace(source="oob", expression=e_oob),
    }
    c_p = [
        dict(
            digest=k,
            expr=v.source,
            universe="ALL",
            neutralize="none",
            decay=0,
            rebalance=1,
        )
        for k, v in v_p.items()
    ]
    sc_p = SweepScreener(
        cut_p,
        first=0,
        universes=["ALL"],
        neutralizations=["none"],
        sub_universes=False,
        backend=gpu_be,
    )
    fwd_p, sum_p = sc_p.screen(
        v_p, c_p, _sweep_args(min_sharpe=100.0), SweepGpuConfig()
    )
    assert [r["digest"] for r in fwd_p] == [e_oob.digest]
    assert sum_p["gpu_screened"] == 1
    assert sum_p["fallback_reasons"] == {"float32 range": 1}


@needs_gpu
def test_codex_secondary_nonfinite_routes_to_fallback_and_config_memory_limit(gpu_be):
    """Codex #6 & Additional：
    - 要求 --min-coverage 或 --min-sub-sharpe 而对应指标为 None 时，必须进 fallback_rows 而非丢弃；
    - SweepGpuConfig.memory_limit 必须在 screen() 分批中生效。"""
    cut = _make_market_cut(t=40, n=32, seed=229, n_industries=4)
    # 清空末日所有成分，使 coverage == None
    cut._arrays["is_listed"][-1, :] = False
    e1 = -dsl.stddev(field("turnover"), 5)
    e2 = dsl.rank(field("close") / field("open") - 1.0)
    variants = {
        e1.digest: SimpleNamespace(source="s1", expression=e1),
        e2.digest: SimpleNamespace(source="s2", expression=e2),
    }
    candidates = [
        dict(
            digest=k,
            expr=v.source,
            universe="ALL",
            neutralize="none",
            decay=0,
            rebalance=1,
        )
        for k, v in variants.items()
    ]
    sc = SweepScreener(
        cut,
        first=0,
        universes=["ALL"],
        neutralizations=["none"],
        sub_universes=False,
        backend=gpu_be,
    )
    fwd, summary = sc.screen(
        variants,
        candidates,
        _sweep_args(min_coverage=0.5, max_turnover=2.0),
        SweepGpuConfig(margin=0.25, memory_limit=1),
    )
    assert len(fwd) == 2
    assert summary["fallback_count"] == 2
    assert summary["fallback_reasons"].get("nonfinite", 0) == 2
    assert summary["batches"] == 2  # config.memory_limit=1 强制逐条分批

    # 子池（TOP800 = CSI300 | CSI500）信号全 NaN -> sub_sharpe == None，要求 min_sub_sharpe 时必须路由至 nonfinite 回退
    cut_sub = _make_market_cut(t=40, n=32, seed=231, n_industries=4)
    top800_cols = (
        cut_sub._arrays["member_csi300"][0] | cut_sub._arrays["member_csi500"][0]
    )
    cut_sub._arrays["turnover"][:, top800_cols] = np.nan
    sc_sub = SweepScreener(
        cut_sub,
        first=0,
        universes=["TOP1800"],
        neutralizations=["none"],
        sub_universes=True,
        backend=gpu_be,
    )
    v_sub = {e1.digest: SimpleNamespace(source="s1", expression=e1)}
    c_sub = [
        dict(
            digest=e1.digest,
            expr="s1",
            universe="TOP1800",
            neutralize="none",
            decay=0,
            rebalance=1,
        )
    ]
    fwd_sub, sum_sub = sc_sub.screen(
        v_sub,
        c_sub,
        _sweep_args(min_sub_sharpe=0.5, max_turnover=2.0),
        SweepGpuConfig(),
    )
    assert len(fwd_sub) == 1
    assert sum_sub["fallback_reasons"].get("nonfinite", 0) == 1


@needs_gpu
def test_codex_lazy_eval_error_fallback_and_gpu_unavailable_reraises(
    gpu_be, monkeypatch
):
    """Codex #8：_flush_pending 内懒求值触发普通异常应回退该批候选，而 GpuUnavailable 在任意阶段绝不能被吞掉。"""
    from ashare.factor.mining.gpu.backend import GpuUnavailable

    cut = _make_market_cut(t=40, n=32, seed=233, n_industries=4)
    expr = -dsl.stddev(field("turnover"), 5)
    variants = {expr.digest: SimpleNamespace(source="e", expression=expr)}
    candidates = [
        dict(
            digest=expr.digest,
            expr="e",
            universe="ALL",
            neutralize="none",
            decay=0,
            rebalance=1,
        )
    ]

    sc = SweepScreener(
        cut,
        first=0,
        universes=["ALL"],
        neutralizations=["none"],
        sub_universes=False,
        backend=gpu_be,
    )
    orig_eval = gpu_be.evaluate
    # 1. 懒求值阶段抛出 RuntimeError -> 放行给 Stage 2 CPU，不崩溃
    sc._preload_fields(("turnover",))
    monkeypatch.setattr(
        gpu_be, "evaluate", lambda *a: (_ for _ in ()).throw(RuntimeError("boom"))
    )
    fwd, summary = sc.screen(variants, candidates, _sweep_args(), SweepGpuConfig())
    assert len(fwd) == 1 and summary["fallback_reasons"].get("gpu error", 0) == 1

    # 2. GpuUnavailable 在 evaluate / _compute_node / _queue_score 任一阶段都绝不得被吞掉
    monkeypatch.setattr(
        gpu_be, "evaluate", lambda *a: (_ for _ in ()).throw(GpuUnavailable("lost gpu"))
    )
    with pytest.raises(GpuUnavailable, match="lost gpu"):
        sc.screen(variants, candidates, _sweep_args(), SweepGpuConfig())
    monkeypatch.setattr(gpu_be, "evaluate", orig_eval)

    with monkeypatch.context() as mp:
        mp.setattr(
            sc,
            "_compute_node",
            lambda *a, **kw: (_ for _ in ()).throw(GpuUnavailable("compute gpu lost")),
        )
        with pytest.raises(GpuUnavailable, match="compute gpu lost"):
            sc.screen(variants, candidates, _sweep_args(), SweepGpuConfig())

    with monkeypatch.context() as mp:
        mp.setattr(
            sc,
            "_queue_score",
            lambda *a, **kw: (_ for _ in ()).throw(GpuUnavailable("queue gpu lost")),
        )
        with pytest.raises(GpuUnavailable, match="queue gpu lost"):
            sc.screen(variants, candidates, _sweep_args(), SweepGpuConfig())


@needs_gpu
def test_codex_select_top_max_corr_1_and_suite_cache_no_leak(gpu_be):
    """Codex #14 / #16：max_corr=1.0 不得因 0.99 硬上限拒绝相同 PnL 候选；suite 缓存不泄漏 backend。"""
    import gc
    import weakref

    from ashare.factor.mining.gpu.sweep import _try_load_kernel_suite

    cut = _make_market_cut(t=30, n=24, seed=239, n_industries=4)
    sc = SweepScreener(
        cut,
        first=0,
        universes=["ALL"],
        neutralizations=["none"],
        sub_universes=False,
        backend=gpu_be,
    )
    pnl_a = np.array([1.0, 2.0, 3.0, 4.0])
    pnl_c = np.array([4.0, 0.0, 2.0, -1.0])
    gated = [
        ({"id": "A"}, {"sharpe": 3.0}, pnl_a),
        ({"id": "B"}, {"sharpe": 2.9}, pnl_a.copy()),
        ({"id": "C"}, {"sharpe": 1.0}, pnl_c),
    ]
    kept, _ = sc._select_top(gated, keep_top=2, max_corr=1.0)
    assert [r["id"] for r in kept] == ["A", "B"]

    # 检验临时 backend 的 suite 缓存不会阻止 GC 回收
    class _TempBackend:
        def __init__(self, base):
            self.mx = base.mx
            self.platform = base.platform
            self.stream = base.stream
            self.rank_group = base.rank_group

    tmp_be = _TempBackend(gpu_be)
    ref = weakref.ref(tmp_be)
    suite = _try_load_kernel_suite(tmp_be)
    assert suite is not None
    del tmp_be, suite
    gc.collect()
    assert ref() is None


@needs_gpu
def test_codex_weight_bt_tile_boundary_hold_consistency_and_shape_guards(
    gpu_be, kernel_suite
):
    """Codex #12 & Direct API shape validation：
    - BT=64 (T_live=128) 与 BT=128 (T_live=520) 跨块持仓日，ring (d<=64) 与 direct (d>64) 均 0-ULP 连续；
    - 正常极小非零权重 (1e-9) 绝不被近相消护栏误清零；
    - SweepKernelSuite 全部直接方法对形状不匹配与 first < 0 抛出 ValueError。"""
    # 1. BT=64 边界 (s=63 -> s=64)
    t_is, m = 130, 3
    t_live = 128
    w_norm = np.tile(np.array([0.1, 0.4, -0.5], dtype=np.float64), (t_is, 1))
    r_exec = np.zeros((t_live, m), dtype=np.float64)
    r_exec[:, 0] = 1.0
    gpnl, gto, _ = kernel_suite.weight_backtest(
        gpu_be.upload(w_norm), gpu_be.upload(r_exec), [(2, 63)], first=0
    )
    pnl = gpu_be.to_host(gpnl)[0]
    to = gpu_be.to_host(gto)[0]
    assert to[64] == 0.0
    assert pnl[64] == pnl[63], (pnl[63], pnl[64])

    # 2. BT=128 多块边界 (T_live=520, s=127->128, 255->256, 383->384)，覆盖 ring 与 direct
    t_is2, t_live2 = 522, 520
    w_norm2 = np.tile(np.array([0.1, 0.4, -0.5], dtype=np.float64), (t_is2, 1))
    r_exec2 = np.zeros((t_live2, m), dtype=np.float64)
    r_exec2[:, 0] = 1.0
    for cfg in [(2, 127), (64, 127), (72, 127)]:
        gp2, gt2, _ = kernel_suite.weight_backtest(
            gpu_be.upload(w_norm2), gpu_be.upload(r_exec2), [cfg], first=0
        )
        p2, t2 = gpu_be.to_host(gp2)[0], gpu_be.to_host(gt2)[0]
        for bnd in (128, 256, 384):
            if bnd % cfg[1] != 0:
                assert t2[bnd] == 0.0, (cfg, bnd, t2[bnd])
                assert p2[bnd] == p2[bnd - 1], (cfg, bnd, p2[bnd - 1], p2[bnd])

    # 3. 真实极小权重 1e-9 必须保留 active=True 与非零 PnL
    w_tiny = np.zeros((10, 4), dtype=np.float64)
    w_tiny[1:, 0] = 1e-9
    w_tiny[1:, 1] = -1e-9
    r_tiny = np.zeros((8, 4), dtype=np.float64)
    r_tiny[:, 0] = 0.01
    gp_t, _gt_t, ga_t = kernel_suite.weight_backtest(
        gpu_be.upload(w_tiny), gpu_be.upload(r_tiny), [(3, 1), (3, 2)], first=0
    )
    assert np.asarray(ga_t, dtype=bool)[0, 1:].all()
    assert gpu_be.to_host(gp_t)[0, 3] == pytest.approx(1e-11, rel=1e-4)

    # 4. 形状与参数防护覆盖 SweepKernelSuite 全部直接入口
    gw = gpu_be.upload(w_norm)
    gr = gpu_be.upload(r_exec)
    bad_r = gpu_be.upload(np.zeros((t_live, m + 1)))
    short_w = gpu_be.upload(np.zeros((t_live - 1, m)))
    v1d = gpu_be.upload(np.zeros((m,)))
    c_bad = gpu_be.mx.array(np.zeros((t_is, m + 1), dtype=np.int8))
    c_ok = gpu_be.mx.array(np.zeros((t_is, m), dtype=np.int8))
    y_bad = gpu_be.upload(np.zeros((t_is, m + 1)))
    bad_mask = gpu_be.mx.array(
        np.ones((t_is, m + 1), dtype=bool), dtype=gpu_be.mx.bool_
    )
    cols = gpu_be.mx.array(np.arange(m, dtype=np.int32))
    cols2d = gpu_be.mx.array(np.zeros((1, m), dtype=np.int32))
    for fn in (
        lambda: kernel_suite.weight_backtest(gw, bad_r, [(0, 1)], first=0),
        lambda: kernel_suite.weight_backtest(short_w, gr, [(0, 1)], first=0),
        lambda: kernel_suite.weight_backtest(gw, gr, [(0, 1)], first=-1),
        lambda: kernel_suite.weight_backtest(v1d, gr, [(0, 1)], first=0),
        lambda: kernel_suite.normalize_pool(gw, cols, bad_mask),
        lambda: kernel_suite.normalize_pool(gw, cols2d, bad_mask[:, :m]),
        lambda: kernel_suite.normalize_pool(v1d, cols, bad_mask[:, :m]),
        lambda: kernel_suite.group_demean(gw, c_bad, 2),
        lambda: kernel_suite.group_demean(v1d, c_ok, 2),
        lambda: kernel_suite.vector_neut(gw, y_bad),
        lambda: kernel_suite.cap_ind_neut(gw, c_bad, gw, 2),
        lambda: kernel_suite.cap_ind_neut(gw, c_ok, y_bad, 2),
        lambda: kernel_suite.neut_ind_and_cap(gw, c_bad, gw, 2),
        lambda: kernel_suite.neut_ind_and_cap(gw, c_ok, y_bad, 2),
        lambda: kernel_suite.cs_rank(v1d),
        lambda: kernel_suite.cs_scale(v1d),
        lambda: kernel_suite.ts_cov(gw, y_bad, 5),
        lambda: kernel_suite.ts_sum(v1d, 5),
        lambda: kernel_suite.ts_count(v1d, 5),
        lambda: kernel_suite.ts_sumif(gw, y_bad, 5),
    ):
        with pytest.raises(ValueError):
            fn()


@needs_gpu
def test_codex_nonzero_cut_start_shape_is_safe(gpu_be):
    """Codex #2：CutPanel(start > 0) 时不得误把绝对 cut.stop 当作暴露行数启动越界 GPU 网格，
    且数值与独立切片面板完全一致。"""
    from ashare.platform.analysis import CutPanel

    base = _make_market_cut(t=40, n=32, seed=241, n_industries=4)
    cut = CutPanel(base, "20990101", start=10)
    assert cut.shape == (30, 32) and cut.stop == 40
    sc = SweepScreener(
        cut,
        first=2,
        universes=["ALL"],
        neutralizations=["industry"],
        sub_universes=False,
        backend=gpu_be,
    )
    assert sc.shape == cut.shape
    assert sc.market.t_is == cut.shape[0] - 2
    assert sc.market.t_live == cut.shape[0] - 4

    # 与从第 10 行构造的独立 _DummyCut 对照逐位一致
    sliced = _DummyCut(
        {k: v[10:] for k, v in base._arrays.items()}, base.dates[10:], base.symbols
    )
    sc_ref = SweepScreener(
        sliced,
        first=2,
        universes=["ALL"],
        neutralizations=["industry"],
        sub_universes=False,
        backend=gpu_be,
    )
    expr = field("turnover") + field("turnover")
    variants = {expr.digest: SimpleNamespace(source="t2", expression=expr)}
    candidates = [
        dict(
            digest=expr.digest,
            expr="t2",
            universe="ALL",
            neutralize="industry",
            decay=6,
            rebalance=1,
        )
    ]
    fwd, summary = sc.screen(variants, candidates, _sweep_args(), SweepGpuConfig())
    fwd_ref, sum_ref = sc_ref.screen(
        variants, candidates, _sweep_args(), SweepGpuConfig()
    )
    assert summary["gpu_screened"] == sum_ref["gpu_screened"] == 1
    assert len(fwd) == len(fwd_ref) == 1
    sig_cut = gpu_be.upload(Evaluator().evaluate(expr, cut))
    sig_ref = gpu_be.upload(Evaluator().evaluate(expr, sliced))
    m_cut, _ = sc._score_signal((sig_cut, gpu_be.range_flag(sig_cut)), candidates)
    m_ref, _ = sc_ref._score_signal((sig_ref, gpu_be.range_flag(sig_ref)), candidates)
    assert m_cut[id(candidates[0])][0] == m_ref[id(candidates[0])][0]


@needs_gpu
def test_codex_exact_cancellation_in_weight_bt_does_not_create_phantom_active(
    gpu_be, kernel_suite
):
    """Codex #11：衰减窗口内非零项精确抵消（-3w + 2w + w = 0）时，不得留下浮点残留把 active 置 True。"""
    a = float(np.float32(0.3))
    w = np.array([a, 0.5 - a, -0.5], dtype=np.float64)
    w_norm = np.vstack(
        [
            np.full((1, 3), np.nan),
            w,
            w,
            -w,
            -w,
            -w,
            -w,
        ]
    )
    r_exec = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.01, 0.0, 0.0],
            [0.02, 0.0, 0.0],
            [0.01, 0.0, 0.0],
            [0.02, 0.0, 0.0],
        ]
    )
    for reb in (1, 3):
        gpnl, _gto, gact = kernel_suite.weight_backtest(
            gpu_be.upload(w_norm), gpu_be.upload(r_exec), [(3, reb)], first=0
        )
        pnl = gpu_be.to_host(gpnl)[0]
        act = np.asarray(gact, dtype=bool)[0]
        # 行 3 精确抵消：-3w + 2w + w == 0，持仓为 0，active[3] 必为 False
        assert not act[3], (reb, act, pnl)
        assert pnl[3] == 0.0, (reb, pnl)


def test_host_range_bad_l2_chunked_all_dtypes_and_boundaries():
    """纯 CPU 验证 L2 分块 `_host_range_bad` 覆盖全 dtype、2D 跨 128 行块与 1D 跨 524,288 块边界。"""
    from ashare.factor.mining.gpu.sweep import _host_range_bad

    # 空数组、bool、有界短整型直接安全返回 False
    for arr in (
        np.empty((0, 8), dtype=np.float64),
        np.empty((10, 0), dtype=np.int64),
        np.array([[True, False]], dtype=np.bool_),
        np.array([[-128, 127]], dtype=np.int8),
        np.array([[0, 65535]], dtype=np.uint16),
        np.array([[-(2**31), 2**31 - 1]], dtype=np.int32),
        np.array([[0, 2**32 - 1]], dtype=np.uint32),
        np.array([[1e20, 1e-20]], dtype=np.float32),  # 交给 GPU range_flag 检查
        np.array([[100.0, -100.0]], dtype=np.float16),
    ):
        assert _host_range_bad(arr) is False, arr.dtype

    # 0D 标量边界
    assert _host_range_bad(np.float64(1e50)) is True
    assert _host_range_bad(np.float64(1e-60)) is True
    assert _host_range_bad(np.float64(0.0)) is False
    assert _host_range_bad(np.float64(np.inf)) is False
    assert _host_range_bad(np.int64(10**15 + 1)) is True
    assert _host_range_bad(np.int64(-(10**15 + 1))) is True
    assert _host_range_bad(np.int64(10**15)) is False
    assert _host_range_bad(np.uint64(10**15 + 1)) is True
    assert _host_range_bad(np.uint64(10**15)) is False

    # 2D 跨 128 行 L2 块边界（异常值落在第 2/3 块末行）
    f64 = np.zeros((300, 16), dtype=np.float64)
    f64[:, 0] = np.nan
    f64[:, 1] = np.inf
    assert _host_range_bad(f64) is False
    f64[299, 15] = 1e50
    assert _host_range_bad(f64) is True
    f64[299, 15] = 1e-60
    assert _host_range_bad(f64) is True

    # 2D int64/uint64 跨 128 行块边界
    i64 = np.zeros((260, 8), dtype=np.int64)
    assert _host_range_bad(i64) is False
    i64[259, 7] = -(10**16)
    assert _host_range_bad(i64) is True

    u64 = np.zeros((260, 8), dtype=np.uint64)
    assert _host_range_bad(u64) is False
    u64[129, 0] = 10**16
    assert _host_range_bad(u64) is True

    # 1D 跨 524,288 分块边界（float64 / int64 / uint64）
    f1d = np.zeros(530_000, dtype=np.float64)
    assert _host_range_bad(f1d) is False
    f1d[-1] = 1e-60
    assert _host_range_bad(f1d) is True
    i1d = np.zeros(530_000, dtype=np.int64)
    assert _host_range_bad(i1d) is False
    i1d[-1] = -(10**16)
    assert _host_range_bad(i1d) is True
    u1d = np.zeros(530_000, dtype=np.uint64)
    assert _host_range_bad(u1d) is False
    u1d[-1] = 10**16
    assert _host_range_bad(u1d) is True


@needs_gpu
def test_neut_pool_norm_mega_kernel_exact_parity(gpu_be, kernel_suite):
    """P0 超融合 neut_pool_norm：覆盖全 7 种 neut_mask、前缀子池、末日覆盖率、大偏移与空分组。"""
    mx = gpu_be.mx
    rng = np.random.default_rng(701)
    t, n, g = 45, 310, 19
    x = rng.standard_normal((t, n)).astype(np.float64)
    x[rng.random((t, n)) < 0.12] = np.nan
    # 制造大偏移行（float32 精确可表示的 1e6 + 小整数）+ 零方差 logcap 行 + 单有效元素行
    x[5, :] = 1e6 + rng.integers(-8, 9, size=n).astype(np.float64)
    x[6, 1:] = np.nan
    codes = rng.integers(-1, g, size=(t, n), dtype=np.int32)
    codes[7, :] = -1
    logcap = (21.5 + rng.standard_normal((t, n)) * 1.2).astype(np.float64)
    logcap[8, :] = 22.0  # 零方差 logcap

    # 主池 180 列，前缀子池 75 列
    m0, m1 = 180, 75
    cols = np.sort(rng.choice(n, size=m0, replace=False)).astype(np.int32)
    sub_mask = rng.random((t, m1)) < 0.75
    main_mask = rng.random((t, m0)) < 0.80
    main_mask[:, :m1] |= sub_mask
    pbits = main_mask.astype(np.uint8)
    pbits[:, :m1] |= sub_mask.astype(np.uint8) << 1

    # float64 参考：groupbt.weights 口径
    want_none = x
    want_ind = gb_weights.group_demean(x, codes)
    want_ci = gb_weights.vector_neut(want_ind, logcap)
    ref_by_bit = {}
    for bit, full_arr in ((1, want_none), (2, want_ind), (4, want_ci)):
        m_full = np.full((t, n), np.nan, dtype=np.float64)
        m_full[:, cols] = np.where(main_mask, full_arr[:, cols], np.nan)
        s_full = np.full((t, n), np.nan, dtype=np.float64)
        s_full[:, cols[:m1]] = np.where(sub_mask, full_arr[:, cols[:m1]], np.nan)
        ref_by_bit[bit] = (
            gb_weights.normalize(m_full)[:, cols],
            gb_weights.normalize(s_full)[:, cols[:m1]],
        )
    want_cov = int((np.isfinite(x[-1, cols]) & main_mask[-1]).sum())

    gx = gpu_be.upload(x)
    gcodes = mx.array(codes.astype(np.int8))
    glc = gpu_be.upload(logcap)
    gcols = mx.array(cols)
    gpbits = mx.array(pbits)
    lc_anc_np = np.nanmean(logcap, axis=1).astype(np.float32)
    glc_anc = mx.array(lc_anc_np)
    # 极端偏移锚点（刻意远离真实均值 21.5，强制触发单趟 OLS 的二趟精确回退分支）
    glc_anc_bad = mx.array(np.full(t, -50.0, dtype=np.float32))

    for neut_mask in range(1, 8):
        for anc in (None, glc_anc, glc_anc_bad) if (neut_mask & 4) else (None,):
            wm, ws, cov = kernel_suite.neut_pool_norm(
                gx,
                gcodes if (neut_mask & 6) else None,
                glc if (neut_mask & 4) else None,
                g if (neut_mask & 6) else 0,
                gcols,
                gpbits,
                neut_mask,
                m1,
                want_cov=True,
                lc_anchor=anc,
            )
            gpu_be.evaluate(wm, ws, cov)
            assert int(cov.item()) == want_cov, (neut_mask, cov.item(), want_cov)
            wm_h = np.asarray(wm, dtype=np.float64)
            ws_h = np.asarray(ws, dtype=np.float64)
            active_bits = [b for b in (1, 2, 4) if neut_mask & b]
            assert wm_h.shape == (len(active_bits), t, m0)
            assert ws_h.shape == (len(active_bits), t, m1)
            for ki, bit in enumerate(active_bits):
                rm = _compare(wm_h[ki], ref_by_bit[bit][0])
                rs = _compare(ws_h[ki], ref_by_bit[bit][1])
                assert rm["missing"] == 0 and rm["abs"] <= WEIGHT_TOL, (
                    neut_mask,
                    bit,
                    rm,
                )
                assert rs["missing"] == 0 and rs["abs"] <= WEIGHT_TOL, (
                    neut_mask,
                    bit,
                    rs,
                )

    # G == 0 时 none 仍正常归一化，industry 与 cap+industry 全为 NaN
    wm0, ws0, _ = kernel_suite.neut_pool_norm(
        gx, None, glc, 0, gcols, gpbits, 7, m1, want_cov=False
    )
    gpu_be.evaluate(wm0, ws0)
    wm0_h = np.asarray(wm0, dtype=np.float64)
    assert _compare(wm0_h[0], ref_by_bit[1][0])["abs"] <= WEIGHT_TOL
    assert np.isnan(wm0_h[1]).all() and np.isnan(wm0_h[2]).all()


@needs_gpu
def test_sweep_elem_extended_ops_deep_stack_and_range_flags(gpu_be, kernel_suite):
    """P2 扩展 ash_sweep_elem：覆盖 EXT_OPS=0/1、DEEP_STACK=0/1、6 输入与全量溢出/下溢捕获。"""
    rng = np.random.default_rng(709)
    t, n = 40, 73
    xs_np = [rng.normal(0.0, 2.0, (t, n)).astype(np.float64) for _ in range(6)]
    xs_np[0][0, 0] = np.nan
    xs_np[1][1, 1] = 0.0
    xs_g = [gpu_be.upload(a) for a in xs_np]

    # 1. 6 输入 + 深度 > 4（触发 DEEP_STACK=1 + EXT_OPS=1）的复杂表达式：
    #    where(gt(x0, x1), fill_nan(x2 + x3, x4), abs(x5))
    ops = SWEEP_ELEM_OPS
    prog = [
        (ops["load"], 0),
        (ops["load"], 1),
        (ops["gt"], 0),
        (ops["load"], 2),
        (ops["load"], 3),
        (ops["add"], 0),
        (ops["load"], 4),
        (ops["fill_nan"], 0),
        (ops["load"], 5),
        (ops["abs"], 0),
        (ops["where"], 0),
    ]
    out, fl = kernel_suite.fuse_elem(prog, xs_g, [], (t, n), check_range=True)
    gpu_be.evaluate(out, fl)
    assert not bool(fl.item())
    c = np.where(
        np.isfinite(xs_np[0]) & np.isfinite(xs_np[1]),
        (xs_np[0] > xs_np[1]).astype(float),
        np.nan,
    )
    a_br = np.where(np.isfinite(xs_np[2] + xs_np[3]), xs_np[2] + xs_np[3], xs_np[4])
    b_br = np.abs(xs_np[5])
    want = np.where(np.isfinite(c), np.where(c != 0.0, a_br, b_br), np.nan)
    r = _compare(gpu_be.to_host(out), want)
    assert r["missing"] == 0 and r["abs"] <= 1e-5, r

    # 2. add 溢出 (>1e15) 与 signed_power 上/下溢捕获，0^-1 不误报
    big = gpu_be.upload(np.full((8, 8), 9e14, dtype=np.float64))
    prog_add = [(ops["load"], 0), (ops["load"], 0), (ops["add"], 0)]
    _, fl_add = kernel_suite.fuse_elem(prog_add, [big], [], (8, 8), check_range=True)
    gpu_be.evaluate(fl_add)
    assert bool(fl_add.item())

    z_arr = gpu_be.upload(np.array([[0.0, 2.0]], dtype=np.float64))
    prog_sp = [(ops["load"], 0), (ops["const"], 0), (ops["signed_power"], 0)]
    out_z, fl_z = kernel_suite.fuse_elem(
        prog_sp, [z_arr], [-1.0], (1, 2), check_range=True
    )
    gpu_be.evaluate(out_z, fl_z)
    assert not bool(fl_z.item())
    assert (
        np.isnan(gpu_be.to_host(out_z)[0, 0])
        and abs(gpu_be.to_host(out_z)[0, 1] - 0.5) < 1e-6
    )


@needs_gpu
def test_f64_upload_clean_and_f32_clean_range_boundaries(gpu_be, kernel_suite):
    """P4 IEEE-754 位转换上传与单遍 f32 清洗：逐位 RNE 舍入一致且精准区分安全/越界边界。"""
    import sys

    from ashare.factor.mining.gpu.kernels import RANGE_HIGH, RANGE_LOW

    if sys.byteorder != "little":
        pytest.skip("仅小端主机启用 uint32[2] 位转换路径")
    mx = gpu_be.mx
    cases = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        1e15,
        -1e15,
        1e-15,
        -1e-15,
        1.000001e15,
        -1.000001e15,
        0.999999e-15,
        -0.999999e-15,
        1e50,
        1e-60,
        -1e-60,
        1e-40,
        -1e-40,
        2.0**-149,
        -(2.0**-149),
        np.nan,
        np.inf,
        -np.inf,
        # 检验最近偶数舍入（exact half-ULP tie）
        float(np.float32(1.0)) + 2.0**-24,
        float(np.float32(1.0)) + 3.0 * (2.0**-24),
    ]
    for v in cases:
        a64 = np.array([[v]], dtype=np.float64)
        u32 = mx.array(a64.view(np.uint32).reshape(-1))
        out, fl = kernel_suite.f64_upload_clean(u32, (1, 1))
        gpu_be.evaluate(out, fl)
        got_fl = bool(fl.item())
        want_fl = bool(
            np.isfinite(v) and (abs(v) > RANGE_HIGH or 0.0 < abs(v) < RANGE_LOW)
        )
        assert got_fl == want_fl, (v, got_fl, want_fl)
        got_v = np.asarray(out, dtype=np.float32)[0, 0]
        if not np.isfinite(v):
            assert np.isnan(got_v), (v, got_v)
        elif abs(v) < 3.4e38:
            # 含次正规数与 -1e-60 -> -0.0f：全量逐位 IEEE-754 RNE 一致
            want_f32 = np.float32(v)
            assert got_v.view(np.uint32) == want_f32.view(np.uint32), (
                v,
                got_v,
                want_f32,
            )
        else:
            assert np.isnan(got_v), (v, got_v)

    # 输入校验：错误维度/dtype/长度必须抛 ValueError
    with pytest.raises(ValueError):
        kernel_suite.f64_upload_clean(mx.zeros((2, 2), dtype=mx.uint32), (1, 2))
    with pytest.raises(ValueError):
        kernel_suite.f64_upload_clean(mx.zeros((4,), dtype=mx.float32), (1, 2))
    with pytest.raises(ValueError):
        kernel_suite.f64_upload_clean(mx.zeros((2,), dtype=mx.uint32), (1, 2))

    # f32_clean_range 清洗 ±inf 为 NaN 并精准标记超范围有限值
    a32 = np.array([[1.0, np.inf, -np.inf, np.nan]], dtype=np.float32)
    o32, f32_fl = kernel_suite.f32_clean_range(mx.array(a32))
    gpu_be.evaluate(o32, f32_fl)
    assert not bool(f32_fl.item())
    h32 = np.asarray(o32, dtype=np.float32)
    assert h32[0, 0] == 1.0 and np.isnan(h32[0, 1:]).all()

    a32_bad = np.array([[1.0, np.float32(1e20)]], dtype=np.float32)
    _, f32_bad = kernel_suite.f32_clean_range(mx.array(a32_bad))
    gpu_be.evaluate(f32_bad)
    assert bool(f32_bad.item())


@needs_gpu
def test_o1_ts_sum_sumif_cov_long_windows_and_cancellation(gpu_be, kernel_suite):
    """P2 O(1) 块重锚 ts_sum / ts_sumif / ts_cov：大窗口、趋势漂移、精确抵消与 NaN 复位。"""
    rng = np.random.default_rng(719)
    t, n = 320, 65
    x = rng.normal(0.0, 2.0, (t, n)).astype(np.float64)
    y = rng.normal(0.0, 1.5, (t, n)).astype(np.float64)
    cond = rng.choice([0.0, 0.0, 1.0, -2.0], size=(t, n)).astype(np.float64)
    # 第 0 列：大偏置 + 线性趋势漂移（检验 ts_cov 重锚）
    x[:, 0] = 1e4 + np.arange(t, dtype=np.float64) * 5.0 + rng.normal(0.0, 0.5, t)
    y[:, 0] = 5e3 + np.arange(t, dtype=np.float64) * 2.0 + rng.normal(0.0, 0.5, t)
    # 第 1 列：正负精确相消至 0
    x[:, 1] = np.where(np.arange(t) % 2 == 0, 100.0, -100.0)
    cond[:, 1] = 1.0
    # 插入 NaN 断点
    x[140:145, 2:10] = np.nan
    cond[200:203, 5:12] = np.nan

    gx, gy, gc = gpu_be.upload(x), gpu_be.upload(y), gpu_be.upload(cond)
    for w, mp in ((60, 1), (60, 30), (120, 120)):
        got_s = gpu_be.to_host(kernel_suite.ts_sum(gx, w, mp))
        want_s = panelops.ts_sum(x, w, min_periods=mp)
        r = _compare(got_s, want_s)
        assert r["missing"] == 0 and r["rel"] <= SPREAD_TOL, ("ts_sum", w, mp, r)

        got_si = gpu_be.to_host(kernel_suite.ts_sumif(gx, gc, w, w))
        want_si = panelops.ts_sumif(x, cond, w, min_periods=w)
        rsi = _compare(got_si, want_si)
        assert rsi["missing"] == 0 and rsi["rel"] <= SPREAD_TOL, ("ts_sumif", w, rsi)

        got_c = gpu_be.to_host(kernel_suite.ts_cov(gx, gy, w, 1))
        want_c = panelops.ts_cov(x, y, w, min_periods=w, ddof=1)
        rc = _compare(got_c, want_c)
        assert rc["missing"] == 0 and rc["rel"] <= SPREAD_TOL, ("ts_cov", w, rc)


@needs_gpu
def test_weight_backtest_allow_r_prefix_and_bt_finalize(gpu_be, kernel_suite):
    """P1 前缀零拷贝 r_exec 复用与融合 bt_finalize：3D 批次与裁剪 r_exec 逐位一致。"""
    rng = np.random.default_rng(727)
    b, t_is, m_main, m_sub = 3, 180, 190, 95
    w_sub = rng.normal(0.0, 0.01, (b, t_is, m_sub)).astype(np.float32)
    w_sub[rng.random(w_sub.shape) < 0.1] = np.nan
    r_main = rng.normal(0.0, 0.02, (t_is - 2, m_main)).astype(np.float32)
    cfgs = [(0, 1), (0, 5), (6, 1), (6, 5), (12, 1), (12, 10)]

    gw = gpu_be.mx.array(w_sub)
    gr_main = gpu_be.mx.array(r_main)
    gr_sub = gpu_be.mx.array(np.ascontiguousarray(r_main[:, :m_sub]))

    p_pref, t_pref, a_pref = kernel_suite.weight_backtest(
        gw, gr_main, cfgs, first=17, allow_r_prefix=True
    )
    p_exact, t_exact, a_exact = kernel_suite.weight_backtest(
        gw, gr_sub, cfgs, first=17, allow_r_prefix=False
    )
    gpu_be.evaluate(p_pref, t_pref, a_pref, p_exact, t_exact, a_exact)
    np.testing.assert_array_equal(np.asarray(p_pref), np.asarray(p_exact))
    np.testing.assert_array_equal(np.asarray(t_pref), np.asarray(t_exact))
    np.testing.assert_array_equal(np.asarray(a_pref), np.asarray(a_exact))


@needs_gpu
def test_cs_rank_large_ev_gt_32_no_bitshift_ub(gpu_be):
    """P0 回归：`rank_group=64` 且 `V=2500` 时 `E_v=40 > 32`，不得触发 32 位移位 UB。"""

    class _NarrowGroupBackend:
        def __init__(self, base):
            self.mx = base.mx
            self.platform = base.platform
            self.stream = base.stream
            self.rank_group = 64

    narrow_suite = SweepKernelSuite(_NarrowGroupBackend(gpu_be))
    rng = np.random.default_rng(733)
    t, n = 6, 2600
    x = rng.normal(0.0, 1.0, (t, n)).astype(np.float32).astype(np.float64)
    # 注入大量并列、-0.0/+0.0 与缺失，验证跨 E_v > 32 边界的线性并列均秩
    x[:, :200] = 0.0
    x[:, 100:200] = -0.0
    x[:, 1000:1300] = 1.5
    x[rng.random((t, n)) < 0.03] = np.nan
    gx = gpu_be.upload(x)
    for norm, pct in ((False, False), (True, False), (False, True)):
        got = gpu_be.to_host(narrow_suite.cs_rank(gx, normalize=norm, pct=pct))
        want = panelops.cs_rank(x, normalize=norm)
        if pct:
            cnt = np.sum(np.isfinite(x), axis=-1, keepdims=True).astype(np.float64)
            want = np.where(np.isfinite(x), want / np.maximum(cnt, 1.0), np.nan)
        r = _compare(got, want)
        assert r["missing"] == 0 and r["abs"] <= 1e-4, (norm, pct, r)


@needs_gpu
def test_weight_bt_exact_cancellation_rebal_gt1_tile_boundary_and_direct(
    gpu_be, kernel_suite
):
    """P1 回归：`rebalance > 1`、块边界（s=64）与 `decay > 64` direct 路径精确抵消均须清零 `active`。"""
    # 1. w=0.1, d=3, reb=3（3*(-w)+2*w+w 在 float32 残余 -7.45e-9）与 w=0.3, d=5, reb=5
    for w_val, d, reb in ((0.1, 3, 3), (0.3, 5, 5)):
        t_live = 140
        w_norm = np.zeros((t_live + 2, 3), dtype=np.float32)
        if d == 3:
            seq = [w_val, w_val, -w_val]  # 在 s = k 满足 3*(-w)+2*w+w = 0
        else:
            # 5*(-w) + 4*0 + 3*w + 2*w + 1*0 = 0
            seq = [0.0, w_val, w_val, 0.0, -w_val]
        # 分别在行 reb（主循环）与行 64（跨 BT=64 块边界，若 64%reb==0 或最近调仓日）构造精确抵消
        for end_row in (reb, 60):
            start_r = end_row - (d - 1)
            for k, val in enumerate(seq):
                w_norm[start_r + k, 0] = np.float32(val)
        r_exec = np.full((t_live, 3), 0.01, dtype=np.float32)
        gpnl, _gto, gact = kernel_suite.weight_backtest(
            gpu_be.mx.array(w_norm), gpu_be.mx.array(r_exec), [(d, reb)], first=0
        )
        gpu_be.evaluate(gpnl, gact)
        pnl = np.asarray(gpnl)[0]
        act = np.asarray(gact, dtype=bool)[0]
        assert not act[reb] and pnl[reb] == 0.0, (w_val, d, reb, act[reb], pnl[reb])
        assert not act[60] and pnl[60] == 0.0, (w_val, d, reb, act[60], pnl[60])
        # s=64 落在下一个 BT=64 块首行，若 64 % reb != 0 应继承行 60 精确为 0 的持仓
        if 64 % reb != 0:
            assert not act[64] and pnl[64] == 0.0, (w_val, d, reb, act[64], pnl[64])

    # 2. direct 路径（d=70 > SWEEP_BT_MAX_RING=64）：70*(-0.1) + 40*(0.1) + 30*(0.1) == 0
    d_big = 70
    w_big = np.zeros((150, 2), dtype=np.float32)
    w_big[70 - 30, 0] = np.float32(0.1)  # k=30 -> wt=40
    w_big[70 - 40, 0] = np.float32(0.1)  # k=40 -> wt=30
    w_big[70, 0] = np.float32(-0.1)  # k=0  -> wt=70
    r_big = np.full((148, 2), 0.02, dtype=np.float32)
    gpnl, _gto, gact = kernel_suite.weight_backtest(
        gpu_be.mx.array(w_big),
        gpu_be.mx.array(r_big),
        [(d_big, 1), (d_big, 5)],
        first=0,
    )
    gpu_be.evaluate(gpnl, gact)
    for ci in (0, 1):
        assert not bool(np.asarray(gact)[ci, 70]), (ci, np.asarray(gact)[ci, 70])
        assert float(np.asarray(gpnl)[ci, 70]) == 0.0


@needs_gpu
def test_ts_cov_exited_outlier_no_permanent_drift(gpu_be, kernel_suite):
    """P1 回归：单个离群值（1e5）退出窗口后，`ts_cov` 必须重锚清除 1e10 残余漂移。"""
    rng = np.random.default_rng(739)
    t, n, w = 140, 16, 20
    x = rng.normal(0.0, 1.0, (t, n)).astype(np.float64)
    y = rng.normal(0.0, 1.0, (t, n)).astype(np.float64)
    x[5, 0] = 1e5
    y[5, 0] = 1e5
    got = gpu_be.to_host(kernel_suite.ts_cov(gpu_be.upload(x), gpu_be.upload(y), w, 1))
    want = panelops.ts_cov(x, y, w, min_periods=w, ddof=1)
    # 离群值在 t=25 完全滑出窗口后，整段 [25:] 不得残留错误符号或漂移
    r = _compare(got[25:, :], want[25:, :])
    assert r["missing"] == 0 and r["abs"] <= SPREAD_TOL, r


@needs_gpu
def test_gpu_valid_warmup_overflow_batch_split_invariance(gpu_be):
    """P1 回归：`gpu_valid(f_warm + f_warm)` 仅预热行溢出时，整批与逐批（memory_limit=1）均必回退。"""
    t, n, first = 40, 24, 12
    cut = _make_market_cut(t=t, n=n, seed=743, n_industries=4)
    fw = np.ones((t, n), dtype=np.float64)
    fw[5, 0] = 9e14  # 仅落在预热行 [0:first)，IS 行全部为 1.0
    cut._arrays["f_warm"] = fw

    expr = ops.valid(field("f_warm") + field("f_warm"))
    variants = {expr.digest: SimpleNamespace(source="v_warm", expression=expr)}
    candidates = [
        dict(
            digest=expr.digest,
            expr="v_warm",
            universe="ALL",
            neutralize="none",
            decay=0,
            rebalance=1,
        )
    ]
    for mem_lim in (None, 1):
        sc = SweepScreener(
            cut,
            first=first,
            eval_start=0,
            universes=["ALL"],
            neutralizations=["none"],
            sub_universes=False,
            backend=gpu_be,
        )
        fwd, summary = sc.screen(
            variants,
            candidates,
            _sweep_args(min_sharpe=100.0),
            SweepGpuConfig(memory_limit=mem_lim),
        )
        assert len(fwd) == 1, (mem_lim, summary)
        assert summary["fallback_reasons"].get("float32 range", 0) == 1, (
            mem_lim,
            summary,
        )


@needs_gpu
def test_ts_cov_zero_mean_step_collapse_and_single_side_outlier(gpu_be, kernel_suite):
    """回归：均值重锚 `ts_cov` 在零均值弱相关、单侧 1e5 离群退出、1e5 阶跃回落与常数段切换均对齐 panelops。"""
    rng = np.random.default_rng(20261216)
    t, n = 360, 32
    x = rng.normal(0.0, 1.0, (t, n)).astype(np.float64)
    y = rng.normal(0.0, 1.0, (t, n)).astype(np.float64)
    # 第 0..3 列：仅 x 侧含 1e5 离群值退出
    x[20, :4] = 1e5
    # 第 4..7 列：1e5 阶跃回落至零均值
    x[:90, 4:8] = 1e5
    y[:90, 4:8] = -5e4
    # 第 8..11 列：中间穿插长常数段（校验 anchored 正确复位）
    x[100:240, 8:12] = 16777216.0
    x[240:, 8:12] = 16777216.0 + np.where(
        np.arange(t - 240)[:, None] % 2 == 0, 0.0, 2.0
    )
    y[240:, 8:12] = 16777216.0 + np.where(
        np.arange(t - 240)[:, None] % 2 == 0, 0.0, 2.0
    )
    x, y = np.ascontiguousarray(x), np.ascontiguousarray(y)
    gx, gy = gpu_be.upload(x), gpu_be.upload(y)
    for w in (20, 60, 120):
        for ddof in (0, 1):
            got = gpu_be.to_host(kernel_suite.ts_cov(gx, gy, w, ddof=ddof))
            want = panelops.ts_cov(x, y, w, min_periods=w, ddof=ddof)
            r = _compare(got, want)
            assert r["missing"] == 0 and r["rel"] <= SPREAD_TOL, (w, ddof, r)
            # 常数段必须精确为 0.0
            assert np.all(got[100 + w : 240, 8:12] == 0.0)


def test_cuda_warp_shfl_never_lane_divergent():
    """P0 回归（真实 CUDA SM 7.5 实测捕获）：全 warp 掩码 0xffffffffu 的 shuffle 严禁放在 lane 条件分支内，否则 CUDA 死锁。"""
    import re

    from ashare.factor.mining.gpu.kernels import BODIES
    from ashare.factor.mining.gpu.sweep_kernels import SWEEP_BODIES

    bad = re.compile(r"\blane\b[^;\n]*\?[^;\n]*(SHFL_|SIMD_)")
    for name, (body, _ins, _outs) in {**BODIES, **SWEEP_BODIES}.items():
        assert not bad.search(body), f"{name} contains lane-divergent warp shuffle/simd"
