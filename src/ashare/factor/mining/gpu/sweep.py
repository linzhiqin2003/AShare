"""BRAIN 模板批量筛选的 GPU 一级粗筛（可选模式，默认关闭）。

复用 `ashare.factor.mining.gpu` 的 `MLXBackend`（Metal / CUDA），仅用于两级漏斗的第一级：
在 IS 窗口（加因果预热）上以 float32 批量求值、按 `groupbt.weights` 同口径全市场中性化、
抽池归一化、固定分母线性衰减、调仓步长与无交易限制理想权重书粗筛；只决定候选是否进入
二级 Rust float64 精算，绝不向对外结果输出任何 float32 指标。

GPU 无法支持、超出 float32 安全范围、执行出错或给出非有限指标的候选一律放行至二级复算。
"""

from __future__ import annotations

import math
import sys
import weakref
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from time import perf_counter

import numpy as np
import panelops

from ...engine import _schedule, _split
from ...groupbt import api as groupbt_api
from ...groupbt.weights import cap_buckets
from .backend import GpuUnavailable, default_backend, supported_node
from .kernels import ELEM_INPUTS, ELEM_OPS, ELEM_STACK, RANGE_HIGH, RANGE_LOW

_ELEM = frozenset(ELEM_OPS) - {"load", "const"}
try:
    from .sweep_kernels import SWEEP_ELEM_INPUTS as _SWEEP_ELEM_INPUTS
    from .sweep_kernels import SWEEP_ELEM_OPS as _SWEEP_ELEM_OPS
    from .sweep_kernels import SWEEP_ELEM_STACK as _SWEEP_ELEM_STACK
except ImportError:
    _SWEEP_ELEM_OPS = ELEM_OPS
    _SWEEP_ELEM_INPUTS = ELEM_INPUTS
    _SWEEP_ELEM_STACK = ELEM_STACK

_SWEEP_ELEM = frozenset(_SWEEP_ELEM_OPS) - {"load", "const"}
# 扩展逐元素程序中可能将合法输入推至安全范围之外的操作码：add/sub/mul/div/power/signed_power
_ELEM_RANGE_OPCODES = frozenset(
    _SWEEP_ELEM_OPS[k]
    for k in ("add", "subtract", "multiply", "divide", "power", "signed_power")
    if k in _SWEEP_ELEM_OPS
)
_CORE_ADD_SUB_OPCODES = frozenset((ELEM_OPS["add"], ELEM_OPS["subtract"]))
# 仅依赖单行且无内联算术子树的范围保持算子：纯根节点时可提前裁去 warmup 行，零批次分裂差异
_SAFE_ROOT_SLICE_OPS = frozenset(
    {"cs_rank", "gpu_cs_pct_rank", "gpu_cs_rank_ones", "gpu_cs_valid_count"}
)
_NEUT_MEGA_MAX_G = 256
_SUITE_CACHE: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_CMP_OPS = frozenset({"lt", "le", "gt", "ge", "eq", "ne"})
_EXTRA_SUPPORTED = {
    "sqrt": frozenset(),
    "power": frozenset(),
    "signed_power": frozenset(),
    "where": frozenset(),
    "is_nan": frozenset(),
    "not_": frozenset(),
    "and_": frozenset(),
    "or_": frozenset(),
    "fill_nan": frozenset(),
    "lt": frozenset(),
    "le": frozenset(),
    "gt": frozenset(),
    "ge": frozenset(),
    "eq": frozenset(),
    "ne": frozenset(),
    "cs_scale": frozenset({"scale", "normalize", "ddof", "lower", "upper", "rcond"}),
    "ts_sum": frozenset({"window", "min_periods", "exact"}),
    "ts_count": frozenset({"window", "min_periods"}),
    "ts_sumif": frozenset({"window", "min_periods"}),
    "ts_cov": frozenset({"window", "min_periods", "ddof"}),
}
# 可能把合法输入放大/缩小至超出 float32 安全范围的非逐元素算子（其余仅继承子节点标记）。
_CHECK_RANGE_OPS = frozenset(
    {
        "power",
        "signed_power",
        "ts_cov",
        "ts_sum",
        "ts_sumif",
        "ts_delta",
        "ts_std",
        "ts_slope",
        "ts_skew",
        "ts_zscore",
        "cs_zscore",
        "cs_scale",
    }
)
_GPU_INTERNAL_OPS = frozenset(
    {"gpu_valid", "gpu_cs_rank_ones", "gpu_cs_valid_count", "gpu_cs_pct_rank"}
)
_FAILED = object()
_RESERVED_PANELS = 18
_DEFAULT_SCORE_FLUSH_FUSED = 4
_DEFAULT_SCORE_FLUSH_FALLBACK = 1
_UPLOAD_CHUNK = 4
_IND_LUT_MAX_CODE = 2_000_000

DEFAULT_GPU_MARGIN = 0.25
DEFAULT_TURNOVER_MARGIN = 0.05
DEFAULT_COVERAGE_MARGIN = 0.02
DEFAULT_CORR_MARGIN = 0.08
_CORR_BLOCK_ROWS = 128
_CORR_MASK_BYTES = 16 << 20
_CORR_BLOCK_MIN = 2048


@dataclass(frozen=True)
class SweepGpuConfig:
    """`ashare alpha sweep --gpu` 一级漏斗配置。"""

    margin: float = DEFAULT_GPU_MARGIN
    keep_top: int | None = None
    memory_limit: int | None = None

    def __post_init__(self):
        if (
            isinstance(self.margin, bool)
            or not isinstance(self.margin, (int, float))
            or not math.isfinite(self.margin)
            or self.margin < 0
        ):
            raise ValueError("gpu_margin 必须是非负有限数")
        if self.keep_top is not None and (
            isinstance(self.keep_top, bool)
            or not isinstance(self.keep_top, int)
            or self.keep_top < 1
        ):
            raise ValueError("gpu_top 必须是正整数")
        if self.memory_limit is not None and (
            isinstance(self.memory_limit, bool)
            or not isinstance(self.memory_limit, int)
            or self.memory_limit <= 0
        ):
            raise ValueError("memory_limit 必须是正整数字节数")


@dataclass(frozen=True, eq=False)
class _GpuNode:
    """仅用于 GPU 内部执行与窥孔优化的轻量节点，绝不修改外部 `Expr` 或摘要。"""

    op: str
    args: tuple[_GpuNode, ...]
    params: tuple[tuple[str, object], ...]
    digest: str


def _const_val(node):
    if node.op == "constant":
        return float(dict(node.params)["value"])
    return None


def _match_ones(node):
    """匹配 `x * 0 + 1`（含交换顺序），返回非恒定子表达式 `x` 或 None。"""
    if node.op != "add" or len(node.args) != 2:
        return None
    a, b = node.args
    if _const_val(b) == 1.0:
        mul = a
    elif _const_val(a) == 1.0:
        mul = b
    else:
        return None
    if mul.op != "multiply" or len(mul.args) != 2:
        return None
    m0, m1 = mul.args
    if _const_val(m1) == 0.0 and m0.op != "constant":
        return m0
    if _const_val(m0) == 0.0 and m1.op != "constant":
        return m1
    return None


class _Lowerer:
    """将 `Expr` 降低为 GPU 内部 DAG：消除冗余排序与变长卷积并保持全局公共子式共享。"""

    def __init__(self):
        self._intern = {}
        self._memo = {}
        self._next_id = 0

    def _make(self, op, args, params):
        key = (op, tuple(a.digest for a in args), params)
        node = self._intern.get(key)
        if node is None:
            self._next_id += 1
            node = _GpuNode(op, args, params, f"g{self._next_id}")
            self._intern[key] = node
        return node

    def _const(self, value: float):
        return self._make("constant", (), (("value", float(value)),))

    def lower(self, expr):
        cached = self._memo.get(expr.digest)
        if cached is not None:
            return cached
        # 显式栈后序遍历，支持任意深度表达式且不触发递归限制
        stack = [(expr, False)]
        while stack:
            cur, ready = stack.pop()
            if cur.digest in self._memo:
                continue
            if not ready:
                stack.append((cur, True))
                for child in reversed(cur.args):
                    if child.digest not in self._memo:
                        stack.append((child, False))
                continue
            args = tuple(self._memo[a.digest] for a in cur.args)
            self._memo[cur.digest] = self._rewrite(cur.op, args, cur.params)
        return self._memo[expr.digest]

    def _rewrite(self, op, args, params):
        # 1. ops.valid(x) = not_(is_nan(x)) -> 单遍 isfinite
        if op == "not_" and len(args) == 1 and args[0].op == "is_nan":
            x = args[0].args[0]
            if x.op != "constant":
                return self._make("gpu_valid", (x,), ())

        # 2. cs_rank(x * 0 + 1, normalize=False) -> (row_finite_count + 1) / 2
        if (
            op == "cs_rank"
            and len(args) == 1
            and not dict(params).get("normalize", False)
        ):
            x = _match_ones(args[0])
            if x is not None:
                return self._make("gpu_cs_rank_ones", (x,), ())

        # 3. ops.cs_valid_count(x) = 2 * cs_rank(x * 0 + 1) - 1 -> row_finite_count
        if op == "subtract" and len(args) == 2 and _const_val(args[1]) == 1.0:
            lhs = args[0]
            if lhs.op == "multiply" and len(lhs.args) == 2:
                m0, m1 = lhs.args
                cand = (
                    m1
                    if _const_val(m0) == 2.0
                    else (m0 if _const_val(m1) == 2.0 else None)
                )
                if cand is not None and cand.op == "gpu_cs_rank_ones":
                    return self._make("gpu_cs_valid_count", (cand.args[0],), ())

        # 4. ops.cs_pct_rank(x) = cs_rank(x) / cs_valid_count(x) -> 单遍百分位排名
        if op == "divide" and len(args) == 2:
            num, den = args
            if (
                num.op == "cs_rank"
                and not dict(num.params).get("normalize", False)
                and den.op == "gpu_cs_valid_count"
                and num.args[0].digest == den.args[0].digest
            ):
                return self._make("gpu_cs_pct_rank", (num.args[0],), ())

            # 5. ops.ts_pct_rank(x, w, w) = ts_rank(x, w, mp=w) / ts_sum(valid(x), w, mp=1)
            # 满窗 ts_rank 有限当且仅当窗口内 w 个值全有限，此时分母恒精确等于 float(w)。
            if num.op == "ts_rank" and den.op == "ts_sum":
                num_p = dict(num.params)
                den_p = dict(den.params)
                w = num_p.get("window")
                if (
                    w is not None
                    and num_p.get("min_periods", w) == w
                    and den_p.get("window") == w
                    and den_p.get("min_periods", w) == 1
                    and len(den.args) == 1
                    and den.args[0].op == "gpu_valid"
                    and num.args[0].digest == den.args[0].args[0].digest
                ):
                    if w == 1:
                        return num
                    return self._make("divide", (num, self._const(float(w))), ())

        return self._make(op, args, params)


def _sweep_supported_node(op, params):
    if supported_node(op, params):
        return True
    allowed = _EXTRA_SUPPORTED.get(op)
    if allowed is None or not set(params) <= allowed:
        return False
    if op == "ts_sum" and "window" in params:
        mp = params.get("min_periods", params["window"])
        return isinstance(mp, int) and 1 <= mp <= params["window"]
    if op.startswith("ts_") and "window" in params:
        if params.get("min_periods", params["window"]) != params["window"]:
            return False
    if op == "ts_cov" and int(params.get("ddof", 1)) != 1:
        return False
    return True


def _row_decay_denom(first, length, decay):
    """与 groupbt / panelbt 同口径的逐行线性衰减分母（含窗口前日数截断）。"""
    rows = first + np.arange(length, dtype=np.float64)
    kk = np.minimum(decay - 1, rows)
    den = (kk + 1.0) * decay - kk * (kk + 1.0) / 2.0
    return den.astype(np.float32)[:, None]


def _const_range_bad(value: float) -> bool:
    """在 Python float64 精度下先检常量是否超出 float32 安全范围，避免降精后变 inf/0 漏检。"""
    return math.isfinite(value) and (
        abs(value) > RANGE_HIGH or 0.0 < abs(value) < RANGE_LOW
    )


def _host_range_bad(arr) -> bool:
    """在 float64/int64/uint64 降精度至 float32 前分块检查安全范围（L2 驻留，零整板临时数组）。"""
    a = np.asarray(arr)
    if a.size == 0 or a.dtype == np.bool_ or a.dtype.kind not in "fiu":
        return False
    if a.dtype.kind == "f":
        if a.itemsize <= 4:
            return False  # float16/float32 不会在转 float32 时丢失范围，交给 GPU range_flag
        if a.ndim == 0:
            v = float(a)
            return math.isfinite(v) and (
                abs(v) > RANGE_HIGH or 0.0 < abs(v) < RANGE_LOW
            )
        step = 32 if a.ndim >= 2 else 524_288
        for r0 in range(0, a.shape[0], step):
            blk = a[r0 : r0 + step]
            fin = np.isfinite(blk)
            if not fin.any():
                continue
            ab = np.abs(blk)
            if bool(
                (fin & ((ab > RANGE_HIGH) | ((ab > 0.0) & (ab < RANGE_LOW)))).any()
            ):
                return True
        return False
    # bool / int8..int32 / uint8..uint32 绝对值 <= 4.3e9 << RANGE_HIGH 且非零 >= 1 >> RANGE_LOW
    if a.itemsize < 8:
        return False
    hi = int(RANGE_HIGH)
    if a.ndim == 0:
        v = int(a)
        return v > hi or v < -hi
    step = 32 if a.ndim >= 2 else 524_288
    is_unsigned = a.dtype.kind == "u"
    for r0 in range(0, a.shape[0], step):
        blk = a[r0 : r0 + step]
        if is_unsigned:
            if int(blk.max()) > hi:
                return True
        elif int(blk.max()) > hi or int(blk.min()) < -hi:
            return True
    return False


def _fast_forward_exec_checked(cut, trade_at, first):
    """仅在执行窗口 `[first+1 : n_rows]` 上前填复权价并算日收益，返回 `(r_exec_f32, overflow)`。"""
    n_rows = int(cut.shape[0])
    t_exec = n_rows - (first + 1)
    n_cols = int(cut.shape[1])
    if t_exec <= 1:
        return np.empty((0, n_cols), dtype=np.float32), False
    raw_p = np.asarray(cut[trade_at])
    raw_adj = np.asarray(cut["adj_factor"])
    px = np.multiply(
        raw_p[first + 1 : n_rows], raw_adj[first + 1 : n_rows], dtype=np.float64
    )
    px[~(np.isfinite(px) & (px > 0))] = np.nan
    # 执行首日缺失的列向左分块回溯上一个有效复权价（严格等价于全历史 ts_ffill）
    missing = np.flatnonzero(np.isnan(px[0]))
    row_end = first + 1
    while missing.size > 0 and row_end > 0:
        row_start = max(0, row_end - 256)
        blk = np.multiply(
            raw_p[row_start:row_end, missing],
            raw_adj[row_start:row_end, missing],
            dtype=np.float64,
        )
        valid = np.isfinite(blk) & (blk > 0)
        has = valid.any(axis=0)
        if has.any():
            hit_pos = np.flatnonzero(has)
            rev_idx = np.argmax(valid[::-1, hit_pos], axis=0)
            last_row = (blk.shape[0] - 1) - rev_idx
            px[0, missing[hit_pos]] = blk[last_row, hit_pos]
            missing = missing[~has]
        row_end = row_start
    filled = panelops.ts_ffill(np.ascontiguousarray(px))
    r64 = np.empty(filled[:-1].shape, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        np.divide(filled[1:], filled[:-1], out=r64)
    r64 -= 1.0
    r_fin = np.isfinite(r64)
    r_overflow = bool((r_fin & ((r64 > RANGE_HIGH) | (r64 < -RANGE_HIGH))).any())
    r64[~r_fin] = 0.0
    return r64.astype(np.float32), r_overflow


def _fast_forward_exec(cut, trade_at, first):
    """仅在执行窗口 `[first+1 : n_rows]` 上前填复权价并算日收益，与 groupbt 逐位一致。"""
    return _fast_forward_exec_checked(cut, trade_at, first)[0]


def _fast_industry_codes(ind_raw, *, compact: bool = False):
    """将原始行业编码映射为 `[-1, G-1]` 的连续组号；`compact=True` 时直接产出 int8/int16/int32。"""
    arr = np.asarray(ind_raw)
    if arr.size == 0:
        return None, 0
    if arr.dtype.kind == "f":
        pos = np.isfinite(arr) & (arr > 0)
        if not pos.any():
            return None, 0
        vals = arr[pos].astype(np.int64)
        known = np.unique(vals)
        n_groups = int(known.size)
        dt = _codes_dtype(n_groups) if compact else np.int32
        out = np.full(arr.shape, -1, dtype=dt)
        out[pos] = np.searchsorted(known, vals).astype(dt)
        return out, n_groups
    if arr.dtype.kind == "u":
        max_code = int(arr.max())
        if max_code == 0:
            return None, 0
        if max_code <= _IND_LUT_MAX_CODE:
            idx = arr.astype(np.intp, copy=False) if arr.dtype == np.uint64 else arr
            present = np.zeros(max_code + 1, dtype=bool)
            present[idx] = True
            present[0] = False
            known = np.flatnonzero(present)
            if known.size == 0:
                return None, 0
            n_groups = int(known.size)
            dt = _codes_dtype(n_groups) if compact else np.int32
            lut = np.full(max_code + 1, -1, dtype=dt)
            lut[known] = np.arange(n_groups, dtype=dt)
            return np.ascontiguousarray(lut[idx]), n_groups
        pos = arr > 0
        known = np.unique(arr[pos])
        n_groups = int(known.size)
        dt = _codes_dtype(n_groups) if compact else np.int32
        codes = np.where(pos, np.searchsorted(known, arr), -1).astype(dt)
        return codes, n_groups

    pos = arr > 0
    if not pos.any():
        return None, 0
    pos_vals = arr[pos]
    max_code = int(pos_vals.max())
    if max_code <= _IND_LUT_MAX_CODE:
        present = np.zeros(max_code + 1, dtype=bool)
        present[pos_vals.astype(np.intp, copy=False)] = True
        known = np.flatnonzero(present)
        n_groups = int(known.size)
        dt = _codes_dtype(n_groups) if compact else np.int32
        lut = np.full(max_code + 1, -1, dtype=dt)
        lut[known] = np.arange(n_groups, dtype=dt)
        safe = np.where(pos, arr, 0).astype(np.intp, copy=False)
        return np.ascontiguousarray(lut[safe]), n_groups
    known = np.unique(pos_vals)
    n_groups = int(known.size)
    dt = _codes_dtype(n_groups) if compact else np.int32
    codes = np.where(pos, np.searchsorted(known, arr), -1).astype(dt)
    return codes, n_groups


def _fast_universe_masks(cut, first, all_pool_specs):
    """仅在 `[first:]` 上构造股票池掩码并复用成分列，与 `groupbt.universe_mask` 逐位一致。"""
    dates_is = np.asarray(cut.dates)[first:]
    listed = np.asarray(cut["is_listed"][first:], dtype=bool)
    member_cache = {}

    def get_member(field_name):
        item = member_cache.get(field_name)
        if item is None:
            arr = np.asarray(cut[field_name][first:], dtype=bool)
            item = (arr, arr.any(axis=1))
            member_cache[field_name] = item
        return item

    masks = {}
    for name, pool_start in all_pool_specs:
        if name not in groupbt_api.UNIVERSES:
            mask = groupbt_api.universe_mask(cut, name, pool_start)[first:]
        else:
            if name == "ALL":
                mask = listed.copy()
            else:
                parts = [get_member(f) for f in groupbt_api.UNIVERSES[name]]
                union = np.logical_or.reduce([p[0] for p in parts])
                covered = np.logical_and.reduce([p[1] for p in parts])
                mask = union & listed & covered[:, None]
            eff_start = (
                max(pool_start or "", groupbt_api.TOP1800_START)
                if name == "TOP1800"
                else pool_start
            )
            if eff_start:
                mask[dates_is < eff_start] = False
        masks[(name, pool_start)] = mask
    return masks


def _codes_dtype(n_groups: int):
    if n_groups <= 127:
        return np.int8
    if n_groups <= 32767:
        return np.int16
    return np.int32


def _try_load_kernel_suite(backend):
    """按弱引用缓存构建 `sweep_kernels.SweepKernelSuite`，无全局强引用泄漏。"""
    try:
        cached = _SUITE_CACHE.get(backend)
        if cached is not None:
            return cached
    except TypeError:
        cached = None
    try:
        from .sweep_kernels import SweepKernelSuite
    except ImportError:
        return None
    try:
        suite = SweepKernelSuite(backend)
    except GpuUnavailable:
        raise
    except Exception:  # noqa: BLE001
        return None
    try:
        _SUITE_CACHE[backend] = suite
    except TypeError:
        pass
    return suite


class _MarketState:
    """IS 窗口上只构建一次的 GPU 中性化、股票池与前向收益状态。"""

    def __init__(
        self,
        backend,
        cut,
        first,
        universes,
        neutralizations,
        *,
        trade_at="open",
        sub_universes=True,
        suite=None,
    ):
        mx = backend.mx
        s = backend.stream
        self.backend = backend
        self.mx = mx
        self.stream = s
        self.suite = _try_load_kernel_suite(backend) if suite is None else suite
        n_rows = int(cut.shape[0])
        self.first = int(first)
        if not 0 <= self.first <= n_rows:
            raise ValueError(f"first 超出面板行数范围：{self.first} vs {n_rows}")
        self.t_is = n_rows - self.first
        self.t_live = self.t_is - 2
        self.n_cols = int(cut.shape[1])

        # 预先汇总股票池规格
        self.pools = {}
        self.pool_pairs = {}
        self.sub_names = {}
        self.pool_start_for = {}
        all_pool_specs = set()
        first_date = str(cut.dates[first])
        for u in universes:
            pool_start = (
                max(first_date, groupbt_api.TOP1800_START)
                if u == "TOP1800"
                else first_date
            )
            self.pool_start_for[u] = pool_start
            subs = groupbt_api.NESTED[u] if sub_universes else ()
            self.sub_names[u] = subs
            for name in (u, *subs):
                all_pool_specs.add((name, pool_start))

        need_ind = any(n in ("industry", "cap+industry") for n in neutralizations)
        need_cap_ind = "cap+industry" in neutralizations
        need_cap_dec = "cap" in neutralizations
        use_metal_u32 = (
            (hasattr(backend, "upload_panel") or self.suite is not None)
            and backend.platform == "metal"
            and sys.byteorder == "little"
        )
        has_be_upload = hasattr(backend, "upload_panel")

        # 大面板时把 4 个独立的 CPU 预处理阶段并发到 4 线程（均释放 GIL）
        def _prep_ind():
            ind_raw = np.asarray(cut["industry"][first:])
            return _fast_industry_codes(ind_raw, compact=(self.suite is not None))

        def _prep_mv_ci():
            mv_raw = np.asarray(cut["total_market_cap"][first:])
            if use_metal_u32 and mv_raw.dtype == np.float64:
                c64 = np.ascontiguousarray(mv_raw)
                if has_be_upload:
                    return ("be_f64", c64, c64.shape)
                return ("u32", mx.array(c64.view(np.uint32).reshape(-1)), c64.shape)
            with np.errstate(over="ignore"):
                mv_f32 = np.ascontiguousarray(mv_raw, dtype=np.float32)
            return ("f32", mx.array(mv_f32), mv_f32.shape)

        def _prep_cap_buckets():
            mv = np.asarray(cut["total_market_cap"][first:], dtype=np.float64)
            with np.errstate(invalid="ignore", divide="ignore"):
                lc = np.where(mv > 0, np.log(mv), np.nan)
            return cap_buckets(lc, 10)

        use_threads = (self.t_is * self.n_cols) >= 200_000
        ind_res = None
        mv_ci_res = None
        cap_bkt_res = None
        if use_threads:
            with ThreadPoolExecutor(max_workers=4) as pool:
                f_exec = pool.submit(
                    _fast_forward_exec_checked, cut, trade_at, self.first
                )
                f_masks = pool.submit(_fast_universe_masks, cut, first, all_pool_specs)
                f_ind = pool.submit(_prep_ind) if need_ind else None
                f_mv = pool.submit(_prep_mv_ci) if need_cap_ind else None
                f_cap = pool.submit(_prep_cap_buckets) if need_cap_dec else None
                r_exec_clean, self.r_exec_overflow = f_exec.result()
                pool_masks = f_masks.result()
                if f_ind is not None:
                    ind_res = f_ind.result()
                if f_mv is not None:
                    mv_ci_res = f_mv.result()
                if f_cap is not None:
                    cap_bkt_res = f_cap.result()
        else:
            r_exec_clean, self.r_exec_overflow = _fast_forward_exec_checked(
                cut, trade_at, self.first
            )
            pool_masks = _fast_universe_masks(cut, first, all_pool_specs)
            if need_ind:
                ind_res = _prep_ind()
            if need_cap_ind:
                mv_ci_res = _prep_mv_ci()
            if need_cap_dec:
                cap_bkt_res = _prep_cap_buckets()

        # 中性化预计算（全市场截面，仅取 [first:]）
        self.ind_state = None
        self.cap_state = None
        self.logcap = None
        self.logcap_anchor = None
        to_eval = []
        if need_ind:
            codes, n_groups = ind_res
            if n_groups > 0 and codes is not None:
                self.ind_state = self._group_state(codes, n_groups, to_eval)
            else:
                self.ind_state = ("empty", None, 0)

        if need_cap_ind:
            kind, mv_arr, mv_shape = mv_ci_res
            if kind == "be_f64":
                mv_g, _ = backend.upload_panel(mv_arr)
            elif kind == "u32":
                mv_g, _ = self.suite.f64_upload_clean(mv_arr, mv_shape)
            else:
                mv_g = mv_arr
            ok = mx.isfinite(mv_g, stream=s) & (mv_g > 0.0)
            self.logcap = mx.where(
                ok,
                mx.log(mx.where(ok, mv_g, 1.0, stream=s), stream=s),
                np.nan,
                stream=s,
            )
            # 预计算 (T_is,) 行锚点（~8.7 KB），供超融合内核做单趟偏移 OLS，零额外扫全市场
            lc_cnt = mx.sum(ok, axis=1, stream=s).astype(mx.float32)
            lc_sum = mx.sum(mx.where(ok, self.logcap, 0.0, stream=s), axis=1, stream=s)
            self.logcap_anchor = mx.where(
                lc_cnt > 0.0,
                lc_sum / mx.maximum(lc_cnt, 1.0, stream=s),
                np.nan,
                stream=s,
            )
            to_eval.extend((self.logcap, self.logcap_anchor))
        if need_cap_dec:
            self.cap_state = self._group_state(cap_bkt_res, 10, to_eval)

        # 股票池与嵌套子池：若子池活跃列为主池真子集，将子池列排在主池前缀，
        # 使超融合内核单次产出主/子两池权重，且子池回测零拷贝复用主池 r_exec！
        r_exec_gpu = (
            mx.array(np.ascontiguousarray(r_exec_clean))
            if r_exec_clean.shape[0] > 0 and all_pool_specs
            else None
        )
        prefix_sub_for = {}  # main_key -> (sub_key, sub_cols, main_cols)
        shared_r_keys = {}  # sub_key -> main_key
        for u in universes:
            ps = self.pool_start_for[u]
            subs = self.sub_names[u]
            if len(subs) == 1:
                main_key = (u, ps)
                sub_key = (subs[0], ps)
                if main_key not in prefix_sub_for and sub_key != main_key:
                    m_main = pool_masks[main_key]
                    m_sub = pool_masks[sub_key]
                    main_act = m_main.any(axis=0)
                    sub_act = m_sub.any(axis=0)
                    if not bool((sub_act & ~main_act).any()):
                        sub_cols = np.flatnonzero(sub_act).astype(np.int32)
                        rest_cols = np.flatnonzero(main_act & ~sub_act).astype(np.int32)
                        main_cols = np.concatenate([sub_cols, rest_cols])
                        prefix_sub_for[main_key] = (sub_key, sub_cols, main_cols)
                        if sub_key not in shared_r_keys:
                            shared_r_keys[sub_key] = main_key

        # 先构建所有非共享 r_exec 的主池，再构建前缀对齐子池（零拷贝共享 r_exec）
        ordered_keys = [k for k in pool_masks if k not in shared_r_keys] + [
            k for k in pool_masks if k in shared_r_keys
        ]
        for key in ordered_keys:
            mask_full = pool_masks[key]
            if key in prefix_sub_for:
                active_cols = prefix_sub_for[key][2]
            else:
                active_cols = np.flatnonzero(mask_full.any(axis=0)).astype(np.int32)
            cols_g = mx.array(active_cols)
            r_prefix = False
            if active_cols.size > 0:
                mask_c = np.ascontiguousarray(mask_full[:, active_cols], dtype=bool)
                mask_g = mx.array(mask_c, dtype=mx.bool_)
                parent_key = shared_r_keys.get(key)
                if (
                    parent_key is not None
                    and parent_key in self.pools
                    and self.pools[parent_key]["n_active"] >= int(active_cols.size)
                ):
                    r_g = self.pools[parent_key]["r_exec"]
                    r_prefix = True
                elif r_exec_gpu is not None:
                    r_g = mx.take(r_exec_gpu, cols_g, axis=1, stream=s)
                else:
                    r_g = mx.zeros(
                        (0, int(active_cols.size)), dtype=mx.float32, stream=s
                    )
            else:
                mask_c = np.empty((self.t_is, 0), dtype=bool)
                mask_g = mx.zeros((self.t_is, 0), dtype=mx.bool_, stream=s)
                r_g = mx.zeros((max(0, self.t_live), 0), dtype=mx.float32, stream=s)
            last_m = np.ascontiguousarray(mask_full[-1], dtype=bool)
            last_g = mx.array(last_m, dtype=mx.bool_)
            # 单池 uint8 位掩码（bit 0 = 本池）供无子池或独立子池超融合使用
            bits_self = (
                mx.array(np.ascontiguousarray(mask_c, dtype=np.uint8))
                if active_cols.size > 0
                else mx.zeros((self.t_is, 0), dtype=mx.uint8, stream=s)
            )
            self.pools[key] = {
                "cols": cols_g,
                "n_active": int(active_cols.size),
                "mask": mask_g,
                "mask_np": mask_c,
                "bits_self": bits_self,
                "r_exec": r_g,
                "r_prefix": r_prefix,
                "last_mask": last_g,
                "last_count": int(last_m.sum()),
            }
            to_eval.extend((cols_g, mask_g, bits_self, last_g))
            if not r_prefix:
                to_eval.append(r_g)

        # 为每个主宇宙预构造 (main_key, prefix_sub_key, pool_bits_g, m_sub, extra_sub_keys)
        for u in universes:
            ps = self.pool_start_for[u]
            main_key = (u, ps)
            subs = self.sub_names[u]
            p_main = self.pools[main_key]
            pref = prefix_sub_for.get(main_key)
            if pref is not None:
                sub_key, sub_cols, _main_cols = pref
                m1 = int(sub_cols.size)
                m0 = p_main["n_active"]
                if m0 > 0:
                    bits = p_main["mask_np"].astype(np.uint8, copy=True)
                    if m1 > 0:
                        bits[:, :m1] |= (
                            self.pools[sub_key]["mask_np"].astype(np.uint8) << 1
                        )
                    pbits_g = mx.array(np.ascontiguousarray(bits))
                else:
                    pbits_g = p_main["bits_self"]
                to_eval.append(pbits_g)
                self.pool_pairs[u] = (main_key, sub_key, pbits_g, m1, ())
            else:
                extra = tuple((sub, ps) for sub in subs)
                self.pool_pairs[u] = (main_key, None, p_main["bits_self"], 0, extra)

        # 释放临时 CPU mask 拷贝
        for pinfo in self.pools.values():
            pinfo.pop("mask_np", None)

        self._decay_cache = {}
        self._rebal_idx_cache = {}

        # 强制同步上传，计入独立初始化时间；随后立即释放全市场 r_exec 临时缓冲
        backend.evaluate(*to_eval)
        del r_exec_gpu

    def _upload_f32_clean(self, array):
        mx, s = self.mx, self.stream
        arr = mx.array(np.ascontiguousarray(array, dtype=np.float32))
        return mx.where(mx.isfinite(arr, stream=s), arr, np.nan, stream=s)

    def _group_state(self, codes, n_groups, to_eval):
        if self.suite is not None:
            compact = np.ascontiguousarray(codes, dtype=_codes_dtype(n_groups))
            codes_g = self.mx.array(compact)
            to_eval.append(codes_g)
            return ("codes", codes_g, int(n_groups))
        flat_g, valid_g, ng = self._group_index(codes, n_groups)
        to_eval.extend((flat_g, valid_g))
        return ("flat", flat_g, valid_g, ng)

    def _group_index(self, codes, n_groups):
        mx = self.mx
        t, n = codes.shape
        valid = codes >= 0
        row_off = np.arange(t, dtype=np.int32)[:, None] * n_groups
        flat = np.where(valid, row_off + codes.astype(np.int32), t * n_groups).reshape(
            -1
        )
        return (
            mx.array(np.ascontiguousarray(flat)),
            mx.array(np.ascontiguousarray(valid), dtype=mx.bool_),
            int(n_groups),
        )

    def group_demean(self, x, state):
        mx, s = self.mx, self.stream
        if state is None or state[0] == "empty":
            return mx.full(x.shape, np.nan, dtype=mx.float32, stream=s)
        if state[0] == "codes":
            _, codes_g, n_groups = state
            return self.suite.group_demean(x, codes_g, n_groups)
        _, flat_idx, valid_g, n_groups = state
        if n_groups == 0 or flat_idx is None:
            return mx.full(x.shape, np.nan, dtype=mx.float32, stream=s)
        t, n = x.shape
        v = mx.isfinite(x, stream=s) & valid_g
        xv = mx.where(v, x, 0.0, stream=s).reshape(-1)
        cv = v.astype(mx.float32, stream=s).reshape(-1)
        size = t * n_groups + 1
        sums = mx.zeros((size,), dtype=mx.float32, stream=s).at[flat_idx].add(xv)
        cnts = mx.zeros((size,), dtype=mx.float32, stream=s).at[flat_idx].add(cv)
        means = sums[:-1] / mx.maximum(cnts[:-1], 1.0, stream=s)
        means_pad = mx.concatenate(
            [means, mx.zeros((1,), dtype=mx.float32, stream=s)], axis=0, stream=s
        )
        gmean = means_pad[flat_idx].reshape(t, n)
        return mx.where(v, x - gmean, np.nan, stream=s)

    def vector_neut(self, x, y):
        if self.suite is not None:
            return self.suite.vector_neut(x, y)
        mx, s = self.mx, self.stream
        valid = mx.isfinite(x, stream=s) & mx.isfinite(y, stream=s)
        cnt = mx.sum(valid, axis=1, keepdims=True, stream=s).astype(mx.float32)
        ok = cnt >= 2.0
        safe_cnt = mx.maximum(cnt, 1.0, stream=s)
        xv = mx.where(valid, x, 0.0, stream=s)
        yv = mx.where(valid, y, 0.0, stream=s)
        mx_ = mx.sum(xv, axis=1, keepdims=True, stream=s) / safe_cnt
        my = mx.sum(yv, axis=1, keepdims=True, stream=s) / safe_cnt
        cx = mx.where(valid, x - mx_, 0.0, stream=s)
        cy = mx.where(valid, y - my, 0.0, stream=s)
        den = mx.sum(cy * cy, axis=1, keepdims=True, stream=s)
        num = mx.sum(cx * cy, axis=1, keepdims=True, stream=s)
        beta = mx.where(
            den != 0.0, num / mx.where(den != 0.0, den, 1.0, stream=s), 0.0, stream=s
        )
        r = cx - beta * cy
        r = mx.where(valid & ok & mx.isfinite(r, stream=s), r, np.nan, stream=s)
        return r

    def neutralize_all(self, sig_is, neuts):
        """按需一次性产出全部中性化面板；`industry` 与 `cap+industry` 同时需要时融合单次启动。"""
        mx, s = self.mx, self.stream
        out = {}
        if "none" in neuts:
            out["none"] = sig_is
        want_ind = "industry" in neuts
        want_ci = "cap+industry" in neuts
        if want_ind or want_ci:
            st = self.ind_state
            if st is None or st[0] == "empty":
                nan_arr = mx.full(sig_is.shape, np.nan, dtype=mx.float32, stream=s)
                if want_ind:
                    out["industry"] = nan_arr
                if want_ci:
                    out["cap+industry"] = nan_arr
            elif self.suite is not None and st[0] == "codes":
                _, codes_g, n_groups = st
                if want_ind and want_ci:
                    ind_arr, ci_arr = self.suite.neut_ind_and_cap(
                        sig_is, codes_g, self.logcap, n_groups
                    )
                    out["industry"] = ind_arr
                    out["cap+industry"] = ci_arr
                elif want_ci:
                    out["cap+industry"] = self.suite.cap_ind_neut(
                        sig_is, codes_g, self.logcap, n_groups
                    )
                else:
                    out["industry"] = self.suite.group_demean(sig_is, codes_g, n_groups)
            else:
                ind_arr = self.group_demean(sig_is, st)
                if want_ind:
                    out["industry"] = ind_arr
                if want_ci:
                    out["cap+industry"] = self.vector_neut(ind_arr, self.logcap)
        if "cap" in neuts:
            out["cap"] = self.group_demean(sig_is, self.cap_state)
        return out

    def normalize_pool(self, x_full, pool_info):
        mx, s = self.mx, self.stream
        if pool_info["n_active"] == 0:
            return mx.full((self.t_is, 0), np.nan, dtype=mx.float32, stream=s)
        if self.suite is not None:
            return self.suite.normalize_pool(
                x_full, pool_info["cols"], pool_info["mask"]
            )
        x = mx.take(x_full, pool_info["cols"], axis=1, stream=s)
        valid = pool_info["mask"] & mx.isfinite(x, stream=s)
        cnt = mx.sum(valid, axis=1, keepdims=True, stream=s).astype(mx.float32)
        safe_cnt = mx.maximum(cnt, 1.0, stream=s)
        mean = (
            mx.sum(mx.where(valid, x, 0.0, stream=s), axis=1, keepdims=True, stream=s)
            / safe_cnt
        )
        d = mx.where(valid, x - mean, 0.0, stream=s)
        total = mx.sum(mx.abs(d, stream=s), axis=1, keepdims=True, stream=s)
        ok = (cnt >= 2.0) & (total > 0.0)
        safe_tot = mx.where(ok, total, 1.0, stream=s)
        return mx.where(valid & ok, d / safe_tot, np.nan, stream=s)

    def decay_weights(self, w_norm, decay):
        mx, s = self.mx, self.stream
        if decay <= 1 or w_norm.shape[1] == 0:
            return w_norm
        key = (decay, w_norm.shape[0])
        if key not in self._decay_cache:
            d_eff = min(decay, w_norm.shape[0])
            ker = mx.arange(
                decay - d_eff + 1, decay + 1, dtype=mx.float32, stream=s
            ).reshape(1, d_eff, 1)
            den = mx.array(_row_decay_denom(self.first, w_norm.shape[0], decay))
            mx.eval(ker, den)
            self._decay_cache[key] = (d_eff, ker, den)
        d_eff, ker, den = self._decay_cache[key]
        valid = mx.isfinite(w_norm, stream=s)
        w0 = mx.where(valid, w_norm, 0.0, stream=s)
        wt = mx.transpose(w0, stream=s)[:, :, None]
        if d_eff > 1:
            wp = mx.pad(wt, [(0, 0), (d_eff - 1, 0), (0, 0)])
        else:
            wp = wt
        num = mx.transpose(mx.conv1d(wp, ker, stream=s)[:, :, 0], stream=s)
        return mx.where(valid, num / den, np.nan, stream=s)

    def _rebalance_idx(self, rebalance):
        idx = self._rebal_idx_cache.get(rebalance)
        if idx is None:
            mx, s = self.mx, self.stream
            idx = (
                mx.arange(self.t_live, dtype=mx.int32, stream=s) // rebalance
            ) * rebalance
            mx.eval(idx)
            self._rebal_idx_cache[rebalance] = idx
        return idx

    def simulate_pool(self, w_dec, pool_info, rebalance):
        """在活跃列上计算无交易限制理想权重的日盈亏、日换手与有效起始掩码。"""
        mx, s = self.mx, self.stream
        if self.t_live <= 0 or pool_info["n_active"] == 0:
            empty = mx.zeros((max(0, self.t_live),), dtype=mx.float32, stream=s)
            return (
                empty,
                empty,
                mx.zeros((max(0, self.t_live),), dtype=mx.bool_, stream=s),
            )
        w_live = mx.where(mx.isfinite(w_dec[:-2], stream=s), w_dec[:-2], 0.0, stream=s)
        if rebalance > 1:
            w_hold = mx.take(w_live, self._rebalance_idx(rebalance), axis=0, stream=s)
        else:
            w_hold = w_live
        active = mx.any(w_hold != 0.0, axis=1, stream=s)
        r_use = (
            pool_info["r_exec"][:, : pool_info["n_active"]]
            if pool_info.get("r_prefix")
            else pool_info["r_exec"]
        )
        pnl = mx.sum(w_hold * r_use, axis=1, stream=s)
        zero_row = mx.zeros((1, pool_info["n_active"]), dtype=mx.float32, stream=s)
        w_prev = mx.concatenate([zero_row, w_hold[:-1]], axis=0, stream=s)
        to = mx.sum(mx.abs(w_hold - w_prev, stream=s), axis=1, stream=s)
        return pnl, to, active

    def simulate_pool_batch(self, w_norm, pool_info, configs):
        """一次性完成多组 `(decay, rebalance)` 的权重回测，返回 `(C, T_live)` 三元组。"""
        mx, s = self.mx, self.stream
        nc = len(configs)
        t_live = max(0, self.t_live)
        if nc == 0 or t_live == 0 or pool_info["n_active"] == 0:
            z = mx.zeros((nc, t_live), dtype=mx.float32, stream=s)
            zf = mx.zeros((nc, t_live), dtype=mx.bool_, stream=s)
            return z, z, zf
        if self.suite is not None:
            return self.suite.weight_backtest(
                w_norm,
                pool_info["r_exec"],
                configs,
                first=self.first,
                allow_r_prefix=bool(pool_info.get("r_prefix", False)),
            )
        decayed = {}
        pnls, tos, acts = [], [], []
        for decay, rebalance in configs:
            if decay not in decayed:
                decayed[decay] = self.decay_weights(w_norm, decay)
            p, t_, a = self.simulate_pool(decayed[decay], pool_info, rebalance)
            pnls.append(p)
            tos.append(t_)
            acts.append(a)
        return (
            mx.stack(pnls, axis=0, stream=s),
            mx.stack(tos, axis=0, stream=s),
            mx.stack(acts, axis=0, stream=s),
        )


class SweepScreener:
    """面向 `ashare alpha sweep --gpu` 的 GPU 批量求值与理想权重粗筛器。"""

    def __init__(
        self,
        cut,
        first,
        universes,
        neutralizations,
        *,
        trade_at="open",
        sub_universes=True,
        eval_start=0,
        backend=None,
        memory_limit=None,
        profile=False,
    ):
        t0 = perf_counter()
        self.backend = backend or default_backend()
        self.mx = self.backend.mx
        self.stream = self.backend.stream
        self.suite = _try_load_kernel_suite(self.backend)
        self.cut = cut
        n_rows = int(cut.shape[0])
        self.first = int(first)
        self.eval_start = int(eval_start)
        if not (0 <= self.eval_start <= self.first <= n_rows):
            raise ValueError(
                f"eval_start/first 超出面板行数范围：{self.eval_start}, {self.first}, {n_rows}"
            )
        self.eval_rows = n_rows - self.eval_start
        self.is_offset = self.first - self.eval_start
        self.shape = (self.eval_rows, int(cut.shape[1]))
        self.memory_limit = memory_limit or self.backend.memory_budget()
        self.profile = bool(profile)
        self._fields = {}
        self._lowerer = _Lowerer()
        self.market = _MarketState(
            self.backend,
            cut,
            first,
            universes,
            neutralizations,
            trade_at=trade_at,
            sub_universes=sub_universes,
            suite=self.suite,
        )
        self.seconds = Counter(setup=perf_counter() - t0)
        self.counts = Counter()
        self.peak_memory = 0
        # 复用的静态 bool 标量（保留 mx.array 类型兼容外部剖析器，同时用身份比较零开销消除 GPU logical_or）
        self._false_flag = self.mx.array(False)
        self._true_flag = self.mx.array(True)
        self.backend.evaluate(self._false_flag, self._true_flag)

    @property
    def device(self):
        return self.backend.device

    @property
    def kernel_id(self):
        extra = (
            getattr(self.suite, "kernel_id", None) if self.suite is not None else None
        )
        return f"{self.backend.kernel_id}+{extra}" if extra else self.backend.kernel_id

    def _lower(self, expr):
        return self._lowerer.lower(expr)

    def _check_syntax(self, expr):
        """检查表达式算子与参数是否受支持，并收集所需字段名（不触发字段上传）。"""
        if expr.op == "constant":
            return "constant root", ()
        stack, seen, fields = [expr], set(), []
        while stack:
            node = stack.pop()
            if node.digest in seen:
                continue
            seen.add(node.digest)
            params = dict(node.params)
            if node.op == "field":
                if params.get("dtype") != "float64" or params.get("broadcast"):
                    return f"field {params.get('value')}: dtype/broadcast", ()
                fields.append(params["value"])
                continue
            if node.op == "constant":
                continue
            if not _sweep_supported_node(node.op, params):
                return f"op {node.op}", ()
            if all(a.op == "constant" for a in node.args):
                return f"op {node.op}: constant operands", ()
            if (
                node.op.startswith(("ts_", "cs_")) and node.args[0].op == "constant"
            ) or (
                node.op in ("ts_corr", "ts_cov", "ts_sumif")
                and node.args[1].op == "constant"
            ):
                return f"op {node.op}: constant operand", ()
            stack.extend(node.args)
        return None, tuple(dict.fromkeys(fields))

    def unsupported(self, expr):
        reason, fields = self._check_syntax(expr)
        if reason is not None:
            return reason
        self._preload_fields(fields)
        for name in fields:
            if self._fields.get(name) is _FAILED:
                return f"field {name}: unavailable"
        return None

    def _preload_fields(self, names):
        """分块并行上传缺失字段并一步完成非有限清洗与高精度 float32 安全范围检查。"""
        missing = [n for n in dict.fromkeys(names) if n not in self._fields]
        if not missing:
            return
        t0 = perf_counter()
        mx, s = self.mx, self.stream
        cut = self.cut
        expected_shape = cut.shape
        eval_start = self.eval_start
        use_metal_u32 = (
            self.suite is not None
            and self.backend.platform == "metal"
            and sys.byteorder == "little"
        )

        def _fetch_slice(name):
            try:
                raw = np.asarray(cut[name])
                if raw.shape != expected_shape or raw.dtype.kind not in "biuf":
                    return name, None
                return name, raw[eval_start:]
            except GpuUnavailable:
                raise
            except Exception:  # noqa: BLE001
                return name, None

        def _prep_host(item):
            name, sliced = item
            if sliced is None:
                return name, None, None, False
            try:
                if use_metal_u32 and sliced.dtype == np.float64:
                    c64 = np.ascontiguousarray(sliced)
                    return name, "u32", c64.view(np.uint32).reshape(-1), False
                if self.suite is not None and (
                    sliced.dtype == np.float32
                    or (sliced.dtype.kind in "biu" and sliced.itemsize < 8)
                ):
                    f32 = np.ascontiguousarray(sliced, dtype=np.float32)
                    return name, "f32_gpu", f32, False
                # int64/uint64 或 CUDA 路径：先 L2 分块检查原始高精度范围再安全降精度（抑制溢出告警）
                host_bad = _host_range_bad(sliced)
                with np.errstate(over="ignore"):
                    f32 = np.ascontiguousarray(sliced, dtype=np.float32)
                return name, "f32_host", f32, host_bad
            except GpuUnavailable:
                raise
            except Exception:  # noqa: BLE001
                return name, None, None, False

        def _stage_field(name, mode, host_arr, host_bad, staged, to_eval):
            if mode is None or host_arr is None:
                self._fields[name] = _FAILED
                return
            try:
                gpu_in = mx.array(host_arr)
                if mode == "u32":
                    arr, flag = self.suite.f64_upload_clean(gpu_in, self.shape)
                elif self.suite is not None:
                    arr, gflag = self.suite.f32_clean_range(gpu_in)
                    flag = self._true_flag if host_bad else gflag
                else:
                    arr = mx.where(
                        mx.isfinite(gpu_in, stream=s), gpu_in, np.nan, stream=s
                    )
                    flag = self._true_flag if host_bad else self.backend.range_flag(arr)
                staged.append((name, arr, flag))
                to_eval.append(arr)
                if flag is not self._true_flag and flag is not self._false_flag:
                    to_eval.append(flag)
                self.counts["fields"] += 1
            except GpuUnavailable:
                raise
            except Exception:  # noqa: BLE001
                self._fields[name] = _FAILED

        def _finalize_chunk(staged, to_eval):
            if not staged:
                return
            if to_eval:
                self.backend.evaluate(*to_eval)
            for name, arr, flag in staged:
                bad = (
                    True
                    if flag is self._true_flag
                    else (False if flag is self._false_flag else bool(flag.item()))
                )
                self._fields[name] = (
                    arr,
                    self._true_flag if bad else self._false_flag,
                )

        if hasattr(self.backend, "upload_panels"):
            valid_items = []
            for name in missing:
                _, sliced = _fetch_slice(name)
                if sliced is None:
                    self._fields[name] = _FAILED
                else:
                    valid_items.append((name, sliced))
            if valid_items:
                try:
                    uploaded = self.backend.upload_panels(
                        [arr for _, arr in valid_items]
                    )
                    for (name, _), (arr, flag) in zip(
                        valid_items, uploaded, strict=True
                    ):
                        bad = bool(flag.item())
                        self._fields[name] = (
                            arr,
                            self._true_flag if bad else self._false_flag,
                        )
                        self.counts["fields"] += 1
                except GpuUnavailable:
                    raise
                except Exception:  # noqa: BLE001
                    for name, sliced in valid_items:
                        try:
                            arr, flag = self.backend.upload_panel(sliced)
                            self.backend.evaluate(arr, flag)
                            bad = bool(flag.item())
                            self._fields[name] = (
                                arr,
                                self._true_flag if bad else self._false_flag,
                            )
                            self.counts["fields"] += 1
                        except GpuUnavailable:
                            raise
                        except Exception:  # noqa: BLE001
                            self._fields[name] = _FAILED
            self.seconds["upload"] += perf_counter() - t0
            return

        # Metal 统一内存走 2 字段小块主线程零锁竞争上传（复刻 2 份 u32 临时缓冲，实测最快）；
        # 非 Metal 或需 CPU 降精/范围检查的大面板路径用 4 线程并发做 NumPy 预处理，主线程再建 mx.array。
        big_panel = (self.shape[0] * self.shape[1]) >= 200_000
        if use_metal_u32 and big_panel and len(missing) >= 2:
            for i in range(0, len(missing), 2):
                staged, to_eval = [], []
                for name in missing[i : i + 2]:
                    _, mode, host_arr, host_bad = _prep_host(_fetch_slice(name))
                    _stage_field(name, mode, host_arr, host_bad, staged, to_eval)
                _finalize_chunk(staged, to_eval)
        elif (not use_metal_u32) and big_panel and len(missing) >= 2:
            workers = min(_UPLOAD_CHUNK, len(missing))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for i in range(0, len(missing), _UPLOAD_CHUNK):
                    chunk = [_fetch_slice(n) for n in missing[i : i + _UPLOAD_CHUNK]]
                    prepared = list(pool.map(_prep_host, chunk))
                    staged, to_eval = [], []
                    for name, mode, host_arr, host_bad in prepared:
                        _stage_field(name, mode, host_arr, host_bad, staged, to_eval)
                    _finalize_chunk(staged, to_eval)
        else:
            staged, to_eval = [], []
            for name in missing:
                _, mode, host_arr, host_bad = _prep_host(_fetch_slice(name))
                _stage_field(name, mode, host_arr, host_bad, staged, to_eval)
            _finalize_chunk(staged, to_eval)
        self.seconds["upload"] += perf_counter() - t0

    def _field(self, name):
        if name not in self._fields:
            self._preload_fields((name,))
        return self._fields[name]

    def _elem_spec(self):
        if self.suite is not None:
            return _SWEEP_ELEM, _SWEEP_ELEM_OPS, _SWEEP_ELEM_INPUTS, _SWEEP_ELEM_STACK
        return _ELEM, ELEM_OPS, ELEM_INPUTS, ELEM_STACK

    def _combine_flags(self, *flags):
        """合并静态安全/越界标记与惰性 GPU bool 标量，恒返回 `mx.array`（零多余 GPU logical_or）。"""
        arrs = []
        for f in flags:
            if f is None or f is False or f is self._false_flag:
                continue
            if f is True or f is self._true_flag:
                return self._true_flag
            arrs.append(f)
        if not arrs:
            return self._false_flag
        if len(arrs) == 1:
            return arrs[0]
        return self.backend.any_flag(arrs)

    def _plan(self, order, uses, want):
        elem_ops, _op_map, max_inputs, max_stack = self._elem_spec()
        consumer = {}
        for node in order:
            for a in node.args:
                consumer[a.digest] = node
        inline = set()
        for node in order:
            d = node.digest
            if (
                node.op in elem_ops
                and d not in want
                and uses[d] == 1
                and consumer.get(d) is not None
                and consumer[d].op in elem_ops
            ):
                inline.add(d)
        panels, depth = {}, {}
        for node in order:
            if node.op not in elem_ops:
                continue
            leaves = self._leaves(node, inline, panels)
            need = self._depth(node, inline, depth)
            if len(leaves) > max_inputs or need > max_stack:
                for a in node.args:
                    inline.discard(a.digest)
                leaves = self._leaves(node, inline, panels)
                need = self._depth(node, inline, depth)
            panels[node.digest] = leaves
            depth[node.digest] = need
        refs = {}
        for node in order:
            if node.digest in inline or node.op in ("field", "constant"):
                continue
            if node.op in elem_ops:
                refs[node.digest] = panels[node.digest]
            else:
                refs[node.digest] = list(
                    dict.fromkeys(a.digest for a in node.args if a.op != "constant")
                )
        return inline, refs

    @staticmethod
    def _depth(node, inline, depth):
        ds = [depth[a.digest] if a.digest in inline else 1 for a in node.args]
        return max(d + i for i, d in enumerate(ds))

    @staticmethod
    def _leaves(node, inline, panels):
        out = []
        for a in node.args:
            if a.op == "constant":
                continue
            out.extend(panels[a.digest] if a.digest in inline else [a.digest])
        return list(dict.fromkeys(out))

    def _program(self, node, inline, leaves, op_map=None):
        ops = op_map if op_map is not None else self._elem_spec()[1]
        prog, consts = [], []
        slot = {d: k for k, d in enumerate(leaves)}

        def emit(n):
            if n.op == "constant":
                consts.append(float(dict(n.params)["value"]))
                prog.append((ops["const"], len(consts) - 1))
            elif n is not node and n.digest not in inline:
                prog.append((ops["load"], slot[n.digest]))
            else:
                for a in n.args:
                    emit(a)
                prog.append((ops[n.op], 0))

        emit(node)
        return prog, consts

    def _clean(self, x):
        mx, s = self.mx, self.stream
        return mx.where(mx.isfinite(x, stream=s), x, np.nan, stream=s)

    def _as_gpu_arg(self, node, by):
        if node.op == "constant":
            return float(dict(node.params)["value"])
        return by[node.digest][0]

    def _cs_rank_gpu(self, x, *, normalize=False, pct=False):
        if hasattr(self.backend, "cs_rank"):
            return self.backend.cs_rank(x, normalize=normalize, pct=pct)
        if self.suite is not None:
            return self.suite.cs_rank(x, normalize=normalize, pct=pct)
        mx, s = self.mx, self.stream
        r = self.backend._rank_rows(x)
        if pct:
            cnt = mx.sum(mx.isfinite(x, stream=s), axis=-1, keepdims=True, stream=s)
            safe_cnt = mx.maximum(cnt.astype(mx.float32), 1.0, stream=s)
            return r / safe_cnt
        if normalize:
            cnt = mx.sum(mx.isfinite(x, stream=s), axis=-1, keepdims=True, stream=s)
            cnt = cnt.astype(mx.float32)
            r = mx.where(cnt == 1, 0.5, (r - 1) / (cnt - 1), stream=s)
            return mx.where(mx.isfinite(x, stream=s), r, np.nan, stream=s)
        return r

    def _compute_internal(self, op, args):
        mx, s = self.mx, self.stream
        x = args[0]
        if op == "gpu_valid":
            return mx.isfinite(x, stream=s).astype(mx.float32, stream=s)
        if op == "gpu_cs_rank_ones":
            v = mx.isfinite(x, stream=s)
            cnt = mx.sum(v, axis=-1, keepdims=True, stream=s).astype(mx.float32)
            return mx.where(v, (cnt + 1.0) * 0.5, np.nan, stream=s)
        if op == "gpu_cs_valid_count":
            v = mx.isfinite(x, stream=s)
            cnt = mx.sum(v, axis=-1, keepdims=True, stream=s).astype(mx.float32)
            return mx.where(v, cnt, np.nan, stream=s)
        if op == "gpu_cs_pct_rank":
            return self._cs_rank_gpu(x, pct=True)
        raise NotImplementedError(op)

    def _compute_extra(self, op, params, args):
        mx, s = self.mx, self.stream
        be = self.backend

        def is_fin(v):
            if isinstance(v, mx.array):
                return mx.isfinite(v, stream=s)
            return mx.array(math.isfinite(v), dtype=mx.bool_)

        def as_bool(v):
            if isinstance(v, mx.array):
                return v != 0.0
            return mx.array(v != 0.0, dtype=mx.bool_)

        if op == "sqrt":
            x = args[0]
            ok = mx.isfinite(x, stream=s) & (x >= 0.0)
            return self._clean(
                mx.where(
                    ok,
                    mx.sqrt(mx.maximum(x, 0.0, stream=s), stream=s),
                    np.nan,
                    stream=s,
                )
            )
        if op == "power":
            a, b = args
            both = is_fin(a) & is_fin(b)
            r = mx.power(a, b, stream=s)
            return self._clean(mx.where(both, r, np.nan, stream=s))
        if op == "signed_power":
            a, b = args
            both = is_fin(a) & is_fin(b)
            sgn = (
                mx.sign(a, stream=s)
                if isinstance(a, mx.array)
                else float(math.copysign(1.0, a) if a != 0 else 0.0)
            )
            mag = mx.abs(a, stream=s) if isinstance(a, mx.array) else abs(a)
            r = sgn * mx.power(mag, b, stream=s)
            return self._clean(mx.where(both, r, np.nan, stream=s))
        if op in _CMP_OPS:
            a, b = args
            both = is_fin(a) & is_fin(b)
            if op == "lt":
                c = a < b
            elif op == "le":
                c = a <= b
            elif op == "gt":
                c = a > b
            elif op == "ge":
                c = a >= b
            elif op == "eq":
                c = a == b
            else:
                c = a != b
            return mx.where(both, c.astype(mx.float32, stream=s), np.nan, stream=s)
        if op == "where":
            cond, a, b = args
            c_fin = is_fin(cond)
            c_true = as_bool(cond)
            chosen = mx.where(c_true, a, b, stream=s)
            return self._clean(mx.where(c_fin, chosen, np.nan, stream=s))
        if op == "is_nan":
            x = args[0]
            return (~mx.isfinite(x, stream=s)).astype(mx.float32, stream=s)
        if op == "not_":
            x = args[0]
            return mx.where(
                mx.isfinite(x, stream=s),
                (x == 0.0).astype(mx.float32, stream=s),
                np.nan,
                stream=s,
            )
        if op in ("and_", "or_"):
            a, b = args
            both = is_fin(a) & is_fin(b)
            ta = as_bool(a)
            tb = as_bool(b)
            res = (ta & tb) if op == "and_" else (ta | tb)
            return mx.where(both, res.astype(mx.float32, stream=s), np.nan, stream=s)
        if op == "fill_nan":
            x, fill = args
            return self._clean(mx.where(is_fin(x), x, fill, stream=s))
        if op == "ts_sum":
            x = args[0]
            w = int(params["window"])
            mp = int(params.get("min_periods", w))
            if self.suite is not None:
                return self.suite.ts_sum(x, w, mp)
            t_len = x.shape[0]
            if mp > t_len:
                return mx.full(self.shape, np.nan, dtype=mx.float32, stream=s)
            w_eff = min(w, t_len)
            valid = mx.isfinite(x, stream=s)
            x0 = mx.where(valid, x, 0.0, stream=s)
            v0 = valid.astype(mx.float32, stream=s)
            if w_eff == 1:
                s_win, c_win = x0, v0
            else:
                ker = mx.ones((1, w_eff, 1), dtype=mx.float32, stream=s)

                def _win_sum(arr):
                    at = mx.transpose(arr, stream=s)[:, :, None]
                    ap = mx.pad(at, [(0, 0), (w_eff - 1, 0), (0, 0)])
                    return mx.transpose(mx.conv1d(ap, ker, stream=s)[:, :, 0], stream=s)

                s_win = _win_sum(x0)
                c_win = _win_sum(v0)
            return self._clean(mx.where(c_win >= float(mp), s_win, np.nan, stream=s))
        if op == "cs_scale":
            # panelops.cs_scale 恒为 x / sum(|x|)（共享签名里的 scale 仅给 cs_winsor_mad 用）
            x = args[0]
            if self.suite is not None:
                return self.suite.cs_scale(x)
            valid = mx.isfinite(x, stream=s)
            denom = mx.sum(
                mx.where(valid, mx.abs(x, stream=s), 0.0, stream=s),
                axis=-1,
                keepdims=True,
                stream=s,
            )
            good_den = (denom > 0.0) & mx.isfinite(denom, stream=s)
            safe = mx.where(good_den, denom, 1.0, stream=s)
            return self._clean(mx.where(valid & good_den, x / safe, np.nan, stream=s))
        if op == "ts_count":
            cond = args[0]
            w = int(params["window"])
            if self.suite is not None:
                return self.suite.ts_count(cond, w, int(params.get("min_periods", w)))
            ind = mx.where(
                mx.isfinite(cond, stream=s),
                (cond != 0.0).astype(mx.float32, stream=s),
                np.nan,
                stream=s,
            )
            return be.compute(
                "ts_sum", {"window": w, "min_periods": w}, [ind], self.shape
            )
        if op == "ts_sumif":
            x, cond = args
            w = int(params["window"])
            if self.suite is not None:
                return self.suite.ts_sumif(
                    x, cond, w, int(params.get("min_periods", w))
                )
            both = mx.isfinite(x, stream=s) & mx.isfinite(cond, stream=s)
            masked = mx.where(
                both, mx.where(cond != 0.0, x, 0.0, stream=s), np.nan, stream=s
            )
            return be.compute(
                "ts_sum", {"window": w, "min_periods": w}, [masked], self.shape
            )
        if op == "ts_cov":
            x, y = args
            w = int(params["window"])
            ddof = int(params.get("ddof", 1))
            if self.suite is not None:
                return self.suite.ts_cov(x, y, w, ddof)
            corr = be.compute(
                "ts_corr", {"window": w, "min_periods": w}, [x, y], self.shape
            )
            sx = be.compute(
                "ts_std", {"window": w, "min_periods": w, "ddof": ddof}, [x], self.shape
            )
            sy = be.compute(
                "ts_std", {"window": w, "min_periods": w, "ddof": ddof}, [y], self.shape
            )
            flat = (
                mx.isfinite(sx, stream=s)
                & mx.isfinite(sy, stream=s)
                & ((sx == 0.0) | (sy == 0.0))
            )
            return self._clean(mx.where(flat, 0.0, corr * sx * sy, stream=s))
        raise NotImplementedError(op)

    def _compute_extra_with_flag(self, op, params, args):
        """执行扩展扫描算子并返回 `(value, extra_range_flag)`；在 `_clean()` 前捕获幂运算上/下溢。"""
        mx, s = self.mx, self.stream
        if op in ("power", "signed_power"):
            a, b = args
            both = (
                mx.isfinite(a, stream=s)
                if isinstance(a, mx.array)
                else mx.array(math.isfinite(a), dtype=mx.bool_)
            ) & (
                mx.isfinite(b, stream=s)
                if isinstance(b, mx.array)
                else mx.array(math.isfinite(b), dtype=mx.bool_)
            )
            if op == "power":
                r = mx.power(a, b, stream=s)
            else:
                sgn = (
                    mx.sign(a, stream=s)
                    if isinstance(a, mx.array)
                    else float(math.copysign(1.0, a) if a != 0 else 0.0)
                )
                mag = mx.abs(a, stream=s) if isinstance(a, mx.array) else abs(a)
                r = sgn * mx.power(mag, b, stream=s)
            a_zero = (
                (a == 0.0)
                if isinstance(a, mx.array)
                else mx.array(a == 0.0, dtype=mx.bool_)
            )
            b_neg = (
                (b < 0.0)
                if isinstance(b, mx.array)
                else mx.array(b < 0.0, dtype=mx.bool_)
            )
            ovf = both & mx.isinf(r, stream=s) & ~(a_zero & b_neg)
            udf = both & (~a_zero) & (r == 0.0)
            extra_flag = mx.any(ovf | udf, stream=s)
            val = self._clean(mx.where(both, r, np.nan, stream=s))
            return val, extra_flag
        return self._compute_extra(op, params, args), None

    def _compute_node(
        self, node, params, inline, leaves, args, *, slice_is: bool = False
    ):
        be = self.backend
        elem_ops, op_map, _max_in, _max_st = self._elem_spec()
        do_slice = slice_is and self.is_offset > 0
        target_shape = (self.market.t_is, self.shape[1]) if do_slice else self.shape
        if node.op in elem_ops:
            prog, consts = self._program(node, inline, leaves, op_map)
            const_bad = any(_const_range_bad(c) for c in consts)
            safe_consts = [0.0 if _const_range_bad(c) else c for c in consts]
            in_panels = [(a[0][self.is_offset :] if do_slice else a[0]) for a in args]
            in_flags = [a[1] for a in args]
            if self.suite is not None:
                need_chk = (not const_bad) and any(
                    op in _ELEM_RANGE_OPCODES for op, _ in prog
                )
                value, flag = self.suite.fuse_elem(
                    prog, in_panels, safe_consts, target_shape, check_range=need_chk
                )
                return value, self._combine_flags(
                    True if const_bad else flag, *in_flags
                )
            value, flag = be.fuse(prog, in_panels, safe_consts, target_shape)
            extra = (
                be.range_flag(value)
                if (
                    not const_bad and any(op in _CORE_ADD_SUB_OPCODES for op, _ in prog)
                )
                else None
            )
            return value, self._combine_flags(
                True if const_bad else flag, extra, *in_flags
            )
        by = {x: a for x, a in zip(leaves, args, strict=True)}
        call_args = [self._as_gpu_arg(a, by) for a in node.args]
        if do_slice:
            call_args = [
                (a[self.is_offset :] if isinstance(a, self.mx.array) else a)
                for a in call_args
            ]
        flags = [a[1] for a in args]
        for idx, arg in enumerate(call_args):
            if not isinstance(arg, self.mx.array):
                if _const_range_bad(arg):
                    flags.append(True)
                    call_args[idx] = 0.0
                else:
                    flags.append(None)
        if node.op in _GPU_INTERNAL_OPS:
            value = self._compute_internal(node.op, call_args)
            return value, self._combine_flags(*flags)
        if (
            node.op == "cs_rank"
            and not params.get("normalize", False)
            and _match_ones(node.args[0]) is not None
        ):
            # 即使直接对未降低的 Expr 求值，也跳过对全 1 面板的第二次 argsort
            value = self._compute_internal("gpu_cs_rank_ones", call_args)
            return value, self._combine_flags(*flags)
        if node.op == "cs_rank":
            value = self._cs_rank_gpu(
                call_args[0], normalize=bool(params.get("normalize", False))
            )
            return value, self._combine_flags(*flags)
        if supported_node(node.op, params):
            value = be.compute(node.op, params, call_args, target_shape)
        else:
            value, extra_flag = self._compute_extra_with_flag(
                node.op, params, call_args
            )
            if extra_flag is not None:
                flags.append(extra_flag)
        if node.op in _CHECK_RANGE_OPS:
            flags.append(be.range_flag(value))
        return value, self._combine_flags(*flags)

    def _queue_score(self, sig_val, rows_for_expr, *, already_is: bool = False):
        """为单条表达式构建惰性 GPU 评分图（不触发同步），返回 `(flag, cov_gpu, sim_batches)`。

        `sim_batches` 保持 6 元组 `(neut, pool_key, cfgs, pnls, tos, actives)` 与 2D `(C, T_live)` 布局，
        底层由超融合 `neut_pool_norm` + 批量 `weight_backtest` 一次性计算并零拷贝切片视图。
        """
        mx, s = self.mx, self.stream
        mkt = self.market
        sig_arr, flag = sig_val
        if flag is True or flag is self._true_flag:
            return self._true_flag, {}, []

        # 截到 IS 起点 [first : stop]（若纯根节点已提前裁切则零开销复用）
        sig_is = (
            sig_arr
            if (already_is or self.is_offset == 0)
            else sig_arr[self.is_offset :]
        )

        # 判断是否可走 P0 超融合路径（零 (T, N) 中性化面板落盘 + 双池同步归一化 + 末日覆盖率融合）
        neuts_all = {r["neutralize"] for r in rows_for_expr}
        ind_st = mkt.ind_state
        ind_ok = (
            ind_st is None
            or ind_st[0] == "empty"
            or (ind_st[0] == "codes" and ind_st[2] <= _NEUT_MEGA_MAX_G)
        )
        cap_ok = "cap" not in neuts_all or (
            mkt.cap_state is not None and mkt.cap_state[0] == "codes"
        )
        use_mega = (self.suite is not None) and ind_ok and cap_ok

        if use_mega:
            rows_by_u = {}
            for r in rows_for_expr:
                rows_by_u.setdefault(r["universe"], []).append(r)

            ind_codes = (
                ind_st[1] if (ind_st is not None and ind_st[0] == "codes") else None
            )
            ind_g = ind_st[2] if (ind_st is not None and ind_st[0] == "codes") else 0
            need_ind_any = (
                any(n in ("industry", "cap+industry") for n in neuts_all)
                and ind_g > 0
                and ind_codes is not None
            )
            # 多宇宙复用同一 (T_is, G, 2) 组统计，只扫全市场一次
            shared_ind_gm = (
                self.suite._group_means(sig_is, ind_codes, mkt.t_is, mkt.n_cols, ind_g)
                if need_ind_any and len(rows_by_u) > 1
                else None
            )

            cov_gpu = {}
            sim_batches = []
            for u, u_rows in rows_by_u.items():
                main_key, pref_sub_key, pbits_g, m_sub, extra_subs = mkt.pool_pairs[u]
                p_main = mkt.pools[main_key]
                u_neuts = {r["neutralize"] for r in u_rows}
                std_neuts = tuple(
                    n for n in ("none", "industry", "cap+industry") if n in u_neuts
                )
                want_cap = "cap" in u_neuts
                std_cfgs = list(
                    dict.fromkeys(
                        (r["decay"], r["rebalance"])
                        for r in u_rows
                        if r["neutralize"] in std_neuts
                    )
                )

                if std_neuts:
                    nmask = (
                        (1 if "none" in std_neuts else 0)
                        | (2 if "industry" in std_neuts else 0)
                        | (4 if "cap+industry" in std_neuts else 0)
                    )
                    want_cov = p_main["last_count"] > 0
                    w_main, w_sub, cov_cnt = self.suite.neut_pool_norm(
                        sig_is,
                        ind_codes if (nmask & 6) else None,
                        mkt.logcap if (nmask & 4) else None,
                        ind_g if (nmask & 6) else 0,
                        p_main["cols"],
                        pbits_g,
                        nmask,
                        m_sub,
                        want_cov=want_cov,
                        gmean=shared_ind_gm,
                        lc_anchor=mkt.logcap_anchor if (nmask & 4) else None,
                    )
                    cov_gpu[u] = (
                        cov_cnt[0] / float(p_main["last_count"])
                        if cov_cnt is not None
                        else None
                    )
                    pm, tm, am = self.suite.weight_backtest(
                        w_main,
                        p_main["r_exec"],
                        std_cfgs,
                        first=mkt.first,
                        allow_r_prefix=bool(p_main.get("r_prefix", False)),
                    )
                    for ki, neut in enumerate(std_neuts):
                        sim_batches.append(
                            (neut, main_key, std_cfgs, pm[ki], tm[ki], am[ki])
                        )
                    if pref_sub_key is not None:
                        p_sub = mkt.pools[pref_sub_key]
                        if w_sub is not None:
                            ps_, ts_, as_ = self.suite.weight_backtest(
                                w_sub,
                                p_sub["r_exec"],
                                std_cfgs,
                                first=mkt.first,
                                allow_r_prefix=bool(p_sub.get("r_prefix", False)),
                            )
                        else:
                            z = mx.zeros(
                                (len(std_neuts), len(std_cfgs), max(0, mkt.t_live)),
                                dtype=mx.float32,
                                stream=s,
                            )
                            zf = mx.zeros(
                                (len(std_neuts), len(std_cfgs), max(0, mkt.t_live)),
                                dtype=mx.bool_,
                                stream=s,
                            )
                            ps_, ts_, as_ = z, z, zf
                        for ki, neut in enumerate(std_neuts):
                            sim_batches.append(
                                (
                                    neut,
                                    pref_sub_key,
                                    std_cfgs,
                                    ps_[ki],
                                    ts_[ki],
                                    as_[ki],
                                )
                            )
                    for sub_key in extra_subs:
                        p_ex = mkt.pools[sub_key]
                        w_ex, _, _ = self.suite.neut_pool_norm(
                            sig_is,
                            ind_codes if (nmask & 6) else None,
                            mkt.logcap if (nmask & 4) else None,
                            ind_g if (nmask & 6) else 0,
                            p_ex["cols"],
                            p_ex["bits_self"],
                            nmask,
                            0,
                            want_cov=False,
                            gmean=shared_ind_gm,
                            lc_anchor=mkt.logcap_anchor if (nmask & 4) else None,
                        )
                        pe, te, ae = self.suite.weight_backtest(
                            w_ex,
                            p_ex["r_exec"],
                            std_cfgs,
                            first=mkt.first,
                            allow_r_prefix=bool(p_ex.get("r_prefix", False)),
                        )
                        for ki, neut in enumerate(std_neuts):
                            sim_batches.append(
                                (neut, sub_key, std_cfgs, pe[ki], te[ki], ae[ki])
                            )

                if want_cap:
                    cap_cfgs = list(
                        dict.fromkeys(
                            (r["decay"], r["rebalance"])
                            for r in u_rows
                            if r["neutralize"] == "cap"
                        )
                    )
                    _, cap_codes, cap_g = mkt.cap_state
                    want_cov_c = (u not in cov_gpu) and (p_main["last_count"] > 0)
                    w_mc, w_sc, cov_c = self.suite.neut_pool_norm(
                        sig_is,
                        cap_codes,
                        None,
                        cap_g,
                        p_main["cols"],
                        pbits_g,
                        2,
                        m_sub,
                        want_cov=want_cov_c,
                    )
                    if u not in cov_gpu:
                        cov_gpu[u] = (
                            cov_c[0] / float(p_main["last_count"])
                            if cov_c is not None
                            else None
                        )
                    pm, tm, am = self.suite.weight_backtest(
                        w_mc,
                        p_main["r_exec"],
                        cap_cfgs,
                        first=mkt.first,
                        allow_r_prefix=bool(p_main.get("r_prefix", False)),
                    )
                    sim_batches.append(("cap", main_key, cap_cfgs, pm[0], tm[0], am[0]))
                    if pref_sub_key is not None:
                        p_sub = mkt.pools[pref_sub_key]
                        if w_sc is not None:
                            ps_, ts_, as_ = self.suite.weight_backtest(
                                w_sc,
                                p_sub["r_exec"],
                                cap_cfgs,
                                first=mkt.first,
                                allow_r_prefix=bool(p_sub.get("r_prefix", False)),
                            )
                        else:
                            z = mx.zeros(
                                (1, len(cap_cfgs), max(0, mkt.t_live)),
                                dtype=mx.float32,
                                stream=s,
                            )
                            zf = mx.zeros(
                                (1, len(cap_cfgs), max(0, mkt.t_live)),
                                dtype=mx.bool_,
                                stream=s,
                            )
                            ps_, ts_, as_ = z, z, zf
                        sim_batches.append(
                            ("cap", pref_sub_key, cap_cfgs, ps_[0], ts_[0], as_[0])
                        )
                    for sub_key in extra_subs:
                        p_ex = mkt.pools[sub_key]
                        w_ex, _, _ = self.suite.neut_pool_norm(
                            sig_is,
                            cap_codes,
                            None,
                            cap_g,
                            p_ex["cols"],
                            p_ex["bits_self"],
                            2,
                            0,
                            want_cov=False,
                        )
                        pe, te, ae = self.suite.weight_backtest(
                            w_ex,
                            p_ex["r_exec"],
                            cap_cfgs,
                            first=mkt.first,
                            allow_r_prefix=bool(p_ex.get("r_prefix", False)),
                        )
                        sim_batches.append(
                            ("cap", sub_key, cap_cfgs, pe[0], te[0], ae[0])
                        )

                if u not in cov_gpu:
                    cov_gpu[u] = None
            return flag, cov_gpu, sim_batches

        # 回退两阶段路径（无 suite 或自定义分组数 G > 256）
        neut_arrays = mkt.neutralize_all(sig_is, neuts_all)
        last_sig = sig_is[-1]
        cov_gpu = {}
        for u in {r["universe"] for r in rows_for_expr}:
            ps = mkt.pool_start_for[u]
            pinfo = mkt.pools[(u, ps)]
            if pinfo["last_count"] > 0:
                cnt = mx.sum(
                    mx.isfinite(last_sig, stream=s) & pinfo["last_mask"], stream=s
                )
                cov_gpu[u] = cnt.astype(mx.float32) / float(pinfo["last_count"])
            else:
                cov_gpu[u] = None

        by_neut_pool = {}
        for r in rows_for_expr:
            u = r["universe"]
            ps = mkt.pool_start_for[u]
            cfg = (r["decay"], r["rebalance"])
            for name in (u, *mkt.sub_names[u]):
                np_key = (r["neutralize"], (name, ps))
                cfgs = by_neut_pool.setdefault(np_key, [])
                if cfg not in cfgs:
                    cfgs.append(cfg)

        sim_batches = []
        for (neut, pool_key), cfgs in by_neut_pool.items():
            pinfo = mkt.pools[pool_key]
            w_norm = mkt.normalize_pool(neut_arrays[neut], pinfo)
            pnls, tos, actives = mkt.simulate_pool_batch(w_norm, pinfo, cfgs)
            sim_batches.append((neut, pool_key, cfgs, pnls, tos, actives))
        return flag, cov_gpu, sim_batches

    def _unpack_sim_raw(self, sim_batches):
        """一次性把本表达式的 `(C, T_live)` GPU 批次转为 NumPy，供 `+E/-E` 共享向量化算指标。"""
        main_keys = {(u, ps) for u, ps in self.market.pool_start_for.items()}
        raw_batches = []
        for neut, pool_key, cfgs, pnls, tos, actives in sim_batches:
            raw_batches.append(
                (
                    neut,
                    pool_key,
                    cfgs,
                    np.asarray(pnls, dtype=np.float64),
                    np.asarray(tos, dtype=np.float64),
                    np.asarray(actives, dtype=bool),
                    pool_key in main_keys,
                )
            )
        return raw_batches

    @staticmethod
    def _compute_sim_host(raw_batches, *, sign: float = 1.0):
        sim_host = {}
        for neut, pool_key, cfgs, pnls_np, tos_np, acts_np, is_main in raw_batches:
            results = _host_metrics_batch(
                pnls_np, tos_np, acts_np, sign=sign, need_pnl=is_main
            )
            for idx, (decay, rebalance) in enumerate(cfgs):
                sim_host[(neut, pool_key, decay, rebalance)] = results[idx]
        return sim_host

    def _unpack_scores(self, cov_gpu, sim_batches, rows_for_expr, *, sign=1.0):
        mkt = self.market
        cov_host = {
            u: (float(v.item()) if v is not None else None) for u, v in cov_gpu.items()
        }
        raw_batches = self._unpack_sim_raw(sim_batches)
        sim_host = self._compute_sim_host(raw_batches, sign=sign)

        out = {}
        for r in rows_for_expr:
            u = r["universe"]
            ps = mkt.pool_start_for[u]
            main_m, main_pnl = sim_host[
                (r["neutralize"], (u, ps), r["decay"], r["rebalance"])
            ]
            subs = [
                sim_host[(r["neutralize"], (sub, ps), r["decay"], r["rebalance"])][0][
                    "sharpe"
                ]
                for sub in mkt.sub_names[u]
            ]
            sub_sh = min(subs) if subs and None not in subs else None
            out[id(r)] = (
                {
                    **main_m,
                    "sub_sharpe": sub_sh,
                    "coverage": cov_host[u],
                },
                main_pnl,
            )
        return out

    def _collect_pending_eval(self, pending):
        to_eval = []
        for _entries, flag, cov_gpu, sim_batches in pending:
            if (
                flag is not None
                and flag is not self._false_flag
                and flag is not self._true_flag
            ):
                to_eval.append(flag)
            to_eval.extend(v for v in cov_gpu.values() if v is not None)
            for _neut, _pk, _cfgs, pnls, tos, actives in sim_batches:
                to_eval.extend((pnls, tos, actives))
        return to_eval

    def _score_signal(self, sig_val, rows_for_expr):
        """对单条表达式在 GPU 上完成所需中性化 × 股票池 × 衰减 × 调仓的理想权重回测。"""
        if sig_val is _FAILED:
            return {id(r): None for r in rows_for_expr}, "gpu error"
        flag, cov_gpu, sim_batches = self._queue_score(sig_val, rows_for_expr)
        if flag is self._true_flag or flag is True:
            self.counts["range"] += 1
            return {id(r): None for r in rows_for_expr}, "float32 range"
        to_eval = self._collect_pending_eval([((), flag, cov_gpu, sim_batches)])
        if to_eval:
            self.backend.evaluate(*to_eval)
        self.peak_memory = max(self.peak_memory, self.backend.active_memory())
        if flag is not None and flag is not self._false_flag and bool(flag.item()):
            self.counts["range"] += 1
            return {id(r): None for r in rows_for_expr}, "float32 range"
        return self._unpack_scores(cov_gpu, sim_batches, rows_for_expr), None

    def _finish_eval_batch(
        self, batch_items, to_eval, scored, fallback_rows, fallback_reasons, args
    ):
        """完成一批已排队 GPU 输出的同步与向量化宿主指标拆解。"""
        t_bt = perf_counter()
        try:
            if to_eval:
                self.backend.evaluate(*to_eval)
        except GpuUnavailable:
            raise
        except Exception:  # noqa: BLE001
            for entries, _flag, _cov, _sim in batch_items:
                for _sign, rows in entries:
                    fallback_rows.extend(rows)
                    fallback_reasons["gpu error"] += len(rows)
            self.seconds["backtest"] += perf_counter() - t_bt
            return
        self.peak_memory = max(self.peak_memory, self.backend.active_memory())

        mkt = self.market
        for entries, flag, cov_gpu, sim_batches in batch_items:
            try:
                is_oob = (
                    True
                    if (flag is self._true_flag or flag is True)
                    else (
                        False
                        if (flag is self._false_flag or flag is None or flag is False)
                        else bool(flag.item())
                    )
                )
                if is_oob:
                    self.counts["range"] += len(entries)
                    for _sign, rows in entries:
                        fallback_rows.extend(rows)
                        fallback_reasons["float32 range"] += len(rows)
                    continue
                # 同一个 base 可能同时服务 +E 和 -E：先将 GPU 序列转为 NumPy 一次复用
                cov_host = {
                    u: (float(v.item()) if v is not None else None)
                    for u, v in cov_gpu.items()
                }
                raw_batches = self._unpack_sim_raw(sim_batches)
            except GpuUnavailable:
                raise
            except Exception:  # noqa: BLE001
                for _sign, rows in entries:
                    fallback_rows.extend(rows)
                    fallback_reasons["gpu error"] += len(rows)
                continue
            sim_by_sign = {}
            for sign, rows in entries:
                if sign not in sim_by_sign:
                    sim_by_sign[sign] = self._compute_sim_host(raw_batches, sign=sign)
                sim_host = sim_by_sign[sign]
                for r in rows:
                    u = r["universe"]
                    ps = mkt.pool_start_for[u]
                    main_m, main_pnl = sim_host[
                        (r["neutralize"], (u, ps), r["decay"], r["rebalance"])
                    ]
                    subs = [
                        sim_host[
                            (r["neutralize"], (sub, ps), r["decay"], r["rebalance"])
                        ][0]["sharpe"]
                        for sub in mkt.sub_names[u]
                    ]
                    sub_sh = min(subs) if subs and None not in subs else None
                    metrics = {
                        **main_m,
                        "sub_sharpe": sub_sh,
                        "coverage": cov_host[u],
                    }
                    if _needs_nonfinite_fallback(metrics, args):
                        fallback_rows.append(r)
                        fallback_reasons["nonfinite"] += 1
                        continue
                    scored.append((r, metrics, main_pnl))
        self.seconds["backtest"] += perf_counter() - t_bt

    def _flush_pending(self, pending, scored, fallback_rows, fallback_reasons, args):
        """一次性同步一批待评估表达式的标量标记与 (K, C, T_live) 序列并拆解指标。"""
        if not pending:
            return
        batch_items = list(pending)
        pending.clear()
        to_eval = self._collect_pending_eval(batch_items)
        self._finish_eval_batch(
            batch_items, to_eval, scored, fallback_rows, fallback_reasons, args
        )

    def screen(
        self,
        variants,
        candidates,
        args,
        config: SweepGpuConfig,
        *,
        on_forwarded=None,
    ):
        """执行一级 GPU 粗筛，返回 (送往二级精算的候选列表, gpu 诊断摘要)。

        当 `keep_top is None`（仅门槛过滤）且提供 `on_forwarded(rows)` 回调时，
        每批 GPU 刷出并过滤完成后立即流式吐出已放行候选，允许二级 Rust/CPU 线程与 GPU 重叠执行。
        """
        t_total = perf_counter()
        if self.market.r_exec_overflow:
            total_s = self.seconds["setup"] + (perf_counter() - t_total)
            summary = {
                "device": self.device,
                "kernel": self.kernel_id,
                "margin": float(config.margin),
                "keep_top": config.keep_top,
                "total_candidates": len(candidates),
                "gpu_screened": 0,
                "gpu_dropped": 0,
                "cpu_rechecked": len(candidates),
                "fallback_count": len(candidates),
                "fallback_reasons": {"float32 range": len(candidates)}
                if candidates
                else {},
                "batches": int(self.counts["batches"]),
                "peak_memory_bytes": int(self.peak_memory),
                "timing": {
                    "setup": round(self.seconds["setup"], 4),
                    "upload": round(self.seconds["upload"], 4),
                    "evaluate": round(self.seconds["evaluate"], 4),
                    "backtest": round(self.seconds["backtest"], 4),
                    "select": round(self.seconds["select"], 4),
                    "total": round(total_s, 4),
                },
            }
            return list(candidates), summary

        by_digest = {}
        for row in candidates:
            by_digest.setdefault(row["digest"], []).append(row)

        digests = list(by_digest.keys())
        exprs = [variants[k].expression for k in digests]
        fallback_rows = []
        fallback_reasons = Counter()

        # 1. 先检查语法/算子支持，再将全部所需字段一次批量上传到 GPU
        syntax_ok = []
        needed_fields = []
        for key, expr in zip(digests, exprs, strict=True):
            reason, fnames = self._check_syntax(expr)
            if reason is None:
                syntax_ok.append((key, expr, fnames))
                needed_fields.extend(fnames)
            else:
                fallback_rows.extend(by_digest[key])
                fallback_reasons["unsupported"] += len(by_digest[key])

        self._preload_fields(needed_fields)

        # 2. 窥孔降阶并剥离顶层 negate（+E 与 -E 共享一次求值与权重回测）
        unique_bases = []
        base_entries = {}
        for key, expr, fnames in syntax_ok:
            if any(self._fields.get(name) is _FAILED for name in fnames):
                fallback_rows.extend(by_digest[key])
                fallback_reasons["unsupported"] += len(by_digest[key])
                continue
            lowered = self._lower(expr)
            sign = 1.0
            base = lowered
            while (
                base.op == "negate"
                and len(base.args) == 1
                and base.args[0].op != "constant"
            ):
                base = base.args[0]
                sign = -sign
            if base.digest not in base_entries:
                unique_bases.append(base)
                base_entries[base.digest] = []
            base_entries[base.digest].append((sign, by_digest[key]))

        # 3. 按设备内存将去重后的根分批：流式求值 + 批量评分（控峰值显存，防 24GB 统一内存换页）
        panel_bytes = max(1, 4 * self.shape[0] * self.shape[1])
        mem_limit = (
            min(self.memory_limit, config.memory_limit)
            if config.memory_limit is not None
            else self.memory_limit
        )
        limit = max(1, mem_limit // panel_bytes - _RESERVED_PANELS - len(self._fields))
        default_flush = (
            _DEFAULT_SCORE_FLUSH_FUSED
            if self.suite is not None
            else _DEFAULT_SCORE_FLUSH_FALLBACK
        )
        score_flush = min(default_flush, max(1, limit // 2))
        use_async_pipe = (not self.profile) and hasattr(self.mx, "async_eval")

        has_quality_gate = any(
            getattr(args, k) is not None
            for k in ("min_sharpe", "min_fitness", "min_sub_sharpe")
        )
        keep_top = config.keep_top
        if keep_top is None and not has_quality_gate:
            keep_top = max(args.top * 5, 64)
        stream_forward = (on_forwarded is not None) and (keep_top is None)
        emitted_fb = 0
        emitted_sc = 0

        def _emit_stream():
            nonlocal emitted_fb, emitted_sc
            if not stream_forward:
                return
            chunk = []
            if len(fallback_rows) > emitted_fb:
                chunk.extend(fallback_rows[emitted_fb:])
                emitted_fb = len(fallback_rows)
            if len(scored) > emitted_sc:
                for row, m, _pnl in scored[emitted_sc:]:
                    if _gpu_passes(m, args, config.margin):
                        chunk.append(row)
                emitted_sc = len(scored)
            if chunk:
                on_forwarded(chunk)

        scored = []  # [(row, metrics, pnl_vec)]
        for batch in _split(unique_bases, limit):
            self.counts["batches"] += 1
            order, uses = _schedule(batch)
            for r in batch:
                uses[r.digest] += 1
            want = Counter(r.digest for r in batch)
            inline, refs = self._plan(order, uses, want)
            live = Counter(want)
            for leaves in refs.values():
                for d in leaves:
                    live[d] += 1

            memo = {}
            handled = set()
            pending = []
            inflight = None  # (batch_items, to_eval) 已提交 async_eval 的上一批

            def _submit_or_flush(pend):
                nonlocal inflight
                if not pend:
                    return
                if not use_async_pipe:
                    self._flush_pending(
                        pend, scored, fallback_rows, fallback_reasons, args
                    )
                    _emit_stream()
                    return
                cur_items = list(pend)
                pend.clear()
                cur_eval = self._collect_pending_eval(cur_items)
                cur_ok = True
                if cur_eval:
                    try:
                        self.mx.async_eval(*cur_eval)
                    except GpuUnavailable:
                        raise
                    except Exception:  # noqa: BLE001
                        cur_ok = False
                        for entries, _flag, _cov, _sim in cur_items:
                            for _sign, rows in entries:
                                fallback_rows.extend(rows)
                                fallback_reasons["gpu error"] += len(rows)
                if inflight is not None:
                    prev_items, prev_eval = inflight
                    inflight = None
                    self._finish_eval_batch(
                        prev_items,
                        prev_eval,
                        scored,
                        fallback_rows,
                        fallback_reasons,
                        args,
                    )
                    _emit_stream()
                if cur_ok:
                    inflight = (cur_items, cur_eval)
                else:
                    _emit_stream()

            for node in order:
                d = node.digest
                if d in inline:
                    continue
                t_ev = perf_counter()
                params = dict(node.params)
                sliced_root = False
                if node.op == "field":
                    val = self._fields[params["value"]]
                elif node.op == "constant":
                    continue
                else:
                    leaves = refs[d]
                    nargs = [memo[x] for x in leaves]
                    if any(a is _FAILED for a in nargs):
                        val = _FAILED
                    else:
                        # 纯根节点且为行独立无范围改变算子：直接跳过 warmup 行，零分批差异
                        sliced_root = (
                            self.is_offset > 0
                            and d in want
                            and live[d] == want[d]
                            and node.op in _SAFE_ROOT_SLICE_OPS
                        )
                        try:
                            val = self._compute_node(
                                node,
                                params,
                                inline,
                                leaves,
                                nargs,
                                slice_is=sliced_root,
                            )
                        except GpuUnavailable:
                            raise
                        except Exception:  # noqa: BLE001
                            val = _FAILED
                    for x in leaves:
                        live[x] -= 1
                        if live[x] == 0:
                            del memo[x]
                memo[d] = val
                if self.profile and val is not _FAILED and node.op != "field":
                    eval_pair = [val[0]]
                    if val[1] is not None and not isinstance(val[1], bool):
                        eval_pair.append(val[1])
                    self.backend.evaluate(*eval_pair)
                self.seconds["evaluate"] += perf_counter() - t_ev

                if d in want and d not in handled:
                    handled.add(d)
                    live[d] -= want[d]
                    if live[d] == 0:
                        del memo[d]
                    entries = base_entries[d]
                    if val is _FAILED:
                        for _sign, rows in entries:
                            fallback_rows.extend(rows)
                            fallback_reasons["gpu error"] += len(rows)
                        continue
                    # 已知范围越界（如静态大常量或上传越界字段）：跳过整套 GPU 回测直通二级
                    if val[1] is self._true_flag or val[1] is True:
                        self.counts["range"] += len(entries)
                        for _sign, rows in entries:
                            fallback_rows.extend(rows)
                            fallback_reasons["float32 range"] += len(rows)
                        continue
                    t_q = perf_counter()
                    all_rows = [r for _sign, rows in entries for r in rows]
                    try:
                        flag, cov_gpu, sim_cache = self._queue_score(
                            val, all_rows, already_is=sliced_root
                        )
                    except GpuUnavailable:
                        raise
                    except Exception:  # noqa: BLE001
                        for _sign, rows in entries:
                            fallback_rows.extend(rows)
                            fallback_reasons["gpu error"] += len(rows)
                        self.seconds["backtest"] += perf_counter() - t_q
                        continue
                    self.seconds["backtest"] += perf_counter() - t_q
                    pending.append((entries, flag, cov_gpu, sim_cache))
                    if self.profile or len(pending) >= score_flush:
                        _submit_or_flush(pending)

            if pending:
                if inflight is not None:
                    _submit_or_flush(pending)
                else:
                    self._flush_pending(
                        pending, scored, fallback_rows, fallback_reasons, args
                    )
                    _emit_stream()
            if inflight is not None:
                prev_items, prev_eval = inflight
                inflight = None
                self._finish_eval_batch(
                    prev_items, prev_eval, scored, fallback_rows, fallback_reasons, args
                )
                _emit_stream()
            memo.clear()
            self.backend.release()

        _emit_stream()

        # 一级放宽门槛筛选
        gated = []
        dropped = 0
        for row, m, pnl in scored:
            if _gpu_passes(m, args, config.margin):
                gated.append((row, m, pnl))
            else:
                dropped += 1

        t_sel = perf_counter()
        if keep_top is not None and len(gated) > keep_top:
            kept, extra_dropped = self._select_top(
                gated, keep_top, args.max_corr, target_top=args.top
            )
            dropped += extra_dropped
        else:
            kept = [row for row, _, _ in gated]
        self.seconds["select"] += perf_counter() - t_sel

        selected_ids = {id(r) for r in fallback_rows} | {id(r) for r in kept}
        forwarded = [r for r in candidates if id(r) in selected_ids]
        total_s = self.seconds["setup"] + (perf_counter() - t_total)

        summary = {
            "device": self.device,
            "kernel": self.kernel_id,
            "margin": float(config.margin),
            "keep_top": keep_top,
            "total_candidates": len(candidates),
            "gpu_screened": len(scored),
            "gpu_dropped": dropped,
            "cpu_rechecked": len(forwarded),
            "fallback_count": len(fallback_rows),
            "fallback_reasons": dict(fallback_reasons),
            "batches": int(self.counts["batches"]),
            "peak_memory_bytes": int(self.peak_memory),
            "timing": {
                "setup": round(self.seconds["setup"], 4),
                "upload": round(self.seconds["upload"], 4),
                "evaluate": round(self.seconds["evaluate"], 4),
                "backtest": round(self.seconds["backtest"], 4),
                "select": round(self.seconds["select"], 4),
                "total": round(total_s, 4),
            },
        }
        return forwarded, summary

    def _select_top(self, gated, keep_top, max_corr, *, target_top=None):
        """按 GPU Sharpe 排序；开启 max_corr 时用 GPU 相关矩阵优先保头部族多样性再补备选。"""
        gated.sort(key=lambda item: -item[1]["sharpe"])
        corr_cap = (
            1.0 if max_corr is None else min(1.0, float(max_corr) + DEFAULT_CORR_MARGIN)
        )
        n = len(gated)
        # 原比较在 float32 中进行。门槛舍入到 1 时，截断后的相关值均不会被排除。
        if np.float32(corr_cap) >= 1.0 or keep_top == 1 or n <= 1:
            return [row for row, _, _ in gated[:keep_top]], len(gated) - keep_top

        # 过线主池收益只有起算前的 NaN 与有限值。直接写入最终精度，不再复制每条 float64 序列。
        mx, s = self.mx, self.stream
        mat = np.stack([pnl for _, _, pnl in gated], dtype=np.float32)
        mat[np.isnan(mat)] = 0.0
        p = mx.array(mat)
        del mat
        p = p - mx.mean(p, axis=1, keepdims=True, stream=s)
        norm = mx.sqrt(mx.sum(p * p, axis=1, keepdims=True, stream=s), stream=s)
        safe = mx.where(norm > 0.0, norm, 1.0, stream=s)
        pn = p / safe
        del p, norm, safe
        # 小矩阵和未验证分块规约顺序的后端沿用整矩阵。大矩阵按需读行，轮间仅缓存布尔掩码。
        block = (
            _CORR_BLOCK_ROWS
            if n >= _CORR_BLOCK_MIN and self.device.startswith("metal:")
            else n
        )

        # 同一族连续排列时多轮会再次访问分散的块。按位打包，只缓存本次选择的掩码；
        # 当 block == n（小矩阵或 CUDA 整矩阵路径）直接按行比较，避免对未访问行白做全矩阵 packbits。
        if block < n:
            mask_bytes = block * ((n + 7) // 8)

            @lru_cache(maxsize=max(1, _CORR_MASK_BYTES // mask_bytes))
            def conflicts(start):
                values = _correlation_block(self.backend, pn, start, block)
                return np.packbits(values > corr_cap, axis=1)

            def row_conflicts(i):
                # 末块向前补齐，防止仅剩一行时 GEMM 换成规约顺序不同的矩阵向量乘法。
                start = min(int(i) // block * block, n - block)
                return np.unpackbits(conflicts(start)[i - start], count=n).view(
                    np.bool_
                )
        else:
            full_corr = None

            def row_conflicts(i):
                nonlocal full_corr
                if full_corr is None:
                    full_corr = _correlation_block(self.backend, pn, 0, n)
                return full_corr[i] > corr_cap

        # 多轮多样性挑选（向量化掩码）：每轮上限聚焦在 target_top 附近的高夏普族，
        # 避免第 1 轮把名额浪费在低/负夏普长尾族上，同时给每个头部族保留多份低换手/中性化备选。
        round_cap = (
            min(
                keep_top,
                max(int(target_top) + 6, int(math.ceil(int(target_top) * 1.35))),
            )
            if target_top is not None and int(target_top) >= 1
            else keep_top
        )
        picked = np.zeros(n, dtype=bool)
        chosen_idx = []
        while len(chosen_idx) < keep_top:
            avail = np.flatnonzero(~picked)
            if avail.size == 0:
                break
            blocked = np.zeros(n, dtype=bool)
            round_count = 0
            for i in avail:
                if blocked[i]:
                    continue
                chosen_idx.append(int(i))
                picked[i] = True
                round_count += 1
                if len(chosen_idx) == keep_top or round_count >= round_cap:
                    break
                blocked |= row_conflicts(i)
        kept = [gated[i][0] for i in chosen_idx]
        return kept, len(gated) - len(kept)


def _correlation_block(backend, pn, start, rows):
    """计算指定行的双向绝对相关性。调用方仅与严格小于 1 的阈值比较，省去截断。"""
    mx, s = backend.mx, backend.stream
    full = rows == pn.shape[0]
    part = pn if full else pn[start : start + rows]
    forward = mx.abs(mx.matmul(part, mx.transpose(pn, stream=s), stream=s), stream=s)
    if full:
        backend.evaluate(forward)
        a = np.asarray(forward, dtype=np.float32)
        return np.maximum(a, a.T)
    reverse = mx.abs(mx.matmul(pn, mx.transpose(part, stream=s), stream=s), stream=s)
    backend.evaluate(forward, reverse)
    return np.maximum(
        np.asarray(forward, dtype=np.float32), np.asarray(reverse, dtype=np.float32).T
    )


def _host_metrics(pnl, turnover, active, periods=240, *, need_pnl: bool = True):
    """从单条 GPU 输出序列计算与 metrics.performance 同口径的标量指标。"""
    live = np.flatnonzero(active)
    if live.size == 0:
        return dict(sharpe=None, return_=None, turnover=None, fitness=None), (
            np.full_like(pnl, np.nan) if need_pnl else None
        )
    first_live = int(live[0])
    p = pnl[first_live:]
    t = turnover[first_live:]
    if not (np.isfinite(p).all() and np.isfinite(t).all()):
        return dict(sharpe=None, return_=None, turnover=None, fitness=None), (
            np.full_like(pnl, np.nan) if need_pnl else None
        )
    n = p.size
    if n < 2:
        return dict(sharpe=None, return_=None, turnover=None, fitness=None), (
            np.full_like(pnl, np.nan) if need_pnl else None
        )
    mean_p = float(np.mean(p))
    sd = float(np.std(p, ddof=1))
    if not (math.isfinite(mean_p) and math.isfinite(sd)):
        return dict(sharpe=None, return_=None, turnover=None, fitness=None), (
            np.full_like(pnl, np.nan) if need_pnl else None
        )
    ret = mean_p * periods
    to = float(np.mean(t))
    if not math.isfinite(to):
        to = None
    sh = (mean_p / sd * math.sqrt(periods)) if sd > 0.0 else None
    if sh is not None and not math.isfinite(sh):
        sh = None
    fit = (
        sh * math.sqrt(abs(ret) / max(to, 0.125))
        if sh is not None and to is not None and math.isfinite(ret)
        else None
    )
    if fit is not None and not math.isfinite(fit):
        fit = None
    if not need_pnl:
        return dict(sharpe=sh, return_=ret, turnover=to, fitness=fit), None
    pnl_aligned = pnl.copy()
    if first_live > 0:
        pnl_aligned[:first_live] = np.nan
    return dict(sharpe=sh, return_=ret, turnover=to, fitness=fit), pnl_aligned


def _host_metrics_batch(
    pnls_2d, tos_2d, acts_2d, *, sign: float = 1.0, need_pnl: bool = True, periods=240
):
    """对 `(R, T_live)` 批量向量化计算宿主指标；子池跳过 `pnl.copy()` 降低拷贝开销。"""
    n_rows, t_live = pnls_2d.shape
    if n_rows == 0:
        return []
    any_act = acts_2d.any(axis=1)
    first_lives = np.argmax(acts_2d, axis=1)
    if bool(any_act.all()) and t_live > 0:
        fl0 = int(first_lives[0])
        if bool((first_lives == fl0).all()) and (t_live - fl0) >= 2:
            p_raw = pnls_2d[:, fl0:]
            p = -p_raw if sign < 0.0 else p_raw
            t = tos_2d[:, fl0:]
            fin_ok = np.isfinite(p).all(axis=1) & np.isfinite(t).all(axis=1)
            with np.errstate(invalid="ignore", over="ignore"):
                means = np.mean(p, axis=1)
                sds = np.std(p, axis=1, ddof=1)
                tos_m = np.mean(t, axis=1)
            sqrt_p = math.sqrt(periods)
            out = []
            for i in range(n_rows):
                if not fin_ok[i]:
                    out.append(
                        (
                            dict(
                                sharpe=None, return_=None, turnover=None, fitness=None
                            ),
                            np.full(t_live, np.nan, dtype=np.float64)
                            if need_pnl
                            else None,
                        )
                    )
                    continue
                mp = float(means[i])
                sd = float(sds[i])
                if not (math.isfinite(mp) and math.isfinite(sd)):
                    out.append(
                        (
                            dict(
                                sharpe=None, return_=None, turnover=None, fitness=None
                            ),
                            np.full(t_live, np.nan, dtype=np.float64)
                            if need_pnl
                            else None,
                        )
                    )
                    continue
                ret = mp * periods
                to_v = float(tos_m[i])
                to = to_v if math.isfinite(to_v) else None
                sh = (mp / sd * sqrt_p) if sd > 0.0 else None
                if sh is not None and not math.isfinite(sh):
                    sh = None
                fit = (
                    sh * math.sqrt(abs(ret) / max(to, 0.125))
                    if sh is not None and to is not None and math.isfinite(ret)
                    else None
                )
                if fit is not None and not math.isfinite(fit):
                    fit = None
                if not need_pnl:
                    pnl_out = None
                elif fl0 == 0:
                    pnl_out = p[i].copy() if sign >= 0.0 else p[i]
                else:
                    pnl_out = -pnls_2d[i] if sign < 0.0 else pnls_2d[i].copy()
                    pnl_out[:fl0] = np.nan
                out.append(
                    (dict(sharpe=sh, return_=ret, turnover=to, fitness=fit), pnl_out)
                )
            return out
    return [
        _host_metrics(
            (-pnls_2d[i] if sign < 0.0 else pnls_2d[i]),
            tos_2d[i],
            acts_2d[i],
            periods=periods,
            need_pnl=need_pnl,
        )
        for i in range(n_rows)
    ]


def _needs_nonfinite_fallback(values, args):
    """主指标或已开启门槛的次级指标非有限时，直接路由至二级 CPU 复算而不参与截断。"""
    sh = values["sharpe"]
    to = values["turnover"]
    if sh is None or to is None or not (math.isfinite(sh) and math.isfinite(to)):
        return True
    if args.min_fitness is not None:
        fit = values["fitness"]
        if fit is None or not math.isfinite(fit):
            return True
    if args.min_sub_sharpe is not None:
        sub = values["sub_sharpe"]
        if sub is None or not math.isfinite(sub):
            return True
    if args.min_coverage is not None:
        cov = values["coverage"]
        if cov is None or not math.isfinite(cov):
            return True
    return False


def _gpu_passes(values, args, margin):
    """带安全边际的 GPU 一级门槛判断。"""
    sh = values["sharpe"]
    to = values["turnover"]
    if sh is None or to is None or not (math.isfinite(sh) and math.isfinite(to)):
        return True  # 非有限交给二级
    if to > args.max_turnover + DEFAULT_TURNOVER_MARGIN:
        return False
    if args.min_sharpe is not None and sh < args.min_sharpe - margin:
        return False
    if args.min_fitness is not None:
        fit = values["fitness"]
        if fit is None or fit < args.min_fitness - 0.5 * margin:
            return False
    if args.min_sub_sharpe is not None:
        sub = values["sub_sharpe"]
        if sub is None or sub < args.min_sub_sharpe - margin:
            return False
    if args.min_coverage is not None:
        cov = values["coverage"]
        if cov is None or cov < args.min_coverage - DEFAULT_COVERAGE_MARGIN:
            return False
    return True


__all__ = [
    "DEFAULT_GPU_MARGIN",
    "GpuUnavailable",
    "SweepGpuConfig",
    "SweepScreener",
]
