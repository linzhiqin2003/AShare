"""GPU 批量模板粗筛（`ashare alpha sweep --gpu`）的端到端基准与逐阶段性能剖析。

默认使用合成面板（无真实数据依赖，可在任意 Metal / CUDA 机器上复现）；设置环境变量
``REAL=1`` 或传 ``--real`` 时只读打开真实数据目录（``--root`` 或 ``ASHARE_DATA_DIR`` / ``data/cn``）。

用法示例::

    # 默认合成面板（450 sims + 2400 sims + 逐阶段剖析）
    uv run --no-sync python bench/gpu/sweep_profile.py

    # 真实 A 股面板（data/cn）
    REAL=1 uv run --no-sync python bench/gpu/sweep_profile.py

    # 指定模板文件并把纯性能数字保存为 JSON（不含任何公式/收益/夏普）
    REAL=1 uv run --no-sync python bench/gpu/sweep_profile.py \\
        --templates <templates.txt> --scales 450,2400 --out bench/gpu/results/sweep_profile.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import common  # noqa: E402

# 25 条公开教材级量价/换手/日内/相关性/波动/估值模板，覆盖 sweep GPU 全部核心算子。
DEFAULT_TEMPLATES = (
    # Family A: Turnover & Liquidity
    "-ts_std(turnover, [10, 20, 60])",
    "-ts_ir(turnover, [10, 20, 60])",
    "-ts_decay_linear(turnover / ts_mean(turnover, [20, 60, 120]), 5)",
    "ts_mean(abs(returns) / log(amount), [10, 20, 60])",
    "-rank(log(adv([10, 20, 60]) / float_market_cap))",
    # Family B: Intraday Microstructure & VWAP
    "ts_decay_linear(1 - close / vwap, [5, 10, 20])",
    "(1 - close / vwap) * ts_rank(turnover, [20, 60, 120])",
    "-ts_mean((close - open) / (high - low + 0.0001 * close), [5, 10, 20])",
    "ts_mean((min(open, close) - low - (high - max(open, close))) / (high - low + 0.0001 * close), [5, 10, 20])",
    # Family C: Price-Volume Correlation & Asymmetry
    "-ts_corr(rank(close), rank(volume), [10, 20, 40])",
    "-ts_corr(returns, turnover, [10, 20, 40])",
    "-ts_cov(rank(close / vwap), rank(turnover), [10, 20, 40])",
    "-ts_mean(where(returns > 0, turnover, 0) - where(returns < 0, turnover, 0), [10, 20, 60])",
    # Family D: Volatility, Amplitude & Path
    "-ts_std(returns, [10, 20, 60])",
    "-ts_mean(log(high / low), [10, 20, 60])",
    "-ts_rank(close, [10, 20, 60])",
    "-ts_count(returns > 0.05, [20, 60, 120])",
    # Family E: Overnight / Intraday & Limit Structure
    "-ts_mean(open / ts_delay(close, 1) - 1, [5, 10, 20])",
    "-ts_mean(close / open - 1, [5, 10, 20])",
    "-ts_mean(close / (upper_limit * adj_factor), [5, 10, 20])",
    "-ts_sumif(returns, turnover > ts_mean(turnover, 20), [10, 20, 60])",
    # Family F: Valuation, Yield & Share Structure
    "ts_mean(rank(1 / pb), [5, 20, 60])",
    "ts_delta(rank(1 / ps_ttm), [20, 60, 120])",
    "rank(dividend_yield) - rank(ts_std(returns, [20, 60, 120]))",
    "rank(free_shares / total_shares) - rank(ts_std(turnover, [10, 20, 60]))",
)

# 8 窗口扩充，单次解析正好把 25 条模板扩成 200 条独立表达式（窗口上限 <= 120，不拉长预热）。
WIDE_WINDOWS = "[3, 5, 10, 15, 20, 30, 60, 120]"

EXTRA_TEMPLATES_50 = (
    "-ts_std(abs(returns), [3, 5, 10, 15, 20, 30, 60, 120])",
    "-ts_mean(turnover * abs(returns), [3, 5, 10, 15, 20, 30, 60, 120])",
    "-ts_decay_linear(rank(close / vwap), [3, 5, 10, 15, 20, 30, 60, 120])",
    "rank(close / ts_mean(close, [5, 10, 15, 20, 30, 45, 60, 120])) - rank(turnover)",
    "-ts_corr(rank(open / close), rank(turnover), [5, 10, 15, 20, 30, 45, 60, 90])",
    "-ts_ir(log(high / low), [5, 10, 15, 20, 30, 45, 60, 90])",
    "-ts_rank(volume / adv(20), [5, 20])",
)

SCALE_SPECS = {
    "450": dict(
        expr_mode="base",
        universes=("TOP1800",),
        neutralizations=("industry", "cap+industry"),
        decays=(0, 6, 12),
        rebalances=(1,),
    ),
    "1200": dict(
        expr_mode="wide",
        universes=("TOP1800",),
        neutralizations=("industry", "cap+industry"),
        decays=(0, 6, 12),
        rebalances=(1,),
    ),
    "2400": dict(
        expr_mode="wide",
        universes=("TOP1800",),
        neutralizations=("industry", "cap+industry"),
        decays=(0, 6, 12),
        rebalances=(1, 5),
    ),
    "3000": dict(
        expr_mode="wide_plus",
        universes=("TOP1800",),
        neutralizations=("industry", "cap+industry"),
        decays=(0, 6, 12),
        rebalances=(1, 5),
    ),
}


def peak_bandwidth(mx, gib=1.0, repeat=7):
    """实测设备显存带宽（1 GiB float32 读+写取最快一次）。"""
    n = int(gib * 2**30 / 4)
    x = mx.zeros((n,), dtype=mx.float32)
    mx.eval(x)
    best = float("inf")
    for _ in range(repeat):
        t0 = time.perf_counter()
        y = x + 1.0
        mx.eval(y)
        best = min(best, time.perf_counter() - t0)
        del y
    mx.clear_cache()
    return 2 * 4 * n / best


def _load_template_lines(path: str | None) -> list[str]:
    if not path:
        return list(DEFAULT_TEMPLATES)
    lines = []
    for raw in Path(path).read_text(encoding="utf-8-sig").splitlines():
        src = raw.partition("#")[0].strip()
        if src:
            lines.append(src)
    if not lines:
        raise ValueError(f"模板文件为空：{path}")
    return lines


def _expand_templates(lines: list[str], mode: str) -> list[str]:
    if mode == "base":
        return list(lines)
    expanded = []
    for src in lines:
        if "[" in src and "]" in src:
            expanded.append(re.sub(r"\[[^\]]+\]", WIDE_WINDOWS, src, count=1))
        else:
            expanded.append(src)
    if mode == "wide_plus":
        expanded.extend(EXTRA_TEMPLATES_50)
    return expanded


def build_workload(lines: list[str], scale_name: str):
    """按规模构造 (variants, candidates, spec)，与 `ashare alpha sweep` 同解析口径。"""
    from ashare.cli import expressions

    if scale_name not in SCALE_SPECS:
        raise ValueError(f"未知规模 {scale_name!r}，可选 {sorted(SCALE_SPECS)}")
    spec = SCALE_SPECS[scale_name]
    sources = _expand_templates(lines, spec["expr_mode"])
    variants = {}
    for src in sources:
        rows, _ = expressions.prepare(src)
        for row in rows:
            variants.setdefault(row.expression.digest, row)
    grid = [
        dict(universe=u, neutralize=n, decay=d, rebalance=r)
        for u, n, d, r in product(
            spec["universes"],
            spec["neutralizations"],
            spec["decays"],
            spec["rebalances"],
        )
    ]
    candidates = [
        dict(digest=key, expr=var.source, **cfg)
        for key, var in variants.items()
        for cfg in grid
    ]
    return variants, candidates, spec


class _SyntheticPanelCache:
    """与 `PanelCache` 同协议的合成面板容器，覆盖 sweep 全部行情/成分/行业/估值字段。"""

    def __init__(self, arrays, dates, symbols, version="synthetic-sweep"):
        self._source = arrays
        self.arrays = dict(arrays)
        self.dates = np.asarray(dates)
        self.symbols = np.asarray(symbols)
        self.end = str(self.dates[-1])
        self.version = version

    @property
    def shape(self):
        return len(self.dates), len(self.symbols)

    def ensure(self, fields):
        missing = set(fields) - set(self._source)
        if missing:
            raise KeyError(f"合成面板缺少字段：{sorted(missing)}")
        for name in fields:
            self.arrays[name] = self._source[name]

    def __getitem__(self, name):
        return self.arrays[name]


def make_synthetic_panel(t=2439, n=5929, seed=17):
    """生成与真实 A 股 IS 同形（约 2187 IS 日 × 5929 股、31 行业、轮动成分池）的合成面板。"""
    from ashare.factor.mining.synthetic import Frictions, market

    # start=2015 时每年 252 日，2015 年占 252 行，IS (20160101..20250101) 恰有 t - 252 = 2187 行
    base = market(t=t, n=n, seed=seed, start=2015, frictions=Frictions.typical())
    rng = np.random.default_rng(seed + 101)
    arrays = {k: np.ascontiguousarray(base[k]) for k in base.fields()}
    quote = np.asarray(arrays["has_quote"], dtype=bool)
    listed = np.asarray(arrays["is_listed"], dtype=bool)
    cap = np.asarray(arrays["total_market_cap"], dtype=np.float64)

    # 31 个申万风格一级行业，约 2% 缺失（编码 0）
    ind_col = rng.integers(1, 32, size=n, dtype=np.int64)
    ind_col[rng.random(n) < 0.02] = 0
    industry = np.broadcast_to(ind_col[None, :], (t, n)).copy()
    industry[~listed] = 0
    arrays["industry"] = industry

    # 模拟半年调样一次的 CSI300 / CSI500 / CSI1000（累计活跃列数接近真实 TOP1800 / TOP800）
    c300 = np.zeros((t, n), dtype=bool)
    c500 = np.zeros((t, n), dtype=bool)
    c1000 = np.zeros((t, n), dtype=bool)
    score = np.where(np.isfinite(cap), np.log(np.maximum(cap, 1.0)), -1e9)
    step = 126
    for s in range(0, t, step):
        e = min(t, s + step)
        noisy = score[s] + rng.standard_normal(n) * 0.8
        noisy[~listed[s]] = -1e12
        order = np.argsort(-noisy)
        c300[s:e, order[: min(300, n)]] = True
        c500[s:e, order[min(300, n) : min(800, n)]] = True
        c1000[s:e, order[min(800, n) : min(1800, n)]] = True
    arrays["member_csi300"] = c300 & listed
    arrays["member_csi500"] = c500 & listed
    arrays["member_csi1000"] = c1000 & listed

    # 估值/股本类辅助字段（正值，缺失与 quote 对齐）
    close = np.asarray(arrays["close"], dtype=np.float64)
    total_shares = np.where(np.isfinite(close) & (close > 0), cap / close, np.nan)
    free_ratio = rng.uniform(0.3, 0.95, size=n)
    free_shares = total_shares * free_ratio[None, :]
    arrays["total_shares"] = np.where(quote, total_shares, np.nan)
    arrays["free_shares"] = np.where(quote, free_shares, np.nan)
    arrays["float_market_cap"] = np.where(quote, cap * free_ratio[None, :], np.nan)
    arrays["pb"] = np.where(quote, np.exp(rng.normal(0.8, 0.6, size=(t, n))), np.nan)
    arrays["ps_ttm"] = np.where(
        quote, np.exp(rng.normal(1.1, 0.7, size=(t, n))), np.nan
    )
    arrays["dividend_yield"] = np.where(
        quote, np.abs(rng.normal(0.02, 0.015, size=(t, n))), np.nan
    )
    for arr in arrays.values():
        arr.flags.writeable = False
    return _SyntheticPanelCache(arrays, base.dates, base.symbols)


def load_data(args):
    """按 REAL=1 / --real 或默认合成模式打开面板，返回 (panel, source_meta, open_s)。"""
    t0 = time.perf_counter()
    if args.real:
        from ashare.paths import data_root
        from ashare.platform.runner import PanelCache

        root = args.root or str(data_root())
        panel = PanelCache(root, include_actions=False)
        source = {"kind": "real", "shape": list(panel.shape)}
    else:
        panel = make_synthetic_panel(t=args.t, n=args.n, seed=args.seed)
        source = {
            "kind": "synthetic",
            "t": args.t,
            "n": args.n,
            "seed": args.seed,
            "shape": list(panel.shape),
        }
    return panel, source, time.perf_counter() - t0


def _make_sweep_args(*, keep_top=60, min_sharpe=0.5, max_corr=0.7):
    return SimpleNamespace(
        max_turnover=0.5,
        min_sharpe=min_sharpe,
        min_fitness=None,
        min_sub_sharpe=None,
        min_coverage=0.8,
        max_corr=max_corr,
        top=20,
        gpu_top=keep_top,
        gpu_margin=None,
        trade_at="open",
        no_sub_universes=False,
    )


def _prepare_cut(panel, variants):
    from ashare.cli.sweep import _eval_start, _prepare_window
    from ashare.factor import groupbt

    nodes = {k: v.expression for k, v in variants.items()}
    t0 = time.perf_counter()
    _, cut, first = _prepare_window(panel, nodes, groupbt.IS)
    ensure_s = time.perf_counter() - t0
    eval_start = _eval_start(nodes, first)
    return cut, first, eval_start, ensure_s


def _is_cs_rank_ones(node) -> bool:
    """检测 `ops.cs_pct_rank` 生成的冗余 `cs_rank(x * 0 + 1)` 模式。"""
    if node.op != "cs_rank" or len(node.args) != 1:
        return False
    arg = node.args[0]
    if arg.op != "add" or len(arg.args) != 2:
        return False
    for a, b in ((arg.args[0], arg.args[1]), (arg.args[1], arg.args[0])):
        if (
            a.op == "constant"
            and float(dict(a.params)["value"]) == 1.0
            and b.op == "multiply"
            and any(
                c.op == "constant" and float(dict(c.params)["value"]) == 0.0
                for c in b.args
            )
        ):
            return True
    return False


def _is_ts_sum_mp1(node) -> bool:
    if node.op != "ts_sum":
        return False
    p = dict(node.params)
    return "window" in p and int(p.get("min_periods", p["window"])) == 1


def _op_bucket(node) -> str:
    from ashare.factor.mining.gpu.sweep import _ELEM

    if node.op in _ELEM:
        return "ash_elem"
    if _is_cs_rank_ones(node):
        return "cs_rank[ones:cs_pct_rank]"
    if node.op == "cs_rank":
        return "cs_rank[data]"
    if _is_ts_sum_mp1(node):
        return "ts_sum[mp=1:ts_pct_rank]"
    return node.op


def _reset_peak_memory(mx):
    if hasattr(mx, "reset_peak_memory"):
        mx.reset_peak_memory()


def _get_peak_memory(mx):
    return int(mx.get_peak_memory()) if hasattr(mx, "get_peak_memory") else 0


# ---- 端到端基准（优化前后通用） ---------------------------------------------------


def benchmark_scale(
    panel,
    lines,
    scale_name,
    *,
    repeat=3,
    keep_top=60,
    shared_backend=None,
    run_cold=True,
):
    """测单规模的冷启动、热端到端（含 setup+upload）与热纯计算（screen only）吞吐。"""
    import mlx.core as mx

    from ashare.factor.mining.gpu.backend import MLXBackend
    from ashare.factor.mining.gpu.sweep import SweepGpuConfig, SweepScreener

    variants, candidates, spec = build_workload(lines, scale_name)
    cut, first, eval_start, ensure_s = _prepare_cut(panel, variants)
    sweep_args = _make_sweep_args(keep_top=keep_top)
    config = SweepGpuConfig(keep_top=keep_top)
    n_exprs = len(variants)
    n_sims = len(candidates)

    cold_total_s = None
    backend_init_s = None
    cold_timing = None
    cold_peak_mem = None

    # 1) Cold: 全新 MLXBackend（含内核编译）+ SweepScreener + screen
    if run_cold or shared_backend is None:
        mx.clear_cache()
        _reset_peak_memory(mx)
        t0 = time.perf_counter()
        cold_be = MLXBackend()
        backend_init_s = time.perf_counter() - t0
        sc_cold = SweepScreener(
            cut,
            first,
            list(spec["universes"]),
            list(spec["neutralizations"]),
            trade_at=sweep_args.trade_at,
            sub_universes=not sweep_args.no_sub_universes,
            eval_start=eval_start,
            backend=cold_be,
        )
        _, cold_summary = sc_cold.screen(variants, candidates, sweep_args, config)
        cold_total_s = time.perf_counter() - t0
        cold_timing = cold_summary["timing"]
        cold_peak_mem = max(cold_summary["peak_memory_bytes"], _get_peak_memory(mx))
        del sc_cold
        mx.clear_cache()
        be = shared_backend or cold_be
    else:
        be = shared_backend

    # 2) Warm Full: 复用已编译 backend，每次新建 SweepScreener（测单次 CLI 全流程）
    warm_full_runs = []
    warm_full_timings = []
    warm_full_peak = 0
    last_summary = None
    sc_warm = None
    for i in range(repeat):
        mx.clear_cache()
        _reset_peak_memory(mx)
        t0 = time.perf_counter()
        sc = SweepScreener(
            cut,
            first,
            list(spec["universes"]),
            list(spec["neutralizations"]),
            trade_at=sweep_args.trade_at,
            sub_universes=not sweep_args.no_sub_universes,
            eval_start=eval_start,
            backend=be,
        )
        _, summary = sc.screen(variants, candidates, sweep_args, config)
        warm_full_runs.append(time.perf_counter() - t0)
        warm_full_timings.append(summary["timing"])
        warm_full_peak = max(
            warm_full_peak, summary["peak_memory_bytes"], _get_peak_memory(mx)
        )
        last_summary = summary
        if i == repeat - 1:
            sc_warm = sc
        else:
            del sc
    mx.clear_cache()

    # 3) Warm Screen-Only: 复用上一次已建好的 SweepScreener（setup 与字段已在 GPU 上，测纯算力吞吐）
    warm_screen_runs = []
    warm_screen_peak = 0
    for _ in range(repeat):
        mx.clear_cache()
        _reset_peak_memory(mx)
        sc_warm.seconds.clear()
        sc_warm.seconds["setup"] = 0.0
        t0 = time.perf_counter()
        _, summary = sc_warm.screen(variants, candidates, sweep_args, config)
        warm_screen_runs.append(time.perf_counter() - t0)
        warm_screen_peak = max(
            warm_screen_peak, summary["peak_memory_bytes"], _get_peak_memory(mx)
        )
    del sc_warm
    mx.clear_cache()

    med_full = statistics.median(warm_full_runs)
    med_screen = statistics.median(warm_screen_runs)
    median_stage_timing = {
        k: statistics.median(t[k] for t in warm_full_timings)
        for k in warm_full_timings[0]
    }

    return (
        {
            "scale": scale_name,
            "exprs": n_exprs,
            "sims": n_sims,
            "eval_shape": [int(cut.stop - eval_start), int(cut.shape[1])],
            "is_shape": [int(cut.stop - first), int(cut.shape[1])],
            "panel_ensure_seconds": ensure_s,
            "backend_init_seconds": backend_init_s,
            "cold_total_seconds": cold_total_s,
            "cold_timing": cold_timing,
            "cold_peak_memory_bytes": cold_peak_mem,
            "warm_full_runs": warm_full_runs,
            "warm_full_median_seconds": med_full,
            "warm_full_sims_per_sec": n_sims / med_full,
            "warm_full_exprs_per_sec": n_exprs / med_full,
            "warm_full_timing_median": median_stage_timing,
            "warm_full_peak_memory_bytes": warm_full_peak,
            "warm_screen_runs": warm_screen_runs,
            "warm_screen_median_seconds": med_screen,
            "warm_screen_sims_per_sec": n_sims / med_screen,
            "warm_screen_exprs_per_sec": n_exprs / med_screen,
            "warm_screen_peak_memory_bytes": warm_screen_peak,
            "gpu_screened": last_summary["gpu_screened"],
            "gpu_dropped": last_summary["gpu_dropped"],
            "cpu_rechecked": last_summary["cpu_rechecked"],
            "fallback_count": last_summary["fallback_count"],
            "fallback_reasons": last_summary["fallback_reasons"],
            "batches": last_summary["batches"],
        },
        be,
    )


# ---- 精细分阶段剖析 ---------------------------------------------------------------


def profile_setup(backend, cut, first, universes, neutralizations, trade_at="open"):
    """逐子步剖析 `_MarketState.__init__` 耗时、显存与上传字节。"""
    from ashare.factor.groupbt import api as groupbt_api
    from ashare.factor.groupbt.weights import cap_buckets

    mx = backend.mx
    t_is = int(cut.stop - first)
    n_cols = int(cut.shape[1])
    sub = {}

    t0 = time.perf_counter()
    price = groupbt_api._adjusted(cut, trade_at)
    sub["adjusted_price_ffill"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    fwd = groupbt_api._forward_return(price)
    r_exec = fwd[first + 1 : cut.stop - 1]
    r_exec_clean = np.where(np.isfinite(r_exec), r_exec, 0.0).astype(np.float32)
    sub["forward_return_clean"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    ind_raw = np.asarray(cut["industry"][first:], dtype=np.int64)
    known = np.unique(ind_raw[ind_raw > 0])
    n_groups = int(known.size)
    codes = np.where(ind_raw > 0, np.searchsorted(known, ind_raw), -1)
    valid_ind = codes >= 0
    row_off = np.arange(t_is, dtype=np.int32)[:, None] * n_groups
    flat_ind = np.where(
        valid_ind, row_off + codes.astype(np.int32), t_is * n_groups
    ).reshape(-1)
    ind_flat_gpu = mx.array(np.ascontiguousarray(flat_ind))
    ind_valid_gpu = mx.array(np.ascontiguousarray(valid_ind), dtype=mx.bool_)
    sub["industry_index_prep"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    mv = np.asarray(cut["total_market_cap"][first:], dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        lc = np.where(mv > 0, np.log(mv), np.nan)
    logcap_gpu = backend.upload(lc)
    sub["logcap_prep_upload"] = time.perf_counter() - t0

    # 额外单独测量 cap_buckets(lc, 10)（当开启 neutralize=cap 时的开销）
    t0 = time.perf_counter()
    buckets = cap_buckets(lc, 10)
    valid_cap = buckets >= 0
    row_off_c = np.arange(t_is, dtype=np.int32)[:, None] * 10
    flat_cap = np.where(
        valid_cap, row_off_c + buckets.astype(np.int32), t_is * 10
    ).reshape(-1)
    cap_flat_gpu = mx.array(np.ascontiguousarray(flat_cap))
    cap_valid_gpu = mx.array(np.ascontiguousarray(valid_cap), dtype=mx.bool_)
    mx.eval(cap_flat_gpu, cap_valid_gpu)
    cap_setup_extra_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    pools_meta = {}
    to_eval = [ind_flat_gpu, ind_valid_gpu, logcap_gpu]
    upload_bytes = flat_ind.nbytes + valid_ind.nbytes + 4 * t_is * n_cols
    all_specs = []
    for u in universes:
        ps = (
            max(str(cut.dates[first]), groupbt_api.TOP1800_START)
            if u == "TOP1800"
            else str(cut.dates[first])
        )
        for name in (u, *groupbt_api.NESTED[u]):
            if (name, ps) not in all_specs:
                all_specs.append((name, ps))

    umask_s = 0.0
    compact_s = 0.0
    for name, ps in all_specs:
        tu = time.perf_counter()
        mask_full = groupbt_api.universe_mask(cut, name, ps)[first:]
        umask_s += time.perf_counter() - tu

        tc = time.perf_counter()
        active_cols = np.flatnonzero(mask_full.any(axis=0)).astype(np.int32)
        mask_c = np.ascontiguousarray(mask_full[:, active_cols], dtype=bool)
        r_c = np.ascontiguousarray(r_exec_clean[:, active_cols], dtype=np.float32)
        last_m = np.ascontiguousarray(mask_full[-1], dtype=bool)
        arrs = (
            mx.array(active_cols),
            mx.array(mask_c, dtype=mx.bool_),
            mx.array(r_c),
            mx.array(last_m, dtype=mx.bool_),
        )
        to_eval.extend(arrs)
        compact_s += time.perf_counter() - tc
        upload_bytes += active_cols.nbytes + mask_c.nbytes + r_c.nbytes + last_m.nbytes
        pools_meta[name] = {
            "n_active": int(active_cols.size),
            "last_count": int(last_m.sum()),
            "pool_panel_bytes_f32": 4 * t_is * int(active_cols.size),
        }
    sub["universe_mask_cpu"] = umask_s
    sub["pool_compact_array"] = compact_s

    t0 = time.perf_counter()
    backend.evaluate(*to_eval)
    sub["gpu_eval_sync"] = time.perf_counter() - t0

    total_s = sum(sub.values())

    # 同时实测当前 `_MarketState(...)` 实际构造耗时（优化后会显著低于上面的基线分步）
    from ashare.factor.mining.gpu.sweep import _MarketState

    mx.clear_cache()
    t_actual0 = time.perf_counter()
    actual_mkt = _MarketState(
        backend,
        cut,
        first,
        list(universes),
        list(neutralizations),
        trade_at=trade_at,
        sub_universes=True,
    )
    actual_s = time.perf_counter() - t_actual0
    actual_mem = backend.active_memory()
    has_suite = getattr(actual_mkt, "suite", None) is not None
    del actual_mkt
    mx.clear_cache()

    return {
        "actual_seconds": actual_s,
        "has_kernel_suite": has_suite,
        "actual_active_memory_bytes": actual_mem,
        "baseline_ref_total_seconds": total_s,
        "total_seconds": actual_s,
        "substeps_seconds": sub,
        "extra_cap_buckets_seconds": cap_setup_extra_s,
        "n_industry_groups": n_groups,
        "pools": pools_meta,
        "upload_bytes": int(upload_bytes),
        "effective_gb_s": upload_bytes / actual_s / 1e9 if actual_s > 0 else 0.0,
        "active_memory_bytes": actual_mem,
    }


def profile_field_upload(backend, cut, eval_start, field_names, *, screener=None):
    """逐字段剖析 `_field` 上传：切片、f64 转拷、f32 清洗+mx.array、range_flag、eval 同步。"""
    mx = backend.mx
    eval_rows = int(cut.stop - eval_start)
    n_cols = int(cut.shape[1])
    panel_bytes_f32 = 4 * eval_rows * n_cols
    breakdown = Counter()
    per_field = {}
    uploaded = {}

    for name in sorted(field_names):
        t0 = time.perf_counter()
        raw = np.asarray(cut[name])
        sliced = raw[eval_start:]
        t1 = time.perf_counter()
        arr_f64 = np.asarray(sliced, dtype=np.float64)
        t2 = time.perf_counter()
        gpu_arr = backend.upload(arr_f64)
        t3 = time.perf_counter()
        flag = backend.range_flag(gpu_arr)
        t4 = time.perf_counter()
        backend.evaluate(gpu_arr, flag)
        t5 = time.perf_counter()
        breakdown["slice"] += t1 - t0
        breakdown["f64_cast"] += t2 - t1
        breakdown["upload_f32_mx"] += t3 - t2
        breakdown["range_flag_build"] += t4 - t3
        breakdown["eval_sync"] += t5 - t4
        per_field[name] = {
            "src_dtype": str(raw.dtype),
            "total_ms": 1e3 * (t5 - t0),
            "upload_ms": 1e3 * (t3 - t2),
            "eval_sync_ms": 1e3 * (t5 - t4),
        }
        uploaded[name] = (gpu_arr, flag)

    total_s = sum(breakdown.values())
    total_bytes = len(field_names) * panel_bytes_f32

    # 对比实验：直接 float32 切片 + 单次 batched mx.eval（避免 18 次 sync 和 f64 中间副本）
    mx.clear_cache()
    t0 = time.perf_counter()
    batched_arrs = []
    batched_flags = []
    for name in sorted(field_names):
        sliced = np.asarray(cut[name])[eval_start:]
        a32 = np.asarray(sliced, dtype=np.float32)
        if not a32.flags.c_contiguous:
            a32 = np.ascontiguousarray(a32)
        g = mx.array(a32)
        g = mx.where(
            mx.isfinite(g, stream=backend.stream), g, np.nan, stream=backend.stream
        )
        f = backend.range_flag(g)
        batched_arrs.append(g)
        batched_flags.append(f)
    backend.evaluate(*batched_arrs, *batched_flags)
    batched_direct_s = time.perf_counter() - t0
    del batched_arrs, batched_flags
    mx.clear_cache()

    actual_preload_s = None
    if screener is not None and hasattr(screener, "_preload_fields"):
        screener._fields.clear()
        mx.clear_cache()
        t0 = time.perf_counter()
        screener._preload_fields(sorted(field_names))
        actual_preload_s = time.perf_counter() - t0
        screener._fields.clear()
        mx.clear_cache()

    return {
        "n_fields": len(field_names),
        "panel_bytes_f32": panel_bytes_f32,
        "total_bytes_f32": total_bytes,
        "actual_preload_seconds": actual_preload_s,
        "actual_preload_gb_s": (
            total_bytes / actual_preload_s / 1e9 if actual_preload_s else None
        ),
        "total_seconds": actual_preload_s if actual_preload_s is not None else total_s,
        "baseline_ref_seconds": total_s,
        "effective_gb_s": (
            total_bytes / (actual_preload_s or total_s) / 1e9
            if (actual_preload_s or total_s) > 0
            else 0.0
        ),
        "substeps_seconds": dict(breakdown),
        "batched_direct_f32_seconds": batched_direct_s,
        "batched_direct_gb_s": total_bytes / batched_direct_s / 1e9
        if batched_direct_s > 0
        else 0.0,
        "per_field_ms": per_field,
    }, uploaded


def _prepare_eval_roots(screener, exprs):
    """按 SweepScreener 自身流程预处理字段并执行可选窥孔降阶（兼容优化前后）。"""
    if hasattr(screener, "_preload_fields"):
        needed = []
        for e in exprs:
            if hasattr(screener, "_check_syntax"):
                reason, fnames = screener._check_syntax(e)
                if reason is not None:
                    raise RuntimeError(f"表达式不支持 GPU：{reason}")
                needed.extend(fnames)
            else:
                needed.extend(e.fields)
        screener._preload_fields(needed)
    else:
        for e in exprs:
            reason = screener.unsupported(e)
            if reason is not None:
                raise RuntimeError(f"表达式不支持 GPU：{reason}")

    if hasattr(screener, "_lower"):
        lowered = []
        seen = set()
        for e in exprs:
            node = screener._lower(e)
            while (
                node.op == "negate"
                and len(node.args) == 1
                and node.args[0].op != "constant"
            ):
                node = node.args[0]
            if node.digest not in seen:
                seen.add(node.digest)
                lowered.append(node)
        return lowered
    return list(exprs)


def profile_expression_eval(screener, variants, peak_bw):
    """同步逐算子剖析表达式求值，并对比无中间同步的整批异步求值耗时。"""
    from ashare.factor.engine import _schedule
    from ashare.factor.mining.gpu.sweep import _ELEM, _FAILED

    be = screener.backend
    mx = be.mx
    raw_exprs = [v.expression for v in variants.values()]
    exprs = _prepare_eval_roots(screener, raw_exprs)

    order, uses = _schedule(exprs)
    for r in exprs:
        uses[r.digest] += 1
    want = Counter(r.digest for r in exprs)
    inline, refs = screener._plan(order, uses, want)
    panel_bytes = 4 * screener.shape[0] * screener.shape[1]

    # A) 整批异步求值（按 8 条根分块 mx.eval，避免全图同时驻留撑爆 24 GB 统一内存）
    mx.clear_cache()
    _reset_peak_memory(mx)
    live = Counter(want)
    for leaves in refs.values():
        for d in leaves:
            live[d] += 1
    memo, root_vals = {}, {}
    t0 = time.perf_counter()
    for node in order:
        d = node.digest
        if d in inline or node.op == "constant":
            continue
        if node.op == "field":
            val = screener._fields[dict(node.params)["value"]]
        else:
            leaves = refs[d]
            nargs = [memo[x] for x in leaves]
            val = screener._compute_node(node, dict(node.params), inline, leaves, nargs)
            for x in leaves:
                live[x] -= 1
                if live[x] == 0:
                    del memo[x]
        memo[d] = val
        if d in want and d not in root_vals:
            root_vals[d] = val
            live[d] -= want[d]
            if live[d] == 0:
                del memo[d]
    t_graph = time.perf_counter() - t0
    root_items = list(root_vals.items())
    chunk_size = 8
    for i in range(0, len(root_items), chunk_size):
        chunk = root_items[i : i + chunk_size]
        to_eval = []
        for _, v in chunk:
            if v is not _FAILED:
                to_eval.extend((v[0], v[1]))
        be.evaluate(*to_eval)
        for k, _ in chunk:
            root_vals.pop(k, None)
    del root_items, memo
    async_eval_s = time.perf_counter() - t0
    async_peak_mem = _get_peak_memory(mx)
    mx.clear_cache()

    # B) 逐节点同步剖析（兼容窥孔内部算子与融合内核；分开算子与 range_flag 耗时）
    mx.clear_cache()
    live2 = Counter(want)
    for leaves in refs.values():
        for d in leaves:
            live2[d] += 1
    memo2 = {}
    op_time = Counter()
    op_count = Counter()
    op_bytes = Counter()
    range_flag_time = 0.0
    range_flag_count = 0

    for node in order:
        d = node.digest
        if d in inline or node.op == "constant":
            continue
        params = dict(node.params)
        if node.op == "field":
            val = screener._fields[params["value"]]
        else:
            leaves = refs[d]
            nargs = [memo2[x] for x in leaves]
            bucket = _op_bucket(node)
            n_in = len(leaves)
            if node.op in _ELEM or hasattr(screener, "_lower"):
                t_a = time.perf_counter()
                value, flag = screener._compute_node(
                    node, params, inline, leaves, nargs
                )
                be.evaluate(value, flag)
                dt = time.perf_counter() - t_a
                op_time[bucket] += dt
                op_count[bucket] += 1
                op_bytes[bucket] += (n_in + 1) * panel_bytes
                val = (value, flag)
            else:
                from ashare.factor.mining.gpu.backend import supported_node

                by = {x: a for x, a in zip(leaves, nargs, strict=True)}
                call_args = [screener._as_gpu_arg(a, by) for a in node.args]
                t_a = time.perf_counter()
                if supported_node(node.op, params):
                    value = be.compute(node.op, params, call_args, screener.shape)
                else:
                    value = screener._compute_extra(node.op, params, call_args)
                be.evaluate(value)
                t_b = time.perf_counter()
                flag = be.any_flag([be.range_flag(value), *(a[1] for a in nargs)])
                be.evaluate(flag)
                t_c = time.perf_counter()
                op_time[bucket] += t_b - t_a
                op_count[bucket] += 1
                op_bytes[bucket] += (n_in + 1) * panel_bytes
                range_flag_time += t_c - t_b
                range_flag_count += 1
                val = (value, flag)
            for x in leaves:
                live2[x] -= 1
                if live2[x] == 0:
                    del memo2[x]
        memo2[d] = val
        if d in want:
            live2[d] -= want[d]
            if live2[d] == 0:
                del memo2[d]
    del memo2
    mx.clear_cache()

    sync_op_sum = sum(op_time.values())
    sync_total = sync_op_sum + range_flag_time
    total_min_bytes = sum(op_bytes.values()) + range_flag_count * panel_bytes
    by_op = {}
    for bucket, sec in sorted(op_time.items(), key=lambda kv: -kv[1]):
        b = op_bytes[bucket]
        gb_s = b / sec / 1e9 if sec > 0 else 0.0
        by_op[bucket] = {
            "count": int(op_count[bucket]),
            "seconds": sec,
            "ms_per_call": 1e3 * sec / op_count[bucket],
            "min_bytes": int(b),
            "effective_gb_s": gb_s,
            "pct_of_peak_bw": 100.0 * gb_s / (peak_bw / 1e9) if peak_bw > 0 else 0.0,
        }
    if range_flag_count > 0:
        rf_bytes = range_flag_count * panel_bytes
        rf_gb_s = rf_bytes / range_flag_time / 1e9 if range_flag_time > 0 else 0.0
        by_op["range_flag"] = {
            "count": int(range_flag_count),
            "seconds": range_flag_time,
            "ms_per_call": 1e3 * range_flag_time / max(1, range_flag_count),
            "min_bytes": int(rf_bytes),
            "effective_gb_s": rf_gb_s,
            "pct_of_peak_bw": 100.0 * rf_gb_s / (peak_bw / 1e9) if peak_bw > 0 else 0.0,
        }

    return {
        "exprs": len(raw_exprs),
        "unique_eval_roots": len(exprs),
        "materialized_nodes": sum(op_count.values()),
        "graph_build_seconds": t_graph,
        "async_eval_seconds": async_eval_s,
        "sync_ops_only_seconds": sync_op_sum,
        "sync_range_flag_seconds": range_flag_time,
        "sync_total_seconds": sync_total,
        "async_peak_memory_bytes": async_peak_mem,
        "total_min_bytes": int(total_min_bytes),
        "async_effective_gb_s": total_min_bytes / async_eval_s / 1e9
        if async_eval_s > 0
        else 0.0,
        "lower_bound_seconds": total_min_bytes / peak_bw if peak_bw > 0 else 0.0,
        "by_op": by_op,
    }


def _eval_signals_subset(screener, variants, digests):
    """只求值给定 digests 的信号并物化到 GPU，控制常驻显存。"""
    from ashare.factor.engine import _schedule

    raw_exprs = [variants[d].expression for d in digests]
    if hasattr(screener, "_lower"):
        nodes = [screener._lower(e) for e in raw_exprs]
        digest_map = {
            orig_d: n.digest for orig_d, n in zip(digests, nodes, strict=True)
        }
    else:
        nodes = raw_exprs
        digest_map = {orig_d: orig_d for orig_d in digests}

    order, uses = _schedule(nodes)
    for r in nodes:
        uses[r.digest] += 1
    want = Counter(r.digest for r in nodes)
    inline, refs = screener._plan(order, uses, want)
    live = Counter(want)
    for leaves in refs.values():
        for d in leaves:
            live[d] += 1
    memo, root_vals = {}, {}
    for node in order:
        d = node.digest
        if d in inline or node.op == "constant":
            continue
        if node.op == "field":
            val = screener._fields[dict(node.params)["value"]]
        else:
            leaves = refs[d]
            nargs = [memo[x] for x in leaves]
            val = screener._compute_node(node, dict(node.params), inline, leaves, nargs)
            for x in leaves:
                live[x] -= 1
                if live[x] == 0:
                    del memo[x]
        memo[d] = val
        if d in want and d not in root_vals:
            root_vals[d] = val
            live[d] -= want[d]
            if live[d] == 0:
                del memo[d]
    del memo
    to_eval = []
    for v in root_vals.values():
        to_eval.extend((v[0], v[1]))
    screener.backend.evaluate(*to_eval)
    return {orig_d: root_vals[digest_map[orig_d]] for orig_d in digests}


def profile_backtest_stages(screener, variants, candidates, peak_bw):
    """精细剖析 `_score_signal` 的每个子阶段 + per-expr sync vs batched sync 对比。"""
    from ashare.factor.groupbt.weights import cap_buckets
    from ashare.factor.mining.gpu.sweep import _host_metrics

    be = screener.backend
    mx, s = be.mx, be.stream
    mkt = screener.market

    by_digest = defaultdict(list)
    for r in candidates:
        by_digest[r["digest"]].append(r)
    digests = list(by_digest.keys())

    # 检测是否启用融合内核（SweepKernelSuite）
    use_fused = (
        getattr(mkt, "suite", None) is not None
        and hasattr(mkt, "neutralize_all")
        and hasattr(mkt, "simulate_pool_batch")
    )
    has_baseline_methods = all(
        hasattr(mkt, m)
        for m in (
            "group_demean",
            "vector_neut",
            "normalize_pool",
            "decay_weights",
            "simulate_pool",
        )
    )
    if not use_fused and not has_baseline_methods:
        total_bt = 0.0
        for i in range(0, len(digests), 8):
            chunk = digests[i : i + 8]
            rv = _eval_signals_subset(screener, variants, chunk)
            t0 = time.perf_counter()
            for d in chunk:
                if hasattr(screener, "_score_signal"):
                    screener._score_signal(rv[d], by_digest[d])
            total_bt += time.perf_counter() - t0
            del rv
            mx.clear_cache()
        return {
            "mode": "fused_opaque",
            "total_seconds": total_bt,
            "note": "_MarketState baseline methods replaced by fused implementation",
        }

    is_bytes = 4 * mkt.t_is * mkt.n_cols
    stage_t = Counter()
    stage_c = Counter()
    stage_b = Counter()

    if use_fused:
        # 1F) 融合内核逐阶段同步剖析（neutralize_all -> normalize_pool -> simulate_pool_batch）
        for i in range(0, len(digests), 8):
            chunk = digests[i : i + 8]
            chunk_vals = _eval_signals_subset(screener, variants, chunk)
            for d in chunk:
                sig_arr, flag = chunk_vals.pop(d)
                rows = by_digest[d]

                t0 = time.perf_counter()
                be.evaluate(flag)
                bad = bool(flag.item())
                stage_t["flag_eval_item"] += time.perf_counter() - t0
                stage_c["flag_eval_item"] += 1
                if bad:
                    del sig_arr, flag
                    continue

                sig_is = (
                    sig_arr[screener.is_offset :] if screener.is_offset > 0 else sig_arr
                )
                neuts = {r["neutralize"] for r in rows}

                t0 = time.perf_counter()
                neut_arrays = mkt.neutralize_all(sig_is, neuts)
                be.evaluate(*neut_arrays.values())
                nk_label = "neutralize_all[" + "+".join(sorted(neuts)) + "]"
                stage_t[nk_label] += time.perf_counter() - t0
                stage_c[nk_label] += 1
                # 读 sig(4B) + codes(1B) + logcap(4B) + 写 2×out(8B) ≈ 4.25× IS panel
                stage_b[nk_label] += int(4.25 * is_bytes)

                last_sig = sig_is[-1]
                cov_gpu = {}
                for u in {r["universe"] for r in rows}:
                    ps = mkt.pool_start_for[u]
                    pinfo = mkt.pools[(u, ps)]
                    if pinfo["last_count"] > 0:
                        t0 = time.perf_counter()
                        cnt = mx.sum(
                            mx.isfinite(last_sig, stream=s) & pinfo["last_mask"],
                            stream=s,
                        )
                        c_val = cnt.astype(mx.float32) / float(pinfo["last_count"])
                        be.evaluate(c_val)
                        stage_t["coverage"] += time.perf_counter() - t0
                        stage_c["coverage"] += 1
                        cov_gpu[u] = c_val

                by_neut_pool = {}
                for r in rows:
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
                    name = pool_key[0]
                    pinfo = mkt.pools[pool_key]
                    p_bytes = 4 * mkt.t_is * pinfo["n_active"]

                    t0 = time.perf_counter()
                    wn = mkt.normalize_pool(neut_arrays[neut], pinfo)
                    be.evaluate(wn)
                    kn = f"normalize_pool[{name}]"
                    stage_t[kn] += time.perf_counter() - t0
                    stage_c[kn] += 1
                    stage_b[kn] += int(2.25 * p_bytes)

                    t0 = time.perf_counter()
                    pnls, tos, actives = mkt.simulate_pool_batch(wn, pinfo, cfgs)
                    be.evaluate(pnls, tos, actives)
                    kb = f"weight_backtest[{len(cfgs)}cfg,{name}]"
                    stage_t[kb] += time.perf_counter() - t0
                    stage_c[kb] += 1
                    # 单次读 w_norm + r_exec = 2× pool panel
                    stage_b[kb] += 2 * p_bytes
                    sim_batches.append((cfgs, pnls, tos, actives))
                    del wn

                t0 = time.perf_counter()
                _ = {u: float(v.item()) for u, v in cov_gpu.items()}
                n_res = 0
                for cfgs, pnls, tos, actives in sim_batches:
                    pnls_np = np.asarray(pnls, dtype=np.float64)
                    tos_np = np.asarray(tos, dtype=np.float64)
                    acts_np = np.asarray(actives, dtype=bool)
                    for idx_c in range(len(cfgs)):
                        _host_metrics(pnls_np[idx_c], tos_np[idx_c], acts_np[idx_c])
                        n_res += 1
                stage_t["host_readback_and_metrics"] += time.perf_counter() - t0
                stage_c["host_readback_and_metrics"] += n_res
                del sig_arr, flag, sig_is, neut_arrays, sim_batches
            mx.clear_cache()

        # 2F) 额外微基准 + sync 批处理实验（融合内核，测试 batch_k = 1, 2, 4, 8, 16）
        sample_digests = digests[: min(16, len(digests))]
        sample_vals = _eval_signals_subset(screener, variants, sample_digests)
        extra_micro = {}
        mv = np.asarray(
            screener.cut["total_market_cap"][screener.first :], dtype=np.float64
        )
        with np.errstate(invalid="ignore", divide="ignore"):
            lc = np.where(mv > 0, np.log(mv), np.nan)
        tmp_eval = []
        cap_st = mkt._group_state(cap_buckets(lc, 10), 10, tmp_eval)
        be.evaluate(*tmp_eval)
        cap_n = min(10, len(sample_digests))
        t0 = time.perf_counter()
        for d in sample_digests[:cap_n]:
            sig_is = (
                sample_vals[d][0][screener.is_offset :]
                if screener.is_offset > 0
                else sample_vals[d][0]
            )
            out_c = mkt.group_demean(sig_is, cap_st)
            be.evaluate(out_c)
        dt_cap = (time.perf_counter() - t0) / cap_n
        extra_micro["group_demean[cap]_ms_per_call"] = 1e3 * dt_cap
        extra_micro["group_demean[cap]_gb_s"] = 2.25 * is_bytes / dt_cap / 1e9
        del cap_st, tmp_eval

        first_u = candidates[0]["universe"]
        ps0 = mkt.pool_start_for[first_u]
        pinfo_main = mkt.pools[(first_u, ps0)]
        sample_w = mkt.normalize_pool(
            sample_vals[sample_digests[0]][0][screener.is_offset :], pinfo_main
        )
        be.evaluate(sample_w)
        for label_cfg, cfgs_test in (
            ("3cfg_r1", [(0, 1), (6, 1), (12, 1)]),
            ("6cfg_r1_r5", [(0, 1), (6, 1), (12, 1), (0, 5), (6, 5), (12, 5)]),
        ):
            t0 = time.perf_counter()
            for _ in range(10):
                res = mkt.simulate_pool_batch(sample_w, pinfo_main, cfgs_test)
                be.evaluate(*res)
            dt_r = (time.perf_counter() - t0) / 10
            extra_micro[f"weight_bt[{label_cfg},{first_u}]_ms_per_call"] = 1e3 * dt_r
        del sample_w
        mx.clear_cache()

        sync_experiment = {}
        for batch_k in (1, 2, 4, 8, 16):
            mx.clear_cache()
            _reset_peak_memory(mx)
            t0 = time.perf_counter()
            n_syncs = 0
            for start_i in range(0, len(sample_digests), batch_k):
                chunk = sample_digests[start_i : start_i + batch_k]
                to_eval_batch = []
                queued = []
                for d in chunk:
                    flag, cov_gpu, sim_batches = screener._queue_score(
                        sample_vals[d], by_digest[d]
                    )
                    to_eval_batch.append(flag)
                    to_eval_batch.extend(v for v in cov_gpu.values() if v is not None)
                    for _, _, _, pnls, tos, acts in sim_batches:
                        to_eval_batch.extend((pnls, tos, acts))
                    queued.append(sim_batches)
                be.evaluate(*to_eval_batch)
                n_syncs += 1
                for sim_batches in queued:
                    for _, _, cfgs, pnls, tos, acts in sim_batches:
                        pnls_np = np.asarray(pnls, dtype=np.float64)
                        tos_np = np.asarray(tos, dtype=np.float64)
                        acts_np = np.asarray(acts, dtype=bool)
                        for idx_c in range(len(cfgs)):
                            _host_metrics(pnls_np[idx_c], tos_np[idx_c], acts_np[idx_c])
                del to_eval_batch, queued
            elapsed = time.perf_counter() - t0
            sync_experiment[f"batch_k={batch_k}"] = {
                "sample_exprs": len(sample_digests),
                "seconds": elapsed,
                "scaled_full_seconds": elapsed * len(digests) / len(sample_digests),
                "sync_calls": n_syncs,
                "peak_memory_bytes": _get_peak_memory(mx),
            }
        del sample_vals
        mx.clear_cache()

        stages = {}
        for k, sec in sorted(stage_t.items(), key=lambda kv: -kv[1]):
            b = stage_b.get(k, 0)
            gb_s = b / sec / 1e9 if sec > 0 and b > 0 else 0.0
            stages[k] = {
                "count": int(stage_c[k]),
                "seconds": sec,
                "ms_per_call": 1e3 * sec / max(1, stage_c[k]),
                "min_bytes": int(b),
                "effective_gb_s": gb_s,
                "pct_of_peak_bw": 100.0 * gb_s / (peak_bw / 1e9)
                if peak_bw > 0 and b > 0
                else 0.0,
            }
        total_sync_s = sum(stage_t.values())
        total_min_bytes = sum(stage_b.values())
        return {
            "mode": "detailed_fused",
            "sync_total_seconds": total_sync_s,
            "total_min_bytes": int(total_min_bytes),
            "lower_bound_seconds": total_min_bytes / peak_bw if peak_bw > 0 else 0.0,
            "stages": stages,
            "extra_micro": extra_micro,
            "sync_batch_experiment": sync_experiment,
        }

    # 1) 逐阶段同步剖析（按 8 条分块物化信号，峰值显存 < 2 GiB，覆盖全部 75 条 / 450 sims）
    for i in range(0, len(digests), 8):
        chunk = digests[i : i + 8]
        chunk_vals = _eval_signals_subset(screener, variants, chunk)
        for d in chunk:
            sig_arr, flag = chunk_vals.pop(d)
            rows = by_digest[d]

            t0 = time.perf_counter()
            be.evaluate(flag)
            bad = bool(flag.item())
            stage_t["flag_eval_item"] += time.perf_counter() - t0
            stage_c["flag_eval_item"] += 1
            if bad:
                del sig_arr, flag
                continue

            sig_is = (
                sig_arr[screener.is_offset :] if screener.is_offset > 0 else sig_arr
            )

            neuts = {r["neutralize"] for r in rows}
            neut_arrays = {}
            if "none" in neuts:
                neut_arrays["none"] = sig_is

            ind_demeaned = None
            if "industry" in neuts or "cap+industry" in neuts:
                t0 = time.perf_counter()
                ind_demeaned = mkt.group_demean(sig_is, mkt.ind_state)
                be.evaluate(ind_demeaned)
                stage_t["group_demean[industry]"] += time.perf_counter() - t0
                stage_c["group_demean[industry]"] += 1
                # 读 x (4B) + flat_idx (4B) + valid (1B) + 写 out (4B) ≈ 3.25× panel
                stage_b["group_demean[industry]"] += int(3.25 * is_bytes)
            if "industry" in neuts:
                neut_arrays["industry"] = ind_demeaned

            if "cap+industry" in neuts:
                t0 = time.perf_counter()
                ci = mkt.vector_neut(ind_demeaned, mkt.logcap)
                be.evaluate(ci)
                stage_t["vector_neut[cap+industry]"] += time.perf_counter() - t0
                stage_c["vector_neut[cap+industry]"] += 1
                # 读 x + logcap + 写 out = 3× panel
                stage_b["vector_neut[cap+industry]"] += 3 * is_bytes
                neut_arrays["cap+industry"] = ci

            last_sig = sig_is[-1]
            cov_gpu = {}
            for u in {r["universe"] for r in rows}:
                ps = mkt.pool_start_for[u]
                pinfo = mkt.pools[(u, ps)]
                if pinfo["last_count"] > 0:
                    t0 = time.perf_counter()
                    cnt = mx.sum(
                        mx.isfinite(last_sig, stream=s) & pinfo["last_mask"], stream=s
                    )
                    c_val = cnt.astype(mx.float32) / float(pinfo["last_count"])
                    be.evaluate(c_val)
                    stage_t["coverage"] += time.perf_counter() - t0
                    stage_c["coverage"] += 1
                    cov_gpu[u] = c_val

            norm_cache = {}
            decay_cache = {}
            sim_cache = {}
            for r in rows:
                u = r["universe"]
                ps = mkt.pool_start_for[u]
                neut = r["neutralize"]
                decay = r["decay"]
                reb = r["rebalance"]
                for name in (u, *mkt.sub_names[u]):
                    pkey = (name, ps)
                    pinfo = mkt.pools[pkey]
                    p_bytes = 4 * mkt.t_is * pinfo["n_active"]

                    nkey = (neut, pkey)
                    if nkey not in norm_cache:
                        t0 = time.perf_counter()
                        wn = mkt.normalize_pool(neut_arrays[neut], pinfo)
                        be.evaluate(wn)
                        k = f"normalize_pool[{name}]"
                        stage_t[k] += time.perf_counter() - t0
                        stage_c[k] += 1
                        # 读 full(抽取 M 列) + mask(1B) + 写 w_norm(4B) ≈ 2.25× pool
                        stage_b[k] += int(2.25 * p_bytes)
                        norm_cache[nkey] = wn

                    dkey = (neut, pkey, decay)
                    if dkey not in decay_cache:
                        if decay <= 1:
                            decay_cache[dkey] = norm_cache[nkey]
                        else:
                            t0 = time.perf_counter()
                            wd = mkt.decay_weights(norm_cache[nkey], decay)
                            be.evaluate(wd)
                            k = f"decay_weights[d={decay},{name}]"
                            stage_t[k] += time.perf_counter() - t0
                            stage_c[k] += 1
                            stage_b[k] += 2 * p_bytes
                            decay_cache[dkey] = wd

                    skey = (neut, pkey, decay, reb)
                    if skey not in sim_cache:
                        t0 = time.perf_counter()
                        res = mkt.simulate_pool(decay_cache[dkey], pinfo, reb)
                        be.evaluate(*res)
                        k = f"simulate_pool[r={reb},{name}]"
                        stage_t[k] += time.perf_counter() - t0
                        stage_c[k] += 1
                        # 读 w_dec + r_exec ≈ 2× pool
                        stage_b[k] += 2 * p_bytes
                        sim_cache[skey] = res

            t0 = time.perf_counter()
            _ = {u: float(v.item()) for u, v in cov_gpu.items()}
            for pnl, to, act in sim_cache.values():
                pnl_np = np.asarray(pnl, dtype=np.float64)
                to_np = np.asarray(to, dtype=np.float64)
                act_np = np.asarray(act, dtype=bool)
                _host_metrics(pnl_np, to_np, act_np)
            stage_t["host_readback_and_metrics"] += time.perf_counter() - t0
            stage_c["host_readback_and_metrics"] += len(sim_cache)

            del (
                sig_arr,
                flag,
                sig_is,
                ind_demeaned,
                neut_arrays,
                norm_cache,
                decay_cache,
                sim_cache,
            )
        mx.clear_cache()

    # 2) 额外微基准：group_demean[cap] 与 simulate_pool[r=5] + sync 批处理实验（用 16 条样本信号，显存安全）
    sample_digests = digests[: min(16, len(digests))]
    sample_vals = _eval_signals_subset(screener, variants, sample_digests)

    extra_micro = {}
    mv = np.asarray(
        screener.cut["total_market_cap"][screener.first :], dtype=np.float64
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        lc = np.where(mv > 0, np.log(mv), np.nan)
    if hasattr(mkt, "_group_state"):
        tmp_cap_eval = []
        cap_st = mkt._group_state(cap_buckets(lc, 10), 10, tmp_cap_eval)
        be.evaluate(*tmp_cap_eval)
    else:
        cap_st = mkt._group_index(cap_buckets(lc, 10), 10)
        be.evaluate(cap_st[0], cap_st[1])
    cap_n = min(10, len(sample_digests))
    t0 = time.perf_counter()
    for d in sample_digests[:cap_n]:
        sig_arr, _ = sample_vals[d]
        sig_is = sig_arr[screener.is_offset :] if screener.is_offset > 0 else sig_arr
        out_c = mkt.group_demean(sig_is, cap_st)
        be.evaluate(out_c)
    dt_cap = (time.perf_counter() - t0) / cap_n
    extra_micro["group_demean[cap]_ms_per_call"] = 1e3 * dt_cap
    extra_micro["group_demean[cap]_gb_s"] = 3.25 * is_bytes / dt_cap / 1e9
    del cap_st

    first_u = candidates[0]["universe"]
    ps0 = mkt.pool_start_for[first_u]
    pinfo_main = mkt.pools[(first_u, ps0)]
    sample_w = mkt.normalize_pool(
        sample_vals[sample_digests[0]][0][screener.is_offset :], pinfo_main
    )
    be.evaluate(sample_w)
    for reb_test in (1, 5):
        t0 = time.perf_counter()
        for _ in range(10):
            res = mkt.simulate_pool(sample_w, pinfo_main, reb_test)
            be.evaluate(*res)
        dt_r = (time.perf_counter() - t0) / 10
        extra_micro[f"simulate_pool[r={reb_test},{first_u}]_ms_per_call"] = 1e3 * dt_r
    del sample_w
    mx.clear_cache()

    # 3) Per-expression mx.eval() sync 同步开销实验（在 16 条已物化信号上对比 batch_k = 1, 2, 4, 8）
    sync_experiment = {}
    for batch_k in (1, 2, 4, 8):
        mx.clear_cache()
        _reset_peak_memory(mx)
        t0 = time.perf_counter()
        n_syncs = 0
        for start_i in range(0, len(sample_digests), batch_k):
            chunk = sample_digests[start_i : start_i + batch_k]
            to_eval_batch = []
            batch_sims = []
            for d in chunk:
                sig_arr, _ = sample_vals[d]
                rows = by_digest[d]
                sig_is = (
                    sig_arr[screener.is_offset :] if screener.is_offset > 0 else sig_arr
                )
                neuts = {r["neutralize"] for r in rows}
                neut_arrays = {}
                ind_dm = (
                    mkt.group_demean(sig_is, mkt.ind_state)
                    if ("industry" in neuts or "cap+industry" in neuts)
                    else None
                )
                if "industry" in neuts:
                    neut_arrays["industry"] = ind_dm
                if "cap+industry" in neuts:
                    neut_arrays["cap+industry"] = mkt.vector_neut(ind_dm, mkt.logcap)
                if "none" in neuts:
                    neut_arrays["none"] = sig_is

                norm_c, dec_c, sim_c = {}, {}, {}
                for r in rows:
                    u = r["universe"]
                    ps = mkt.pool_start_for[u]
                    for name in (u, *mkt.sub_names[u]):
                        pk = (name, ps)
                        nk = (r["neutralize"], pk)
                        if nk not in norm_c:
                            norm_c[nk] = mkt.normalize_pool(
                                neut_arrays[r["neutralize"]], mkt.pools[pk]
                            )
                        dk = (r["neutralize"], pk, r["decay"])
                        if dk not in dec_c:
                            dec_c[dk] = mkt.decay_weights(norm_c[nk], r["decay"])
                        sk = (r["neutralize"], pk, r["decay"], r["rebalance"])
                        if sk not in sim_c:
                            sim_c[sk] = mkt.simulate_pool(
                                dec_c[dk], mkt.pools[pk], r["rebalance"]
                            )
                for pnl, to, act in sim_c.values():
                    to_eval_batch.extend((pnl, to, act))
                batch_sims.append(sim_c)
            be.evaluate(*to_eval_batch)
            n_syncs += 1
            for sim_c in batch_sims:
                for pnl, to, act in sim_c.values():
                    _host_metrics(
                        np.asarray(pnl, dtype=np.float64),
                        np.asarray(to, dtype=np.float64),
                        np.asarray(act, dtype=bool),
                    )
            del to_eval_batch, batch_sims
        elapsed = time.perf_counter() - t0
        sync_experiment[f"batch_k={batch_k}"] = {
            "sample_exprs": len(sample_digests),
            "seconds": elapsed,
            "scaled_full_seconds": elapsed * len(digests) / len(sample_digests),
            "sync_calls": n_syncs,
            "peak_memory_bytes": _get_peak_memory(mx),
        }
    del sample_vals
    mx.clear_cache()

    stages = {}
    for k, sec in sorted(stage_t.items(), key=lambda kv: -kv[1]):
        b = stage_b.get(k, 0)
        gb_s = b / sec / 1e9 if sec > 0 and b > 0 else 0.0
        stages[k] = {
            "count": int(stage_c[k]),
            "seconds": sec,
            "ms_per_call": 1e3 * sec / max(1, stage_c[k]),
            "min_bytes": int(b),
            "effective_gb_s": gb_s,
            "pct_of_peak_bw": 100.0 * gb_s / (peak_bw / 1e9)
            if peak_bw > 0 and b > 0
            else 0.0,
        }

    total_sync_s = sum(stage_t.values())
    total_min_bytes = sum(stage_b.values())
    return {
        "mode": "detailed_baseline",
        "sync_total_seconds": total_sync_s,
        "total_min_bytes": int(total_min_bytes),
        "lower_bound_seconds": total_min_bytes / peak_bw if peak_bw > 0 else 0.0,
        "stages": stages,
        "extra_micro": extra_micro,
        "sync_batch_experiment": sync_experiment,
    }


def profile_select_top(backend, t_live, counts=(450, 2400), keep_top=60, max_corr=0.7):
    """独立剖析 `_select_top` 相关矩阵 GPU matmul 与多轮多样性挑选耗时。"""
    from ashare.factor.mining.gpu.sweep import DEFAULT_CORR_MARGIN

    mx, s = backend.mx, backend.stream
    rng = np.random.default_rng(42)
    out = {}
    corr_cap = min(0.99, float(max_corr) + DEFAULT_CORR_MARGIN)
    for m in counts:
        # 模拟有家族相关性的日收益矩阵
        factors = rng.standard_normal((25, t_live)).astype(np.float64)
        pnls = [factors[i % 25] + rng.standard_normal(t_live) * 0.4 for i in range(m)]

        t0 = time.perf_counter()
        mat = np.stack([np.nan_to_num(p, nan=0.0) for p in pnls]).astype(np.float32)
        t1 = time.perf_counter()
        p = mx.array(mat)
        p = p - mx.mean(p, axis=1, keepdims=True, stream=s)
        norm = mx.sqrt(mx.sum(p * p, axis=1, keepdims=True, stream=s), stream=s)
        safe = mx.where(norm > 0.0, norm, 1.0, stream=s)
        pn = p / safe
        corr_abs = mx.abs(mx.matmul(pn, mx.transpose(pn, stream=s), stream=s), stream=s)
        backend.evaluate(corr_abs)
        t2 = time.perf_counter()
        corr_np = np.asarray(corr_abs, dtype=np.float32)
        t3 = time.perf_counter()
        remaining = list(range(m))
        chosen = []
        while remaining and len(chosen) < keep_top:
            round_picked = []
            next_rem = []
            for i in remaining:
                if len(chosen) < keep_top and all(
                    corr_np[i, j] <= corr_cap for j in round_picked
                ):
                    round_picked.append(i)
                    chosen.append(i)
                else:
                    next_rem.append(i)
            remaining = next_rem
        t4 = time.perf_counter()
        out[str(m)] = {
            "m": m,
            "keep_top": keep_top,
            "total_ms": 1e3 * (t4 - t0),
            "stack_cast_ms": 1e3 * (t1 - t0),
            "gpu_matmul_ms": 1e3 * (t2 - t1),
            "readback_ms": 1e3 * (t3 - t2),
            "python_greedy_ms": 1e3 * (t4 - t3),
        }
    return out


def _print_report(report):
    bw = report["peak_bandwidth_gb_s"]
    print(f"\n=== GPU Sweep Profile ({report['device']}, peak BW = {bw:.1f} GB/s) ===")
    print(f"Data source: {report['source']}")

    print("\n[1] End-to-End Scales")
    print(
        f"{'scale':>6} {'exprs':>5} {'sims':>5} | {'cold(s)':>8} {'warm_full':>9} "
        f"{'full s/s':>9} | {'screen(s)':>9} {'scr s/s':>9} {'scr e/s':>8} | {'peak MiB':>8}"
    )
    for name, row in report["scales"].items():
        cold_str = (
            f"{row['cold_total_seconds']:8.3f}"
            if row["cold_total_seconds"] is not None
            else f"{'—':>8}"
        )
        print(
            f"{name:>6} {row['exprs']:>5} {row['sims']:>5} | "
            f"{cold_str} {row['warm_full_median_seconds']:9.3f} "
            f"{row['warm_full_sims_per_sec']:9.1f} | "
            f"{row['warm_screen_median_seconds']:9.3f} {row['warm_screen_sims_per_sec']:9.1f} "
            f"{row['warm_screen_exprs_per_sec']:8.1f} | "
            f"{row['warm_full_peak_memory_bytes'] / 2**20:8.1f}"
        )

    st = report.get("stages")
    if not st:
        return

    setup = st["setup"]
    ref_ms = 1e3 * setup.get("baseline_ref_total_seconds", setup["total_seconds"])
    print(
        f"\n[2] Setup (_MarketState.__init__): actual={1e3 * setup['total_seconds']:.1f} ms "
        f"(suite={setup.get('has_kernel_suite', False)}, ref_substeps={ref_ms:.1f} ms)"
    )
    for k, v in sorted(setup["substeps_seconds"].items(), key=lambda kv: -kv[1]):
        print(f"  {k:28s} {1e3 * v:8.2f} ms")
    print(
        f"  {'(extra) cap_buckets(10)':28s} {1e3 * setup['extra_cap_buckets_seconds']:8.2f} ms"
    )
    print(f"  pools: {setup['pools']}")

    up = st["upload"]
    ref_up = up.get("baseline_ref_seconds", up["total_seconds"])
    print(
        f"\n[3] Field Upload ({up['n_fields']} fields, {up['total_bytes_f32'] / 2**20:.1f} MiB f32): "
        f"actual={1e3 * up['total_seconds']:.1f} ms ({up['effective_gb_s']:.1f} GB/s, "
        f"ref_serial={1e3 * ref_up:.1f} ms)"
    )
    for k, v in sorted(up["substeps_seconds"].items(), key=lambda kv: -kv[1]):
        print(f"  {k:28s} {1e3 * v:8.2f} ms")
    print(
        f"  {'[alt] direct f32 batched':28s} {1e3 * up['batched_direct_f32_seconds']:8.2f} ms "
        f"({up['batched_direct_gb_s']:.1f} GB/s)"
    )

    ev = st["eval"]
    print(
        f"\n[4] Expression Eval ({ev['exprs']} exprs, {ev['materialized_nodes']} nodes): "
        f"async={1e3 * ev['async_eval_seconds']:.1f} ms "
        f"(sync_sum={1e3 * ev['sync_total_seconds']:.1f} ms, "
        f"BW={ev['async_effective_gb_s']:.1f} GB/s, "
        f"lower_bound={1e3 * ev['lower_bound_seconds']:.1f} ms)"
    )
    print(
        f"  {'operator':28s} {'cnt':>4} {'total ms':>9} {'ms/call':>8} {'GB/s':>7} {'%peak':>6}"
    )
    for op, info in ev["by_op"].items():
        print(
            f"  {op:28s} {info['count']:4d} {1e3 * info['seconds']:9.2f} "
            f"{info['ms_per_call']:8.2f} {info['effective_gb_s']:7.1f} "
            f"{info['pct_of_peak_bw']:5.1f}%"
        )

    bt = st["backtest"]
    if bt.get("mode") in ("detailed_baseline", "detailed_fused"):
        print(
            f"\n[5] Backtest ({bt['mode']}): sync_sum={1e3 * bt['sync_total_seconds']:.1f} ms "
            f"(lower_bound={1e3 * bt['lower_bound_seconds']:.1f} ms)"
        )
        print(
            f"  {'stage':30s} {'cnt':>4} {'total ms':>9} {'ms/call':>8} {'GB/s':>7} {'%peak':>6}"
        )
        for k, info in bt["stages"].items():
            print(
                f"  {k:30s} {info['count']:4d} {1e3 * info['seconds']:9.2f} "
                f"{info['ms_per_call']:8.2f} {info['effective_gb_s']:7.1f} "
                f"{info['pct_of_peak_bw']:5.1f}%"
            )
        print("  extra micro:", {k: round(v, 3) for k, v in bt["extra_micro"].items()})
        print(
            "  sync batching experiment (on 16 materialized signals, scaled to full):"
        )
        for k, info in bt["sync_batch_experiment"].items():
            print(
                f"    {k:12s} {1e3 * info['seconds']:7.1f} ms "
                f"(scaled {1e3 * info['scaled_full_seconds']:7.1f} ms, "
                f"{info['sync_calls']:2d} syncs, peak {info['peak_memory_bytes'] / 2**20:.1f} MiB)"
            )
    else:
        print(f"\n[5] Backtest ({bt.get('mode')}): {1e3 * bt['total_seconds']:.1f} ms")

    sel = st["select_top"]
    print("\n[6] _select_top Correlation Matrix")
    for m, info in sel.items():
        print(
            f"  M={m:>4}: total={info['total_ms']:.2f} ms "
            f"(stack={info['stack_cast_ms']:.2f}, gpu_matmul={info['gpu_matmul_ms']:.2f}, "
            f"readback={info['readback_ms']:.2f}, py_greedy={info['python_greedy_ms']:.2f})"
        )


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="GPU alpha sweep benchmark & stage profiler"
    )
    ap.add_argument(
        "--real",
        action="store_true",
        default=os.environ.get("REAL", "").strip().lower() in ("1", "true", "yes"),
        help="Use real data/cn panel (also enabled by REAL=1 env var)",
    )
    ap.add_argument("--root", default=None, help="Data root directory (with --real)")
    ap.add_argument("--templates", default=None, help="Optional template file path")
    ap.add_argument(
        "--scales",
        default="450,2400",
        help="Comma-separated scales (450,1200,2400,3000)",
    )
    ap.add_argument(
        "--stage-scale", default="450", help="Scale for detailed stage profiling"
    )
    ap.add_argument("--repeat", type=int, default=3, help="Warm benchmark repeats")
    ap.add_argument(
        "--cold-each", action="store_true", help="Run cold backend init for every scale"
    )
    ap.add_argument(
        "--keep-top", type=int, default=60, help="gpu_top cap for benchmark"
    )
    ap.add_argument(
        "--no-stages",
        action="store_true",
        help="Skip detailed synchronous stage profiler",
    )
    ap.add_argument("--t", type=int, default=2439, help="Synthetic total rows")
    ap.add_argument("--n", type=int, default=5929, help="Synthetic total symbols")
    ap.add_argument("--seed", type=int, default=17, help="Synthetic RNG seed")
    ap.add_argument(
        "--out", default=None, help="Optional JSON output path (metrics only)"
    )
    args = ap.parse_args(argv)

    import mlx.core as mx

    from ashare.factor.mining.gpu.sweep import SweepScreener

    lines = _load_template_lines(args.templates)
    panel, source, open_s = load_data(args)
    bw_bytes = peak_bandwidth(mx)

    report = {
        "source": source,
        "panel_open_seconds": open_s,
        "machine": common.machine(),
        "load_before": common.load_avg(),
        "peak_bandwidth_bytes_s": bw_bytes,
        "peak_bandwidth_gb_s": bw_bytes / 1e9,
        "scales": {},
    }

    shared_be = None
    for idx, scale_name in enumerate(
        s.strip() for s in args.scales.split(",") if s.strip()
    ):
        print(
            f"[bench] running scale={scale_name} (repeat={args.repeat})...", flush=True
        )
        res, shared_be = benchmark_scale(
            panel,
            lines,
            scale_name,
            repeat=args.repeat,
            keep_top=args.keep_top,
            shared_backend=shared_be,
            run_cold=(idx == 0 or args.cold_each),
        )
        print(
            f"[bench] scale={scale_name} done: warm_full={res['warm_full_median_seconds']:.2f}s "
            f"({res['warm_full_sims_per_sec']:.1f} sims/s), "
            f"warm_screen={res['warm_screen_median_seconds']:.2f}s "
            f"({res['warm_screen_sims_per_sec']:.1f} sims/s), "
            f"peak={res['warm_full_peak_memory_bytes'] / 2**20:.0f} MiB",
            flush=True,
        )
        report["scales"][scale_name] = res
        report["device"] = shared_be.device
        report["kernel_id"] = shared_be.kernel_id

    if not args.no_stages:
        print(f"[bench] profiling stages on scale={args.stage_scale}...", flush=True)
        variants, candidates, spec = build_workload(lines, args.stage_scale)
        cut, first, eval_start, _ = _prepare_cut(panel, variants)
        field_names = sorted(
            {f for v in variants.values() for f in v.expression.fields}
        )

        mx.clear_cache()
        setup_prof = profile_setup(
            shared_be, cut, first, spec["universes"], spec["neutralizations"]
        )
        print(
            f"[bench]   setup done: {1e3 * setup_prof['total_seconds']:.1f} ms",
            flush=True,
        )
        sc = SweepScreener(
            cut,
            first,
            list(spec["universes"]),
            list(spec["neutralizations"]),
            trade_at="open",
            sub_universes=True,
            eval_start=eval_start,
            backend=shared_be,
        )
        mx.clear_cache()
        upload_prof, _ = profile_field_upload(
            shared_be, cut, eval_start, field_names, screener=sc
        )
        print(
            f"[bench]   upload done: {1e3 * upload_prof['total_seconds']:.1f} ms",
            flush=True,
        )
        mx.clear_cache()
        eval_prof = profile_expression_eval(sc, variants, bw_bytes)
        print(
            f"[bench]   eval done: async={1e3 * eval_prof['async_eval_seconds']:.1f} ms, "
            f"sync_sum={1e3 * eval_prof['sync_total_seconds']:.1f} ms",
            flush=True,
        )
        bt_prof = profile_backtest_stages(sc, variants, candidates, bw_bytes)
        print("[bench]   backtest stages done", flush=True)
        sel_prof = profile_select_top(
            shared_be, sc.market.t_live, counts=(450, 2400), keep_top=args.keep_top
        )
        del sc
        mx.clear_cache()

        report["stages"] = {
            "scale": args.stage_scale,
            "setup": setup_prof,
            "upload": upload_prof,
            "eval": eval_prof,
            "backtest": bt_prof,
            "select_top": sel_prof,
        }

    report["load_after"] = common.load_avg()
    _print_report(report)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=1, default=float)
        )
        print(f"\nSaved JSON report to {out_path}")


if __name__ == "__main__":
    main()
