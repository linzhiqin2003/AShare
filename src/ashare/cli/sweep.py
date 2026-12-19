"""BRAIN 模板粗筛。只在样本内选拔，冻结名单后才另行求值验证。"""

import math
import queue
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from copy import copy
from itertools import batched, product
from pathlib import Path
from time import perf_counter

import numpy as np
import panelops

from ashare.factor import Evaluator, groupbt
from ashare.factor.engine import default_memory_limit
from ashare.factor.groupbt.metrics import performance
from ashare.paths import data_root
from ashare.platform.analysis import CutPanel, finite
from ashare.platform.backtest.engine import WindowPanel
from ashare.platform.config import CHOICES, ops_threads, parallel_budget
from ashare.platform.language import MAX_WINDOW
from ashare.platform.runner import PanelCache
from ashare.platform.storage import _correlation

from . import expressions
from .core import CLIError, calculate, store


def _templates(args):
    sources = list(args.expr or [])
    if args.file:
        text = (
            sys.stdin.read()
            if args.file == "-"
            else Path(args.file).read_text(encoding="utf-8-sig")
        )
        for line in text.splitlines():
            source = line.partition("#")[0].strip()
            if source:
                sources.append(source)
    if not sources:
        raise CLIError("至少提供一个 --expr 或非空 --file")
    variants = {}
    for source in sources:
        rows, _ = expressions.prepare(source)
        for row in rows:
            variants.setdefault(row.expression.digest, row)
    return variants


def _grid(args):
    def choices(value, key):
        items = [v.strip() for v in value.split(",")]
        allowed = [c or "none" for c in CHOICES[key]]
        if any(v not in allowed for v in items):
            raise CLIError(f"{key} 只支持 {', '.join(allowed)}")
        return dict.fromkeys(items)

    def days(value, minimum):
        items = [int(v) for v in value.split(",")]
        if any(not minimum <= v <= MAX_WINDOW for v in items):
            raise CLIError(f"天数须为 {minimum}–{MAX_WINDOW} 之间的整数")
        # 与平台一致：衰减 0、1 对应同一账本。
        return dict.fromkeys(0 if minimum == 0 and v == 1 else v for v in items)

    for key in (
        "min_sharpe",
        "min_fitness",
        "max_turnover",
        "min_sub_sharpe",
        "min_coverage",
        "max_corr",
        "max_library_corr",
    ):
        value = getattr(args, key, None)
        if value is None:
            continue
        if not math.isfinite(value) or (
            key in ("min_coverage", "max_corr", "max_library_corr")
            and not 0 <= value <= 1
        ):
            raise CLIError(f"--{key.replace('_', '-')} 超出有效范围")
    if args.max_turnover < 0 or args.top < 1 or args.validate_top < 0:
        raise CLIError("换手上限、验证数量不能为负，--top 必须为正")
    if args.no_sub_universes and args.min_sub_sharpe is not None:
        raise CLIError("禁用子池时不能要求子池夏普")
    gpu_enabled = bool(getattr(args, "gpu", False))
    gpu_full = getattr(args, "gpu_full", False)
    verify = getattr(args, "cpu_verify", None)
    if gpu_full and (gpu_enabled or args.full):
        raise CLIError("--gpu-full 不能与 --gpu 或 --full 同用")
    if verify is not None:
        if not gpu_full:
            raise CLIError("--cpu-verify 仅在开启 --gpu-full 时有效")
        if verify != "all":
            try:
                valid = verify.isascii() and verify.isdecimal() and int(verify) > 0
            except ValueError:
                valid = False
            if not valid:
                raise CLIError("--cpu-verify 须为正整数或 all")
    gpu_top = getattr(args, "gpu_top", None)
    gpu_margin = getattr(args, "gpu_margin", None)
    if not gpu_enabled and (gpu_top is not None or gpu_margin is not None):
        raise CLIError("--gpu-top 与 --gpu-margin 仅在开启 --gpu 时有效")
    if gpu_top is not None and gpu_top < 1:
        raise CLIError("--gpu-top 必须为正整数")
    if gpu_margin is not None and (not math.isfinite(gpu_margin) or gpu_margin < 0):
        raise CLIError("--gpu-margin 必须是非负有限数")
    return [
        dict(universe=u, neutralize=n, decay=d, rebalance=r)
        for u, n, d, r in product(
            choices(args.universe, "universe"),
            choices(args.neutralize, "group_neutralize"),
            days(args.decay, 0),
            days(args.rebalance, 1),
        )
    ]


def _metrics(result, start, coverage, *, years=None):
    # groupbt 返回含预热的日期轴。统计和相关只传窗口内行，两个模式统一取 weights。
    pnl = result.pnl["weights"][start:]
    values = performance(pnl, result.turnover["weights"][start:])
    sh = finite(values["sharpe"])
    if years is None:
        years = np.asarray(result.dates)[start:].astype("U4")
    returns = [np.nansum(pnl[years == y]) for y in np.unique(years[np.isfinite(pnl)])]
    subs = [
        finite(
            performance(sub.pnl["weights"][start:], sub.turnover["weights"][start:])[
                "sharpe"
            ]
        )
        for sub in result.subs.values()
    ]
    values.update(
        fitness=finite(
            sh * math.sqrt(abs(values["return"]) / max(values["turnover"], 0.125))
        )
        if sh is not None
        else None,
        n_years=len(returns),
        pos_years=sum(int(r > 0) for r in returns),
        sub_sharpe=min(subs) if subs and None not in subs else None,
        coverage=coverage,
    )
    return values


def _passes(values, args):
    if finite(values["sharpe"]) is None or not values["turnover"] <= args.max_turnover:
        return False
    for key in ("sharpe", "fitness", "sub_sharpe", "coverage"):
        limit = getattr(args, "min_" + key)
        if limit is not None and (finite(values[key]) is None or values[key] < limit):
            return False
    return True


def _eval_start(nodes, start):
    """全部表达式的回看窗口均有限时，跳过窗口前冗余历史行（供 GPU 一级粗筛）。"""
    lookbacks = [node.lookback for node in nodes.values()]
    if lookbacks and all(lb is not None for lb in lookbacks):
        return max(0, int(start) - max(lookbacks))
    return 0


def _prepare_window(panel, nodes, window):
    view = copy(panel)
    view.arrays = {}
    cut = CutPanel(view, window[1])
    start = int(np.searchsorted(cut.dates, window[0]))
    if cut.stop - start < 3:
        raise CLIError("研究窗口内交易日不足", 2, "data_unavailable")
    view.end, view.dates = str(cut.dates[-1]), cut.dates
    view.ensure(set(groupbt.FIELDS).union(*(node.fields for node in nodes.values())))
    return view, cut, start


def _simulate(
    panel,
    variants,
    candidates,
    window,
    args,
    timing,
    *,
    prepared=None,
    last_masks_cache=None,
    shared_cache=None,
    audit=None,
):
    # 共享同一个数据版本。截断字段加载边界（含基准、行业等派生列），不让验证使用 IS 的短缓存。
    if not candidates:
        return
    by_digest = {}
    for row in candidates:
        by_digest.setdefault(row["digest"], []).append(row)
    nodes = {key: variants[key].expression for key in by_digest}
    if prepared is None:
        view, cut, start = _prepare_window(panel, nodes, window)
    else:
        view, cut, start = prepared
        missing_fields = set(groupbt.FIELDS).union(
            *(node.fields for node in nodes.values())
        ) - set(view.arrays)
        if missing_fields:
            view.ensure(missing_fields)
    if last_masks_cache is not None:
        last_masks = last_masks_cache
        needed_u = {row["universe"] for row in candidates} - set(last_masks)
        if needed_u:
            last_day = WindowPanel(view, cut.stop - 1, cut.stop)
            for u in needed_u:
                last_masks[u] = groupbt.universe_mask(last_day, u)[0]
    else:
        last_day = WindowPanel(view, cut.stop - 1, cut.stop)
        last_masks = {
            u: groupbt.universe_mask(last_day, u)[0]
            for u in {row["universe"] for row in candidates}
        }
    years_cached = np.asarray(cut.dates)[start:].astype("U4")

    # 求值器自身限制中间数组；weights_only 模式无需 10 组持仓簿，可放宽批次以减少 run_many 重复构市。
    per_expr = (16 if args.full else 10) * math.prod(cut.shape)
    size = max(1, default_memory_limit() // per_expr)
    batches = batched(Evaluator().evaluate_many(nodes, cut), size, strict=False)
    if shared_cache is not None:
        cache_ctx = nullcontext(shared_cache)
    elif len(nodes) > size:
        cache_ctx = groupbt.SharedCache(cut)
    else:
        cache_ctx = nullcontext(None)
    with cache_ctx as active_shared:
        while True:
            tick = perf_counter()
            batch = next(batches, None)
            if batch is None:
                return
            timing["evaluate"] += perf_counter() - tick
            signals = dict(batch)
            rows = [row for key in signals for row in by_digest[key]]
            options = [
                dict(
                    universe=r["universe"],
                    group_neutralize=None
                    if r["neutralize"] == "none"
                    else r["neutralize"],
                    decay=r["decay"],
                    rebalance=r["rebalance"],
                    trade_at=args.trade_at,
                    sub_universes=not args.no_sub_universes,
                    weights_portfolio=True,
                    window=window,
                )
                for r in rows
            ]
            run_kwargs = dict(workers=args.workers, weights_only=not args.full)
            if active_shared is not None:
                run_kwargs["_shared"] = active_shared
            tick = perf_counter()
            results = groupbt.run_many(
                [signals[r["digest"]] for r in rows],
                cut,
                options,
                **run_kwargs,
            )
            timing["backtest"] += perf_counter() - tick
            coverage = {}
            for row, result in zip(rows, results, strict=True):
                key = row["digest"], row["universe"]
                if key not in coverage:
                    mask = last_masks[key[1]]
                    coverage[key] = (
                        float(np.isfinite(signals[key[0]][-1, mask]).mean())
                        if mask.any()
                        else None
                    )
                row_years = (
                    years_cached if len(result.dates) == len(cut.dates) else None
                )
                values = _metrics(result, start, coverage[key], years=row_years)
                if window == groupbt.IS:
                    if audit is not None:
                        audit(row, values, result, start)
                    if _passes(values, args):
                        row["is"] = values
                        row["pnl"] = result.pnl["weights"][start:].copy()
                else:
                    row["validation"] = values
            del batch, signals, results


def _load_library_pnl():
    """只读加载因子库已有条目的样本内日收益序列，供跨轮正交筛选使用。"""
    rows = []
    with store() as database:
        with database.connect() as db:
            entries = db.execute(
                "SELECT id, name, latest FROM entries WHERE latest IS NOT NULL ORDER BY updated DESC"
            ).fetchall()
        for entry in entries:
            with database.open_series(entry["latest"]) as saved:
                if saved is None or "is.dates" not in saved.files:
                    continue
                pnl_key = (
                    "is.pnl.weights"
                    if "is.pnl.weights" in saved.files
                    else "is.pnl.long_short"
                )
                if pnl_key not in saved.files:
                    continue
                rows.append(
                    (
                        entry["id"],
                        entry["name"],
                        np.asarray(saved["is.dates"]),
                        np.asarray(saved[pnl_key], dtype=np.float64),
                    )
                )
    return rows


def _library_corr_for(dates, pnl, lib_rows):
    worst_abs = None
    nearest = None
    for entry_id, name, lib_dates, lib_pnl in lib_rows:
        c = _correlation(dates, pnl, lib_dates, lib_pnl)
        if c is None:
            continue
        ac = abs(c)
        if worst_abs is None or ac > worst_abs:
            worst_abs = ac
            nearest = {"id": entry_id, "name": name, "corr": round(float(c), 4)}
    return (None if worst_abs is None else round(float(worst_abs), 4)), nearest


def _filter_against_library(passed, dates, lib_rows, max_lib_corr):
    if max_lib_corr is None:
        return passed, 0
    kept, rejected = [], 0
    for row in passed:
        worst_abs, nearest = _library_corr_for(dates, row["pnl"], lib_rows)
        if worst_abs is not None and worst_abs > max_lib_corr:
            rejected += 1
            continue
        row["max_library_corr"] = worst_abs
        row["nearest_library"] = nearest
        kept.append(row)
    return kept, rejected


def _select(passed, dates, args, *, lib_rows=None):
    max_lib = getattr(args, "max_library_corr", None)
    lib_rejected = 0
    if max_lib is not None:
        passed, lib_rejected = _filter_against_library(
            passed, dates, lib_rows or [], max_lib
        )
    passed.sort(key=lambda row: -row["is"]["sharpe"])
    selected = []
    for row in passed:
        correlations = [
            abs(c)
            for other in selected
            if (c := _correlation(dates, row["pnl"], dates, other["pnl"])) is not None
        ]
        maximum = max(correlations, default=None)
        if args.max_corr is not None and (
            len(correlations) != len(selected)
            or (maximum is not None and maximum > args.max_corr)
        ):
            continue
        row["max_self_corr"] = maximum
        selected.append(row)
        if len(selected) == args.top:
            break
    for row in passed:
        row.pop("pnl", None)
    return selected, lib_rejected


def _gpu_prefilter(
    panel,
    variants,
    candidates,
    args,
    *,
    _window_cache=None,
    stage2_timing=None,
    simulated_ids=None,
):
    from ashare.factor.mining.gpu.sweep import (
        DEFAULT_GPU_MARGIN,
        GpuUnavailable,
        SweepGpuConfig,
        SweepScreener,
    )

    nodes = {key: variant.expression for key, variant in variants.items()}
    view, cut, start = _prepare_window(panel, nodes, groupbt.IS)
    if _window_cache is not None:
        _window_cache["is"] = (view, cut, start)
    eval_start = _eval_start(nodes, start)
    universes = list(dict.fromkeys(row["universe"] for row in candidates))
    neutralizations = list(dict.fromkeys(row["neutralize"] for row in candidates))
    margin = DEFAULT_GPU_MARGIN if args.gpu_margin is None else args.gpu_margin
    config = SweepGpuConfig(margin=margin, keep_top=args.gpu_top)
    has_quality_gate = any(
        getattr(args, k) is not None
        for k in ("min_sharpe", "min_fitness", "min_sub_sharpe")
    )
    # 仅门槛过滤模式（keep_top is None）下把 GPU 放行块流式交给后台 CPU/Rust 线程重叠复算
    enable_stream = (
        stage2_timing is not None
        and simulated_ids is not None
        and config.keep_top is None
        and has_quality_gate
        and len(candidates) > 0
    )
    try:
        screener = SweepScreener(
            cut,
            start,
            universes,
            neutralizations,
            trade_at=args.trade_at,
            sub_universes=not args.no_sub_universes,
            eval_start=eval_start,
        )
        if not enable_stream:
            return screener.screen(variants, candidates, args, config)

        work_q: queue.Queue = queue.Queue()
        abort = threading.Event()
        last_masks_cache = {}
        # 对齐 _simulate 批次上限，避免流式过细切片导致 groupbt.run_many 重复构市与削弱 CSE
        per_expr = (16 if args.full else 10) * math.prod(cut.shape)
        stream_digests_target = max(1, default_memory_limit() // per_expr)
        pending_rows = []
        pending_digests = set()

        if _window_cache is not None:
            stream_cache = _window_cache.setdefault("shared", groupbt.SharedCache(cut))
            stream_cache_ctx = nullcontext(stream_cache)
        else:
            stream_cache_ctx = groupbt.SharedCache(cut)

        with stream_cache_ctx as groupbt_cache:

            def _stage2_worker():
                while True:
                    chunk = work_q.get()
                    if chunk is None or abort.is_set():
                        return
                    _simulate(
                        panel,
                        variants,
                        chunk,
                        groupbt.IS,
                        args,
                        stage2_timing,
                        prepared=(view, cut, start),
                        last_masks_cache=last_masks_cache,
                        shared_cache=groupbt_cache,
                    )

            def _flush_stream_buf(*, force: bool = False):
                if not pending_rows or abort.is_set():
                    return
                if not force and len(pending_digests) < stream_digests_target:
                    return
                chunk = list(pending_rows)
                pending_rows.clear()
                pending_digests.clear()
                for r in chunk:
                    simulated_ids.add(id(r))
                work_q.put(chunk)

            def _on_forwarded(rows):
                for r in rows:
                    if id(r) not in simulated_ids:
                        pending_rows.append(r)
                        pending_digests.add(r["digest"])
                _flush_stream_buf(force=False)

            with ThreadPoolExecutor(max_workers=1) as stage2_pool:
                fut = stage2_pool.submit(_stage2_worker)
                try:
                    forwarded, summary = screener.screen(
                        variants,
                        candidates,
                        args,
                        config,
                        on_forwarded=_on_forwarded,
                    )
                    _flush_stream_buf(force=True)
                except BaseException:
                    abort.set()
                    raise
                finally:
                    work_q.put(None)
                fut.result()
        return forwarded, summary
    except GpuUnavailable as error:
        raise CLIError(
            str(error),
            2,
            "gpu_unavailable",
            "安装可选依赖 uv sync --extra gpu，或去掉 --gpu 使用 CPU",
        ) from None


def _gpu_full(panel, variants, candidates, grid, args, timing, *, lib_rows=None):
    """对整张网格执行 IS 权重回测。复核时丢弃 GPU 指标，保证两次过滤互相独立。"""
    from ashare.factor.mining.gpu import GpuUnavailable
    from ashare.factor.mining.gpu.full import FullSweep

    tick = perf_counter()
    nodes = {key: v.expression for key, v in variants.items()}
    prepared = _prepare_window(panel, nodes, groupbt.IS)
    _, cut, start = prepared
    max_lib = getattr(args, "max_library_corr", None)
    gpu_lib_rejected = 0
    try:
        engine = FullSweep(
            cut,
            start,
            grid,
            trade_at=args.trade_at,
            sub_universes=not args.no_sub_universes,
            eval_start=_eval_start(nodes, start),
        )
        pnl = engine.run_full(variants, candidates)
        passed = [i for i, r in enumerate(candidates) if _passes(r["is"], args)]
        if max_lib is not None and passed:
            gpu_dates = np.asarray(cut.dates)[start + 1 : -1]
            filtered = []
            for idx in passed:
                series = np.asarray(pnl[idx], dtype=np.float64)
                worst_abs, nearest = _library_corr_for(
                    gpu_dates, series, lib_rows or []
                )
                if worst_abs is not None and worst_abs > max_lib:
                    gpu_lib_rejected += 1
                    continue
                candidates[idx]["max_library_corr"] = worst_abs
                candidates[idx]["nearest_library"] = nearest
                filtered.append(idx)
            passed = filtered
        verify = getattr(args, "cpu_verify", None)
        limit = args.top if verify in (None, "all") else int(verify)
        selected = engine.select(
            candidates, pnl, passed, top=limit, max_corr=args.max_corr
        )
        timing["gpu_full"] = perf_counter() - tick
        summary = engine.summary(len(candidates), timing["gpu_full"])
        summary["gpu_passed"] = len(passed)
        del pnl, engine
    except GpuUnavailable as error:
        raise CLIError(
            str(error),
            2,
            "gpu_unavailable",
            "安装可选依赖 uv sync --extra gpu，或去掉 --gpu-full 和 --cpu-verify 使用 CPU",
        ) from None
    if verify is None:
        return selected, len(passed), summary, gpu_lib_rejected
    # 保持原始网格顺序以稳定处理同分项。all 必须包含 GPU 门槛外的组合。
    chosen = {id(r) for r in selected}
    scope = [r for r in candidates if verify == "all" or id(r) in chosen]
    reviewed = [
        {
            k: v
            for k, v in r.items()
            if k not in ("is", "max_self_corr", "max_library_corr", "nearest_library")
        }
        for r in scope
    ]
    original = {id(row): src for row, src in zip(reviewed, scope, strict=True)}
    differences = dict(
        cpu_only_passed=0,
        gpu_only_passed=0,
        missing_mismatches=0,
        max_abs_sharpe=None,
        max_abs_sub_sharpe=None,
    )

    def compare(row, values, _result, _start):
        gpu = original[id(row)]["is"]
        cpu_ok, gpu_ok = _passes(values, args), _passes(gpu, args)
        differences["cpu_only_passed"] += int(cpu_ok and not gpu_ok)
        differences["gpu_only_passed"] += int(gpu_ok and not cpu_ok)
        for k in ("sharpe", "sub_sharpe"):
            a, b = finite(values[k]), finite(gpu[k])
            if a is None or b is None:
                differences["missing_mismatches"] += int(a != b)
            else:
                key = "max_abs_" + k
                differences[key] = max(differences[key] or 0.0, abs(a - b))

    summary.update(
        cpu_rechecked=len(reviewed), cpu_verify=verify, verification=differences
    )
    _simulate(
        panel,
        variants,
        reviewed,
        groupbt.IS,
        args,
        timing,
        prepared=prepared,
        audit=compare,
    )
    cpu_passed = [r for r in reviewed if "is" in r]
    survivors, lib_rejected = _select(
        cpu_passed, cut.dates[start:], args, lib_rows=lib_rows
    )
    gpu_ids = [id(r) for r in selected[: args.top]]
    cpu_ids = [id(original[id(r)]) for r in survivors]
    differences.update(
        selected_overlap=len(set(gpu_ids) & set(cpu_ids)), same_order=gpu_ids == cpu_ids
    )
    return survivors, len(cpu_passed), summary, lib_rejected


def _cpu_selection(panel, variants, candidates, args, timing, *, lib_rows=None):
    gpu_summary = None
    to_simulate = candidates
    is_window_cache = {}
    simulated_ids = set()
    try:
        if getattr(args, "gpu", False):
            to_simulate, gpu_summary = calculate(
                _gpu_prefilter,
                panel,
                variants,
                candidates,
                args,
                _window_cache=is_window_cache,
                stage2_timing=timing,
                simulated_ids=simulated_ids,
            )
            timing["gpu_screen"] = gpu_summary["timing"]["total"]
        remaining = (
            [r for r in to_simulate if id(r) not in simulated_ids]
            if simulated_ids
            else to_simulate
        )
        if remaining:
            calculate(
                _simulate,
                panel,
                variants,
                remaining,
                groupbt.IS,
                args,
                timing,
                prepared=is_window_cache.get("is"),
                shared_cache=is_window_cache.get("shared"),
            )
    finally:
        is_shared = is_window_cache.pop("shared", None)
        if is_shared is not None:
            is_shared.close()
        is_window_cache.clear()
    passed = [r for r in to_simulate if "is" in r]
    first, stop = np.searchsorted(panel.dates, groupbt.IS)
    survivors, lib_rejected = _select(
        passed, panel.dates[first:stop], args, lib_rows=lib_rows
    )
    return survivors, len(passed), gpu_summary, lib_rejected


def run(args):
    from .memory import record_sweep

    started = perf_counter()
    args.workers = parallel_budget() if args.workers is None else args.workers
    args.threads = ops_threads() if args.threads is None else args.threads
    if not 1 <= args.workers <= 8 or not 1 <= args.threads <= 64:
        raise CLIError("--workers 须在 1–8，--threads 须在 1–64")
    grid = _grid(args)
    variants = _templates(args)
    candidates = [
        dict(digest=key, expr=variant.source, **settings)
        for key, variant in variants.items()
        for settings in grid
    ]
    max_lib = getattr(args, "max_library_corr", None)
    lib_rows = _load_library_pnl() if max_lib is not None else None
    panel = PanelCache(str(data_root()), include_actions=False)
    timing = dict(evaluate=0.0, backtest=0.0)
    previous = panelops.get_num_threads()
    mode = (
        "gpu-full"
        if getattr(args, "gpu_full", False)
        else ("gpu" if getattr(args, "gpu", False) else "cpu")
    )
    try:
        panelops.set_num_threads(args.threads)
        if getattr(args, "gpu_full", False):
            survivors, passed_count, gpu_summary, lib_rejected = calculate(
                _gpu_full,
                panel,
                variants,
                candidates,
                grid,
                args,
                timing,
                lib_rows=lib_rows,
            )
        else:
            survivors, passed_count, gpu_summary, lib_rejected = _cpu_selection(
                panel, variants, candidates, args, timing, lib_rows=lib_rows
            )
        frozen = survivors[: args.validate_top]
        if frozen:
            calculate(
                _simulate, panel, variants, frozen, groupbt.VALIDATION, args, timing
            )
    finally:
        panelops.set_num_threads(previous)
    for row in survivors:
        del row["digest"]
    record_sweep(
        variants=variants,
        total_sims=len(candidates),
        passed_count=passed_count,
        survivors=survivors,
        mode=mode,
        job_id=getattr(args, "job_id", None),
        hypothesis=getattr(args, "hypothesis", "") or "",
        family=getattr(args, "family", "") or "",
    )
    timing["total"] = perf_counter() - started
    result = dict(
        job=args.job_id,
        timing=timing,
        total_sims=len(candidates),
        passed_count=passed_count,
        survivors=survivors,
        weights_only=not args.full,
        workers=args.workers,
        threads=args.threads,
    )
    if max_lib is not None:
        result["library_rejected"] = lib_rejected
    if gpu_summary is not None:
        result["gpu"] = gpu_summary
    return result
