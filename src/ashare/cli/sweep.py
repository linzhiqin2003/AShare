"""BRAIN 模板粗筛。只在样本内选拔，冻结名单后才另行求值验证。"""

import math
import sys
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
from .core import CLIError, calculate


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
    ):
        value = getattr(args, key)
        if value is None:
            continue
        if not math.isfinite(value) or (
            key in ("min_coverage", "max_corr") and not 0 <= value <= 1
        ):
            raise CLIError(f"--{key.replace('_', '-')} 超出有效范围")
    if args.max_turnover < 0 or args.top < 1 or args.validate_top < 0:
        raise CLIError("换手上限、验证数量不能为负，--top 必须为正")
    if args.no_sub_universes and args.min_sub_sharpe is not None:
        raise CLIError("禁用子池时不能要求子池夏普")
    return [
        dict(universe=u, neutralize=n, decay=d, rebalance=r)
        for u, n, d, r in product(
            choices(args.universe, "universe"),
            choices(args.neutralize, "group_neutralize"),
            days(args.decay, 0),
            days(args.rebalance, 1),
        )
    ]


def _metrics(result, start, coverage):
    # groupbt 返回含预热的日期轴。统计和相关只传窗口内行，两个模式统一取 weights。
    pnl = result.pnl["weights"][start:]
    values = performance(pnl, result.turnover["weights"][start:])
    sh = finite(values["sharpe"])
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


def _simulate(panel, variants, candidates, window, args, timing):
    # 共享同一个数据版本。截断字段加载边界（含基准、行业等派生列），不让验证使用 IS 的短缓存。
    by_digest = {}
    for row in candidates:
        by_digest.setdefault(row["digest"], []).append(row)
    nodes = {key: variants[key].expression for key in by_digest}
    view = copy(panel)
    view.arrays = {}
    cut = CutPanel(view, window[1])
    start = int(np.searchsorted(cut.dates, window[0]))
    if cut.stop - start < 3:
        raise CLIError("研究窗口内交易日不足", 2, "data_unavailable")
    view.end, view.dates = str(cut.dates[-1]), cut.dates
    view.ensure(set(groupbt.FIELDS).union(*(node.fields for node in nodes.values())))
    last_day = WindowPanel(view, cut.stop - 1, cut.stop)
    last_masks = {
        u: groupbt.universe_mask(last_day, u)[0]
        for u in {row["universe"] for row in candidates}
    }

    # 求值器自身限制中间数组；下游另给汇集的信号和 groupbt 的隔离副本留预算。
    size = max(1, default_memory_limit() // (16 * math.prod(cut.shape)))
    batches = batched(Evaluator().evaluate_many(nodes, cut), size, strict=False)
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
                group_neutralize=None if r["neutralize"] == "none" else r["neutralize"],
                decay=r["decay"],
                rebalance=r["rebalance"],
                trade_at=args.trade_at,
                sub_universes=not args.no_sub_universes,
                weights_portfolio=True,
                window=window,
            )
            for r in rows
        ]
        tick = perf_counter()
        results = groupbt.run_many(
            [signals[r["digest"]] for r in rows],
            cut,
            options,
            workers=args.workers,
            weights_only=not args.full,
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
            values = _metrics(result, start, coverage[key])
            if window == groupbt.IS:
                if _passes(values, args):
                    row["is"] = values
                    row["pnl"] = result.pnl["weights"][start:].copy()
            else:
                row["validation"] = values
        del batch, signals, results


def _select(passed, dates, args):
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
        del row["pnl"]
    return selected


def run(args):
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
    panel = PanelCache(str(data_root()), include_actions=False)
    timing = dict(evaluate=0.0, backtest=0.0)
    previous = panelops.get_num_threads()
    try:
        panelops.set_num_threads(args.threads)
        calculate(_simulate, panel, variants, candidates, groupbt.IS, args, timing)
        passed = [r for r in candidates if "is" in r]
        first, stop = np.searchsorted(panel.dates, groupbt.IS)
        survivors = _select(passed, panel.dates[first:stop], args)
        frozen = survivors[: args.validate_top]
        if frozen:
            calculate(
                _simulate, panel, variants, frozen, groupbt.VALIDATION, args, timing
            )
    finally:
        panelops.set_num_threads(previous)
    for row in survivors:
        del row["digest"]
    timing["total"] = perf_counter() - started
    return dict(
        job=args.job_id,
        timing=timing,
        total_sims=len(candidates),
        passed_count=len(passed),
        survivors=survivors,
        weights_only=not args.full,
        workers=args.workers,
        threads=args.threads,
    )
