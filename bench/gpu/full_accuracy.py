"""在同一 IS 面板上逐组、逐日核对 GPU 与 CPU 全量账本，独立于测速。"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import panelops

from ashare.cli import sweep
from ashare.cli.core import make_parser
from ashare.factor import groupbt
from ashare.factor.mining.gpu.full import FullSweep
from ashare.paths import data_root
from ashare.platform.runner import PanelCache
from bench.gpu.full_sweep import arguments, compare, identity, templates


def errors(cpu, gpu):
    """按相同候选顺序汇总，先核对缺失，再取有限对。"""
    result = {}
    for key in cpu[0]:
        a, b = [np.array([r[key] for r in items], dtype=float) for items in (cpu, gpu)]
        valid = np.isfinite(a) & np.isfinite(b)
        result[key] = dict(
            missing_mismatches=int(np.sum(np.isfinite(a) != np.isfinite(b))),
            absolute=np.percentile(abs(a[valid] - b[valid]), [50, 95, 99, 100]).tolist()
            if valid.any()
            else None,
        )
    return result


def audit(panel, opt, tmp):
    variants = sweep._templates(opt)
    grid = sweep._grid(opt)
    base = [
        dict(digest=key, expr=v.source, **setting)
        for key, v in variants.items()
        for setting in grid
    ]
    cpu = [r.copy() for r in base]
    by_id = {identity(r): i for i, r in enumerate(cpu)}
    nodes = {k: v.expression for k, v in variants.items()}
    prepared = sweep._prepare_window(panel, nodes, groupbt.IS)
    _, cut, start = prepared
    size = len(base)
    # 只存本次进程的临时文件，两个池各存日损益和换手。窗口两端没有可成交收益。
    ref = np.memmap(
        tmp / "daily.bin",
        dtype=np.float64,
        mode="w+",
        shape=(size, 2, 2, len(cut.dates) - start - 2),
    )
    metrics = [None] * size

    def record(row, values, result, first):
        i = by_id[identity(row)]
        if metrics[i] is not None:
            raise AssertionError("CPU 重复记账")
        metrics[i] = values
        for k, book in enumerate((result, result.subs["TOP800"])):
            ref[i, k, 0] = book.pnl["weights"][first + 1 : -1]
            ref[i, k, 1] = book.turnover["weights"][first + 1 : -1]

    timing = dict(evaluate=0.0, backtest=0.0)
    sweep._simulate(
        panel, variants, cpu, groupbt.IS, opt, timing, prepared=prepared, audit=record
    )
    if any(v is None for v in metrics):
        raise AssertionError("CPU 缺少候选")
    cpu_passed = [i for i, r in enumerate(cpu) if "is" in r]
    expected = sweep._select([cpu[i] for i in cpu_passed], cut.dates[start:], opt)

    engine = FullSweep(cut, start, grid, eval_start=sweep._eval_start(nodes, start))
    seen = np.zeros(size, dtype=bool)
    corr = np.full((size, 2), np.nan)
    maximum = np.zeros((2, 2))
    totals = np.zeros((2, 2))
    counts = np.zeros((2, 2), np.int64)
    tails = np.zeros((2, 2), np.int64)
    missing = np.zeros((2, 2), np.int64)

    def check(i, row, books):
        if seen[i] or i != by_id[identity(row)]:
            raise AssertionError("GPU 顺序或身份不符")
        seen[i] = True
        a = ref[i]
        b = np.asarray(books, dtype=np.float64)
        missing[:] += np.sum(np.isfinite(a) != np.isfinite(b), axis=-1)
        valid = np.isfinite(a) & np.isfinite(b)
        diff = np.where(valid, abs(a - b), 0.0)
        maximum[:] = np.maximum(maximum, diff.max(axis=-1))
        totals[:] += diff.sum(axis=-1)
        counts[:] += valid.sum(axis=-1)
        tails[:] += (diff > np.array([1e-4, 0.001])[:, None]).sum(axis=-1)
        for k in range(2):
            x, y = a[k, 0], b[k, 0]
            both = np.isfinite(x) & np.isfinite(y)
            if both.sum() >= 3 and np.std(x[both]) > 0 and np.std(y[both]) > 0:
                corr[i, k] = np.corrcoef(x[both], y[both])[0, 1]

    pnl = engine.run_full(variants, base, audit=check)
    if not seen.all():
        raise AssertionError("GPU 缺少候选")
    actual = [r["is"] for r in base]
    gpu_passed = [i for i, r in enumerate(actual) if sweep._passes(r, opt)]
    chosen = engine.select(base, pnl, gpu_passed, top=opt.top, max_corr=opt.max_corr)

    def top(items):
        v = np.array([r["sharpe"] for r in items], float)
        return np.argsort(-v, kind="stable")[:100]

    a, b = top(metrics), top(actual)
    return dict(
        total=size,
        device=engine.device,
        quantiles=[50, 95, 99, 100],
        metrics=errors(metrics, actual),
        order=["TOP1800", "TOP800"],
        columns=["pnl", "turnover"],
        daily_missing_mismatches=missing.tolist(),
        daily_pairs=counts.tolist(),
        daily_mean_abs=(totals / np.maximum(1, counts)).tolist(),
        daily_max_abs=maximum.tolist(),
        daily_over_1bp_pnl_or_0_001_turnover=tails.tolist(),
        daily_corr_min=np.nanmin(corr, axis=0).tolist(),
        daily_corr_unavailable=np.isnan(corr).sum(axis=0).tolist(),
        top100_overlap=len(set(a) & set(b)),
        top100_order=np.array_equal(a, b),
        passed_difference=len(set(cpu_passed) ^ set(gpu_passed)),
        cpu_passed=len(cpu_passed),
        gpu_passed=len(gpu_passed),
        **compare(dict(survivors=expected), dict(survivors=chosen)),
    )


def acceptable(values):
    if not all(
        (
            values["same_order"],
            values["top100_overlap"] >= 99,
            values["passed_difference"] == 0,
            not np.any(values["daily_missing_mismatches"]),
            not any(v["missing_mismatches"] for v in values["metrics"].values()),
            np.all(np.asarray(values["daily_pairs"]) > 0),
            np.all(np.asarray(values["daily_max_abs"]) < [1e-4, 0.005]),
            not any(values["daily_corr_unavailable"]),
            np.all(np.asarray(values["daily_corr_min"]) > 0.99999),
        )
    ):
        return False
    limits = {
        "sharpe": 0.001,
        "sub_sharpe": 0.001,
        "fitness": 0.001,
        "return": 0.0001,
        "maxdrawdown": 0.0001,
        "turnover": 0.00001,
        "coverage": 0.000001,
    }
    for key, bound in limits.items():
        delta = values["metrics"][key]["absolute"]
        if not delta or not delta[-1] < bound:
            return False
    for key in ("n_years", "pos_years"):
        delta = values["metrics"][key]["absolute"]
        if not delta or delta[-1] != 0:
            return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, choices=(450, 3000, 12000), default=450)
    count = parser.parse_args().count
    with tempfile.TemporaryDirectory(prefix="ashare-diff-") as tmp:
        root = Path(tmp)
        path = root / "templates.txt"
        path.write_text("\n".join(templates(count)) + "\n", encoding="utf-8")
        opt = make_parser().parse_args(arguments(count, path))
        panelops.set_num_threads(opt.threads)
        values = audit(PanelCache(str(data_root()), include_actions=False), opt, root)
        print(json.dumps(values, indent=2))
        if count != values["total"] or not acceptable(values):
            raise SystemExit("精度或完整性检查未通过")


if __name__ == "__main__":
    main()
