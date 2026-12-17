"""连续权重 CPU / GPU 对照。使用本地 IS，独立进程交替计时，仅输出汇总。"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from itertools import product
from pathlib import Path

from bench.gpu.sweep_profile import DEFAULT_TEMPLATES, WIDE_WINDOWS, _expand_templates

_INPUTS = (
    "(close - open) / vwap",
    "(high - low) / close",
    "open / ts_delay(vwap, 1) - 1",
    "vwap / close - 1",
    "log(amount)",
    "turnover * (close / open - 1)",
    "abs(returns) * turnover",
    "volume / adv(20) - 1",
    "rank(returns) - rank(turnover)",
    "(2 * close - high - low) / (high - low + 0.0001 * close)",
)
_OPERATORS = (
    "-ts_mean({x}, {w})",
    "-ts_std({x}, {w})",
    "-ts_decay_linear({x}, {w})",
    "-ts_rank({x}, {w})",
    "-ts_delta({x}, {w})",
    "-ts_max({x}, {w})",
    "-ts_ir({x}, {w})",
    "-ts_corr({x}, returns, {w})",
    "-ts_cov({x}, turnover, {w})",
    "-ts_sumif({x}, returns > 0, {w})",
)


def templates(count):
    base = list(DEFAULT_TEMPLATES)
    if count == 450:
        return base
    if count == 3000:
        return _expand_templates(base, "wide_plus")
    return _expand_templates(base, "wide") + [
        op.format(x=x, w=WIDE_WINDOWS) for x, op in product(_INPUTS, _OPERATORS)
    ]


def arguments(count, path):
    return [
        "alpha",
        "sweep",
        "--file",
        str(path),
        "--universe",
        "TOP1800",
        "--neutralize",
        "industry,cap+industry",
        "--decay",
        "0,6,12",
        "--rebalance",
        "1" if count == 450 else "1,5",
        "--min-sharpe",
        "0.5",
        "--min-coverage",
        "0.8",
        "--max-turnover",
        "0.5",
        "--max-corr",
        "0.70",
        "--top",
        "100",
        "--workers",
        "4",
        "--threads",
        "8",
        "--json",
        "--foreground",
    ]


def identity(row):
    return tuple(
        row[k] for k in ("expr", "universe", "neutralize", "decay", "rebalance")
    )


def measure(argv, mode, tmp):
    flags = [] if mode == "cpu" else ["--gpu-full"]
    env = dict(os.environ, ASHARE_PLATFORM_DIR=tmp)
    tick = time.perf_counter()
    run = subprocess.run(
        [sys.executable, "-m", "ashare.cli", *argv, *flags],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    seconds = time.perf_counter() - tick
    values = json.loads(run.stdout)["data"]
    if mode == "gpu" and (
        values["gpu"]["cpu_rechecked"]
        or values["gpu"]["gpu_backtested"] != values["total_sims"]
    ):
        raise ValueError("未执行 GPU 全量回测")
    return values, dict(
        seconds=seconds,
        internal=values["timing"]["total"],
        passed=values["passed_count"],
        peak_gpu_bytes=values.get("gpu", {}).get("peak_memory_bytes"),
    )


def compare(cpu, gpu):
    a, b = [[identity(r) for r in v["survivors"]] for v in (cpu, gpu)]
    return dict(
        cpu_selected=len(a),
        gpu_selected=len(b),
        intersection=len(set(a) & set(b)),
        same_order=a == b,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, choices=(450, 3000, 12000), default=450)
    parser.add_argument("--pairs", type=int, default=4)
    parser.add_argument("--gpu-first", action="store_true")
    opt = parser.parse_args()
    if opt.pairs < 1:
        parser.error("--pairs 应为正数")
    with tempfile.TemporaryDirectory(prefix="ashare-gpu-") as tmp:
        path = Path(tmp) / "templates.txt"
        path.write_text("\n".join(templates(opt.count)) + "\n", encoding="utf-8")
        argv = arguments(opt.count, path)
        result = dict(
            count=opt.count,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            pairs=[],
        )
        for i in range(opt.pairs):
            order = ["cpu", "gpu"]
            if (i % 2 == 1) != opt.gpu_first:
                order.reverse()
            row = {}
            data = {}
            for mode in order:
                data[mode], row[mode] = measure(argv, mode, tmp)
                if data[mode]["total_sims"] != opt.count:
                    raise ValueError("模板规模与目标不一致")
                print(i + 1, mode, row[mode], file=sys.stderr, flush=True)
            row.update(compare(data["cpu"], data["gpu"]))
            result["pairs"].append(row)
        medians = {
            key: statistics.median(p[key]["seconds"] for p in result["pairs"])
            for key in ("cpu", "gpu")
        }
        result.update(wall_medians=medians, speedup=medians["cpu"] / medians["gpu"])
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
