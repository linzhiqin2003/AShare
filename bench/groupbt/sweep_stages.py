"""测量模板复核的 Rust 各阶段。只读样本内行情，输出时间、峰值内存和逐位摘要。"""

import argparse
import json
import resource
import sys
from time import perf_counter

import panelbt
import panelops

from ashare.factor import groupbt
from ashare.factor.groupbt import api
from bench.groupbt.batch import digest
from bench.groupbt.common import synthetic


def inputs(real):
    if not real:
        panel, signal = synthetic(n=1024)
        return panel, signal, ("20150101", "20260101")
    import ashare.data

    panel = ashare.data.open().panel(groupbt.FIELDS, end="20241231")
    close = panel["close"] * panel["adj_factor"]
    returns = close / panelops.ts_delay(close, 1) - 1
    return panel, panelops.ts_std(returns, 20), groupbt.IS


def measure(panel, signal, window, mode, *, full, repeat):
    # 与 sweep 一样，主池和子池分别记账。计时前预热同一批次复用的价格块。
    prepared = api._prepare(
        signal,
        panel,
        "TOP1800",
        group_neutralize=mode,
        window=window,
        weights_only=not full,
        _shared={},
    )
    opts = prepared.options.copy()
    for key in ("rebalance", "weighted", "record_holdings", "decay"):
        del opts[key]
    cache = opts.pop("exposure_cache")
    variants = [
        dict(weighted=True, rebalance=r, decay=d) for d in (0, 6, 12) for r in (1, 5)
    ]
    times = []
    expected = None
    with cache.with_prices(
        prepared.args[1], opts["execution_start"], weights_only=not full
    ) as prices:
        for i in range(repeat + 1):
            start = perf_counter()
            out = panelbt.run_group_weights_batch(
                *prepared.args,
                **opts,
                exposure_cache=prices,
                variants=variants,
                profile=True,
            )
            wall = perf_counter() - start
            cross, price, _, ledger, risk = out[0][0]["stages"]
            if i:
                times.append(
                    dict(wall=wall, cross=cross, prices=price, ledger=ledger, risk=risk)
                )
            check = digest(
                [
                    [{k: v for k, v in pool.items() if k != "stages"} for pool in run]
                    for run in out
                ]
            )
            if expected is None:
                expected = check
            assert expected == check
            del out
    return dict(shape=prepared.args[0].shape, sha256=expected, seconds=times)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real", action="store_true")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat 必须为正整数")
    panel, signal, window = inputs(args.real)
    results = {
        mode: measure(panel, signal, window, mode, full=args.full, repeat=args.repeat)
        for mode in ("industry", "cap+industry")
    }
    print(
        json.dumps(
            dict(
                build=panelbt._core.SOURCE_SHA256,
                full=args.full,
                real=args.real,
                results=results,
                rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                / (1024**2 if sys.platform == "darwin" else 1024),
            )
        )
    )


if __name__ == "__main__":
    main()
