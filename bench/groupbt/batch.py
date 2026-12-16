"""P-068 独立进程基准。只读真实面板，临时因子仅写入本工作树的 .cache。"""

import argparse
import gc
import hashlib
import json
import os
import resource
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import panelbt

import ashare.data
from ashare.factor import groupbt
from ashare.factor.groupbt import api

LAGS = (1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 40, 60)
FIELDS = ("close", "open", "volume", "amount")


def templates(panel, count):
    """四种字段各十三个回看期。只需写样本内信号，保留历史行以对齐价格。"""
    first = int(np.searchsorted(panel.dates, groupbt.IS[0]))
    folder = Path(".cache/p068") / panel.version
    folder.mkdir(parents=True, exist_ok=True)
    factors = []
    for field in FIELDS:
        x = None
        for lag in LAGS:
            path = folder / f"{field}-{lag}.npy"
            if not path.exists():
                if x is None:
                    x = panel[field][first - max(LAGS) :].astype(np.float64)
                    if field in ("close", "open"):
                        x *= panel["adj_factor"][first - max(LAGS) :]
                tmp = path.with_suffix(".tmp")
                target = np.lib.format.open_memmap(tmp, "w+", np.float64, panel.shape)
                with np.errstate(divide="ignore", invalid="ignore"):
                    np.divide(
                        x[max(LAGS) :], x[max(LAGS) - lag : -lag], out=target[first:]
                    )
                    target[first:] -= 1
                del target
                tmp.replace(path)
            factors.append(np.load(path, mmap_mode="r"))
            if len(factors) == count:
                return factors
    return factors


def digest(data):
    """保留形状、类型、原始字节、键顺序和浮点特殊值。"""
    h = hashlib.sha256()

    def add(value):
        if isinstance(value, dict):
            add(list(value.items()))
        elif isinstance(value, (list, tuple)):
            h.update(f"[{len(value)}]".encode())
            for v in value:
                add(v)
        elif value is None:
            h.update(b"None")
        else:
            a = np.asarray(value)
            assert not a.dtype.hasobject
            h.update(f"{a.dtype.str}{a.shape}:".encode())
            h.update(a.tobytes())

    add(data)
    return h.hexdigest()


def signatures(results, single, fast):
    weights, full = [], []
    if single:
        for r in results:
            if len(r["pnl"]) in (1, 12):
                weights.append((r["pnl"][-1], r["turnover"][-1], r["first_live"]))
            full.append({k: v for k, v in r.items() if k != "stages"})
    else:
        for result in results:
            for r in (result, *result.subs.values()):
                weights.append(
                    (
                        r.pnl["weights"],
                        r.turnover["weights"],
                        r.table("weights").to_dicts(),
                    )
                )
                full.append(
                    (
                        r.group_pnl,
                        r.pnl,
                        r.turnover,
                        r.exposure,
                        r.holdings,
                        r.to_dict(),
                    )
                )
    return dict(
        full=None if fast else digest(full),
        weights=digest(weights) if weights else None,
    )


def verify(panel, x):
    """对照用同一输入分别调用四个公开入口。跨进程核对本函数打印的摘要。"""
    base = dict(universe="TOP1800", weights_portfolio=True, record_holdings=True)
    configs = [
        dict(base, group_neutralize=mode, rebalance=n, decay=d)
        for mode in ("industry", "cap+industry")
        for n in (1, 5)
        for d in (0, 6, 12)
    ]
    configs.append(dict(base, trade_at="close", n_groups=5, decay=3, rebalance=5))
    results = groupbt.run_many([x] * len(configs), panel, configs, workers=4)
    hashes = []
    for c, batch in zip(configs, results, strict=True):
        individual = groupbt.run(x, panel, **c)
        expected = signatures([individual], False, False)
        assert signatures([batch], False, False) == expected
        prepared = api._prepare(x, panel, **c)
        args, opts = prepared.args, prepared.options.copy()
        single = panelbt.run_group_weights(*args, **opts)
        ledger = {k: opts.pop(k) for k in ("weighted", "rebalance", "record_holdings")}
        many = panelbt.run_group_weights_batch(*args, **opts, variants=[ledger, {}])
        assert digest(single) == digest(many[0])
        hashes.append((expected, digest(many)))
    if hasattr(groupbt.GroupBacktest, "weights_only"):
        fast = groupbt.run_many(
            [x] * len(configs),
            panel,
            [dict(c, record_holdings=False) for c in configs],
            weights_only=True,
            workers=4,
        )
        assert (
            signatures(fast, False, True)["weights"]
            == signatures(results, False, False)["weights"]
        )
    print(
        json.dumps(
            dict(
                source=panelbt._core.SOURCE_SHA256,
                n=len(configs),
                sha256=digest(hashes),
            )
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "case",
        choices=(
            "prepare",
            "verify",
            "synthetic",
            "plain",
            "d0",
            "d6",
            "d12",
            "fast6",
            "triple",
            "sweep",
            "fast",
        ),
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--count", type=int, default=52)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument(
        "--rebalance", type=int, default=1, help="计时场景的调仓间隔（交易日）"
    )
    parser.add_argument(
        "--stream", action="store_true", help="仅共享均值，逐批重算收益和风险"
    )
    parser.add_argument(
        "--external", action="store_true", help="使用调用方的线程池，按给定并发数调度"
    )
    args = parser.parse_args()
    if args.rebalance < 1:
        parser.error("--rebalance 必须为正整数")
    if args.rebalance != 1 and args.case in ("synthetic", "verify", "prepare"):
        parser.error("--rebalance 只用于计时场景")
    if args.case == "synthetic":
        from bench.groupbt.common import synthetic

        verify(*synthetic(n=317))
        return
    if args.stream:
        # 独立进程消融，保留同一批次合并与调度。
        panelbt.GroupExposureCache.with_prices = lambda cache, *a, **kw: nullcontext(
            cache
        )

    root = Path(os.environ["ASHARE_DATA_DIR"])
    panel = ashare.data.open(root.parent if root.name == "cn" else root).panel(
        [*groupbt.FIELDS, "amount", "volume"], end="20241231"
    )
    case = args.case
    sweep = case in ("sweep", "fast", "prepare")
    fast = case in ("fast6", "fast")
    single = not sweep and case != "triple"
    factors = templates(panel, args.count if sweep else 1)
    if case == "verify":
        verify(panel, factors[0])
        return
    if case == "prepare":
        print(panel.version, panel.shape, len(factors))
        return
    base = dict(
        universe="TOP1800",
        trade_at="open",
        sub_universes=True,
        weights_portfolio=case != "plain",
        rebalance=args.rebalance,
    )
    if fast:
        base["weights_only"] = True
    if single:
        d = int(case[1:]) if case.startswith("d") else (6 if fast else 0)
        p = api._prepare(
            factors[0], panel, **base, group_neutralize="cap+industry", decay=d
        )

        def run():
            return panelbt.run_group_weights(*p.args, **p.options)
    else:
        modes = ("industry", "cap+industry") if sweep else ("cap+industry",)
        configs = [
            dict(base, group_neutralize=m, decay=d) for m in modes for d in (0, 6, 12)
        ]

        def run(signals=factors):
            pool = ThreadPoolExecutor(args.workers) if args.external else nullcontext()
            with pool as executor:
                return groupbt.run_many(
                    [x for x in signals for _ in configs],
                    panel,
                    configs * len(signals),
                    workers=args.workers,
                    executor=executor,
                )

    if sweep:
        # 预读相同输入，预热两种中性化与调仓路径。每次计时重新建立任务缓存。
        for x in factors:
            np.add.reduce(x.view(np.uint8).ravel()[::4096], dtype=np.uint64)
        run(factors[: min(len(factors), args.workers)])
    else:
        run()
    samples = []
    for _ in range(args.repeat):
        gc.collect()
        start = time.perf_counter(), time.process_time()
        out = run()
        samples.append((time.perf_counter() - start[0], time.process_time() - start[1]))
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
            1024**2 if sys.platform == "darwin" else 1024
        )
        if len(samples) < args.repeat:
            del out
    print(
        json.dumps(
            dict(
                case=case,
                rebalance=args.rebalance,
                workers=args.workers,
                stream=args.stream,
                external=args.external,
                n=len(out),
                version=panel.version,
                source=panelbt._core.SOURCE_SHA256,
                wall_cpu=samples,
                rss_mib=rss,
                **signatures(out, single, fast),
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
