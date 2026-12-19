"""策略回测复用网页引擎，并按网页格式存档。"""

import hashlib
import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path

from .core import CLIError, calculate, dumps, result_root, store


def persist(key, name, source, settings, version, outputs, elapsed):
    from ashare.platform.backtest.jobs import SCHEMA, write_part

    folder = result_root() / "backtests"
    folder.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(folder / "index.sqlite3")) as db, db:
        db.execute(SCHEMA)
        db.execute(
            "INSERT OR REPLACE INTO backtests (id,name,source,settings,status,created,finished,elapsed,data_version,code_version) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (
                key,
                name,
                source,
                dumps(settings),
                "running",
                time.time(),
                None,
                elapsed,
                version,
                dumps({"cli": 1}),
            ),
        )
    for part, output in outputs.items():
        write_part(folder, key, part, output)
    with closing(sqlite3.connect(folder / "index.sqlite3")) as db, db:
        db.execute(
            "UPDATE backtests SET status='complete',finished=? WHERE id=?",
            (time.time(), key),
        )
    return {
        "id": key,
        "settings": settings,
        "parts": {part: out["document"] for part, out in outputs.items()},
    }


def entry(args):
    from ashare.paths import data_root
    from ashare.platform.backtest.engine import run_backtest
    from ashare.platform.backtest.settings import identity, normalize
    from ashare.platform.runner import PanelCache

    from .alpha import resolve

    with store() as database:
        row, variant, _ = resolve(database, args.entry)
        if row is None:
            raise CLIError("backtest entry 需要已有因子条目", 2, "data_unavailable")
    settings = normalize(json.loads(args.settings))
    panel = PanelCache(str(data_root()))
    version = panel.version_for(variant.expression)
    key = identity(variant.expression.digest, settings, version)
    started = time.perf_counter()
    outputs = calculate(run_backtest, panel, variant.expression, settings)
    return persist(
        key,
        row["name"],
        variant.source,
        settings,
        version,
        outputs,
        time.perf_counter() - started,
    )


def weights(args):
    import numpy as np
    import panelops

    from ashare._targets import weight_arrays
    from ashare.backtest import execution_targets
    from ashare.paths import data_root
    from ashare.platform.backtest import engine
    from ashare.platform.backtest.settings import identity, normalize
    from ashare.platform.runner import PanelCache

    path = Path(args.path)
    with np.load(path, allow_pickle=False) as file:
        dates, symbols, values = (file[k] for k in ("dates", "symbols", "weights"))
    dates = np.char.replace(dates.astype(str), "-", "")
    if (
        dates.ndim != 1
        or symbols.ndim != 1
        or values.shape != (len(dates), len(symbols))
        or not len(dates)
    ):
        raise CLIError("权重文件须包含 dates[K]、symbols[N]、weights[K,N]")
    if len(set(symbols)) != len(symbols) or np.any(dates[1:] <= dates[:-1]):
        raise CLIError("日期须严格升序；证券不能重复")
    settings = normalize(json.loads(args.settings))
    panel = PanelCache(str(data_root()))
    if not set(dates) <= set(panel.dates):
        raise CLIError("权重日期必须是面板中的样本内或验证期交易日；不接受测试期")
    if not set(symbols) <= set(panel.symbols):
        raise CLIError("权重包含面板中没有的证券")
    columns = np.array([list(panel.symbols).index(s) for s in symbols], dtype=np.int64)
    weight_arrays(
        np.arange(len(dates)), values, columns
    )  # 所有行先校验，不能因不在窗口而静默跳过坏值。
    engine.ensure_fields(panel, settings)
    shared = engine.shared_context(panel, settings["lots"] == "board")
    context = {
        **shared,
        "markets": shared.setdefault("backtest_markets", {}),
        "data": panel.data,
        "benchmark": settings.get("benchmark"),
    }
    outputs = {}
    started = time.perf_counter()
    for part, window in engine.WINDOWS.items():
        first, stop = np.searchsorted(panel.dates, window)
        keep = (dates >= window[0]) & (dates < window[1])
        signal_rows = np.searchsorted(panel.dates, dates[keep]) - first
        targets = execution_targets(
            panelops.SparseTargets(*weight_arrays(signal_rows, values[keep], columns)),
            t=stop - first,
            lag=1,
        )
        result, _, _, report = calculate(
            engine.run_window, panel, None, settings, window, context, targets=targets
        )
        outputs[part] = {
            "document": engine.page_document(
                report, result, panel.symbols, shared["names"]
            ),
            "rebalances": engine.rebalance_rows(report),
            "trades": engine.trade_arrays(result, panel.symbols),
            "dates": np.asarray(report["daily"]["date"]),
        }
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    key = identity(digest, settings, panel.version)
    return persist(
        key,
        path.stem,
        "external-weights:" + digest,
        settings,
        panel.version,
        outputs,
        time.perf_counter() - started,
    )
