"""用本地合成美股面板调用完整的独立核查函数，不访问数据目录或网络。"""

import argparse
import hashlib
import json
import resource
import sys
import tempfile
import time
import tracemalloc
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl

from ashare.data.overseas_verify import _audit_panel


def build(root, days, width, errors):
    dates = [
        (date(2010, 1, 1) + timedelta(days=i)).strftime("%Y%m%d") for i in range(days)
    ]
    symbols = [f"S{i:04}" for i in range(width)]
    # 全部证券在最后两个交易日有相同的报价和有效因子。
    pairs = dict(
        ts_code=symbols * 2, trade_date=[d for d in dates[-2:] for _ in symbols]
    )
    daily = pl.DataFrame(dict(**pairs, close=10.0, pre_close=10.0, vol=1.0))
    factor = pl.DataFrame(dict(**pairs, exchange="NAS", cum_adjfactor=1.0))
    basic = pl.DataFrame(dict(ts_code=symbols, classify="EQ"))
    folder = root / "panel_all" / "synthetic"
    folder.mkdir(parents=True)
    (folder.parent / "current.json").write_text(json.dumps(dict(version=folder.name)))
    fields = {}

    def save(name, value):
        v = np.broadcast_to(value, (days, width))
        np.save(folder / f"{name}.npy", v)
        fields[name] = dict(dtype=str(v.dtype))

    quote = np.arange(days)[:, None] >= days - 2
    for name in ("tradable", "has_quote", "is_listed"):
        save(name, quote)
    for name in ("close", "previous_close", "open", "amount"):
        save(name, np.where(quote, 10.0, np.nan))
    save("volume", quote.astype(float))
    for name in ("split", "action_ratio", "adj_factor"):
        save(name, 1.0)
    for name in ("action_check", "action_source"):
        save(name, np.uint8(0))
    save("action_suspect", False)
    save("equivalent_cash", 0.0)
    save("delist_recovery", np.nan)
    invalid = np.zeros((days, width), bool)
    if errors == invalid.size:
        invalid[:] = True
    elif errors:
        invalid.flat[np.linspace(0, invalid.size - 1, errors, dtype=int)] = True
    save("delist", invalid)
    meta = dict(market="us", symbols=symbols, dates=dates, fields=fields)
    (folder / "metadata.json").write_text(json.dumps(meta))
    return (
        SimpleNamespace(root=root),
        "all",
        daily,
        factor,
        {},
        basic,
        dates,
        set(symbols),
    )


def measure(days, width, errors):
    if days < 2 or width < 1 or not 0 <= errors <= days * width:
        raise ValueError("面板形状或错误格数不合法")
    scratch = Path("tmp")
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        args = build(Path(tmp), days, width, errors)
        before = time.perf_counter_ns()
        start = time.process_time_ns()
        result = _audit_panel(*args)
        cpu_ms = (time.process_time_ns() - start) / 1e6
        ms = (time.perf_counter_ns() - before) / 1e6
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        problems, checked, jumps = result
        assert len(problems) == min(errors, 201) and not any(jumps)
        assert all(row["field"] == "delist" for row in problems)
        if errors > 200:
            assert problems[-1]["problem"].endswith(f"（另有 {errors - 200} 格）")
        tracemalloc.start()
        try:
            repeat = _audit_panel(*args)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        assert result == repeat
        return dict(
            name=f"{days}x{width}-{errors}",
            checked=checked,
            errors=errors,
            cpu_ms=cpu_ms,
            ms=ms,
            peak_bytes=peak,
            rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
            sha256=hashlib.sha256(
                json.dumps(result, ensure_ascii=False).encode()
            ).hexdigest(),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=int, default=1536)
    parser.add_argument("--width", type=int, default=384)
    parser.add_argument("--errors", type=int, default=0)
    args = parser.parse_args()
    print(json.dumps(measure(args.days, args.width, args.errors)))
