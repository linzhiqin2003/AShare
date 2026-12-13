"""模拟账户开户、重开与证券扩容。子进程隔离场景，只读写临时合成账本。"""

import gc
import hashlib
import json
import resource
import subprocess
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path

from paperbroker import Broker, Costs, Instrument, Lots, MarketConfig
from paperbroker.journal import canonical

# 初始证券数，规则覆盖条目数，操作，追加数。
CASES = {
    "tiny": (4, 0, "open", 0),
    "market": (5500, 0, "open", 0),
    "overrides": (5500, 5500, "open", 0),
    "subset": (32, 5500, "open", 0),
    "journal": (5500, 0, "journal", 0),
    "reopen": (5500, 550, "reopen", 0),
    "append": (5500, 550, "append", 4),
    "grow": (64, 550, "append", 5500),
}


def _setup(name):
    size, overrides, action, extra = CASES[name]
    symbols = [f"证券{i}" for i in range(max(size + extra, overrides))]
    instruments = {
        s: Instrument(
            tick=10,
            t_plus_one=False,
            costs=Costs(120 + i % 5, 10, 80, 1, 2, 3, 700),
            lots=Lots(5, 10),
        )
        for i, s in enumerate(symbols[:overrides])
    }
    config = MarketConfig(instruments=instruments)
    names, additions = symbols[:size], symbols[size : size + extra]
    return config, names, additions


def _measure(root, name, trace):
    size, _, action, _ = CASES[name]
    config, names, additions = _setup(name)
    journal = root if action in {"journal", "reopen"} else None
    if action == "reopen":
        # 初始化的高水位不计入本次重开。
        subprocess.run([sys.executable, "-P", __file__, name, str(root)], check=True)
    if action == "append":
        broker = Broker(names, config=config)
        assert broker.session(7, 1, "continuous")["accepted"]
    gc.collect()
    if trace:
        tracemalloc.start()
    loops = 80 if name == "tiny" and not trace else 1
    cpu, wall = time.process_time_ns(), time.perf_counter_ns()
    if action == "append":
        assert broker.append_symbols(additions)["accepted"]
    else:
        for _ in range(loops):
            broker = Broker(
                names, config=config, journal=journal, read_only=action == "reopen"
            )
    ms = (time.perf_counter_ns() - wall) / (1e6 * loops)
    used = (time.process_time_ns() - cpu) / (1e6 * loops)
    if trace:
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        broker.close()
        return peak
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    assert broker.symbols == names + additions
    assert broker.symbol_ids == {s: i for i, s in enumerate(broker.symbols)}
    digest = hashlib.sha256(broker.dump())
    digest.update(canonical([broker.history, broker.events(), broker.account()]))
    broker.close()
    if journal:
        for file in ("manifest.json", "events.jsonl"):
            digest.update((journal / file).read_bytes())
    return dict(
        name=name,
        symbols=size,
        ms=ms,
        cpu_ms=used,
        rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
        sha256=digest.hexdigest(),
    )


def _seed(root):
    config, names, _ = _setup("reopen")
    with Broker(names, config=config, journal=root) as b:
        assert b.session(7, 1, "continuous")["accepted"]


if __name__ == "__main__":
    if len(sys.argv) == 3:
        _seed(Path(sys.argv[2]))
    elif len(sys.argv) == 2:
        Path("tmp").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir="tmp") as path:
            result = _measure(Path(path) / "timed", sys.argv[1], False)
            result["peak_bytes"] = _measure(Path(path) / "traced", sys.argv[1], True)
            print(json.dumps(result))
    else:
        print(
            json.dumps(
                [
                    json.loads(
                        subprocess.check_output([sys.executable, "-P", __file__, name])
                    )
                    for name in CASES
                ]
            )
        )
