"""正常回收策略下反复重开同一合成账户，记录关闭后的存活数和峰值 RSS。"""

import gc
import hashlib
import json
import resource
import subprocess
import sys
import tempfile
import time
import weakref
from pathlib import Path

from paperbroker import Broker
from paperbroker.journal import canonical

# 证券数、重开次数、是否只读。
CASES = {
    "small": (4, 256, True),
    "mid": (512, 80, True),
    "market": (5500, 32, True),
    "writer": (5500, 32, False),
}


def observe(_):
    pass


def measure(root, name):
    size, loops, read_only = CASES[name]
    symbols = [f"证券{k}" for k in range(size)]
    with Broker(symbols, journal=root) as seed:
        assert seed.session(1, 1, "continuous")["accepted"]
        expected = hashlib.sha256(seed.dump()).digest()
        log = (root / "events.jsonl").read_bytes()
    del seed
    gc.collect()
    refs, digest = [], hashlib.sha256()
    start, cpu = time.perf_counter_ns(), time.process_time_ns()
    for _ in range(loops):
        with Broker(symbols, journal=root, read_only=read_only) as account:
            # 带回调的弱引用不会与引擎已有的无回调引用合并。
            refs.append(weakref.ref(account, observe))
            digest.update(canonical([account.account(), account.events(after=0)]))
            assert account.request_id == 1
        del account
    ms = (time.perf_counter_ns() - start) / (1e6 * loops)
    cpu_ms = (time.process_time_ns() - cpu) / (1e6 * loops)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    alive = sum(r() is not None for r in refs)
    gc.collect()
    assert not any(r() is not None for r in refs)
    with Broker(symbols, journal=root, read_only=True) as check:
        assert hashlib.sha256(check.dump()).digest() == expected
    assert log == (root / "events.jsonl").read_bytes()
    digest.update(expected)
    digest.update(log)
    digest.update((root / "manifest.json").read_bytes())
    return dict(
        name=name,
        symbols=size,
        loops=loops,
        alive=alive,
        ms=ms,
        cpu_ms=cpu_ms,
        rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
        sha256=digest.hexdigest(),
    )


if __name__ == "__main__":
    if len(sys.argv) == 2:
        Path("tmp").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir="tmp") as temp:
            print(json.dumps(measure(Path(temp), sys.argv[1])))
    else:
        print(
            json.dumps(
                [
                    json.loads(
                        subprocess.check_output([sys.executable, "-P", __file__, case])
                    )
                    for case in CASES
                ]
            )
        )
