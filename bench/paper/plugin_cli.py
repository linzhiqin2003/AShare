"""独立进程启动插件清单与账户帮助，核对输出、退出码并记录资源占用。"""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def measure(name, module, args, env):
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        start = time.perf_counter_ns()
        with subprocess.Popen(
            [sys.executable, "-m", module, *args], stdout=out, stderr=err, env=env
        ) as child:
            _, status, usage = os.wait4(child.pid, 0)
            child.returncode = os.waitstatus_to_exitcode(status)
        elapsed = time.perf_counter_ns() - start
        out.seek(0)
        err.seek(0)
        body, errors = out.read(), err.read()
    assert child.returncode == 0 and not errors
    if "--json" in args:
        listing = json.loads(body)
        if module == "ashare.cli":
            assert listing["schema"] == "ashare.cli/1"
            assert listing["command"] == "paper plugins"
            listing = listing["data"]["result"]
        assert listing["brokers"]["paper"]["is_live"] is False
    return dict(
        name=name,
        ms=elapsed / 1e6,
        cpu_ms=(usage.ru_utime + usage.ru_stime) * 1000,
        rss_bytes=usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024),
        sha256=hashlib.sha256(body).hexdigest(),
    )


def main():
    with tempfile.TemporaryDirectory() as directory:
        env = os.environ.copy()
        for key in ("DATA", "PLATFORM", "PAPER", "MINING"):
            env[f"ASHARE_{key}_DIR"] = str(Path(directory) / key.lower())
        listing = ["plugins", "list", "--json"]
        results = [
            measure("module", "ashare.paper", listing, env),
            measure("forward", "ashare.cli", ["paper", *listing], env),
            measure("account_help", "ashare.paper", ["account", "--help"], env),
        ]
        print(json.dumps(results))


if __name__ == "__main__":
    main()
