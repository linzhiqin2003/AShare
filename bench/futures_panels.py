"""建账、广播、交易限制与坏输入诊断。计时以外另核对对象和交易。"""

import gc
import hashlib
import json
import pickle
import resource
import subprocess
import sys
import time
import tracemalloc

import numpy as np
import panelbt as bt

CASES = (
    "tiny",
    "minimal",
    "bars",
    "locked",
    "broadcast",
    "sparse",
    "bad-price",
    "bad-rate",
)


def fixture(name):
    t, n = (9, 5) if name == "tiny" else (1500, 384)
    rng = np.random.default_rng(20261213)
    prices = rng.uniform(90.0, 110.0, (t, n))
    params = dict(
        settlement=prices,
        close=prices,
        exec_price=prices,
        expiry=np.full(n, t),
        multiplier=10.0,
        margin_rate=0.10,
        config=bt.Config(initial_cash=1e7, record_trades=True, record_positions=True),
    )
    if name in ("tiny", "bars", "locked", "broadcast", "sparse"):
        params.update(
            open=prices,
            high=prices + 1.0,
            low=prices - 1.0,
            volume=rng.integers(1, 1000, (t, n)).astype(float),
            infer_locked=name != "bars",
        )
        params["volume"][1::5, ::8] = np.nan
        params["high"][1::13] = params["low"][1::13] = prices[1::13]
    if name == "broadcast":
        params.update(
            no_buy=rng.random((1, n)) < 0.05,
            no_sell=rng.random((t, 1)) < 0.05,
            fee_per_contract=np.full((t, 1), 0.50),
            fee_rate=np.full((1, n), 0.00025),
            limit_up=np.full((1, n), 108.0),
            limit_down=92.0,
            delivery_fee_rate=np.full((1, n), 0.001),
            cash_settled=np.arange(n) % 2 == 0,
            expiry=np.full(n, t - 2),
        )
    if name == "sparse":
        params["tradable"] = rng.random((t, n)) > 0.9
        params["tradable"][0, :4] = True
        params["margin_rate"] = np.asfortranarray(rng.uniform(0.10, 0.20, (t, n)))
        params["fee_rate"] = np.full((t, n), 0.0001)[:, ::-1]
        params["open"] = np.asfortranarray(prices)
    if name == "bad-price":
        params["close"] = -prices
    if name == "bad-rate":
        params["margin_rate"] = np.full((t, n), np.nan)

    def run():
        try:
            book = bt.FuturesBook(**params)
        except ValueError as exc:
            if name not in ("bad-price", "bad-rate"):
                raise
            return str(exc)
        assert not name.startswith("bad-")
        return book

    return run


def signature(value):
    if isinstance(value, str):
        return hashlib.sha256(value.encode()).hexdigest()
    target = np.full(value.shape, np.nan)
    target[0, :4] = 1.0
    target[-1, :4] = 0.0
    result = value.run(target, "lots")
    assert result.diagnostics["trades"] > 0
    digest = hashlib.sha256()

    class Sink:
        def write(self, data):
            digest.update(data)

    pickle.dump((value, result), Sink(), protocol=5)
    return digest.hexdigest()


def measure(name):
    run = fixture(name)
    gc.collect()
    repeat = 64 if name == "tiny" else 1
    start, cpu = time.perf_counter_ns(), time.process_time_ns()
    for _ in range(repeat - 1):
        run()
    result = run()
    cpu_ms = (time.process_time_ns() - cpu) / 1e6 / repeat
    ms = (time.perf_counter_ns() - start) / 1e6 / repeat
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    sha = signature(result)
    del result
    gc.collect()
    tracemalloc.start()
    again = run()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert signature(again) == sha
    return dict(
        name=name,
        ms=ms,
        cpu_ms=cpu_ms,
        peak_bytes=peak,
        rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
        sha256=sha,
    )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        result = measure(sys.argv[1])
    else:
        result = [
            json.loads(subprocess.check_output([sys.executable, "-P", __file__, name]))
            for name in CASES
        ]
    print(json.dumps(result, allow_nan=False))
