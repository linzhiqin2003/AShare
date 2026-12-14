"""合成两钱包的初始化、指纹和快照对照，交易与行情生成不计时。"""

import gc
import hashlib
import json
import time
import tracemalloc
from dataclasses import replace
from statistics import median

import numpy as np
import panelbt as bt

from ashare.backtest.crypto_wallets import TwoWallet
from test.test_crypto import scenario
from test.test_crypto_wallets import ZERO, markets


def pair(days, count):
    prices = np.full((days, count), 100.0)
    f, _, _, config = scenario(prices, np.zeros_like(prices), costs=ZERO)
    s, u = markets([100] * days)
    valid = np.ones_like(prices, bool)
    s.market = bt.Market(prices, prices, valid, valid, crypto_spot=True)
    u.market = replace(f, futures=replace(f.futures, multiplier=np.full(count, 0.1)))
    u.config = config
    for market in (s, u):
        coins = [f"C{j:04d}" for j in range(count)]
        market.symbols = tuple(f"{market.kind}:{name}USDT" for name in coins)
        market.profiles = [
            dict(market.profiles[0], coin=c, instrument=instrument)
            for c, instrument in zip(coins, market.symbols, strict=True)
        ]
        market.signal_prices = np.vstack([np.full((1, count), np.nan), prices[:-1]])
        market.arrays = {
            "coin_units": np.ones((1, count)),
            "lifecycle": np.full(prices.shape, "active", dtype=object),
            "execution_symbol": np.tile(
                np.asarray(market.symbols, dtype=object), (days, 1)
            ),
        }
    return s, u


def measure(name, fn, verify, repeats=5):
    samples, cpu = [], []
    expected = verify(fn())
    for i in range(repeats + 1):
        gc.collect()
        if i == repeats:
            tracemalloc.start()
        before = time.process_time_ns()
        start = time.perf_counter_ns()
        value = fn()
        ms = (time.perf_counter_ns() - start) / 1e6
        if i == repeats:
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
        else:
            cpu.append((time.process_time_ns() - before) / 1e6)
            samples.append(ms)
        assert verify(value) == expected
        del value
    return dict(
        name=name,
        ms=median(samples),
        cpu_ms=median(cpu),
        peak_bytes=peak,
        sha256=expected,
    )


def run():
    spot, usdm = pair(1536, 64)
    plan = np.full((1536, 64, 2), np.nan)

    def new():
        return TwoWallet(spot, usdm, plan)

    yield measure("init", new, lambda s: s._fingerprint)
    sim = new()
    yield measure("digest", sim._digest, lambda v: v)
    for _ in range(1480):
        sim.step()
    yield measure("snapshot", sim.snapshot, lambda b: hashlib.sha256(b).hexdigest())
    snapshot = sim.snapshot()
    yield measure(
        "restore",
        lambda: TwoWallet.restore(snapshot, spot, usdm, plan),
        lambda s: hashlib.sha256(s.snapshot()).hexdigest(),
        repeats=3,
    )
    # 在持有真实逐行头寸时重复测量，避免只有全零暴露的快照受益。
    rng = np.random.default_rng(3061)
    orders = np.full_like(plan, np.nan)
    orders[1:, :, 0] = rng.integers(0, 3, orders[1:, :, 0].shape)
    orders[1:, :, 1] = rng.uniform(-0.7, 0.7, orders[1:, :, 1].shape)
    live = TwoWallet(
        spot,
        usdm,
        orders,
        initial=(100000, 100000),
        allow_residual=True,
        record_trades=False,
    )
    for _ in range(1480):
        live.step()
    assert np.any(live._residual[1 : live.day])
    yield measure("positions", live.snapshot, lambda b: hashlib.sha256(b).hexdigest())
    # 让每行都不同，检查不能合并字符串行时的通用路径。
    for market in (spot, usdm):
        market.arrays["execution_symbol"][:, 0] = [f"v{i}" for i in range(len(plan))]
        market.arrays["lifecycle"][::2, 1] = "ended"
    yield measure("changing", sim._digest, lambda v: v)
    for m in (spot, usdm):
        for a in m.arrays["execution_symbol"], m.arrays["lifecycle"]:
            a[1::2, :] = np.array([f"var{i}" for i in range(a.shape[1])])
    yield measure("churn", sim._digest, lambda v: v)
    # 所有合约每个时点都换一个名字，强制走非重复编码路径。
    for m in (spot, usdm):
        table = m.arrays["execution_symbol"]
        table.flat[:] = [f"s{i:07d}" for i in range(table.size)]
    yield measure("unique", sim._digest, lambda v: v)


if __name__ == "__main__":
    print(json.dumps(list(run())))
