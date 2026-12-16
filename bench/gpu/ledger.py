"""同一批日调仓目标，交替比较 CPU 全量账本与 MLX 账本，包含传输与读回。"""

import argparse
import json
import time

import numpy as np
from panelbt.weights import run_weights_batch

from ashare.factor.mining.gpu.backend import MLXBackend
from ashare.factor.mining.gpu.ledger import LEDGER_ID, WeightLedger


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=int, default=2185)
    parser.add_argument("--columns", type=int, default=3457)
    parser.add_argument("--books", type=int, default=16)
    parser.add_argument("--repeat", type=int, default=4)
    args = parser.parse_args()
    b, t, n = args.books, args.days, args.columns
    if min(b, t, n, args.repeat) < 1:
        parser.error("规模和轮数必须为正")
    rng = np.random.default_rng(183)
    w = rng.standard_normal((b, t, n), dtype=np.float32)
    w -= w.mean(axis=2, keepdims=True)
    w /= np.abs(w).sum(2, keepdims=True)
    w[:, 4::13, ::5] = np.nan
    r = rng.standard_normal((t, n), dtype=np.float32) * 0.02
    perm = rng.choice(
        np.arange(4, dtype=np.uint8), size=(t, n), p=[0.04, 0.02, 0.02, 0.92]
    )
    ret = r.astype(float)
    targets = w.astype(float)
    buy, sell = (perm & 1) != 0, (perm & 2) != 0
    be = MLXBackend()
    ledger = WeightLedger(be)

    def cpu():
        result = run_weights_batch(ret, targets, buy, sell, keep_weights=False)
        return np.stack([np.stack((v.pnl, v.turnover), axis=1) for v in result])

    def gpu():
        out, _ = ledger.run(*map(be.mx.array, (w, r, perm)), [(0, 1)])
        return np.asarray(out).copy()[:, 0]

    ref = cpu()

    def check(result):
        delta = np.abs(result - ref).max(axis=(0, 1))
        np.testing.assert_array_less(delta, [1e-7, 1e-5])
        return delta.tolist()

    max_error = check(gpu())
    pairs = []
    for i in range(args.repeat):
        row = {}
        for run in (cpu, gpu) if i % 2 == 0 else (gpu, cpu):
            tick = time.perf_counter()
            out = run()
            row[run.__name__] = time.perf_counter() - tick
            check(out)
        pairs.append(row)
    print(
        json.dumps(
            dict(
                backend=be.device,
                kernel=LEDGER_ID,
                shape=w.shape,
                seconds=pairs,
                max_error=max_error,
            )
        )
    )


if __name__ == "__main__":
    main()
