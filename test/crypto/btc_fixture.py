"""只在临时目录创建带波动和真实结算时点的 BTC 合成库。"""

import json

import numpy as np

from test.crypto.test_backtest import sample
from test.crypto.test_timing_c8 import settings


def wave(data):
    for bars in data["data"].values():
        for i, bar in enumerate(bars["klines"]):
            bar.update(
                open=100 + float(np.sin(i / 20)),
                close=100 + float(np.sin((i + 1) / 20)),
                quote_volume=1000000 + 150000 * float(np.sin(i / 17)),
                taker_buy_quote_volume=500000 + 100000 * float(np.sin(i / 11)),
            )


def study_files(root):
    root.mkdir(exist_ok=True)
    cfg = settings(
        ledger=str((root / "ledger.jsonl").resolve()), assume="conservative", horizon=2
    )
    path = root / "study.json"
    path.write_text(json.dumps(cfg.value))
    ds = sample(root, kind="usdm", hours=81 * 24, change=wave)
    return ds, cfg, path
