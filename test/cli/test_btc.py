"""BTC 命令只用合成数据，检查独立跨所输入和正式台账。"""

import json

import numpy as np
import polars as pl

from ashare.data.crypto.timeutil import DAY
from test.crypto.btc_fixture import study_files
from test.crypto.test_timing_c8 import T


def test_catalog_file_and_missing_schema(cli, cli_env):
    path = cli_env / "formulas.txt"
    path.write_text("# 示例\nclose / ts_delay(close, [24, 72])-1\n")
    code, out, _ = cli("btc", "catalog", "--name", "momentum_24h", "--file", path)
    assert code == 0 and out["data"]["count"] == 2
    assert [r["lookback"] for r in out["data"]["items"]] == [24, 72]
    code, _, err = cli("btc", "catalog", "--expr", "rank(close)")
    assert code == 1 and "截面" in err[-1]["message"]
    code, _, err = cli(
        "btc",
        "sweep",
        "study.json",
        "--name",
        "momentum_24h",
        "--stage",
        "confirmation",
    )
    assert code == 1 and "参数" in err[-1]["message"]


def test_sweep_market_and_combination(cli, cli_env):
    ds, cfg, path = study_files(cli_env / "btc")
    x = np.arange(40)
    source = cli_env / "exchanges.parquet"
    pl.DataFrame(
        {
            "available_at": T + x * DAY,
            "bn_funding_1d": np.sin(x),
            "hl_funding_1d": np.cos(x),
        }
    ).write_parquet(source)
    market = cli_env / "breadth.parquet"
    pl.DataFrame(
        {
            "available_at": np.repeat(T + x * DAY, 2),
            "symbol": ["A", "B"] * 40,
            "return_1d": np.sin(np.arange(80)),
            "funding_1d": np.cos(np.arange(80)),
        }
    ).write_parquet(market)
    args = [
        path,
        "--data",
        ds.root,
        "--source",
        f"23={source}",
        "--market",
        f"23={market}",
        "--expr",
        "funding_spread",
        "--expr",
        "market_return",
    ]
    code, out, err = cli(
        "btc",
        "sweep",
        *args,
        "--hours",
        "1,4",
        "--targets",
        "return,volatility,downside",
    )
    assert code == 0, (err, cli.failures)
    assert out["data"]["tests"] == 12
    assert {g["eligible"] for g in out["data"]["groups"]} == {2}
    code, out, err = cli(
        "btc",
        "combine",
        *args,
        "--method",
        "ridge",
        "--train-days",
        "10",
        "--refit-days",
        "4",
        "--long-only",
        "--positions",
    )
    assert code == 0, (err, cli.failures)
    report = out["data"]
    assert report["attempts"] == 13
    assert len(report["positions"]) == len(report["available_at"]) == report["days"]
    assert all(0 <= v <= 1 for v in report["positions"])
    assert max(report["available_at"]) < cfg.bounds("mining")[1]
    records = [
        json.loads(line) for line in (ds.root / "ledger.jsonl").read_text().splitlines()
    ]
    assert [r["event"] for r in records] == ["exploration", "exploration"]
    code, _, err = cli("btc", "sweep", *args, "--source", f"0={source}")
    assert code == 1 and "重复" in err[-1]["message"]
