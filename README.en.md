# AShare

[中文](README.md) · [CLI](docs/CLI.md) · [Research platform](docs/PLATFORM.md) · [Performance log](docs/PERF_LOG.md) · [Changelog](CHANGELOG.md)

AShare is a quantitative research framework for Chinese A-shares. Define factors and strategies in Python, then use Rust kernels for panel operations, portfolio backtests and paper trading. Start with a single expression, screen variations locally, inspect group returns and test a portfolio under trading constraints and costs.

- **Factor research.** Built-in implementations of Alpha158, Alpha101 and GTJA 191 support research with rank IC, long–short groups, continuous weights, rolling model training and multiple testing.
- **Execution.** A-share rules cover T+1, price limits, suspensions, board lots, minimum commissions, dividends, splits, dividend tax, delistings and unfilled orders. Backtesting and paper trading share fee and order-size rules in [`tradecore`](crates/tradecore/).
- **Batch screening.** By default, the CPU evaluates every combination. An optional first pass uses MLX on Apple Metal or NVIDIA CUDA to select candidates for CPU evaluation.

![AShare architecture and results](docs/assets/architecture.png)

## Quick start

Use Python 3.13, [uv](https://docs.astral.sh/uv/) and the [pinned Rust toolchain](rust-toolchain.toml). Run these commands from the repository root. No market data or credentials are needed.

```bash
make dev
.venv/bin/ashare help --json
.venv/bin/ashare alpha check '-ts_std(turnover,[5,20,60])' --json
```

`alpha check` lists the expressions, fields and history needed for each of the three windows. Run this three-day backtest with `.venv/bin/python` to produce a self-contained HTML report.

```python
import numpy as np
import panelbt as bt
from ashare.report import tearsheet

prices = np.array([[10., 20.], [11., 19.], [12., 21.]])
market = bt.Market(prices, prices, prices > 0, prices > 0)
targets = bt.Targets.from_dense([[0.5, 0.5], [np.nan, np.nan], [0., 0.]])
costs = bt.Costs(commission_rate=0, commission_min=0,
                 fee_rate_buy=0, fee_rate_sell=0, slippage=0)
config = bt.Config(initial_cash=1000, min_qty=0, qty_step=0, record_trades=True)
result = bt.run(market, targets, costs, config)
print(result.nav)  # [1.    1.025 1.125]

dates = ["20240102", "20240103", "20240104"]
symbols = ["A", "B"]
report = tearsheet(result, market, targets, dates, symbols)
report.save("report.html")
```

This example allows fractional shares and charges no fees. Buy equal weights on the first row, hold on the all-`NaN` row and liquidate on the last. `panelbt` executes targets on the supplied row. When a closing signal should trade the next day, align it once with `ashare.backtest.execution_targets`.

### Load public factors

```python
from ashare.factor.formula import load_registry

for name in ("alpha158", "alpha101", "gtja191"):
    registry = load_registry(name)
    print(name, len(registry), registry.names()[0])
```

| Factor set | Registered | Verification |
|---|---:|---|
| Qlib Alpha158 | 158 | [Conversion and checks](docs/factors/ALPHA158_VERIFY.md) |
| WorldQuant Alpha101 | 101 | [Formula checks](docs/factors/VERIFY_alpha101.md) |
| GTJA 191 | 186 | [Checks](docs/factors/VERIFY_gtja191.md) · [Five exclusions](docs/factors/CONVENTIONS.md) |

See [implementation conventions](docs/factors/CONVENTIONS.md), [sources and licences](docs/factors/sources/README.md) and the [single-factor notebook](docs/notebooks/single_factor_check.ipynb). Locally mined factors and experiment ledgers stay outside version control. Most detailed guides are in Chinese.

<details>
<summary>Compute momentum and next-day rank IC on synthetic prices</summary>

Rows are trading days and columns are securities. The 20-day mean uses returns available by the end of each day. Next-day returns are used only as evaluation labels.

```python
import numpy as np
import panelops

rng = np.random.default_rng(0)
close = 10 * np.exp(np.cumsum(rng.normal(0, 0.02, (500, 300)), axis=0))
ret = close[1:] / close[:-1] - 1
momentum = panelops.cs_rank(panelops.ts_mean(ret, window=20))
forward = np.vstack([ret[1:], np.full((1, 300), np.nan)])
ic = panelops.rank_ic(momentum, forward)
print(np.isfinite(ic).sum())  # 479
```

</details>

## Screen templates on your data

Market data is distributed separately by its providers. The default data root is `data/`. Set `ASHARE_DATA_DIR` to use an existing root. To build an A-share panel from [Tushare](https://tushare.pro), set `TUSHARE_TOKEN` in the environment, run `.venv/bin/ashare data sync`, then `.venv/bin/ashare data build-panel`. See [data locations](docs/DATA_LOCATIONS.md) and the [data package specification](docs/DATA_SPEC.md).

This example evaluates 36 combinations across three windows, two neutralisation methods, three decay settings and two rebalance intervals. TOP1800 includes a nested TOP800 check, which does not double the count.

```bash
.venv/bin/ashare status --json
.venv/bin/ashare alpha sweep --expr '-ts_std(turnover,[5,20,60])' \
  --universe TOP1800 --neutralize industry,cap+industry \
  --decay 0,6,12 --rebalance 1,5 --max-corr 0.70 --json
```

By default `sweep` screens in-sample data only (2016–2024), using continuous-weight returns before costs. It leaves the factor library unchanged. Once the shortlist is frozen, `--validate-top K` adds 2025 validation results. The separate `alpha test` command reserves the test period (2026 onwards) once per canonical expression. See [portfolio backtesting](docs/PLATFORM.md#策略回测) for execution and costs.

### Full GPU weight backtests

After installing the optional dependencies below, run `.venv/bin/ashare alpha sweep --file templates.txt --gpu-full --json` to backtest every in-sample configuration in float32, including trade restrictions and nested universes. CPU verification is optional. Add `--cpu-verify 100` to recompute the first 100 GPU selections or `--cpu-verify all` to recompute every configuration. When enabled, CPU results determine the final list and metrics. See [accuracy and timings](docs/perf_log.d/gpu-full-sweep.md).

### Optional GPU screening

Prepare a UTF-8 file called `templates.txt` with one template per line. The sync command adds GPU support to the development environment and retains installed extras.

```bash
uv sync --all-packages --group dev --group ml --extra platform --extra gpu --inexact
.venv/bin/ashare alpha sweep --file templates.txt --rebalance 1,5 \
  --min-sharpe 0.5 --max-turnover 0.5 --min-coverage 0.8 --max-corr 0.70 \
  --gpu --gpu-top 60 --top 20 --json
```

The GPU estimates returns in float32 using ideal weights without price limits or suspensions. `--gpu-top` caps the regular shortlist. Unsupported expressions and numerical exceptions go to the CPU in addition to that cap. The CPU recomputes final metrics in float64 with trading constraints. `--top` caps the returned list. **Screening can miss candidates.** Omit `--gpu`, all `--gpu-*` options and `--cpu-verify` to evaluate every combination on the CPU.

### Measured performance

Apple M5 Pro, 24 GiB unified memory, MLX 0.32.4. The A-share sample covers 2,187 trading days and 5,929 securities. The runs used the thresholds above and `--gpu-top 60`. Total wall time includes startup, screening, CPU evaluation, deduplication and output.

| Templates | Expressions | Input combinations | GPU stage | CPU evaluations | Total wall time |
|---:|---:|---:|---:|---:|---:|
| 32 | 250 | 3,000 | 5.07 s | 60 | 17.77 s |
| 125 | 1,000 | 12,000 | 13.97 s | 132 | 35.87 s |
| 1,000 | 2,000 | 24,000 | 24.39 s | 84 | 47.55 s |

The first two rows are medians of three runs each. The last row is a single run. Numerical range checks sent an additional 72 combinations to the CPU in the 12,000 case and 24 in the 24,000 case. See [GPU measurements and recall](docs/GPU_MINING.md#批量模板测速).

A separate `panelbt` benchmark used 4,000 days, 5,500 stocks, about 100 holdings and proportional commission only. Rebalancing every 21 days took 2.70 ms and daily rebalancing took 27.60 ms, excluding input preparation. See [engine comparisons](docs/BENCHMARKS.md), [operator benchmarks](docs/PANELOPS_BENCHMARKS.md) and [RQAlpha reconciliation](docs/RECON_RQALPHA.md).

![Historical benchmark for rebalancing every 21 days, log time scale](docs/assets/backtest-engines.en.svg)

| Engine | Monthly rebalance | With board lots & cash scaling | Daily rebalance |
|---|---:|---:|---:|
| **panelbt** (this repo) | **2.7 ms** | **2.5 ms** | **27.6 ms** |
| Hand-written NumPy, sparse holdings | 9.0 ms | 8.0 ms | 80.7 ms |
| vectorbt (Numba / Rust) | 1.20 s / 1.29 s | 0.99 s / — | 2.82 s / 1.70 s |
| bt / backtrader | 7.4 s / 331 s | 3.6 s / 278 s | 44.8 s / 336 s |

- The complete A-share rule set (price limits, suspensions, T+1, minimum commission, dividends/splits with tax, delisting, unfilled order carry-forward) runs in ~**1.7 ms** on the same panel (~**3.5 ms** with an index-futures hedge); peak memory is `0.46 GB` vs `2.6 GB` (bt), `2.9 GB` (backtrader) and `6.6–8.2 GB` (vectorbt).
- **Factor operators (`panelops`)**: across 68 operators on a 4,000 × 5,500 panel (window 20, 5% missing), single-threaded `panelops` beats NumPy, bottleneck and single-threaded Polars on 67/68 ops, and default multi-threaded beats all libraries on all 68 (`ts_rank` 19 ms, `cs_rank` 27 ms, `rank_ic` 56 ms vs Polars 320 / 296 / 645 ms).
- **End-to-end research & verification**: evaluating 95 factors + rank IC + full-history fundamental risk model + 61 month-end portfolio solves + full A-share backtest on 4,824 × 5,923 real data runs in **`66.5 s`** (down from `189.6 s`); corporate actions reconcile against exchange adjustment factors across **53,487 events with 0 failures**.

![End-to-end research run before and after the optimisation round](docs/assets/research-run.en.svg)

## Guides by task

| Task | Where to start |
|---|---|
| Work in a browser | With Node.js 22.12+ and npm, run `make web` and `.venv/bin/ashare platform serve`. Open [127.0.0.1:8765](http://127.0.0.1:8765). See the [platform guide](docs/PLATFORM.md) |
| Test and discover factors | [Group backtests](docs/GROUP_BACKTEST.md) · [Mining](docs/MINING_NOTES.md) · [LLM search](docs/LLM_MINING.md) · [Machine learning](docs/ML_NOTES.md) |
| Build and analyse portfolios | [Risk and optimisation](docs/RISK_NOTES.md) · [Allocation](docs/ALLOCATION_NOTES.md) · [Events](docs/EVENTS_NOTES.md) · [Attribution and capacity](docs/ANALYSIS_NOTES.md) · [Reports](docs/REPORT_NOTES.md) |
| Use other markets | [Hong Kong and US equities](docs/HKUS_DATA.md) · [Funds and convertible bonds](docs/FUND_CB_DATA.md) · [Convertible backtests](docs/CB_BACKTEST.md) · [Futures](docs/FUTURES_BACKTEST.md) · [Overseas futures](docs/FOREIGN_FUTURES.md) |
| Study crypto markets | [Spot and perpetuals](docs/CRYPTO_BACKTEST.md) · [Minute bars](docs/CRYPTO_MINUTE.md) · [Five-minute BTC research](docs/CRYPTO_5M_PREDICTION.md) · [BTC factors and timing](docs/BTC_RESEARCH.md) |
| Connect and sync data | [Futures data](docs/FUTURES_DATA.md) · [Shared data sync](docs/OSS_SYNC.md) · [Data verification](docs/DATA_NOTES.md) |
| Run paper trading | [Daily operations and reconciliation](docs/PAPER_OPS.md) · [Broker, feed and hook plugins](docs/BROKER_PLUGINS.md). The built-in broker simulates trades. External adapters default to `dry_run=True` |

## Development and testing

The [research layer](src/ashare/) calls four independent native extension packages. NumPy is their only Python runtime dependency.

| Package | Purpose |
|---|---|
| [panelbt](packages/panelbt/) | Portfolio, futures and event-driven backtests, batch summaries and step-by-step simulation |
| [panelops](packages/panelops/) | Time-series and cross-sectional operators, IC and turnover |
| [portopt](packages/portopt/) | Risk model calculations and conic optimisation |
| [paperbroker](packages/paperbroker/) | Simulated orders, matching, accounts and settlement |

Rerun `make dev` after editing Rust. `make check` runs Python and Rust checks and tests. Run `make web-check` separately for the frontend. `make install-cli` installs the launcher in your user directory.

[Design](docs/DESIGN.md) · [Testing](docs/TESTING.md) · [Roadmap](docs/ROADMAP.md) · [Apache-2.0](LICENSE)

Interfaces may change as the project evolves. The research examples do not constitute investment advice.
