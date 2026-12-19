# AShare

[English](README.en.md) · [命令行](docs/CLI.md) · [研究平台](docs/PLATFORM.md) · [性能记录](docs/PERF_LOG.md) · [更新日志](CHANGELOG.md)

AShare 是以 A 股为主的量化研究框架。用 Python 定义因子和策略，用 Rust 内核计算面板算子、组合回测和模拟成交。可以从一条表达式开始，在本地批量筛选、检查分组收益，再把选股信号交给考虑交易限制和成本的组合回测。

- **研究因子**。内置 Alpha158、Alpha101 和国泰君安 191 的公开实现。支持 Rank IC、分组多空、连续权重、滚动训练和多重检验。
- **检验能否成交**。A 股规则覆盖 T+1、涨跌停、停牌、整手、最低佣金、分红送转、红利税、退市和未成交顺延。回测与模拟盘共用 [`tradecore`](crates/tradecore/) 的费用和申报规则。
- **批量筛选**。默认由 CPU 精算全部组合。可选 MLX 在 Apple Metal 或 NVIDIA CUDA 上做第一轮筛选，再由 CPU 精算候选。

![AShare 的架构与成果](docs/assets/architecture.png)

## 快速开始

在仓库根目录使用 Python 3.13、[uv](https://docs.astral.sh/uv/) 和 [Rust 工具链](rust-toolchain.toml)。以下步骤不需要行情或数据密钥。

```bash
make dev
.venv/bin/ashare help --json
.venv/bin/ashare alpha check '-ts_std(turnover,[5,20,60])' --json
```

`alpha check` 会列出三个窗口对应的表达式、所需字段和历史长度。用 `.venv/bin/python` 可以直接跑下面的三日回测，并生成离线 HTML 报告。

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

示例允许零碎股且费用为零。第一行等权买入，第二行全为 `NaN` 表示不调仓，第三行清仓。`panelbt` 在目标所在行成交。由收盘信号构造次日订单时，在研究层用 `ashare.backtest.execution_targets` 对齐一次。

### 加载公开因子

```python
from ashare.factor.formula import load_registry

for name in ("alpha158", "alpha101", "gtja191"):
    registry = load_registry(name)
    print(name, len(registry), registry.names()[0])
```

| 因子集 | 已注册 | 逐条核对 |
|---|---:|---|
| Qlib Alpha158 | 158 | [转换与验证](docs/factors/ALPHA158_VERIFY.md) |
| WorldQuant Alpha101 | 101 | [公式核对](docs/factors/VERIFY_alpha101.md) |
| 国泰君安 191 | 186 | [核对结果](docs/factors/VERIFY_gtja191.md) · [5 条排除项](docs/factors/CONVENTIONS.md) |

参见[翻译约定](docs/factors/CONVENTIONS.md)、[来源与许可](docs/factors/sources/README.md)和[单因子检验 Notebook](docs/notebooks/single_factor_check.ipynb)。自行挖掘的因子和试验台账保存在本地。

<details>
<summary>用合成行情计算一个动量因子和次日 Rank IC</summary>

每行是交易日，每列是一只股票。20 日均值只用截至当天的收益，向前对齐的次日收益只作检验标签。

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

## 在自己的行情上筛选模板

仓库不分发行情。默认数据根目录是 `data/`，可用 `ASHARE_DATA_DIR` 指向已有数据根目录。自行同步 A 股行情时，从环境变量 `TUSHARE_TOKEN` 读取 [Tushare](https://tushare.pro) 凭据。用 `.venv/bin/ashare data sync` 同步，再用 `.venv/bin/ashare data build-panel` 构建面板。详见[数据位置](docs/DATA_LOCATIONS.md)和[自有数据接入](docs/DATA_SPEC.md)。

在项目环境里运行下面的命令。三个窗口 × 两种中性化 × 三种衰减 × 两种调仓周期，共 36 组。主池 TOP1800 附带 TOP800 子池，子池不重复计数。

```bash
.venv/bin/ashare status --json
.venv/bin/ashare alpha sweep --expr '-ts_std(turnover,[5,20,60])' \
  --universe TOP1800 --neutralize industry,cap+industry \
  --decay 0,6,12 --rebalance 1,5 --max-corr 0.70 --json
```

`sweep` 默认只看样本内（2016–2024），按连续权重收益筛选，未扣交易成本，不写入因子库。冻结名单后可用 `--validate-top K` 检查 2025 年验证期。测试期从 2026 年开始，只能通过独立的 `alpha test` 按规范表达式预约一次。策略成本和交易细节见[组合回测](docs/PLATFORM.md#策略回测)。

### 全量 GPU 连续权重回测

安装下文的 GPU 依赖后，用 `.venv/bin/ashare alpha sweep --file templates.txt --gpu-full --json` 在 GPU 上逐组计算含涨跌停、停牌和子池的 float32 连续权重账本。默认不做 CPU 复核。可加 `--cpu-verify 100` 精算 GPU 入选的前 100 组，或 `--cpu-verify all` 对照全部配置。复核后指标和名单以 CPU 为准。详见[精度边界和测速](docs/perf_log.d/gpu-full-sweep.md)。

### 可选 GPU 粗筛

准备 UTF-8 文件 `templates.txt`，每行一条模板。以下命令在开发环境中加装 GPU 依赖，保留现有依赖。

```bash
uv sync --all-packages --group dev --group ml --extra platform --extra gpu --inexact
.venv/bin/ashare alpha sweep --file templates.txt --rebalance 1,5 \
  --min-sharpe 0.5 --max-turnover 0.5 --min-coverage 0.8 --max-corr 0.70 \
  --gpu --gpu-top 60 --top 20 --json
```

GPU 用 float32 计算不含涨跌停和停牌限制的理想权重收益。`--gpu-top` 限制常规入围数，遇到不支持的算子或数值风险会额外交给 CPU。最终指标来自包含交易限制的 float64 复核，`--top` 决定最终返回上限。**初筛可能漏选**，需要逐组精算时去掉 `--gpu`、所有 `--gpu-*` 参数和 `--cpu-verify`。

### 性能实测

Apple M5 Pro，24 GiB 统一内存，MLX 0.32.4。A 股样本覆盖 2,187 个交易日、5,929 只股票，使用上述门槛和 `--gpu-top 60`。完整命令耗时包含启动、GPU 粗筛、CPU 精算、去重和结果输出。

| 模板 | 展开后表达式 | 输入组合 | GPU 阶段 | CPU 精算组合 | 完整命令 |
|---:|---:|---:|---:|---:|---:|
| 32 | 250 | 3,000 | 5.07 秒 | 60 | 17.77 秒 |
| 125 | 1,000 | 12,000 | 13.97 秒 | 132 | 35.87 秒 |
| 1,000 | 2,000 | 24,000 | 24.39 秒 | 84 | 47.55 秒 |

前两行各取三轮中位数，最后一行单次实测。12,000 组中有 72 组触发数值保护，24,000 组中有 24 组。详见 [GPU 测量与召回率](docs/GPU_MINING.md#批量模板测速)。

单次组合回测另有独立基准。4,000 日 × 5,500 只股票、约 100 只持仓、仅比例佣金，`panelbt` 每 21 日调仓耗时 2.70 ms，每日调仓 27.60 ms，均不含输入准备。见[引擎对比](docs/BENCHMARKS.md)、[算子对比](docs/PANELOPS_BENCHMARKS.md)和 [RQAlpha 逐笔对账](docs/RECON_RQALPHA.md)。

![每 21 日调仓的历史基准，横轴为对数时间](docs/assets/backtest-engines.svg)

| 引擎 | 每月调仓 | 加整手和现金缩减 | 每日调仓 |
|---|---:|---:|---:|
| **panelbt**（本仓库） | **2.7 ms** | **2.5 ms** | **27.6 ms** |
| 手写 NumPy 逐日循环，稀疏持仓 | 9.0 ms | 8.0 ms | 80.7 ms |
| vectorbt（Numba / Rust） | 1.20 s / 1.29 s | 0.99 s / — | 2.82 s / 1.70 s |
| bt / backtrader | 7.4 s / 331 s | 3.6 s / 278 s | 44.8 s / 336 s |

- 完整 A 股规则（涨跌停、停牌、T+1、最低佣金、分红送转及红利税、退市、未成交顺延）在同一面板上约 **1.7 ms**，加股指期货对冲腿约 **3.5 ms**；峰值内存 `0.46 GB`（bt `2.6 GB`、backtrader `2.9 GB`、vectorbt `6.6–8.2 GB`）。
- **因子算子（`panelops`）**：68 个时序、截面与逐元素算子（4,000 × 5,500 面板、窗口 20、缺失 5%），单线程 67/68 快于 NumPy、bottleneck 与单线程 Polars，默认多线程全部 68 个领先（`ts_rank` 19 ms、`cs_rank` 27 ms、`rank_ic` 56 ms 对 Polars 320 / 296 / 645 ms）。
- **端到端研究与核验**：真实 4,824 日 × 5,923 股上完成 95 个因子 + 秩 IC + 全历史风险模型 + 61 期组合优化 + A 股规则回测，从 `189.6 s` 降至 **`66.5 s`**；公司行为与交易所复权因子全历史对账 **53,487 个事件，0 个对不上**。

![一次完整研究在优化前后的耗时](docs/assets/research-run.svg)

## 按任务查文档

| 任务 | 入口 |
|---|---|
| 报告查看器与平台 | 安装 Node.js 22.12+ 和 npm，运行 `make web` 和 `.venv/bin/ashare platform serve`，打开 [127.0.0.1:8765](http://127.0.0.1:8765) 浏览 CLI 生成的因子、对比与回测报告。见[研究平台](docs/PLATFORM.md) |
| 8,987 个 A 股扩展字段 | 按需拉取 `cn-fields`（支持 `--fields-groups` 与 `--fields-years`），用 `ashare data fields --summary --json` 查质量分布。见 [OSS 同步](docs/OSS_SYNC.md#团队共享财报和资金流)、[财报 PIT 与资金流](docs/PIT_MONEYFLOW.md) 与 [Tushare 字段说明](docs/TUSHARE_FIELDS.md) |
| Agent 命令行与报告生成 | 运行 `.venv/bin/ashare help --json`；`report factor` / `report compare` 生成离线 HTML + PNG 并输出精简 JSON，`--max-bytes` 防撑爆上下文。见[统一命令行](docs/CLI.md) |
| 检验和搜索因子 | [分组回测](docs/GROUP_BACKTEST.md) · [因子挖掘](docs/MINING_NOTES.md) · [LLM 搜索](docs/LLM_MINING.md) · [机器学习](docs/ML_NOTES.md) |
| 构建和分析组合 | [风险与优化](docs/RISK_NOTES.md) · [资产配置](docs/ALLOCATION_NOTES.md) · [事件研究](docs/EVENTS_NOTES.md) · [归因与容量](docs/ANALYSIS_NOTES.md) · [报告](docs/REPORT_NOTES.md) |
| 扩展到其他市场 | [港美股](docs/HKUS_DATA.md) · [基金与转债](docs/FUND_CB_DATA.md) · [转债回测](docs/CB_BACKTEST.md) · [期货](docs/FUTURES_BACKTEST.md) · [境外期货](docs/FOREIGN_FUTURES.md) |
| 做加密资产研究 | [现货与永续](docs/CRYPTO_BACKTEST.md) · [分钟线](docs/CRYPTO_MINUTE.md) · [BTC 五分钟研究](docs/CRYPTO_5M_PREDICTION.md) · [BTC 单币因子与组合](docs/BTC_RESEARCH.md) |
| 接入和同步数据 | [期货行情](docs/FUTURES_DATA.md) · [共享行情同步](docs/OSS_SYNC.md) · [数据层核验](docs/DATA_NOTES.md) |
| 运行模拟盘 | [每日任务与对账](docs/PAPER_OPS.md) · [券商、行情和钩子插件](docs/BROKER_PLUGINS.md)。内置券商为模拟盘，外部适配器默认 `dry_run=True` |

## 开发与测试

[研究层](src/ashare/) 调用四个相互独立的原生扩展包。各包的 Python 运行依赖只有 NumPy。

| 包 | 用途 |
|---|---|
| [panelbt](packages/panelbt/) | 组合、期货和事件驱动回测，支持批量摘要与逐步模拟 |
| [panelops](packages/panelops/) | 时序与截面算子、IC 和换手 |
| [portopt](packages/portopt/) | 风险模型计算与锥规划求解 |
| [paperbroker](packages/paperbroker/) | 模拟订单、撮合、账户与结算 |

修改 Rust 后重新运行 `make dev`。`make check` 运行 Python 和 Rust 检查与测试，前端另用 `make web-check`。`make install-cli` 可把命令行启动器安装到用户目录。

[设计](docs/DESIGN.md) · [测试指南](docs/TESTING.md) · [路线图](docs/ROADMAP.md) · [Apache-2.0](LICENSE)

项目仍在开发，接口可能变化。研究示例不构成投资建议。
