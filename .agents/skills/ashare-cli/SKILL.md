---
name: ashare-cli
description: "用 ashare CLI 做 A 股量化投研、因子检验、BRAIN 模板批量筛选、组合回测、数据与 OSS 巡检、模拟盘运维。Use the ashare CLI for A-share quant research, factor testing, WorldQuant BRAIN alpha template sweeps, backtesting, data and OSS inspection, and paper trading."
---

# AShare 研究操作手册

能用 CLI 完成就不要写临时 Python 脚本。命令找不到时，在仓库用 `.venv/bin/ashare` 或 `uv run --no-sync ashare`。先确认数据版本和结果目录，禁止误用其他工作树的库。

## 读结果

每次都加 `--json`。分别捕获 stdout、stderr 和退出码。成功只解析 stdout 的一个对象，核对 `schema: "ashare.cli/1"` 和 `command`，取 `data`。缺失值为 null。忽略 stderr 的 `event: "job"` 进度行，可留存其中的 id。失败读 stderr 末行 JSON 的 error、message、hint。上下文紧张时加 `--max-bytes 16384`（或设环境变量 `ASHARE_CLI_MAX_BYTES`），超长 JSON 自动落盘并返回结构化摘要与 `artifact` 路径。

| 退出码 | 处理 |
|---|---|
| 0 | 成功，检查结果数量和指标是否有效 |
| 1 | 用法或表达式错误，查帮助、字段与算子再改 |
| 2 | 数据不可用，检查挂载、文件、面板版本 |
| 3 | 规则拒绝或取消，查已有记录，严禁绕过或自动重试 |
| 4 | 计算失败，查任务和输入，需要时加 `--debug` 看脱敏诊断 |

## 冷启动

从上到下查，按需选主题。已有入口的详细参数放在 `--` 后，追加 `--help` 只读帮助。

```sh
ashare status --json
ashare memory status --json
ashare help --json
ashare guide fields --json
ashare guide operators --json
ashare guide rewrites --json
ashare guide windows --json
ashare guide universe --json
ashare guide neutralize --json
ashare guide costs --json
ashare guide pitfalls --json
ashare guide workflows --json
ashare data search 收盘 --limit 20 --json
ashare data fields --summary --json
ashare data fields --include-research --limit 50 --offset 0 --json
ashare data fields --tier 高覆盖候选 --unique-values --names-only --output fields.txt --json
ashare data fields --tier 高覆盖候选 --min-train 0.9 --min-recent 0.8 --min-recent-cs-days 60 --names-only --limit 50 --json
ashare data fields --group fund_period --group minute_5 --varying-only --summary --json
ashare data fields --max-bytes 8192 --json
ashare data field fi_profit_dedt --json
ashare data quote 000001.SZ --days 5 --json
ashare data quote 000001.SZ --adjusted --days 5 --json
```

## 先筛选，再冻结

先写下假设、方向和通过门槛，记录所有试验数。将下列大写占位符和文件名换成本次输入，表达式用单引号。先检查每个模板的 rewritten、variants 与 warnings。文件用 UTF-8，每行一个模板，跳过空行和 # 注释，`--file -` 读标准输入。每个模板最多展开 8 组，多个模板可同批跑。

```sh
ashare alpha check '-ts_std(turnover,[5,20,60])' --json
ashare alpha sweep --file templates.txt --neutralize industry,cap+industry --decay 0,6,12 --max-corr 0.70 --max-library-corr 0.70 --hypothesis '资金流反转' --family moneyflow --json
ashare alpha sweep --expr '-ts_std(turnover,[5,20,60])' --universe TOP1800 --min-sharpe 1 --min-fitness 0.5 --max-turnover 0.70 --top 10 --workers 2 --threads 2 --json
ashare alpha sweep --file templates.txt --min-sharpe 1 --min-fitness 0.5 --max-corr 0.70 --gpu --gpu-top 120 --gpu-margin 0.25 --json
```

全量 GPU 用 `ashare alpha sweep --file templates.txt --gpu-full --json`。所有 IS 配置均按交易限制运行 float32 连续权重回测。可加 `--cpu-verify 100` 精算 GPU 入选的前 100 组，或 `--cpu-verify all` 对照全部。复核后名单以 CPU 为准，有限复核无法找回 GPU 已淘汰的候选。关注 gpu.gpu_backtested、gpu.cpu_rechecked 和 gpu.verification。与 `--gpu`、`--full` 互斥。设备或算子不支持会报错。

P-068 默认 `weights_only`，按信号合并衰减和调仓变体。仓库基准 312 组仅权重回测约 16 秒，未计求值和读盘。看 total_sims、passed_count 和 survivors。按 IS 夏普降序，相关上限针对与已入选者的 IS 日盈亏绝对相关。粗筛不入因子库。可选 `--gpu`（默认关闭，需 `--extra gpu`）先以 MLX float32 无交易限制粗筛再将放行候选送 Rust float64 精确复核，最终结果不含 float32 数字。

- IS（2016–2024）用于调参搜索。只在 IS 确定表达式、配置和名单，保留原始输入文件。
- VALIDATION（2025）只对冻结候选显式查看。固定筛选命令后追加 `--validate-top K` 验证前 K 名，或用下方深评命令。对比已入库结果时才加 `--validation`。不得据此重新调参。
- TEST（2026 起）按规范表达式在共享结果库全局仅一次。仅在用户明确要求最终检验时执行 `ashare alpha test ENTRY --once --json`。SQLite 原子预约，预约后失败也消耗机会。严禁试探性运行、改别名或换库重试。

## 深评、入库与组合回测

`alpha run` 会同时计算 IS 和验证期，默认写共享库。取 `data.items[].entry` 完整 ID，后续一律用它，名称可能重复。

```sh
ashare alpha run '-ts_std(turnover,20)' --universe TOP1800 --neutralize cap+industry --decay 6 --weights-portfolio --json
ashare alpha corr ENTRY --json
ashare library list --sort sharpe --json
ashare library show ENTRY --json
ashare library compare ENTRY_A ENTRY_B --json
ashare library compare ENTRY_A ENTRY_B --validation --json
ashare library tag ENTRY reviewed candidate --json
ashare library export --output library.json --json
ashare backtest entry ENTRY --settings '{"top_n":30,"rebalance":"month"}' --json
ashare backtest weights weights.npz --json
ashare portfolio combine ENTRY_A ENTRY_B --method min_corr --max-corr 0.70 --report --json
ashare portfolio optimize ENTRY_A ENTRY_B --rebalance month --max-weight 0.03 --industry-bound 0.03 --json
ashare ml fuse ENTRY_A ENTRY_B --models ridge,lgbm,mlp,cs_attn,gru --blend rank_icir --save-signal alpha.npz --report --json
ashare portfolio optimize --signal alpha.npz --rebalance month --max-weight 0.03 --industry-bound 0.03 --json
ashare memory log --limit 20 --json
ashare memory note '低换手波动溢价' --family vol --status validated --json
ashare report factor ENTRY --json
ashare report factor '-ts_std(turnover,20)' --compare-neutral --json
ashare report compare ENTRY_A ENTRY_B --json
ashare report html report.json --output report.html --register --json
ashare report list --json
ashare eval factor '-ts_std(turnover,20)' --json
ashare mine run --strategy random --count 20 --seed 0 --json
```

- `report factor` / `report compare` / `report html --register` 将离线交互 HTML 与高清 PNG 登记到本地报告中心，stdout 仅输出精简核心指标、中文告警与 `viewer_url`，打开 `ashare platform serve --json -- --help` 对应的 Web 报告查看器即可沉浸查阅。

- `alpha` 的 open/high/low/close/vwap 自动乘 adj_factor，volume 自动除以它，含分红送转调整。原始面板与 `data quote` 默认未复权，勿给表达式重复复权。
- decay 只作用于连续权重书（weights_portfolio / weights_only）。深评须加 `--weights-portfolio` 才算这本账，默认摘要仍为分组多空，两种夏普不能混用。
- sweep 收益未扣成本。Margin 低于 15 bp 的因子不要直接当 A 股实盘单因子。用 backtest 检查成本、受限成交、回撤。外部 NPZ 给信号日 dates、symbols、weights，系统统一错位到下一交易日。
- eval 和 backtest 包含验证期，只用于冻结后的评估。mine 另有挖掘台账与留出纪律，禁止自动解锁。

## 巡检、运维与资源

A 股时点财报、资金流、分时、事件等研究字段以 `cn-fields` 单独共享，配合匹配的 `cn-panel` 使用。目录中的预置研究字段按披露日代理读取。下载版无原始档案，不支持严格观测模式或自定义科目。经授权发布时先对本地源库执行 `data verify-research --all-fields` 与 `data export-fields --extended --inventory --only-gaps`，复核缺口及对账警告，再用 `data export-fields --extended --output-root STAGE` 导出，推送范围只选 `cn-fields`。禁止同步整个研究目录。详见 `docs/OSS_SYNC.md` 和 `docs/TUSHARE_FIELDS.md`。

第二版 `data fields --summary` 才给出下载版的实际质量分布。先看 `nonempty`、`varying_expression`、`recent_cross_section`，再按 `groups` 和 `flags` 中的实际取值筛选。低覆盖、空列和常数均保留。多次指定 `--require-flag` 时须全部命中，任一 `--exclude-flag` 命中即排除。按已选范围使用 `--unique-values`，只保留非常数表达式列，每组全期同值字段留一个。该结果只作目录去重。分时先核对 `m5_valid`，北交所另查 `m5_valid_1505`，公募月末持仓不能和每天公布的批次相加，市场及现况附表不能倒填历史。

先查状态。写数据、发布、运行账户前核对目标和授权。OSS 凭据由环境提供，示例只预演传输。模拟盘报告参数为账户目录。

```sh
ashare data status --json
ashare data locations --json
ashare data oss status --json
ashare data oss pull --scope cn-panel,cn-fields --dry-run --json
ashare data oss pull --scope cn-fields --fields-groups core --dry-run --json
ashare data oss pull --scope cn-fields --fields-groups non-minute --fields-years 2020:2026 --dry-run --json
ashare data oss push --root STAGE --scope cn-fields --dry-run --json
ashare data oss pull --scope cn-panel --dry-run --json
ashare data oss push --scope cn-panel --dry-run --json
ashare futures verify --json -- --help
ashare funds verify --json -- --help
ashare crypto verify --json -- --help
ashare crypto metrics status --json
ashare spec check PACKAGE --json
ashare timing guide --json
ashare timing check study.json --json
ashare btc catalog --family price --json
ashare btc sweep study.json --expr 'ts_delta(close,[24,168])' --hours 4,24 --targets return,downside --json
ashare btc evaluate study.json --name momentum_168h --json
ashare btc combine study.json --name momentum_168h --name cvd_24h --method ridge --json
ashare paper plugins list --json
ashare paper daily status --json
ashare paper status ACCOUNT_DIR --json
ashare paper report ACCOUNT_DIR --json
ashare jobs list --json
ashare jobs show JOB --json
ashare jobs cancel JOB --json
```

BTC 单币用小时原价。sweep 的期限按小时，evaluate 和 combine 的设定按天，均限挖掘期。现货、合约指标与外部时点表的接入方式见 `docs/BTC_RESEARCH.md`。

同一结果目录的 CLI 重任务默认低优先级 FIFO 串行。不要重复提交排队任务。sweep 的 `--workers` 控制并发上限（1–8，大面板引擎至多 4），`--threads` 控制 panelops 线程（1–64）。默认沿用平台预算，机器繁忙时两项都设为 1 或 2。
