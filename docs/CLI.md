# 统一命令行 ashare

`ashare` 面向研究员和辅助 agent。运行 `make dev` 后使用 `.venv/bin/ashare` 或 `.venv/bin/python -m ashare.cli`。用 `make install-cli` 安装到用户目录，`make uninstall-cli` 卸载。包装脚本使用本仓库 venv，默认从本仓库 `data/` 读取数据，不受当前工作目录影响。`ASHARE_DATA_DIR` 可覆盖。

## 命令总表

下表来自 `ashare.cli.registry.COMMANDS`。实时参数和默认值以 `ashare help --json` 为准。转调命令的参数直接从已有入口的 argparse 定义提取。原生子命令保留在各自模块，所有入口都支持 `--json`、`--debug`、`--foreground` 与 `--max-bytes`（也可用环境变量 `ASHARE_CLI_MAX_BYTES`）。

| 命令 | 用途 |
|---|---|
| `help` | 全部命令和参数 |
| `guide` | 研究纪律和常用口径 |
| `status` | 快速数据、位置、任务和因子库总览 |
| `alpha check` | 检查表达式和等价改写 |
| `alpha sweep` | IS 模板批量筛选、可选 GPU 全量回测或粗筛、CPU 精算、相关去重和冻结验证 |
| `alpha run` | 平台样本内和验证期回测，默认入库 |
| `alpha test` | 完整面板的测试期，只许一次 |
| `alpha import-views` | 导入既有测试期查看记录 |
| `alpha corr` | 与库内独立因子的样本内收益相关 |
| `library list` | 按网页口径筛选排序分组 |
| `library show` | 查看条目和完整指标 |
| `library series` | 导出多空、分组、IC 日序列 |
| `library compare` | 比较条目，验证期需显式指定 |
| `library rename` | 同表达式所有配置同步更名 |
| `library tag` | 设置条目标签 |
| `library export` | 导出因子库 JSON |
| `backtest entry` | 网页送去回测的策略计算 |
| `backtest weights` | 外部目标权重的 A 股策略回测 |
| `portfolio combine` | 在样本内严格因果地去重、加权并合成多因子信号（支持 `equal`/`icir`/`sharpe`/`min_corr`） |
| `portfolio optimize` | 多因子合成或外部统一 Alpha `.npz`（`--signal`）+ 风险约束组合优化（`ashare.risk` + Rust 凸优化）+ 真实成本回测并登记报告中心 |
| `ml fuse` | 滚动多模型（`ridge`/`lgbm`/`mlp`/`cs_attn`/`gru`）深度学习因子融合与因果滚动集成，导出统一 Alpha `.npz` 并可选登记因子报告 |
| `memory status` | 查看全局探索记忆地图、累计试验数与 Bonferroni t 门槛 |
| `memory log` | 查询历史 sweep 探索会话记录（支持按家族/字段组筛选） |
| `memory note` | 记录研究假设、结论或死胡同供跨会话复用 |
| `eval factor` | 单因子完整评估，止于验证期末 |
| `mine run` | 枚举、随机、进化或 LLM 挖掘 |
| `mine status` | 挖掘次数和留出段状态 |
| `mine ledger` | 读取挖掘台账 |
| `mine unlock` | 解锁一次搜索的留出段 |
| `report show` | 读取已保存的 Tearsheet |
| `report html` | 生成 Tearsheet HTML，可选 `--register` 登记到报告中心 |
| `report factor` | 生成单因子评估报告（离线 HTML + PNG + 精简摘要），默认登记到报告中心 |
| `report compare` | 生成多因子横向对比报告（离线 HTML + PNG + 等权组合与相关性诊断） |
| `report list` | 列出报告中心已生成的因子、对比与回测报告 |
| `data status` | 快速读取面板元数据 |
| `data fields` | 字段、单位、质量层与可知时点（支持 `--limit`/`--offset`/`--output` 防撑爆上下文） |
| `data field` | 单个字段说明 |
| `data search` | 按关键词查字段或证券（支持 `--limit`） |
| `data quote` | 仅读取一只证券最近 N 天，默认未复权，`--adjusted` 切换到表达式口径 |
| `data oss` | 调用共享行情同步的 status、pull、push |
| `data export-fields` | 盘点来源、预处理或导出个股研究产品 |
| `data sync-equity` | 同步个股、事件、财报扩展和关联接口 |
| `data sync-research` | 按报告期和交易日增量同步研究源档案 |
| `data verify-research` | 检查源档案和逐年覆盖率，下载版在拉取时独立校验 |
| `data locations` | 不扫描全目录的位置检查 |
| `jobs list` | 查询 CLI 任务 |
| `jobs show` | 查询任务和结果 |
| `jobs cancel` | 取消排队或运行中的 CLI 任务 |
| `data sync` | 转调 ashare.data.__main__ sync |
| `data verify` | 转调 ashare.data.__main__ verify |
| `data build-panel` | 转调 ashare.data.__main__ build-panel |
| `futures sync` | 转调 ashare.data.__main__ sync-futures |
| `futures build` | 转调 ashare.data.__main__ build-futures |
| `futures verify` | 转调 ashare.data.__main__ verify-futures |
| `funds sync` | 转调 ashare.data.__main__ sync-funds |
| `funds build` | 转调 ashare.data.__main__ build-funds |
| `funds verify` | 转调 ashare.data.__main__ verify-funds |
| `crypto sync` | 转调 ashare.data.crypto.__main__ sync |
| `crypto build` | 转调 ashare.data.crypto.__main__ build |
| `crypto verify` | 转调 ashare.data.crypto.__main__ verify |
| `crypto signals-sync` | 转调 ashare.data.crypto.__main__ signals-sync |
| `crypto signals-build` | 转调 ashare.data.crypto.__main__ signals-build |
| `crypto signals-verify` | 转调 ashare.data.crypto.__main__ signals-verify |
| `paper status` | 转调 ashare.paper.__main__ status |
| `paper run` | 转调 ashare.paper.__main__ start |
| `paper report` | 读取指定账户目录的 latest.json |
| `paper plugins` | 查看券商、行情和钩子插件 |
| `paper daily` | 查看或运行每日流水线、影子对账 |
| `platform serve` | 转调 ashare.platform.__main__ --service-results |
| `platform service` | 管理既有常驻服务目标 |
| `spec` | 数据包 seal、check、info、export |
| `timing` | 单标的择时的只读指南 guide 和设定校验 check |
| `crypto metrics` | 合约指标 sync、build、verify、status |

## 给 agent 的工作顺序

项目技能 [ashare-cli](../.agents/skills/ashare-cli/SKILL.md) 提供可直接替换参数的命令模板。修改时将同一文件复制到 `.claude/skills/ashare-cli/SKILL.md`，两份均使用普通文件。集成边界见 [CL1 实现笔记](CL1_NOTES.md)。

先运行 `ashare status --json` 和 `ashare help --json`。用 `ashare guide fields --json` 查看字段口径，也可将 fields 换为 operators、rewrites、windows、universe、neutralize、costs、workflows 或 pitfalls。先用 `alpha check` 检查表达式，再用 `alpha sweep` 做样本内筛选。仅对冻结的候选执行 `alpha run`，后续使用返回的完整 entry ID，避免名称重复。

重任务默认低优先级，在同一结果目录内排队串行计算。stderr 立即给出任务 id，另一个终端可用 `jobs list/show/cancel`。当前进程同步等待完成，适合 agent 读取退出码。也可以在 shell 后台运行。挖掘重跑依靠原台账复用候选。普通失败任务通过原命令重跑。已预约测试期即使失败也不能重试。

结果库使用 `platform_dir(service=True)`，默认 `<data>/platform/results`，与网页常驻服务共用条目和 float64 序列。`ASHARE_PLATFORM_DIR` 可直接指定结果目录，不会再追加 `results`。`alpha run --no-save` 不增加因子条目，但保留 CLI 任务记录。

## JSON 与退出码

成功时，stdout 只包含一个 JSON 对象，查询报价会得到如下结构。

```json
{"schema":"ashare.cli/1","command":"data quote","data":{"symbol":"EXAMPLE","version":"...","adjusted":false,"items":[]}}
```

失败时 stdout 为空。下例为重复请求测试期时 stderr 的最后一行。

```json
{"schema":"ashare.cli/1","command":"alpha test","error":"refused","message":"这个表达式的测试期已经查看或预约过，不能再次执行","hint":"查看已有记录"}
```

重任务 stderr 的前置事件为 `{"schema":"ashare.cli/1","event":"job","id":"...","status":"queued"}`。不要把 stderr 的事件当成最终成功结果。错误默认不输出堆栈和本机路径。`--debug` 增加脱敏诊断。缺失、非有限数用 `null`，不输出 NaN/Infinity。`library series` 的 JSON/CSV 保留 float64 的往返精度。对比图数据沿用网页的 float32 传输口径。

| 退出码 | 含义 | 常见处理 |
|---|---|---|
| 0 | 成功 | 读取 data |
| 1 | 用法或表达式错误 | 查看 help/check |
| 2 | 数据不可用 | 检查挂载、位置、面板和文件 |
| 3 | 规则拒绝或取消 | 禁止自动重试或绕过测试期预约 |
| 4 | 计算失败 | 用 `jobs show` 查看任务，必要时加 `--debug` |

## Agent 上下文预算保护与报告中心

面向 AI Agent 调用时，避免把数千个字段或完整日收益序列直接打印到 stdout：

- **全局字节上限**：传 `--max-bytes N` 或在环境里设 `ASHARE_CLI_MAX_BYTES=16384`。超出预算时，CLI 自动把完整 JSON 原子保存到 `<platform_dir>/cli_outputs/`，stdout 仅返回 `truncated: true`、结构化摘要和 `artifact` 路径；显式 `--max-bytes 0` 可临时关闭。
- **字段分页与落盘**：`data fields` 支持 `--summary`、`--limit`、`--offset`、`--output fields.csv|json|txt`；`data search` 支持 `--limit`。
- **精致报告放产物、精简摘要走 stdout**：`report factor`、`report compare` 与 `report html --register` 会把自包含离线 HTML 与高清 PNG 登记到统一报告中心（`<platform_dir>/reports/`，可用 `ASHARE_REPORTS_DIR` 覆盖），stdout 仅返回 `< 2 KB` 的核心指标、中文诊断告警与 `viewer_url`，浏览器打开 `ashare platform serve` 即可在 Web 报告查看器中沉浸浏览。

```sh
ashare report factor ENTRY --json
ashare report factor '-ts_std(turnover,20)' --compare-neutral --json
ashare report compare ENTRY_A ENTRY_B --json
ashare report list --json
ashare portfolio combine ENTRY_A ENTRY_B --method min_corr --max-corr 0.70 --report --json
ashare portfolio optimize ENTRY_A ENTRY_B --rebalance month --max-weight 0.03 --industry-bound 0.03 --json
ashare ml fuse ENTRY_A ENTRY_B --models ridge,lgbm,mlp,cs_attn,gru --blend rank_icir --save-signal alpha.npz --report --json
ashare portfolio optimize --signal alpha.npz --rebalance month --max-weight 0.03 --industry-bound 0.03 --json
ashare memory status --json
ashare memory note '低换手波动溢价' --family vol --status validated --json
ashare data fields --include-research --limit 50 --offset 0 --json
ashare data fields --tier 高覆盖候选 --names-only --output fields.txt --json
```

**跨轮去重、探索记忆与扩展字段缓存**：
- `alpha sweep` 新增 `--max-library-corr`（0–1），在 CPU、`--gpu` 与 `--gpu-full` 下统一对比因子库已有条目的样本内日收益并过滤撞车候选；每次 sweep 自动记入 `<platform_dir>/exploration_memory.sqlite3`（可用 `--hypothesis` / `--family` 标注假设），通过 `ashare memory status / log / note` 查看全局探索地图和 Bonferroni 多重检验门槛。
- 下载版扩展字段（财报、资金流、个股扩展组）首次投影后自动按 `(底板版本, 扩展版本, 年份集合)` 写入 `<data>/cn/stock_fields/.mmap_cache/` 只读 mmap 缓存（默认上限 `ASHARE_FIELD_CACHE_MB=2048`，0 关闭），多轮 sweep 秒级复用且每次命中前仍校验底层 Parquet 完整性。

## A 股研究字段

第二版登记 8,987 个字段，含 48 个基础字段。研究员用团队只读凭据，指定 `ASHARE_OSS_BUCKET` 与独立的本地数据根，按顺序拉取基础面板与扩展字段。两个版本须匹配。详见[下载、导出和校验流程](OSS_SYNC.md#团队共享财报和资金流)及[分组、筛选和时点](TUSHARE_FIELDS.md)。

```sh
ashare data oss pull --scope cn-panel,cn-fields --json
ashare data fields --summary --json
ashare data fields --tier 高覆盖候选 --unique-values --names-only --json
ashare data fields --tier 高覆盖候选 --min-train 0.9 --min-recent 0.9 --names-only --json
ashare data fields --group minute_5 --exclude-flag 全空 --min-recent-cs-days 60 --summary --json
ashare data fields --require-flag 事件日 --varying-only --names-only --json
ashare data fields --include-research --json
ashare data field fi_profit_to_op --json
ashare data search 每股经营 --json
ashare alpha check 'rank(keep_where(mf_reconciled,mf_net_main_amount/amount))*rank(fi_profit_dedt/fin_assets)' --json
```

不加筛选的 `data fields` 默认只列基础字段，`--include-research` 查完整登记簿。仅查定义或检查表达式无需行情。研究字段的 `available` 表示下载版本是否包含该列，未核查时为 `null`。另看 `nonempty`、`coverage` 和 `quality`。质量筛选需第二版下载目录。多个 `--group` 取并集，`--require-flag` 要求所有标记，任一 `--exclude-flag` 命中即排除。用 `--summary` 查看当前版本实际出现的分组和标记。标记计数可以重叠。只看名称改用 `--names-only`。

`--unique-values` 先应用其他筛选，再保留有变化的表达式列，同值组内只留当前结果中按名称排序最前的字段。`同值参照` 给出完整同值组的首个字段名。仅当全样本在市股票日的数值和缺失位置完全一致时才标为“全期同值”。用 `--summary` 查看 `distinct_varying_expression`。它只衡量这个版本有多少种不同的面板取值。不能据此断言经济含义相同，也不能把全样本去重结果当作当时已知的历史信息。

研究源单独同步。常规 `data sync` 不会更新扩展源。原有财报及资金流用 `verify-research` 检查，第二版的完整分区盘点用 `export-fields --extended --inventory`。历史代理、严格观测和首次安装见[财报 PIT 与个股资金流](PIT_MONEYFLOW.md)。

```sh
ashare data fields --include-research --json
ashare data field fin_cf_sales_ttm --json
ashare data search 大单 --json
ashare alpha check 'rank(keep_where(mf_reconciled, mf_net_main_amount / amount))' --json
ashare data sync-research --json -- --quarters 8
ashare data verify-research --json -- --start 20160101 --end 20241231 --all-fields
ashare data export-fields --extended --inventory --only-gaps --json
ashare data export-fields --extended --inventory minute_5 factor_value --hashes --json
```

`mine run` 可重复指定 `--research-field`，每次加入一列。搜索快照保存字段选择，读取同一搜索时恢复。只要研究源、可见策略或计算版本有变化，就不能以新数据替代旧快照解锁留出段。

## BRAIN 模板批量筛选

```sh
ashare alpha sweep --expr '-ts_std_dev(turnover,[5,20,60])' --expr 'ts_ir(returns,20)' --json
ashare alpha sweep --file templates.txt --neutralize industry,cap+industry --decay 0,6,12 --max-corr 0.70 --json
ashare alpha sweep --file templates.txt --gpu-full --json
ashare alpha sweep --file templates.txt --gpu-full --cpu-verify 100 --top 20 --json
ashare alpha sweep --file templates.txt --gpu-full --cpu-verify all --json
printf '%s\n' 'rank(turnover)' | ashare alpha sweep --file - --workers 2 --threads 2 --json
```

`--expr` 可重复，与 `--file` 合用。文件为 UTF-8，一行一个表达式，忽略空行和 `#` 之后的注释。每个模板由 `expressions.prepare` 展开至多 8 组，先展开再等价改写。相同表达式摘要只算一次。批量任务不受网页单标签页 8 组的总量限制。

| 参数 | 取值与默认行为 |
|---|---|
| `--universe`、`--neutralize` | 默认 TOP1800 和 industry,cap+industry。股票池可选 TOP800、TOP1800、ALL，中性化可选 none、industry、cap、cap+industry |
| `--decay`、`--rebalance` | 默认 0,6,12 和 1，单位为交易日。0 和 1 日衰减等价。以上四个参数按逗号拆分后取笛卡尔积 |
| `--trade-at`、`--no-sub-universes` | 下一交易日 open（默认）或 close 成交。默认同时回测嵌套小池，指定后只算主池 |
| `--full` | 默认走 P-068 的 `weights_only=True`。开启后额外计算分组、多空和暴露，两种模式都用连续权重书筛选、汇总和去重 |
| `--min-sharpe`、`--min-fitness`、`--min-sub-sharpe`、`--min-coverage` | 默认不设下限。子池取所有嵌套小池夏普的最小值，无子池为 null。覆盖率为窗口末日池内信号有限值占比。要求的指标缺失则不能通过 |
| `--max-turnover`、`--max-corr`、`--top` | 日均换手上限默认 0.70。按 IS 夏普降序，同分保留输入顺序。可限制与已选各项的日盈亏绝对相关，按共同有效日计算，相关不可估时不入选。默认保留前 20 名 |
| `--gpu` | 默认关闭。开启后用 MLX 做样本内粗筛，入围和需要复核的组合交给 CPU。设备不可用时退出 2，错误码 `gpu_unavailable` |
| `--gpu-full` | 所有 IS 配置均使用 GPU 连续权重账本，包含停牌和买卖方向限制。默认不复核。与 `--gpu`、`--full` 和粗筛参数互斥 |
| `--cpu-verify N`、`--cpu-verify all` | 仅用于 `--gpu-full`。用 CPU 对 GPU 过线且去相关后的前 N 组，或全部原始组合重新求值、回测并选拔 |
| `--gpu-top K` | 限制 GPU 正常入围的组合数，K 为正整数。强制复核的组合另计。与最终输出数量 `--top` 分开设置 |
| `--gpu-margin M` | 非负有限数，默认 0.25。只放宽粗筛门槛，CPU 仍按原阈值判断。此项和 `--gpu-top` 均要求 `--gpu` |
| `--validate-top K` | 默认 0。冻结后才显式指定，最多追加前 K 名的验证期指标，不改变名单和次序 |
| `--workers`、`--threads` | 回测并发上限 1–8，panelops 线程数 1–64，默认取平台 `parallel_budget()` 和 `ops_threads()`。大面板由引擎将并发进一步限制到 4 |

CPU 路径将字段和求值面板截到 IS 结束日前，再由 `Evaluator.evaluate_many` 复用子式。按面板大小分批，同一信号的所有配置共享同一数组，交给 `groupbt.run_many` 合并衰减和调仓变体、复用行情。所有批次合并筛选。IS 为 2016–2024，验证期为 2025，边界含起不含止。验证时只重新求值冻结名单，保留历史预热，独立起算。sweep 无 TEST 入口，不入因子库。

结果 `data.timing` 按秒报告求值、回测与总耗时，含显式验证。`total_sims` 是 IS 组合数，`passed_count` 是过门槛且夏普有效的数量，尚未相关去重和截取前 K 名。`survivors` 每行含展开后的 expr、配置、is、max_self_corr（首名为 null）和按需追加的 validation。指标含年化 return、sharpe、fitness（夏普乘以年化收益绝对值除以 max(换手, 0.125) 后的平方根）、turnover、maxdrawdown、margin（bp）、正收益年数 pos_years、有效年数 n_years、sub_sharpe、coverage。未扣交易成本，margin 低于 15 bp 时尤其需要检查真实成本。

### 选择精算范围

全量 GPU 安装方式及算子范围见 [GPU 说明](GPU_MINING.md)。`data.gpu.gpu_backtested` 是 GPU 实际回测数，`gpu_passed` 是 GPU 过线数，`cpu_rechecked` 是 CPU 复核数。开启复核后，`passed_count` 和 `survivors` 以 CPU 复核范围为准，`gpu.verification` 对照过线差异、主池和子池最大夏普误差、最终名单重合数与顺序。N 小于 `--top` 时最多输出 N 组。只复核 N 组无法找回 GPU 已淘汰的组合。验证期只对显式冻结的前 K 组使用 CPU。

不带 `--gpu` 或 `--gpu-full` 时，CPU 精算所有去重后的表达式与配置组合。大批量探索可按[GPU 安装与测量说明](GPU_MINING.md)加装可选依赖。以下两个例子都要求本地已有 A 股面板。

```sh
# 只按门槛初筛，通过放宽门槛的组合全部复核
ashare alpha sweep --file templates.txt --min-sharpe 1 --gpu --json

# 常规候选最多复核 120 组，相关去重后最多返回 20 组
ashare alpha sweep --file templates.txt --min-sharpe 1 --max-corr 0.70 \
  --gpu --gpu-top 120 --gpu-margin 0.25 --top 20 --json
```

省略 `--gpu-top` 时，行为取决于质量门槛。

- 指定 `--min-sharpe`、`--min-fitness`、`--min-sub-sharpe` 中任意一项时，只用门槛筛选。引擎可在 GPU 处理下一批时让 CPU 复核上一批。
- 三项都未指定时，常规候选上限为 `max(5 × top, 64)`。默认 `--top 20` 对应 100 组。只设换手上限、覆盖率下限或相关性上限不会取消这个预算。

GPU 按 float32 理想权重粗筛，忽略涨跌停和停牌限制。CPU 用 float64 重新求值并计入交易限制。**同一组合的复核指标沿用 CPU 口径，入选名单可能与全量精算不同。** `--full` 只改变复核时计算的账本，不能取消初筛。

### 读懂 GPU 计数与耗时

开启 `--gpu` 后，`data.gpu` 记录设备、内核、实际采用的 `keep_top` 和 `margin`，以及下列组合计数。一个组合是一个展开后的表达式搭配一套配置，嵌套子池不重复计数。

| 字段 | 含义 |
|---|---|
| `gpu_screened` / `gpu_dropped` | 成功得到 GPU 评分的数量 / 其中被门槛或名额淘汰的数量 |
| `fallback_count` / `fallback_reasons` | 强制送 CPU 的数量及原因，包括不支持的算子、数值范围保护和非有限指标 |
| `cpu_rechecked` | 样本内 CPU 实际复核数，包含强制复核。`total_sims = gpu_screened + fallback_count = gpu_dropped + cpu_rechecked` |

`data.passed_count` 只统计复核后满足原门槛的数量。`data.timing.gpu_screen` 为一级耗时，`evaluate` 和 `backtest` 统计 CPU 求值和回测。阶段可能重叠，不能直接相加。比较任务总耗时看 `data.timing.total`，比较从进程启动到输出完成的时间需在命令外计时。

## 常见任务

```sh
# 试表达式、查看等价改写。两个别名由登记规则处理
ashare alpha check 'ts_ir(rank(close-open),20)' --json
ashare alpha check '-ts_std_dev(turnover,20)' --json

# 仅用于冻结候选，默认入库且同时计算验证期，最多八组
ashare alpha run '-ts_std(turnover,20)' --universe ALL --neutralize industry --name 示例 --json
ashare alpha run '-ts_std(turnover,[10,20])' --neutralize none,industry --json
ashare alpha run 'rank(turnover)' --no-save --json
ashare alpha run '-ts_std(turnover,20)' --neutralize cap+industry --decay 6 --weights-portfolio --json

# 图中不中性化和行业中性使用第一组配置的其余设置。额外对照只绘图，不自动入库
ashare alpha run '-ts_std(turnover,20)' --universe ALL --neutralize industry --chart alpha.png --json

# 因子库、对比、标签和策略回测
ashare library list --sort sharpe --universe ALL --group expression --json
ashare library show ENTRY --json
ashare library compare ENTRY_A ENTRY_B --validation --json
ashare library rename ENTRY 新名称 --json
ashare library tag ENTRY reviewed candidate --json
ashare backtest entry ENTRY --settings '{"top_n":30,"rebalance":"month"}' --json

# 最终选定后才运行测试期。再次执行（含别名、不同配置）退出 3
ashare alpha import-views test_views.jsonl --json
ashare alpha test ENTRY --once --json

# 截取验证期或已存档的测试期。start/end 含端点
ashare library series ENTRY --part validation --start 20250101 --end 20250630 --view all --output validation.csv --json
ashare library series ENTRY --part test --start 20260101 --view groups --output test.json --json
ashare library export --output library.json --json

# 转调已有模块时，原生参数可直接传，也可放在 -- 后
ashare data quote 000001.SZ --days 5 --json
ashare data quote 000001.SZ --days 5 --adjusted --json
ashare data oss status --json
ashare data oss pull --scope cn-panel --dry-run --json
ashare data oss push --scope cn-panel --dry-run --json
ashare spec check PACKAGE --json
ashare crypto metrics status --json
ashare timing guide --json
ashare timing check study.json --json
ashare paper plugins list --json
ashare paper daily status --json
ashare data sync --json -- --help
ashare crypto verify --json -- --help
ashare paper status --json -- account
ashare paper report --json -- account
```

`backtest weights` 接受不含 pickle 的 NPZ 文件，包含 `dates[K]`（信号日 YYYYMMDD，严格升序）、`symbols[N]`、`weights[K,N]`（非负有限数，行和 ≤ 1）。日期须在本地样本内/验证期交易日内。信号统一下一交易日执行，窗口内独立起算，不传测试期。费用和报告复用网页引擎。

`eval factor` 接表达式或 `.npy` 因子矩阵。矩阵行列必须与完整面板对应，计算截断至验证期末。完整指标含 IC、分组、多头端、分年和市值段。`mine run --strategy enumerate|random|evolution` 使用统一时间窗。结果快照和原台账写到 `<data>/mining`，`mine unlock SEARCH --once` 复用原留出段纪律。LLM 用 `--strategy llm --llm-args '...'` 转调已有 LLM 入口（密钥只放环境变量）。其预算、模型等参数参见原入口帮助。

## 研究口径与限制

`data/cn` 面板和 `data quote` 默认显示未复权原始列。`alpha` 表达式沿用平台 DSL，自动按送转、分红复权，`open/high/low/close/vwap` 乘 `adj_factor`，`volume` 除以它。`data quote --adjusted` 可直接核对。表达式里再写 `close*adj_factor` 会重复复权，check 提示风险并保留原表达式。

`decay` 只作用于连续权重书。深评时用 `alpha run --weights-portfolio` 打开它，平台主摘要仍取分组多空，不能直接与 sweep 的连续权重夏普比较。

BRAIN `ts_ir(x,d)` 等价于 `ts_mean(x,d)/ts_std(x,d)`，`ts_std_dev` 等价于 `ts_std`。标准差采用样本分母 n−1。

`alpha run` 的研究收益按 groupbt 口径（年化 240 日）。`backtest` 才按策略费用配置撮合。图左是日收益简单累加，验证期浅灰底，灰线上证指数 `000001.SH`，线尾标样本内/验证夏普。图右为十分组年化收益，G1 最高。中文字体依次尝试 PingFang SC、Hiragino Sans GB。

旧查看记录默认从 `<data>/research/alpha_try/test_views.jsonl` 导入，也可显式 `--import-views FILE`。按表达式摘要限制，别名和空格不会增加机会。数据库不能防止人为删除记录或更换独立结果库。

转调入口直接接收原生参数，也可用 `--` 隔开，结果放在 `data.result`。参见[数据规范](DATA_SPEC.md)、[共享行情](OSS_SYNC.md)和[模拟盘](PAPER_OPS.md)。OSS 预演仍可能读取远端版本指针。择时没有独立运行器，`timing check` 仅调用 `Settings.load` 返回设定哈希、标的和 UTC 毫秒区间，不打开台账，不预约名单。运行研究见[择时评估](TIMING_EVAL.md)。
