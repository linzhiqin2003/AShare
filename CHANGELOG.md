# Changelog

## 2026-12-19

- **8,987 个 A 股扩展字段收口与 `FinancialDB` 共存**：合流 `ashare.stock_fields/2`（48 基础 + 1,892 时点财报 + 2,050 重述 + 24 资金流 + 480 5m + 1,781 1m + 301 Tushare 因子 + 2,411 个股/事件扩展）与主干 `src/ashare/data/pit/`（`FinancialDB`），保留两套 API 完全兼容。
- **OSS 按需分组/年份拉取与基础面板前向兼容**：`ashare data oss pull --scope cn-fields` 新增 `--fields-groups`（`meta`/`core`/`non-minute`/`minute`/`all` 或精确分组）与 `--fields-years`（支持叠加拉取并自动升级完整版）；`Published` 与 `Data` 支持基础 `cn-panel` 每日向前更新时不破坏已有 `cn-fields`（新增日/新股自动补 `NaN`，复合缓存版本防撞车）。
- **GPU 全量 Sweep 扩展字段精度修复**：`OrderKeys.apply()` 新增 `_unmask` 解包 `keep_where` 与单侧 `NaN` 的 `where`，修复 `rank(keep_where(mf_reconciled, mf_net_main_amount / amount))` 在 `--gpu-full` 下的排序同值偏差（与 CPU 精确一致）；缺失扩展分组时 CLI 返回退出码 `2` 并提示精确拉取命令。
- **Agent 上下文预算保护与统一报告中心**：新增全局 `--max-bytes` / `ASHARE_CLI_MAX_BYTES`（超限时完整输出原子保存至 `cli_outputs/`，stdout 返回摘要与路径），`data fields` 支持 `--limit`/`--offset`/`--output`，`data search` 支持 `--limit`；新增 `ashare.report.hub`、`ashare report factor`、`ashare report compare`、`ashare report list` 及 `report html --register`（产出离线交互 HTML + 高清 PNG，stdout 仅输出精简核心指标、中文诊断告警与查看器链接）。
- **Web 平台收敛为轻量报告查看器**：新增 `/api/reports` 接口与全屏分栏 `ReportsPage.vue`（支持搜索、同源计数类型筛选、交互 HTML 与静态 PNG 切换、新窗口打开与删除），顶栏默认页切换为「报告」（`报告 / 因子库 / 数据 / 模拟盘`，保留 `#/research` 与 `#/backtest` 兼容入口）。
- **多因子合成与风险约束组合优化 CLI**：新增 `ashare.portfolio.pipeline` 及 `ashare portfolio combine / optimize`，支持样本内严格因果标准化、去重与四类加权（`equal`/`icir`/`sharpe`/`min_corr`），直连 `ashare.risk` 风险模型与 Rust 凸优化器（含按期软约束放松梯队与 T+1 错位），自动执行 `panelbt` 真实 A 股成本回测并登记 Tearsheet 到报告中心（同时支持导出 `backtest weights` 兼容 NPZ）。
- **跨库正交去重、Agent 探索记忆台账与扩展字段 mmap 缓存**：`alpha sweep` 新增 `--max-library-corr`（CPU / `--gpu` / `--gpu-full` 全路径统一对比已有因子库过滤高相关候选）与 `--hypothesis` / `--family` 标注，每次扫描自动写入 `exploration_memory.sqlite3` 并提供 `ashare memory status / log / note`（字段组/家族探索地图与 Bonferroni 多重检验 t 门槛）；新增 `ashare.data.field_cache.FieldMmapCache`（版本化原子只读 `.npy` 缓存、`ASHARE_FIELD_CACHE_MB` LRU 预算与防篡改校验）加速多轮扩展字段读取。
- **深度学习多因子融合与组合优化闭环（`ashare.ml.nn`、`ashare.ml.blend`、`ashare ml fuse`）**：新增按交易日截面训练的 `CrossSectionMLP`（`mlp`）、$O(N \cdot M \cdot D)$ 诱导锚点截面注意力 `CrossSectionAttention`（`cs_attn`）与掩码因果时序 `TemporalGRU`（`gru`），支持 `ic`/`rank_ic`/`mse` 截面损失、MLX Metal/CUDA 加速、可选 PyTorch 与零额外依赖纯 NumPy 解析梯度后端及后端无关 `.npz` 权重；`FeatureStore.sequence_window` 与 `Batch.sequence` 提供严格因果 `(B, L, F)` 滑窗张量；`ashare.ml.blend` 新增严格因果滚动元集成 `blend_predictions`（`equal`/`rank_mean`/`rank_icir`）与统一 Alpha `.npz` 契约（`WalkResult.save_alpha`）；新增 `ashare ml fuse` CLI 并通过 `ashare portfolio optimize --signal <NPZ>` 贯通风险模型、Rust 凸优化与 `panelbt` 真实成本回测及报告中心。

## 2026-12-16

- **批量筛选**。`ashare alpha sweep --gpu` 支持 MLX 在 Metal 或 CUDA 上粗筛，再由 CPU 按交易限制精算。默认仍为 CPU 全量模式。`--gpu-margin` 控制初筛边际，`--gpu-top` 控制常规入围数，数值保护和不支持的候选额外复核。见 [CLI](docs/CLI.md#选择精算范围) 和 [GPU 性能与召回](docs/GPU_MINING.md#批量模板测速)。
- **计算复用**。因子挖掘与模板粗筛共享排序、滚动窗口和字段上传实现。`groupbt.SharedCache` 支持在同一只读面板上跨批复用市场数据，见[分组回测](docs/GROUP_BACKTEST.md#跨批复用市场数据)。
- **可靠性与资源使用**。本轮还更新了模拟器快照、风险模型滚动计算、组合求解失败后的恢复、平台后台任务清理和面板校验。各项验证与适用范围见[性能记录](docs/PERF_LOG.md)。
- **GPU 内核与 CUDA 实测修复**。修复真实 NVIDIA SM 7.5 下 `ash_sweep_cs_rank` 因 `lane` 分支调用 `__shfl_sync(0xffffffffu)` 导致的 CUDA 死锁；以滚动 L1 / 加权 L1 守卫和均值重锚修复 `ts_mean`/`ts_sum`/`ts_decay_linear`（零均值提速 15–26×）与 `sweep ts_cov`（提速 6–7×）的误重扫退化；CUDA 统一启用 `rank_group=512`（`rank_ic` +36%、`cs_rank` +27%）；`MLXBackend` 与 `bench/gpu/verify_cuda.sh` 补齐 CUDA 13 头文件自动切换 `mlx[cuda13]` 与报错提示。

## 2026-12-13

- **CL1 统一研究命令行**。新增 [`ashare`](docs/CLI.md) 和跨代理 `ashare-cli` 技能。接入 P-068 样本内批量筛选、冻结验证、数据规范、OSS、合约指标、择时检查和模拟盘插件与每日任务。表达式保留自动复权，原始行情默认未复权。

- **P-068 分组回测批量提速**。`panelbt.run_group_weights_batch` 的变体可单独指定 `decay`，
  未指定时继承外层值。`groupbt.run_many` 合并同信号的衰减变体，任务内限额复用收益和风险数据。
  四个分组入口均支持 `weights_only=True`，只计算全池权重及所选子池。真实样本内 312 项
  配对测量从 64.56 秒降至 20.04 秒，仅权重模式 16.13 秒。[测量与逐位核对](docs/perf_log.d/P-068-groupbt-batch.md)

## 2026-12-12（合入 PR #11–#13 `P-058`/`P-059`/`P-062` + 修复单因子 Notebook 环境变量泄漏）
- **合入 PR #12（`67e4535`，`P-058` 研究平台按需解压序列）**：新增 `Store.open_series()` 上下文按图视图/收尾/对照所需字段惰性解压 NPZ；对比页直接复用已读样本内序列计算相关矩阵并避免并发版本错位；严格递增同日期轴跳过 `intersect1d`（乱序/重复/缺日仍走原路径）。6 场景耗时中位数降 33.6%–53.0%、峰值分配降 1.1%–69.4%，输出 SHA-256 逐位一致。
- **合入 PR #11（`9250342`，`P-059` 模拟盘账本恢复与防污染修复）**：保持全链 WAL 校验，按快照偏移仅重放已校验尾段，恢复期间按跨日重筛历史并结束时一次生成待投递队列；修复校验和通过但缺字段的快照先覆盖内核再回退导致的污染。5 场景耗时降 17.2%–82.2%、峰值分配降最高 28.3%。
- **合入 PR #13（`84c03b5`，`P-062` 平台事件流单快照读取）**：`Store.poll_events` 以单条索引 `LEFT JOIN` 同时读取任务状态与至多 128 条事件，消除空读与读状态间隙丢失终态事件的竞态，首屏移出事件循环、满页立即续传（64 变体空轮询 `3.18 → 0.83 ms`、301 条续传 `561 → 51 ms`）。
- **修复 `docs/notebooks/ashare_single_factor.py` 导入期 `ASHARE_DATA_DIR` 泄漏**：移除模块导入时的 `os.environ.setdefault("ASHARE_DATA_DIR", ...)`，改为 `run_single_factor(..., panel=None)` 时经 `_default_data_root()` 显式传给 `ashare.data.open()`，根治随机测试顺序下偶发污染 `test_developer_environment_does_not_leak_into_tests` 的问题，并补回归测试。

## 2026-12-12（合入 PR #10 稳定性与内存留存修复 `P-055..P-057` + 阿里云 OSS 共享数据同步）
- **合入 PR #10（`d73a290`，稳定性、防损坏修复与 `P-055..P-057`）**：
  - `paperbroker` WAL 提交后异常锁死故障句柄防旧快照覆盖新进度；`panelbt.Result.to_npz` 同目录临时文件原子替换（含 NumPy 2.1 ZIP 异常处理）+ `run_batch(max_position_bytes=...)` + `Targets.snapshot()`。
  - 平台研究/回测调度器写库或启动失败后释放名额并退避补写终态，持仓缺档/超时返回 HTTP 503；四标签页严守并发预算并即时释放诊断/结果数组（`P-055`，4 页线程模式峰值 RSS −31.5%、进程模式耗时 −32.4%）；`panelops`/`portopt` 空闲 Rayon 线程池自动回收（`P-056`，额外线程 54 → 0）；`ashare.data.manifest` 用 `weakref.finalize` 修复 SQLite 连接与 WAL 泄漏（`P-057`，96 次开关泄漏连接 96 → 0、未回写 WAL 页 192 → 0）。
- **阿里云 OSS 共享行情同步（`src/ashare/data/oss_sync.py`、`docs/OSS_SYNC.md`、`test/data/test_oss_sync.py`）**：
  - 基于官方 `ossutil` v2 提供 `python -m ashare.data.oss_sync push|pull|status`，严格按公开行情白名单同步（`panels` 默认同步 A 股/基金/可转债/期货面板与美股 ETF；`full` 另同步 `cn/raw` 与 `sqlite3.backup()` 无 WAL 一致性清单快照），严禁触碰 `mining`/`paper`/`platform`/`research`/`live` 与 `account.json`；版本化面板先同步 `<version>/` 后原子发布 `current.json`，附 RAM 单桶读写/只读最小权限策略模板与离线单测。

## 2026-12-12（x86 AVX-512 `log1p` 根因修复 + PR #9 `P-050..P-052` + PR #8 `P-053..P-054` + PR #5）
- **修复 GitHub Linux x86 AVX-512 CI 偶发 1-ULP 失败（`portopt._rolling`、`ashare.risk.rolling`、`ashare.risk.fundamental`）**：定位 `test_rolling_batch_checkpoint_bits[131-291]` 在 AVX-512 机器上 `cmra_prefix[194, 127]` 出现 `0x96`/`0x95` 1-ULP 偏差的根因——NumPy 2.5.4 `DOUBLE_log1p_X86_V4` 用无符号右移检查步长，负步长（1D 或单行 2D `risk_free[:, ::-1]`）回退标量 glibc `log1p`，而多行 2D 被 `NpyIter` 缓冲为正步长走 Intel SVML `__svml_log1p8_ha`（且 1 元素逆序切片虽标 `C_CONTIGUOUS` 仍保留负步长）。统一经正步长 C 连续缓冲区调用 `np.log1p` 并补确定性回归测试。
- **合入 PR #9（`P-050..P-052`，稀疏选股、按需简版估值与稠密窗口零拷贝错位，100% 逐字节无损）**：
  - **P-050（`top_equal_targets`）**：平台与模拟盘共用 Rust `panelops.targets` 分块稀疏等权选股并保留旧版浮点求和修正；真实 2016–2024（2,187×5,929）日度前 100 选股 `799 → 68 ms`（−91.5%）、峰值 RSS `619 → 272 MiB`；全市场日频窗口回测 `1,136 → 221 ms`（−80.5%）、月频 `192 → 51 ms`（−73.4%）。
  - **P-051（`_sample_marks`）**：简版报告只在采样日与期末按 64 日分块向前回溯实持列收盘价并缓存，全市场月频简版报告 `149.5 → 44.7 ms`（−70.1%），tracemalloc 峰值 `54.2 → 4.95 MiB`（−91%）。
  - **P-052（`Targets.from_dense(first_day=...)`）**：稠密信号错位先裁尾再仅移动稀疏行号，省掉整张 `T×N` 移位副本与二次校验，4,846×5,929 低频错位 `13.0 → 6.0 ms`（−54.1%）、峰值 `574 → 368 MiB`。
- **合入 PR #8（`P-053..P-054`，批量紧凑 v4 归档与有界 Rayon 线程池缓存，100% 逐字节无损）**：
  - **P-053（v4 紧凑批量归档）**：`Result.to_npz(path, compact=True)` 省略引擎共享只读零广播日平面（读端兼容 v1–v4 并保持只读零广播），128×4,000×64 读回内存 `113.83 → 43.03 MiB`、读取 `156.63 → 118.71 ms`。
  - **P-054（有界显式 Rayon 线程池缓存）**：`panelbt-core::with_pool` 在 `threads=0` 直接复用当前 Rayon 池、显式线程数按 4 槽 LRU 缓存，变化批次 K 线程数 `16→120` 压回恒定 `16`，热态中位数 `10.85 → 4.56 ms`。
- **合入 PR #5（`docs/notebooks/single_factor_check.ipynb` + `ashare_single_factor.py`）并关闭已被替代的 PR #4**：合入前清理个人绝对路径与外部内部引用、改为 `plotly` 惰性导入、`scipy.stats.rankdata` 平均秩消除同值 RankIC 偏差、换手按有效收益日对齐并修复单边初始换手与空/单点 IR 边界、统一 `[0, stop)` 面板切片消除私有 API 依赖与 `end` 后前视风险，补充 `test/test_single_factor_notebook.py`（6 项回归测试）。

## 2026-12-12（券商插件化体系 + Rust 组合路径规则与事件策略 + 可转债全生命周期回测）
- **券商 / 行情 / 钩子 Mod 插件化体系（`ashare.broker` + `ashare.paper`，详见 `docs/BROKER_PLUGINS.md`、`docs/DESIGN.md` 9.2）**：
  - 定义统一 9 态订单状态机（`OrderStatus`）、不可变领域模型与 `BrokerAdapter` / `FeedAdapter` / `HookPlugin` 协议（显式连接态不自重连、`BrokerQueryError` 严格区分查询失败与空结果、`client_order_id ≤ 24 ASCII` 幂等提交）。
  - 基于 Python `entry_points` 实现 `ashare.brokers` / `ashare.feeds` / `ashare.hooks` / `ashare.mods` 严格发现（导入/注册/重名立即报错），内置 `"paper"`/`"paperbroker"`（`PaperBrokerAdapter` 包装现有 `paperbroker.Broker`，含崩盘恢复 `client_orders.json`）、`"tushare_rt"`/`"replay"`/`"minute"` 与 `"audit_log"`；外部实盘适配器（miniQMT / CTP / IBKR 等）可在独立包挂载、零污染主库依赖。
  - 新增适配器前置预交易风控门 `RiskGuard`（实盘适配器默认 `dry_run=True` 必须人工显式关闭；单笔金额、单股权重、单日笔数、每秒速率、价格偏离、可卖数量、黑名单 7 项检查；`pause()` / `resume()` / `cancel_all()`；崩溃未决委托 `_uncertain` 核查与白名单脱敏审计日志）。
  - 接入 `ashare.paper.ops`（`strategy.json` v1 100% 向后兼容，新增 `python -m ashare.paper plugins list [--json]` 与 `account create --broker/--feed/--hook`，插件产出的 v2 日报直接走 `daily reconcile` 影子对账、`unexplained_diff == 0.0`）。
- **组合级路径依赖声明式规则与轻量事件驱动策略接口（`panelbt`，详见 `packages/panelbt/SPEC.md`、`docs/DESIGN.md` 4.22）**：
  - **Rust 声明式 `PortfolioRules`**（`crates/panelbt-core/src/portfolio_rules.rs` + `Config.portfolio_rules`）：单态化编译保证未启用时零运行时开销且保持原有快照（`PBTSTEP3/4`）与冻结摘要逐位不变；启用时在 `run` / `run_batch` / `run_batch_summary` / `Simulator`（`PBTSTEP5` 快照可恢复）全链路提供严格因果的**回撤阶梯降仓**（含滞回恢复与非调仓日触发减仓）、**组合回撤止损与冷却重置**、**滚动 Welford / EWMA 目标波动率缩放**，新增 `TradeReason.PORTFOLIO_DRAWDOWN` / `PORTFOLIO_STOP`，并与独立纯 Python 参考实现 `reference_portfolio_rules.py` 随机逐位对拍通过。
  - **轻量事件驱动 `Strategy` 接口**（`packages/panelbt/python/panelbt/strategy.py`）：在 Rust `Simulator` 上封装 `Strategy` / `Context` / `PositionView` / `StrategyRunner` / `run_strategy`，支持 `on_start` / `on_bar` / `on_after_bar` / `on_end`、四种目标下单模式与资金划转；`ctx.history()` 严格止于 `day - 1` 杜绝前视、`ctx.positions` 直连 Rust 稀疏持仓列（500 日 × 2,000 股 × 30 持仓每日读完整持仓仅 **34.9 ms**），支持无 pickle 的安全快照恢复。
- **可转债全生命周期回测升级（`ashare.data.cb_rules` + `ashare.backtest.cb`，详见 `docs/CB_BACKTEST.md`、`docs/DESIGN.md` 6.15）**：
  - 新增 `coupon_cashflows` 周年派息与 `coupon_tax_rate`（0% / 20% 利息税，严格防到期赎回价重复计息与摘牌后派息）、`PutEvent` 回售行权结算、`exchange_fees=True` 沪深经手费与 `in_conversion_period` 转股期掩码（保持原 `cb_market` 默认行为 100% 向后兼容）。
  - 新增 `run_cb_backtest` 三模式赎回/转股生命周期（`"exit"` / `"redemption"` / `"convert"` 经济转股：Decimal 精确整股 + 零头现金、T+1 卖股含两代印花税与跌停/停牌顺延及逐笔重放对齐）、`compare_redemption_modes`、`cb_stock_market` 转债+正股联合面板、`double_low_weights` 双低轮动与 `discount_arb_backtest` 负溢价折价转股套利；2020–2024 真实 `data/cn/fund_panel/cb` 1,212 日双低周度轮动三模式净值分别为 2.4495 / 2.4145 / 2.4587，折价套利独立 Decimal 复算 0 股差、现金/权益误差 `< 1e-6` 元。

## 2026-12-12（第五轮全链路无损内存优化 P-046..P-049）
- **P-046（`ashare.data` 惰性 SQLite 清单与前缀扫描）**：`Manifest` 改为按需主键前缀范围扫描，避免 `ad.open()` 启动时全量反序列化 87,785 行分区元信息；`Store.open_reader` / `Manifest.pin_reader()` 用 `clonefile`/`FICLONE`/WAL 事务固定一致性快照并保持插入序。真实 `data/cn` 启动峰值 RSS `294.4 → 90.5 MB`（**−69.3%**）、耗时 `208.1 → 15.2 ms`（**13.7×**），期货组合构建提速 **3.73×**。
- **P-047（`ashare.risk` 零拷贝 mmap 面板与低峰值初始化）**：新增零拷贝 `PanelView` 与 `_CastView` 惰性窗口转型、行业码 `int8/int16` 紧凑查找表、分块 `adjusted_returns` 与连续批量视图。600 日风险模型初始化峰值 RSS **`3,212.6 → 261.4 MB`（−91.9%）**，全程峰值 **`3,212.6 → 697.4 MB`（−78.3%，省 2.52 GB）**，总耗时 `3,714.7 → 1,602.2 ms`（**2.32×**），输出逐位一致。
- **P-048（`ashare.platform` 与 `ashare.report` 内存瘦身与分块计算）**：`rank_ic` 零拷贝滞后视图、`_compute_ic_inputs` 改为 256 行分块调用 Rust `panelops.ts_ffill`（消除 438 MB 全矩阵临时分配且快 23.2%）、原地 `industry_l1`、`WindowPanel.corporate_actions()` 窗口稀疏直通、`build_tearsheet`/`extras.py` 向量化消费 `TradesTable` 与仅活跃列 `mark`/`contributions`/`concentration`。4 变体研究峰值 **`2,481.9 → 1,875.9 MB`（−24.4%，省 606 MB，快 1.61×）**，`tearsheet_extras` 峰值 **`1,261.5 → 766.3 MB`（−39.3%，快 2.43×）**。
- **P-049（`panelbt` 零字节广播平面、流式摘要缓冲与 CSR 稀疏持仓）**：`run_batch_packed` 对全局未写入日平面返回只读 0 字节标量广播视图（K=1000 持有结果缓冲 `930.8 → 377.7 MB`，**−59.4%**）；`run_batch_summary` 切换为单序列 `SummaryClose`（50 万行 K=32 4 线程峰值增量仅 19.8 MB）；新增可选 `Config.record_positions="sparse"`（CSR `SparsePositions`、v3 归档与 `Stepper` 快照兼容）并直接接入 `ashare.report.build_tearsheet` 与平台回测引擎（19 年全市场持仓 `219.2 → 3.86 MB` **−98.2%** 且单次回测提速 **2.76×**；5 年 `tearsheet_extras` 开稀疏持仓峰值降至 **703.7 MB / −44.2%**）。
- **一致性与验证**：真实 `data/cn` 7/7 场景输出 SHA-256 100% 逐位一致；无性能回退（主要路径提速 1.61×–22.5×）；详见 `docs/PERF_LOG.md`。

## 2026-12-12（第四轮性能攻坚 P-038..P-045 + RQAlpha 外部独立对账 + 模拟盘 P3 闭环）
- **平台行情复用与批量摘要（PR #6，P-038..P-039）**：平台回测工作进程按 `(窗口, trade_at)` 复用已校验 `Market`（变体回测 **6.9×**）；`panelbt.run_batch_summary` 逐日结算时流式累计回撤与收益和（永续批量 **1.26×**），保持双遍方差顺序与逐位一致。
- **第四轮全链路非高频性能攻坚（P-040..P-045，详见 `docs/PERF_LOG.md` 与 `docs/perf_log.d/P-040..P-045`）**：
  - **P-040（`panelbt` 持仓记录解耦与零拷贝列式 `TradesTable`）**：新增 `Config.record_positions: bool | None = None` 与实现 `Sequence[Trade]` 的只读列式 `TradesTable`（Rust 零拷贝 10 列输出、v2 列式 `.npz` 归档兼容读取 v1 JSON），29.8 万笔合成回测 `398.3 → 68.3 ms`（**5.83×**，0 持仓内存），真实 A 股 53.9 万笔仅明细 **42.3 ms**（25 ns/笔，省 230 MB），冻结挖掘摘要逐位不变。
  - **P-041（期货组合原生 Rust 换月驱动）**：`crates/panelbt-core/src/futures_portfolio.rs` 将 `FuturesPortfolio` 换月驱动下沉至 Rust（释放 GIL、免探针强平+到期读取、Rayon 共享日程批量并行），经 `FuturesBook.simulate_products` / `simulate_products_batch` 接入 `ashare.backtest.futures_step` 与 `FuturesPortfolio.run_batch`；真实 20 品种 × 620 合约（1,455 日）单次 **11.9×–16.9×**（1.75–2.57 ms），K=32 批量 **132×–228×**（4.70 ms），200 随机与真实三口径 100% 逐位一致。
  - **P-042（稀疏 `CorporateActions` 与面板旁路索引）**：新增 `panelbt.CorporateActions` 与 Rust 并行 `extract_actions` / `action_index`（保留惰性 `Market.split`/`cash_div` 视图与旧版 `PBTSTEP2/3/4` 快照零物化兼容）；`ashare.data.panel.build` 同步发布 `corporate_actions.npz` 旁路、`Data.panel` 与 `market_from_panel` 直接按区间与证券投影重映射，4,846×5,929 公司行为转换由 460 MB / 62.8 ms 降至 1.7 MB / **3.84 ms**（旁路 **0.165 ms**），`Market` 完整构建提速 **3.0×–3.9×**。
  - **P-043..P-045（风险模型全历史重建 Rust 管线）**：`crates/portopt-core` 新增批量 `RollingDescriptors`、`exposures_batch`、行主序增量 `SpecificMoments`、正交行业压缩 SVD `specific_variance` 与 `factor_covariance`，结合并行 `ModelCache` 落盘与零拷贝 `_prefix_chain`；真实 A 股（N=5,929, K=42）300 日无缓存 **0.632 s**（配对 **4.87×** / 空闲 **9.65×**）、600 日含缓存 **2.627 s**（**6.96×**）、全历史 4,846 日重建仅 **19.97 s**（无缓存）/ **24.02 s**（含落盘），精度达 $10^{-14}$–$10^{-19}$。
- **外部独立体检（RQAlpha 6.5.1 对账，DESIGN 第 4 步，详见 `docs/RECON_RQALPHA.md`）**：
  - 新增 `ashare.recon`（`rqalpha_bridge.py` + `reconcile.py`）与自动跳过测试 `test/recon/test_rqalpha_recon.py`，在隔离 `.cache/rqalpha-venv` 中直接将本地真实 `data/cn` 注入 RQAlpha `AbstractDataSource`（不进主依赖与许可证边界）。
  - 5 年真实 A 股（2021–2025，1,212 日）6 场景审计全部通过：精确重放 **1,379/1,379** 与 **1,368/1,368** 匹配（0 股/0 元差，净值差 ≤ 0.005 bps），极端压力组（4 只非整数拆股 + 3 只退市 + 29 分红 + 科创板）净值差 `-0.015 bps`，独立权重偏差全部归因；同数据纯内存性能对比实测 `panelbt` 单次快 **7,800×–9,300×**、100 组批量快 **47,000×–81,000×**。
- **研究→模拟盘闭环（P3，详见 `docs/PAPER_OPS.md`）**：
  - `crates/tradecore` 新增定点费用/整手/红利税原语并接入 `crates/paperbroker-core`（含双向过户费、佣金上限、红利税、`buy_fees` 敞口，保持 v3 WAL/快照兼容）；`ashare.paper.profiles` 直接同步 `strategy.json` 参数。
  - `ashare.paper.ops` 新增自定义 Python 策略钩子（`--callable module:func` / `--params` / `--fields` / `--allow-empty`）、`LiveSource` 活跃监控列表剪枝（清仓标的自动移出轮询）、`carry_blocked` 未成交残余跨日顺延、以及 `daily reconcile` / `nightly --reconcile` 影子回测四项归因（三日精确对账 0.0000 未解释差额，扰动四项精确拆解）。
- **验证**：`ruff`（925 文件）、`cargo fmt`、`cargo clippy --locked -D warnings`、40 项 Rust 单测、**7,333 项 pytest**（0 失败）与 306 项前端 Vitest 全绿。

## 2026-12-07（现金流回测引擎原语、美股 ETF 数据源与通用回测可视化）
- 设计先更新 `docs/DESIGN.md`（4.20 节与 6.14 节）及 `packages/panelbt/SPEC.md`：
  - **`panelbt` 内核与指标层（Rust + 纯 Python 参考实现对拍）**：
    - 支持零初始本金启动（`Config.initial_cash >= 0.0`，为 0 时 `nav = unit_nav`、`equity` 记录真实货币市值、空仓不误判破产）。
    - 新增增量下单目标模式 `Targets(kind="delta_cash" | "delta_shares")`：未列持仓保持不动、负值在现金账户合法并截断至清仓、支持声明式退出规则与 `Simulator` 步进及快照指纹校验；支持 `delta_cash` 多空平仓与反手。
    - 新增分红自动再投 `Config(reinvest_dividends=True)`：在交易阶段起点免佣折算碎股再投（防 `Simulator.state` 前视泄漏，不改快照格式，资金守恒精确成立），退市/停牌/不可买自动退回现金。
    - 新增纯 NumPy 资金流与跨币种分析：`panelbt.metrics.xirr`、`cumulative_invested`、`cashflow_summary`，以及 `panelbt.markets.convert_home_flows`、`home_currency_ledger`。
  - **`ashare` 美股 ETF 数据层与现金流策略构造器**：
    - 新增 `ashare.data.us_etf`（`USEtfStore` / `build_us_market`，在 `ashare.paths` 登记 `us_etf`）：本地 Parquet 缓存 Yahoo Finance 日线、真实拆股与分红，还原未复权历史价与拆股前分红并对照 `adjclose` 核验，使 `panelbt` 按真实历史股数执行拆股与 IBKR 按股佣金。
    - 新增 `ashare.backtest.cashflow`：`DrawdownTier`、`drawdown_ladder_plan`、`periodic_dca_plan`、`salary_reserve_check` 与 `run_cashflow_strategy`。
  - **通用回测报告与一键出图（`ashare.report`）**：
    - 解除 `build_tearsheet` 对 `cash_flow != 0` 与 `initial_cash == 0` 的报错限制（使用 `unit_nav` 计时间加权指标并新增 `cashflow` 资金流区块；无资金流的既有 A 股报告与 `tearsheet.html` 逐字节不变）。
    - 新增 `ashare.report.plot.plot_tearsheet`、`Tearsheet.save_png(path)` 及 `python -m ashare.report png`，支持任意回测（现金流多联图或标准净值双联图）一键导出高清 PNG。
- 修复 `ashare.factor.mining.search._obj_digest` 对 `Config.reinvest_dividends=False` 默认值规范化省略，守住 `mining_cpu_digest.json` 与既有台账缓存逐位不变。
- 验证：新增 21 项引擎/数据/报告/回归测试（含随机 Rust vs Python 参考对拍、零前视 DRIP 与快照恢复）；`ruff`、`cargo fmt`、`cargo clippy -D warnings`、35 项 Rust 单测、306 项前端单测、6,935 项 pytest 全绿（0 失败）。

## 2026-12-06（第三轮全系统算法级优化 P-033..P-037 + BTC 5 分钟涨跌预测研究框架）
- 全系统算法级优化（相对冻结基线 `6656598` 做 3 轮交替 AB/BA 配对，29/29 场景全部提速、0 回退；详见 `docs/PERF_LOG.md` 与 `docs/perf_log.d/P-033..P-037`）：
  - **P-033（`panelops-core` 截面稳定 LSD 基数排序）**：按 IEEE-754 保序双射实现 11-bit 6 趟 / 8-bit 8 趟稳定基数排序并跳过全同位段，接入 `cs_rank`、`group_returns`、`factor_autocorr`、`group_turnover`、`rank_ic` 及 `numpy_exact::RowOps::groups`（`turnover` 1.77×、`group_returns` 1.42×、`autocorr_rank` 1.34×、`rank_ic` 1.15×、`cs_rank` 1.11×，100% 逐位一致）。
  - **P-034（`panelops-core` 瘦高面板时间轴并行与有序滑窗算法）**：零分配 `RowSlice`、瘦高面板（`N < workers, T >= 4096`）全算子时间轴逐位并行、$O(\log W)$ 二分 `sorted_mad`、单移位 `update_sorted`、缓存调优 Treap 阈值（`W > 1024` / `W > 4096`）与融合 `RANK`。BTC 5m（700k×1）提速 **1.32× – 41.77×**（`ts_mad(288)` 336.1 → 8.05 ms **41.77×**、`ts_median(288)` 179.8 → 4.96 ms **36.23×**、`ts_mad(2016)` 1698.9 → 99.6 ms **17.06×**）；A 股宽面板 `ts_mad(252)` 300.4 → 51.3 ms（**5.86×**），100% 逐位一致。
  - **P-035（风险模型 FWL 闭式解与稀疏行 Gram 回归）**：`ashare.risk.fundamental.standardize` 用 Frisch–Waugh–Lovell $O(N)$ `bincount` 闭式解（**4.22×**，`max_diff = 6.88e-15`）；`orthogonalize` 改正规方程 + 条件数检查；`portopt-core::regress` 稀疏行上三角 Gram 累加 + 特征值条件数检查（**2.10×**，`df = 1.04e-17`），秩亏自动回退 SVD。
  - **P-036（组合优化固定股票精确消元预处理）**：`ashare.portfolio.canonical` 消除 `lower == upper` 固定股票（精确折叠预算、暴露、换手与跟踪误差 SOC 标量行，支持全冻结与 `update_vectors`），`portopt-core::solve_many` 零克隆共享 CSC（N=2000 40% 冻结：Clarabel **1.75×**、Rust **1.72×**，`dobj = 1.17e-13`）。
  - **P-037（`panelbt` 瘦高高频优化与 `run_batch_summary`）**：标量时间参数长度 1 零拷贝（单次省 78.4 MB 且保持快照哈希不变）、`Output.written_daily` 稀疏平面追踪（700k×1 `batch K=64` 1161.8 → 507.7 ms **2.29×**，100% 逐位一致）、新增恒定内存 `bt.run_batch_summary -> SummaryBatchResult`（K=64 **300.5 ms** / K=256 **1103.7 ms**）。
- BTC 5 分钟涨跌预测研究框架（使用说明见 `docs/CRYPTO_5M_PREDICTION.md`）：
  - `ashare.data.crypto.minute` 新增 `parse_interval`、`aggregate(frame, interval="5m")`、`resampled_bars`，不完整 bar 显式标 `complete=False`。
  - `ashare.backtest.crypto` / `crypto_intraday.py` 新增 `crypto_minute_market(..., interval="5m")` 与通用 `bar_ms` / `periods_per_year`（5m 为 `105_120`）：严格 `signal_prices[t] = close[t-1]`、8h UTC 右边界精确资金费、整点网格规则映射避免 70 万诊断段膨胀、5m 标记价强平、可选 `fee_rate` 覆盖做 maker 敏感性研究。
  - 新增 `ashare.data.crypto.btc5m` 与 `ashare.paths` 登记项 `crypto_btc5m`：通过本地 git 忽略的 `LOCATION.json` 指针零拷贝只读挂载 `Binance` 项目已下载的高颗粒度 BTC/Polymarket 数据（2024-01 起 1m 现货、2026-08 起 1s 现货、36,550 份 Polymarket 5m 历史合约、1,112.8 万条 L2 盘口深度曲线与原始逐档快照/成交），不复制数据、不写源目录。
  - 新增 `ashare.factor.prediction` 研究子包：`forward_returns`（支持开盘/收盘口径与精确持仓区间资金费扣除）、`direction_labels`（死区过滤）、`purged_walk_forward` / `purged_kfold`、向量化 `roc_auc` / `brier_score` / `log_loss` / `information_coefficient` / `newey_west_tstat` / `non_overlapping_tstat` / `evaluate_predictions`、向量化滞回 `signal_to_positions` + 稀疏目标并行 `sweep_thresholds`（基于 `bt.run_batch_summary`）与前缀截断防前视自检 `check_causal` / `assert_causal`。
- 验证：新增 5 组共 67 项回归与功能测试；`ruff`、`cargo fmt`、`cargo clippy -D warnings`、35 项 Rust 单测与 6,911 项 pytest 全绿（0 失败）。

## 2026-12-06（回测引擎第二轮全面性能优化，P-026 至 P-032）
- `panelbt` 内核与绑定（详细配对数据见 `docs/PERF_LOG.md` 与 `docs/perf_log.d/P-026..P-032`）：
  - **P-026**：新增 `Market.first_close` 与按列惰性 `past_close` 缓存，根治晚上市/长期停牌回扫的 $O(T^2 N)$ 悬崖（合成 IPO 233.4 → 2.78 ms **83.9×**；真实 A 股 4841×5927 月度 493 → 12.1 ms **40.6×**、周度 3.67 s → 45.8 ms **80.1×**、全市场 18.2 s → 164.1 ms **110.9×**）；`step_down_quantity` 修复 `affordable` 细步长 ULP 死循环隐患；`merge_commands` 线性归并替代全数组排序去重；纯退市 $O(N+T)$ 快路径。
  - **P-027**：新增 `BatchOutput` 与 `_core.run_batch` 直接写入 C 连续 `(K, T)` 张量、复用每线程 `RunScratch`、缓存 Rayon 线程池，并在 `py.detach` 中先做 CSR 结构校验防越界 panic；`bench/benchmark.py` K=1000 批量回测 491.1 → 171.0 ms（**2.87×**，后处理 213.9 → 0.414 ms **517×**），小批量 `K=2` 0.674 → 0.338 ms（**2.00×**）。
  - **P-028**：订单 `Quote` 缓存复用、去除 `Core::open`/`Core::trade` 的 `#[inline(always)]`（`_core.abi3.so` `__text` 净减 34 KiB）、`open_basket` L1 `SpotPrep` 预计算（`long_short_scaled` 12.89 → 6.43 ms **2.01×**）、加密货币静默小时融合与稀疏 `wallets.close`（`crypto_70k` 177.0 → 95.2 ms **1.86×**）。
  - **P-029**：`scan_close`/`scan_delist`/`action_index_checked` 单遍融合、并行 `_core.validate_ohlc`/`validate_crypto`/`from_dense`，`from_dense` 48.62 → 0.995 ms（**48.9×**）、`market_crypto_val` 62.68 → 8.29 ms（**7.57×**）、`market_val_ohlc` 52.41 → 15.31 ms（**3.42×**）、`market_val_8` 17.35 → 9.37 ms（**1.85×**）；`ashare.backtest.market.market_inputs` 改 `np.where` 提速 1.44× 并保留 `inf` 校验。
  - **P-030**：`weights` 第 0 轮无冻结短路与 `held_dirty` 增量清零、`run_weights_batch` 64 行分块多线程并行（`weights_batch_11g` 135.2 → 27.6 ms **4.90×**）；`group_weights` `PriceTile` 256 列分块并行与重账本优先调度（`group_weights_10g` 121.6 → 75.0 ms **1.62×**；真实 A 股阶段 1 68.0 → 25.9 ms **2.63×**）。
  - **P-031 / P-032**：Slice-by-4 CRC32 与零克隆 `Stepper::encode`（`sim_snapshot_roundtrip` 27.7 → 12.6 ms **2.20×**，保持 `PBTSTEP2/3/4` 逐字节兼容）、栈数组 `with_market!`、聚合 `state_info` + `DayRecord._make`（`sim_state_step_4000` 20.55 → 6.90 ms **2.98×**）、惰性零拷贝 `_market_digest`（`sim_init_full` 688.7 → 0.161 ms **4269×**）、`Trade` `slots=True` + Rust `TradeFactory`（`record_trades_d100` 293.5 → 110.8 ms **2.65×**）；`TwoWallet.step` 无回调小时免 16 数组深拷贝（4800h 229.6 → 167.3 ms **1.37×**）。
- 验证：24 项交替 AB/BA 配对场景与真实 A 股（4841×5927）全部 100% SHA-256 逐位一致；新增 Rust 单测与 `test/test_perf_round2_regressions.py`（9 项），`make check` 全绿（35 项 Rust 单测 + 6,844 项 pytest，0 失败）。

## 2026-11-15（加密货币第二批、分钟线、数据存放位置）
- C4 两钱包（`ashare.backtest.crypto_wallets`）：现货腿 + U 本位腿动态划转，币安式 W/U 账本、可划转额规则、`MarginBand` 加预补资、按币数对冲、下架退出意图保留到两腿都处理完。内核导出与成交共用的开仓保证金判定，预补资用它回验（浮点舍入少开一张的问题追了三轮，最后从这里根治）。四轮独立审查；变异 28/28；旧接口 1,600 项输出逐位一致、400 份旧快照可恢复。
- C5 / 历史规则：最近一个月资金费的推断延伸（显式开启、单独版本）；BTC/ETH 第一档、清算费按公告补齐历史，证据与推断分级。
- C6 资金费率与基差因子（`ashare.factor.crypto`、`crypto_eval`，`docs/CRYPTO_FACTORS.md`）：季度合约仅信号数据集（交割后归档填充行登记为质量例外）；12 个按 `available_at` 标时间的时序因子；推断用可加对数收益、正向 Hodrick 1B、模拟的 Berger–Boos 保守 p 值、固定 8 名额 Holm。BTC/ETH 样本外 8 项确认检验全部不显著（报告 `docs/crypto_factors_report.md`）。设计经四轮对抗审查后重写推断方案。
- C7 分钟线（`ashare.data.crypto.minute`，`docs/CRYPTO_MINUTE.md`）：BTC/ETH 现货、永续、标记价、指数价 1 分钟线，2020-01 起 2,891 万行、1.8 GB；1m 聚合 1h 与小时面板逐小时对账，约 0.015% 的差异来自官方两份归档本身。
- D1 数据存放位置（`ashare.paths`，`docs/DATA_LOCATIONS.md`）：统一入口 `dataset_dir`，冷数据用 `LOCATION.json` 指针放外置盘、外置盘没挂或位置变量为空时报错而不是退回别处；`python -m ashare.paths status | move`（逐文件 SHA-256 核对后才删源）。本机已把 `dev`、`crypto`、`crypto_minute` 搬到外置盘。

## 2026-11-15（加密货币回测：币安现货、U 本位永续与季度）
- 设计 `docs/DESIGN.md` 4.17、6.10（经三轮对抗审查定稿），规则事实与出处 `docs/markets/BINANCE.md`。引擎一律逐小时推进，日频策略只在 `trade_hour` 那一行下单；现货账户和合约账户第一批各自独立（两钱包放第二批 C4）。
- `panelbt` 内核（`Futures(funding=, maint_rate=, liquidation=Liquidation(...), qty_step=, min_qty=, min_notional=)`，SPEC 新增一节）：资金费按收盘持有的张数在行右边界收付；维持保证金与初始保证金分开；按标记价格强平（开盘、成交后、盘中联合压力 λ、收盘四处检查），清算费按剩余权益封顶、穿仓缺口单列；随时间变化的下单规则与只减仓豁免。不开启时旧输出、快照逐位不变（1,200 份 + 300 份快照）。独立参考实现 `reference_crypto.py`、对拍 2,220 组、变异 27/27。
- 数据层 `ashare.data.crypto`（`docs/CRYPTO_DATA.md`）：data.binance.vision 归档 + 公开 REST，校验和、断点续跑；带 `known_at` 版本的下架 / 结算 / 迁移事件；按月分块的小时面板（资金费现金、结算价、标记价、下单规则及来源标记）；独立校验；交易所停机的半截 K 线只由成交线自证。真实数据：BTC、ETH 现货与永续 2020-01 至 2026-10-31，239,612 格、955 份归档、校验 0 错误（只在本机 `data/crypto`）。
- 市场档案 `panelbt.markets.get("binance_spot" | "binance_usdm")`：费率按 BINANCE.md「回测口径」分段；维持保证金、分档上限、清算费只在有据区间内直接用，区间外报错，显式 `assume=` 放行并进诊断。
- `ashare.backtest.crypto`（`docs/CRYPTO_BACKTEST.md`）：`crypto_market`、`daily_targets`（只错位一次、不在非 `trade_hour` 重试）、`top_n`（按币、真实时间窗口、含后来下架的币）、季度换月、按公告 `known_at` 的现货下架退出（含转换链、未变现单列）。例子：BTC/ETH 日频趋势（20/60/120 日动量投票、20% 波动目标）2020-01 至 2026-10，永续 2 倍上限年化 12.6%、最大回撤 18.7%，现货只做多年化 15.2%、回撤 13.5%；2021-05-19 强平价等手算逐项相符；与 Quant `account.py` 的差异逐项解释。
- 审查：三条线各经一次 Codex 独立审查（共找出 C1 3 个、C3 4 个 P0，以及 C2 的 `known_at` 退化和夹具里的真实行情），全部返工修复并写成回归测试；主干 5,884 个测试通过。

## 2026-11-14（GitHub Actions CI）
- `.github/workflows/ci.yml`：每个 PR 和推送 `main` 跑四个 job——检查（ruff、Rust fmt / clippy）、Rust 测试、Python 测试（Linux 上 `uv sync --locked` 从锁文件安装，pytest 并行、随机顺序）、前端（类型检查、单测、构建）。action 钉 SHA，不用任何密钥和真实数据。Rust 版本固定在 `rust-toolchain.toml`（1.95.0），本机和 CI 用同一个。
- 第一次在 Linux 上跑暴露一个跨平台差异：引擎里外部现金流 `requested.max(-available)` 在两个零之间取大，Rust 不规定零号，x86 给 -0.0、ARM 给 +0.0，8 个逐位测试失败。现在归一成 +0.0；冻结摘要 `test/fixtures/no_rules_digest.json` 重新生成——600 个用例逐字段对比旧构建，124 个只在 `cash_flow` 的零号上不同，数值全部相同。新测试 `test_cash_flow_zeros_are_positive` 守住。
- 第二轮 Linux 失败的处理：Li–Ji 有效试验数对整数特征值不连续（OpenBLAS 给 9.99999999999993、Accelerate 给 10，结果差 1），现在把距整数 1e-9·n 以内的特征值视为整数，新测试 `test_li_ji_is_stable_at_integer_eigenvalues`；分组回测两份实现对比的 `assert_allclose` 加 `atol=1e-12`（近零值的差来自 numpy 按平台不同的 SIMD 求和顺序）；两份在 macOS arm64 上冻结的逐位摘要只在该平台上比对，其他平台明确跳过；期货与参考实现对拍失败时逐个种子打印差在哪个字段、差多少。
- 滚动算子的线性守卫从「行数翻倍、比例 ≤ 3」改为「行数 ×4、比例 ≤ 8」：GitHub 的 4 核机器上并行跑测试时，线性的 `ts_std`、`ts_max` 也测出 3.04、3.07；翻倍时线性与平方只差 2 倍，×4 时差 4 倍（本机 4 份并行实测 3.75–4.09，平方增长的假算子 16.1）。
- `test_auto_fallback_peak_memory` 改为只量 `optimize` 期间峰值内存的增量（< 1 GB）：Linux 上导入和夹具就接近 1 GB，进程总峰值 1.04 GB 误报；要守的是回退被 DPP 编译撑到 8.11 GB 的回归。`test/comparison.py` 的字典比较失败时列出不同的键（该文件不归 pytest 改写，原来失败消息为空）。
- 期货混合账户与参考实现的对拍：「`cash_flow` 计数差一」的舍入种子不再写死成 {2, 1280}。生成器里的 `np.exp`、`log`、dirichlet 随 CPU 选 SIMD 和数学库路径，输入在末位就不同；Linux CI 上 seed 151 四次里失败两次（只给 exp 加 1 ulp 扰动，300 次里 172 次翻转）。现在任何种子都允许这个计数差一、其余字段必须一致，但这类种子最多 8 个（各种扰动下实测都是 2 个）；参考实现改成只数存入的变异被拦下。
- 研究平台：任务结束时先写服务端内存事件、再把状态标成结束。原来顺序相反，轮询到「已结束」立刻读事件的调用方偶尔漏掉最后一条（ci-local 上 `test_benchmark_switch_recomputes_display_only` 失败一次）；新测试 `test_finish_writes_events_before_status_leaves_running` 在旧代码上失败。

## 2026-11-14（公开因子库并入）
- 三套公开因子（Qlib Alpha158、WorldQuant Alpha101、国泰君安 191）从本地私有包并入本仓库：翻译、独立参考实现、注册表与已知例外在 `ashare.factor.alphas`，约定、翻译规范、参考实现说明、逐条核对报告和公式原文在 `docs/factors/`，测试在 `test/factor/alphas/`（只用合成数据）。三套作为内置因子集注册（`formula.plugins._builtin`），入口点机制留给别的因子包。论文附录、研报附录和聚宽「公用函数说明」的逐字抄录（`alpha101_defs.md`、`gtja191_defs.md`）不随仓库发布；Qlib 的源码原文按 MIT 许可保留版权声明。自己挖出来的因子仍不进仓库。

## 2026-11-14（大模型因子挖掘）
- `--provider deepseek|openrouter|opencode-go`（`client.PROVIDERS`、`client_for`）：OpenCode Go 订阅可直接用，密钥读 `OPENCODE_API_KEY` 或 `opencode auth login` 存下的；请求带自己的 User-Agent 和每次搜索一个的 `x-opencode-session`；预算按 `usage.opencode.allowance`（订阅内 `usage.cost` 恒为 0）；`--reasoning` 在 Go 上映射为 `reasoning_effort`（low/high/max）。
- 跨次研究记忆（`llm/memory.py`，`docs/LLM_MINING.md`「跨次记忆」）：每轮的假设、因子和训练段结果存进 `<root>/llm/memory/`，下一次搜索按口径取回以往最好的因子、按向量（`qwen/qwen3-embedding-8b`，OpenRouter）取回相近的以往假设，并接上上次的研究笔记；验证段起点晚于本次的以往条目不取，数据集标签不同的不取。新增 `EmbeddingClient`；`mine()` 的 `evaluate.task` 多给 `split`。提示词版本升到 `llm-research/2`。
- `--max-tokens`（默认 32768）与 `--reasoning`（OpenRouter）：首次实跑时 DeepSeek Flash 默认思考把 4096 的输出上限用完、三轮回答全空；现在被截断成空回答会立即停下并说明。OpenRouter 的 `usage.cost` 有效时按实际扣费计入预算。
- 新增 `ashare.factor.mining.llm`（`docs/LLM_MINING.md`）：`mine()` 的第四种策略 `LLMResearch`，参考 RD-Agent 的研究循环在本框架里重写（不依赖 RD-Agent，提示词自写）。每轮：提示词（场景、空间、语法例子、训练段最好的因子、最近几轮假设与结果、更早提交过的表达式、上一轮的校验错误、模型维护的笔记、探索或细化的建议）→ 模型回 JSON → 表达式按空间白名单解析校验（`parse`，不执行代码；不合法的不评估、不算试验，错误反馈）→ 跨轮去重 → 交 `evaluate` → 训练段反馈。停止：轮数、费用或 token 预算、连续无效轮、接口报错。`ChatClient` 是只用 httpx 的 OpenAI 兼容客户端（默认 DeepSeek 官方、`deepseek-flash`，密钥读 `DEEPSEEK_API_KEY`，429/5xx/传输错误退避重试，报错不带密钥，费用按 usage 计）。转写记录写到台账目录下的 `llm/`，落在仓库里（`data/` 除外）直接报错。命令行 `python -m ashare.factor.mining.llm`（`--synthetic`、`--screen gpu`）。
- `mine()` 给策略加两个只读入口：`evaluate.task`（适应度设置、粗筛门槛、台账目录）和 `evaluate.train_feedback(expr)`（只读结果行的训练段）；其余策略不读，CPU 路径与改动前逐位相同（冻结摘要测试通过）。
- 测试 `test/factor/test_mining_llm*.py`：解析、客户端、停止条件、去重、白名单、合成行情端到端找到埋入的信号、改动验证段与留出段后提示词逐字不变（改动训练段则变）；六处变异全部抓到。

## 2026-11-14（平台常驻服务）
- 研究平台改由 launchd 常驻（`make platform-service`，模板 `deploy/platform/launchd/com.ashare.platform.plist.in`，目标在 `mk/platform.mk`）：登录即启动，退出后自动拉起。新增 `--host-subnet <网段>`：监听本机在该网段上的地址，地址出现、消失或变化时以 75 退出由服务管理器按新地址重启（VPN 晚连、重连换地址都不用人管）。测试 `test/platform/test_service.py`（读网卡失败跳过本轮、不退出）。本机访问用 127.0.0.1：从本机访问自己的 VPN 地址会绕隧道，每个请求慢 1 秒以上。

## 2026-11-14（研究台与回测合并）
- 研究台和回测页合并成一个「研究」页（方向 A，设计稿 `p10_merge_a1/a2_light`）：顶栏只剩研究、因子库、数据、模拟盘。左栏一套 tab，编辑器在上，设置摊在编辑器下方（不再是弹出层）；结果区顶部「因子检验｜策略回测」分段切换和一行组名。两个视图共用表达式和「样本与成交」（样本区间、验证开关、成交价、基准），其余设置随视图切换；运行按钮只跑当前视图，两个视图的结果分别存在 tab 上。涨跌停与停牌两边含义不同（研究：是否计入；回测：挡住的委托怎么处理），不合并。
- 旧链接与旧数据：`#/backtest` 跳到研究页的策略回测视图，`#/backtest?entry=<id>`（因子库「送去回测」）新开 tab 带入条目；合并前回测页的 `ashare.backtest.tabs` 启动时迁成研究 tab（空白 tab 不迁），研究草稿多存 `mode` 和 `backtest`。后端接口不变。
- 时间窗刷子抽成共用组件 `TimeBrush.vue`：策略回测的净值图也用底部缩略图拖动、拉两端改窗口（净值按窗口起点归一、回撤窗内重算），替代「1 年 / 3 年 / 5 年 / 全部」按钮。

## 2026-11-14（GPU 粗筛）
- CUDA 实测（GCE L4）：第一次跑 Rank IC 内核在截面 > 1024 时超出每块资源上限，CUDA 上每天的线程数改为 256（Metal 仍 1024），差分测试加线程数参数；修后 `test/factor/gpu` 123 过，合成面板一代 256 个 2.35 s。`verify_cuda.sh` 开头检查 `cc` 等工具。
- 新增 `ashare.factor.mining.gpu`（可选依赖 `gpu`：macOS `mlx`、Linux `mlx[cuda12]`；`docs/GPU_MINING.md`）与 `mine(screen="gpu" | GpuScreen(...))`：GPU 上 float32 整代粗筛，t 值不低于 min(screen_t, z₁₋α) − 0.3 的、GPU 算不了的（不支持的算子、超出 float32 安全范围、排序由舍入决定）送 CPU 按 float64 复算，台账、统计检验与结果的数字全部来自 CPU；没送的记 `stage="gpu_screen"` 且不带指标。默认 `screen="cpu"` 与改动前逐位相同（冻结摘要守住）。MLX 自定义内核一份正文给 Metal 与 CUDA；Rank IC 一天一个线程组、不按因子 argsort；逐元素算子链用解释器内核融合；GPU 粗筛与 CPU 复算分块重叠。真实面板一代 256 个粗筛 3.0 s（CPU 4 线程 26.1 s、14 线程 11.8 s）；`mine` 端到端两代 95.4 → 59.6 s，选择完全相同。CUDA 未实测，一键验证脚本 `bench/gpu/verify_cuda.sh`。合入审查补了一条回归测试：GPU 算不了的候选必须送 CPU（当成不过线丢掉时原测试全过）。

## 2026-11-13（指数基准）
- 研究平台的基准从写死的主流指数名单 `catalog.BENCHMARKS`（22 个，含红利低波：2016-06 至 2018-05 源里只有收盘价）里选，默认上证指数 `000001.SH`（`catalog.DEFAULT_BENCHMARK`）。名单里的指数与股票池指数（`INDEXES`，含义不变）一起走 `index_daily` 的逐指数逐月分区（`INDEX_DAILY_CODES`）；`Data.indexes(query)` 列出名单里本地有日线的指数，可按代码或简称搜索。`table("index_daily", symbols=…)` 只打开所请求代码、月份的分区，报告、事件研究、因子输入里取基准的地方都带上 `symbols`。第一版的全市场方案（`index_daily_all`、`index_basic`）按用户决定撤掉，真实库里的分区已删除。名单、取舍和加指数的方法见 `docs/DATA_NOTES.md`「基准指数」。窗口终点所在月份有测试守着；窗口里只有空分区时，公开长表的列给出正常的字符串、浮点类型（原来是 Null，成交量额是 Int32）。
- 正式面板的 `code_version` 会变（`catalog.py`、`sync.py` 参与代码哈希）：下次 `build-panel` 整体重建一代，矩阵内容不变。

## 2026-11-13（补充算子）
- 补充算子表 `ashare.factor.formula.ops_extra`：69 个算子的定义，其中 53 个用现有 `panelops` 算子精确组合成表达式（`build(name, ...)`），16 个需要新内核、调用时明确报错；与内核同名但口径不同的记在 `CONFLICTS`，只在本模块内生效。合入前修正：`vector_neut`、`ts_vector_neut` 改为不带截距的投影（原先算成带截距的回归），`ts_backfill` 的窗口含当天（原先多往回看一天），`sigmoid` 和单账本的 `scale` 改为可构造（`sigmoid` 按符号分两支算，输入很负时不溢出）；`ts_decay_linear(dense=True)` 跳过缺失后窗口里有一个有效值就出数；每个可构造的算子与逐窗口、逐截面的 NumPy 写法逐格对数，口径（标准差分母、偏度峰度、分组字段类型）写进模块说明。
## 2026-11-13（分组回测）
- 研究窗口统一：日期定义挪到 `ashare.factor.windows`（样本内 2016-01-01 至 2025-01-01，验证 2025 年，测试 2026 年起）；因子挖掘新增 `Split.standard()`，与分组回测的 `window` 共用同一套日期。
- 回测窗口：`run(..., window=groupbt.IS)` 默认只用样本内 2016-01-01 至 2025-01-01，止日及以后的行情和因子不读（面板先截断再计算，有测试守住）；样本外 `VALIDATION`（2025 年）、`TEST`（2026 年起）要显式传入。涉及 `TOP1800` 的回测从 2015-01-01 起；绩效表不列没有结果的时间段。
- 新增 `ashare.factor.groupbt`（`docs/GROUP_BACKTEST.md`）：全市场因子矩阵 → 股票池（`TOP800` / `TOP1800` / `ALL`，大池自动带嵌套小池）→ 中性化（行业、市值分组、`vector_neut` 截面正交）与归一化权重 → 5 或 10 组等权分组和 top − bottom 多空组合 → 分组累计盈亏图（SVG）、多空与 top 组两张按年或按季的绩效表（return、sharpe、turnover、maxdrawdown、margin）和四个风险因子的暴露。成交时点 `open` / `close`（信号日的下一个交易日），涨跌停与停牌限制（冻结的持仓占着额度，其余按剩余额度缩放）。口径参照 WorldQuant BRAIN，一年按 240 个交易日，不扣成本。与逐日逐股循环的参考实现对拍，十二处变异全部抓到。

## 2026-11-13（境外期货）
- Databento 的 K 线只留场内发布方：ICE 数据集（`IFEU.IMPACT`）另有场外成交发布方（`publisher_id` 84，大宗、EFP），同一合约同一时段各出一根 K 线，原先一起聚合进日线和分钟线，最高、最低、收盘和电子盘成交量都会错。新增 `on_exchange_bars` 与 `ON_EXCHANGE_PUBLISHERS`（CME 1、ICE 欧洲 57），日线和分钟线都先过滤，丢掉的行数记在诊断 `off_exchange_bar_rows`；K 线没有 `publisher_id` 列、或数据集没登记场内发布方时报错。用真实的布伦特连续合约分钟线核对过（过滤后同一分钟不再有重复行）。

## 2026-11-13（因子挖掘）
- 复核返工：默认基准改为同一套 `panelbt` 成交机制持有信号日股票池全体等权（同样的调仓日表、成交错位、可交易规则和费用），零假设下超额接近 0；评估的默认初始资金改为 100 亿元（`capital=`，成本模型不变：1 亿元时最低佣金让持有全体的基准每年多扣约 0.4%，零假设下超额偏正）；旧的收盘到收盘基准留作 `benchmark="close"`，文档里「纯噪声超额为负」的说法更正，并给出真实数据上新旧基准的对照。合成行情加摩擦（`Frictions`：停牌、退市、ST、中途上市）。IC 的 t 值改为重叠方差上界 s²·h/n、自由度按不重叠的块数，块数不足时不给 p 值；网格模拟（h ∈ {1, 5, 20} × n ∈ {250, 750, 1500}）下 Holm 不超名义水平。PSR / DSR 按超额日序列的方差比修正序列相关（Lo 2002，Bartlett 默认 20 阶、`var_ratio_lags=` 可设，默认打开，`autocorr=False` 关）。变异检查结果改为合并写入（`--only` 不再覆盖其余条目），ml 的变异留档恢复齐全。评估定义加入成交价 `exec` 与基准口径，台账复用按这次的粗筛门槛重判。标签和台账挪到 `ashare.labels`、`ashare.ledger`（`ashare.ml` 转出、接口不变），挖掘不再依赖 ml 依赖组；台账末尾半行先补换行再写。去重键把 `ts_corr` 当对称、去掉非负量上的 `abs`；截面算子默认不排价格、成交量水平。PBO 无候选时显示不适用；私有 Rank IC 内核缺失时提示一次。补真实收益噪声检验与去重键审计，变异清单补齐、全部抓到。
- 单因子评估 `ashare.factor.evaluate`（`docs/DESIGN.md` 6.2.2、`docs/MINING_NOTES.md`）：收益标签复用 `ashare.ml.labels`（t+1 开盘买）；多个持有期的 Rank IC（Hansen–Hodrick 均匀核 t 值、Student t 的 p 值）、分组收益与单调性、多头端（前 10% 等权、`execution_targets` 错位、`panelbt.run_batch` 扣成本，相对等权或给定基准的超额、信息比率、夏普、回撤、换手、成本）、分年度、分市值段、自相关、与已有因子的相关；`to_dict()` 与 `text()`。对 pandas / NumPy 逐日循环的参考实现和直接 `panelbt.run` 对拍。
- 统计检验 `ashare.factor.stats`（不依赖搜索器）：概率夏普、折算夏普、Bonferroni / Holm / BH / BY、CSCV 回测过拟合概率、有效试验数（平均相关、Nyholt、Li–Ji）、HAC t 值、Student t 尾概率；对论文数值例子、手算和模拟对拍。
- 表达式搜索 `ashare.factor.mining`：带量纲约束的搜索空间、规范形去重与数值去重、枚举 / 随机 / 进化三种确定性策略、两段式评估、切分必填且留出段在搜索中读不到（`Truncated`，扰动测试逐位不变）、只能解锁一次的留出段、断点续跑、复用 `ashare.ml.ledger` 的试验台账（跨搜索与手工累计）、合成行情。纯噪声与埋信号模拟、真实数据小例子（仓库只留汇总统计）、性能基线、19 处变异全部抓到。

## 2026-11-13（港股、美股数据）
- 新增港股、美股原始库与面板（`docs/DESIGN.md` 6.1.3、`docs/HKUS_DATA.md`）：Tushare 权限实测；按市场分目录的原始库（日历、证券表、日线、前复权因子快照、港股通名单与南向持股、汇率）；「交易日 × 证券」面板两套（近 3 年全部证券、2010 年起 200 只样本），读取入口 `ashare.data.open(root, market="hk"|"us")`；由因子比识别拆并股和等效现金；独立校验与逐条登记的已知例外。命令 `sync-overseas`、`select-sample-overseas`、`build-overseas`、`verify-overseas`。A 股侧输出逐位不变。
- 复核后返工：美股公司行为必须有价格印证才执行，印证不了的和最后一次成交之后的因子变化（并购、退市）不执行并逐格标记 `action_suspect`；整数比规则收紧（10 倍以上只认整数）；因子序列按天取（转板分段拼接）；只放三大交易所的普通股与存托凭证；价格不连续的列拆成 `代码#2`；美股统一为价格收益加拆并股、上市退市只用当时可知的信息；美股面板标为试验性。港股：停牌期内多次事件的等效现金参考价、大比值事件按股数调整（不扣税）、南向持股错位一天、人民币柜台指向主柜台。校验按字段定义独立核对公司行为、上市、港股通字段，坏数据不再让校验崩溃；A 股、期货子命令拒绝 `--market hk|us`。
- 第二轮复核返工：港股先用交易所前收印证公司行为（合股、大比例供股时价格常被同时打压，此前有真实事件被判成不执行），前收对不上或缺失再看价格；新增逐格 `action_check` 记印证方式（只靠当日收盘才印证的单独标出，属日内前视）。美股：同一代码几条交易所序列时按开始日和交易所优先顺序选（不再看序列哪天结束），行情不再按因子序列的结束日截断；拆段处旧列从新列开始那天起不再上市并在那天退市，按偏悲观的清算价了结（新字段 `delist_recovery`）；合计比值不到 1.25 倍的窗口里非整数的股数调整要价格走到一半以上才执行。新增截断不变性测试，依赖以后数据的字段写成清单（`LOOKAHEAD_FIELDS`）；文档改写顶部警告（面板是事后清洗过的数据，`action_suspect` 只用于事后诊断）。校验补「前收印证了却没执行」、缺口之后的等效现金、拆段两列不重叠与清算回收率；读取按名字找列；美股日线取值冲突合成一条例外规则。
- 第三轮复核返工：美股当天有成交却没有三大交易所因子的格不可交易（多为转场外后的错价行情，相邻几天在几十倍之间来回跳），连续 5 个这样的成交日在第 5 个那天退市、按与拆段相同的偏悲观清算价了结（`delist_recovery`），因子恢复就恢复可交易；美股拆段从 30 处降到 20 处（转场外尾段造成的拆段没有了）。港股大比值窗口前收容差放到 1%（只多执行 08121.HK 2024-08-20），美股小窗口里改变股数的事件只认开盘价印证。校验新增：可交易必须当天有因子、相邻可交易日价格跳出 [1/3, 3] 且无事件解释的逐条列出（按规则登记）、前收容差与构建对齐、没有上一成交日的窗口也核等效现金。无因子退市的天数 `US_ORPHAN_DAYS` 进了面板版本键（与 `US_GAP_SPLIT` 一样），美股面板的版本会变一次；面板元数据的 `code_version` 此前误记成最后一个代码名，改为源码哈希。
- 第四轮复核返工：美股价格跳变的已知例外不再按类别整体豁免。跳变日成交额达到前 10 个可交易日中位数 5 倍以上的自动归为真实行情，其余必须按代码和日期逐条登记（近 3 年 114 处，分盘中崩跌、疑似漏记的拆股、低价股跳格、原因未查明四类），整类条目读清单时直接报错。构建侧新增：没有执行了的公司行为、价格上跳超过 3 倍而成交量、成交额都没有放大（疑似源漏记的合股）时按拆段处理，旧列按偏悲观清算价了结（近 3 年 12 处）；阈值进版本键，美股面板版本再变一次；校验独立重算这条。补无因子连续计数清零、20 天宽限、成交量为 0 的陈旧行、清算倍数含当天拆并股的手算用例；文档补无因子退市前场外价、回收率可能大于 1、退市后再上市、跳变检查覆盖不到的情形。
- 第五轮复核返工：美股价格跳变的交易印证改为上跳看成交股数、下跳看成交额（成交额 ≈ 价格 × 股数，漏记的 N 合 1 让股数 ÷N、成交额照样随当天活跃度放大，第四轮的成交额规则会把「活跃的一天 + 漏记的合股」当成真实拉升）；构建侧疑似合股拆段去掉成交额条件，只看成交股数不超过前 10 日中位数的 1.5 倍（近 3 年 12 → 14 处，多了 MOVE 2025-10-10、ZOOZ 2026-06-01），阈值变了、美股面板版本再变一次；校验信息项改名 `price_jumps_confirmed`，新登记 8 处成交股数只有 1.5–5 倍的上跳。补门槛两侧的边界测试；文档写明 5 倍门槛的取法，以及 4 处像漏记拆股的下跳没有拆开、面板不适合做空研究。
- 第五轮复核后小返工：成交股数的基准按 10 日窗口里执行了的拆并股换算成跳变日的单位（构建与校验各自实现；跳变前几天刚做过大比例合股的 DFNS、DVLT、GSIW 原来被算小、误登记，现在自动印证，清单去掉这 3 条）；夹具补跳变前股数前低后高的序列、合股后的真实拉升、拆段两列交界处的拉升，守住基准的取法（含 a、中位数、10 天、按整个代码）；文档去掉由真实行情算出的倍数，补下跳方向的对称漏洞和「人工核实的漏记事件」清单这条遗留。
- 合入后 A 股面板的 `code_version` 会变一次（它哈希了本批改动过的 `catalog.py`、`store.py`），下次 `build-panel` 是一次全量重建，按面板版本缓存的结果随之失效；这是预期内的，A 股数据本身不变。
## 2026-11-13（期货回测）
- 期货回测收尾：追保强平行同时是结束行时，强平后剩下的仓位照常接续（此前被丢掉），只丢强平前就在等的开仓并计入诊断；有挂起目标时不再按旧手数换月；补三条定向测试（调仓兼结束行的乘数参照、落地等在途单、换月不盖调用方顺延单）；文档注明换月重叠期间保证金按两份算。
- 期货回测差异复核返工：逐行推进挪到 `ashare.backtest.futures_step`，不再自己记发出过的单子（修掉顺延成交后被别的品种换月重发、强平后加回仓位的问题），追保强平行丢掉等待中的开仓；三种写法在合约有价之前都挂起；有旧合约残余时挂起目标落地并平掉残余；换月取整零头、旧合约没价时持仓加倍、落地、强平行进诊断；个人持仓期限改用数据层的交易所日历、补齐时警告（偏晚、偏乐观）、新增提前量 `personal_lead`；SPEC 注明负价检查只在 `FuturesBook` 一层；变异清单增至 31 处；动量例子数字不变。
- 期货回测复核返工：`FuturesPortfolio.run` 改为逐行推进，第一行（品种还没有合约）给 k 手就开 k 手；换月行只动换月的品种、保持手数，其他品种不再被拉回目标名义；期货账本无条件拒绝 0 和负价（`validate=False` 也一样）；`book_from_table` 最后交易日等于样本末日时照常了结；交割月类个人持仓期限与 SC 类同一口径（提前一天）、日历截在到期前时用工作日补齐；一字板推断的偏向、负价、交易单位分界空仓一夜、不模拟规则的偏向、混合现金账户的旧口径写进文档；动量例子重跑（年化 5.11%、回撤 47.7%，费用按权益 1.9%/年），变异清单增至 25 处。
- 纯期货组合回测（DESIGN 4.14、SPEC「Stand-alone futures portfolios」、`docs/FUTURES_BACKTEST.md`）：`panelbt.FuturesBook` 把逐合约逐日的交易所参数建成市场，按手数、名义或保证金三种写法给目标，期货公司条款（`FuturesAccount`）、实物交割与个人持仓期限的强平（按结算价、计手续费和滑点）、涨跌停掩码与一字板推断、缺值默认报错；内核不改，现有路径逐位不变。`ashare.backtest.futures.futures_portfolio` 按数据层换月规则持有具体合约、个人持仓期限前换月、交易单位分界平旧开新，`signal_prices` 只作信号。独立朴素参考实现对拍、性质测试、14 处变异全部抓到；RB2310 真实数据手工核对逐项相同；动量例子（`bench/futures_momentum.py`，品种按当时成交额取，不用全样本名单）与「连续价格直接算收益」的错误做法对比。数据层 `FuturesData` 新增 `held_columns`、`adjust_prices`、`panelbt_inputs` 三个公开转发入口，回测层只走公开入口；修复跨交易单位分界日时 `futures_portfolio` 重复读同一合约行情而报错。
- 外部行情入口 `ashare.backtest.futures.book_from_table`（长表，字段名同 `futures_schema`），合成 WTI 式月度合约链例子 `bench/futures_wti_example.py`。
- 混合面板里的退出规则（DESIGN 4.15、SPEC「Exit rules in mixed panels」）：有期货列时止损、止盈、移动止损、持有期只作用于现货列，保证金账户的规则平仓削减扣掉期货保证金，内核增加「期货 + 记账」特化，参考实现接上期货路径；限价目标在有期货列的市场里继续拒绝。
## 2026-11-13（场内基金、可转债与资产配置）
- 场内基金与可转债数据（`docs/DESIGN.md` 6.1.4、`docs/FUND_CB_DATA.md`）：13 个接口权限探查；2015-01-05 起全量下载（`sync-funds`），数据集单列为 `FUND_DATASETS`、版本另算，股票和期货输出逐位不变；基金面板（拆分与折算由前收盘缺口反推、复权因子同时变化才认）和可转债面板（转股价、强赎、剩余规模按公告次日起可知，转股价值、溢价率、双低、剩余期限；零成交占位行不算行情），单位与 A 股面板一致（成交量份 / 张、成交额元，按实测换算）；`fund_market`、`cb_market` 给出 `panelbt` 行情与费用（免印花税和过户费、交易单位、涨跌停）；独立校验 `verify-funds`，只认逐条登记的已知例外。
- 复核返工（基金面板两处会改写收益的错误）：停牌期间的拆分、折算原先被漏掉（复牌日看不到复权因子变化，96 次，如 159919.SZ 2019-01-14 被当成 −10%），同一次分红原先按两个除息日记两次（如 512700.SH 2020-03-24 / 25）；改为以复权因子为准裁决、只在有行情日之间比较、分红按经济条款去重（`fund_actions`）。复用代码的复权因子映射到对应证券（同一只并列、两只拆成两列），有行情无因子的格子 11185 → 3；沿用价不算行情。校验重写为跨停牌、覆盖全部有行情日的两条独立路径（在修复前的面板上会失败），新面板 pass，例外逐条登记。可转债：没卖掉的按赎回价了结、强赎公告后不能买、默认最后交易日前 1 天清仓。T+0 分类修正（「有色」「MSCI 中国 A」）。资产配置：风险平价诊断分开报 ridge、目标波动在事前波动为 0 时不加杠杆；文档补超额收益夏普和收益分解，换手改正（原先多乘了 2）。
- 第二轮收尾：复用代码拆列时旧证券存续期内的行情全归七位代码（164814.SZ 原先有 396 天行情在两列各出现一次），记错代码的副本行情去掉（160641.SZ 两天）；新增硬不变量「两列不许有同一段相同行情、七位与六位代码不许重叠」。深市 2020-02-25 基金收盘按次日前收盘修补（243 格，`close_corrected`）。证券表加 `fund_class`，分级基金默认不进 `fund_market`、校验整类不判定。例外表 164 → 59 条，原因未查明 159 → 54 条。风险平价在原协方差上迭代用完时也回退到 ridge（`solved_with_ridge`），诊断加 `original_status`。补两处存活变异的测试（首选除息日错、赎回价不能从最后交易日当天起估值）。
- 资产配置 `ashare.allocation`（`docs/DESIGN.md` 6.8、`docs/ALLOCATION_NOTES.md`）：固定权重与再平衡带、等权、倒波动、带预算的风险平价（牛顿法，坐标下降参考实现对拍，无解时加 ridge 并记录）、目标波动、最小方差、均值方差、趋势过滤；协方差复用 `ashare.risk`，不前视；四只 ETF 的真实数据例子与性能基线。
## 2026-11-13（panelops 滑动求和精度）
- 退化窗口给精确值：`ts_sum`、`ts_mean`、`ts_sumif` 的窗口有效值全相等（含全为 0、`sumif` 条件全假）时，和为正确舍入的「个数 × 值」、均值恰为该值、零一律是正零；由整数的连续相等计数判定，不靠容差。修掉「整窗为 0 时残差 −6.8e-14」（开平方得 NaN、取对数得 43.7、比值得 3.75e13）。
- 窗口不超过 3 行时 `ts_sum`、`ts_mean`、`ts_sumif` 逐窗口做无误差的补偿求和（证明不了精确时改算正确舍入的和），和是正确舍入的，只取决于窗口内容。更长的窗口默认仍是增量算法，最后一位依赖窗口之前的行。
- 新增 `exact=True`（`ts_sum`、`ts_mean`、`ts_sumif`，Rust 层 `Options::exact`，默认关闭）：每格是窗口内数值的正确舍入和，与顺序、历史无关（均值是这个和除以个数）；部分和溢出时改用定点累加，结果仍正确舍入；只收 bool。修掉「同一组数给出相差 1 ulp 的和」（对两个窗口和求相关时零方差格子得 ±1）。代价与窗口长度无关，见 `docs/PANELOPS_BENCHMARKS.md`。
- 默认路径速度（新旧构建交替计时）：w ≤ 3 比改前快，更长的窗口几何平均与改前持平，但稠密的 `ts_sum`、`ts_mean` 在 w ≥ 4 很可能慢 2–4%（高负载下测得，待空闲机器复测），单格见 `docs/PANELOPS_BENCHMARKS.md`。已有输出在 w ≤ 3 的格子、退化窗口及其后到下一次定期重建之间的格子变化（变化的格子大多更接近精确值，个别更远，统计见 `docs/PANELOPS_BENCHMARKS.md`）；`panelops.build_id` 随之改变，因子缓存自动重算。`ashare.factor` 的表达式规范形式不收录 `exact=False`，已有表达式的摘要不变。
- 表达式层现在把所有参数里的 `numpy.bool_` 规范成 `bool`（不只是 `exact`）：以前会被拒的 `normalize=np.True_` 这类写法现在能建成表达式；已有表达式的文本和摘要不变。
## 2026-11-13（境外期货的来源适配）
- 新增 Databento、Bloomberg 两个境外期货适配器（`docs/DESIGN.md` 6.1.2、`docs/FOREIGN_FUTURES.md`），**未用真实账号验证**：取数层 `ashare.data.sources.databento`（费用闸门：先 `metadata.get_cost`，默认预算 0 只估不取）、`ashare.data.sources.bloomberg`（`//blp/refdata` 的历史、参考、分钟线请求）；换算层 `futures_foreign*` 把合约表、日线、分钟线、日历转成与境内相同的统一字段（CME / ICE 交易日归属、十年回绕、final 结算价、持仓量归属），`build_panel` 接期货面板、连续合约和 `panelbt_inputs`。可选依赖 `ashare[databento]`，默认不装；`blpapi` 不作可选依赖，需要时按文档手动安装。
- 境外期货适配器按复核返工（仍**未用真实账号验证**）：区间第一天不再混进 start 之前几天的 K 线（开市日覆盖整个取数窗口，窗口外的时刻丢掉不顺延，start 当天也有前结算价）；费用闸门改为整份计划先估总价、会话内缓存已取的表、预算与估价必须是有限非负数、加锁；Bloomberg 的 `fieldExceptions`、历史请求的 `securityError`、`PX_SETTLE` 整列为空、合约表缺字段都报错；结算价缺失计数进诊断并默认报错；DBN v1 的数量未定义值当空；`minute` 区间外直接报错；`futures_continuous` 的 `ratio` 复权遇到非正价格报错（境内输出不变）；`pyproject.toml` 去掉 `bloomberg` 可选依赖与 Bloomberg 包索引，`uv.lock` 不再含 `blpapi`。
- 境外期货适配器按差异复核再修：区间中间某个工作日缺结算价或统计时不再悄悄当休市（K 线会并进下一开市日），默认报错，真正的休市日用新参数 `closed_days` 声明（诊断 `closed_days_with_bars`）；首个交易日缺失时合约的行不再被丢掉（诊断 `unknown_listing_contracts`）；`spent_usd` 被改成负数或非有限值时取数前报错。
## 2026-11-13（港股、美股市场档案）
- `panelbt.markets` 新增三份档案：香港本地账户 `HK_DIRECT`、港股通 `HK_SOUTHBOUND`、美股 `US`（`docs/DESIGN.md` 4.16、`docs/markets/PROFILES.md`），按名字取 `markets.get("hk_southbound")`（A 股取到的是原 `ASHARE` 对象）。2010 年起按日期分段的法定费用逐项表（港股印花税、证监会与会财局征费、交易费、股份交收费及上下限、交易系统使用费；美股 SEC 规费、FINRA TAF），每段注明生效日与调研出处；每笔固定费用、单项下限和取整按参考成交额折成比例费，上限忽略（偏悲观）；按证券的分红扣税（H 股、外商投资企业 H 股、港股通 20%、美股 10%/30%/0%、ADR）；退市默认除牌日按 0；港股通合资格掩码与汇兑损耗；Reg T 与港股本地保证金账户构造函数；人民币折算工具。不改内核，需要内核支持的能力列成清单。A 股档案输出不变。
- 港美股档案复核返工：允许做空时退市处理必须显式选择（"zero" 对空头偏乐观）；港股本地新增可选的中国居民企业红筹 10% 预扣标记（默认不启用、未核实），不给 H 股标记时告警；`config(cash_div=)` 让分红税只看当天派息的证券；`net_dividends` 拒绝允许做空的账户；覆盖 `fee_rate_*` 时港股通 `fx_cost` 仍叠加；交收费通告编号更正为 PT/SCS/CCASS/022/2025；`fill_value` 偏差方向按费用项分开写；README 三个例子各自可单独运行。

## 2026-11-13（事件驱动）
- 新增 `ashare.events`（`docs/DESIGN.md` 6.6、`docs/EVENTS_NOTES.md`）：事件表与可知时点、四类内置事件提取（业绩预告、业绩快报、分红、指数成分调整）、事件转 `panelbt.Targets`、事件研究（三种异常收益口径；首选日历时间组合 Newey–West 检验，另并排朴素、按月聚类与自助法；窗口不完整与上市不足的事件剔除并计数）；两个真实例子 `python -m ashare.events.examples`，性能基线 `python -m ashare.events.bench`。错位、回测行情与费用用主干公共的 `execution_days`、`market_from_panel`。

## 2026-11-12
- 立项：选型与方案（`docs/DESIGN.md` 0.1）

- 步骤 1：建立 Python 3.13/uv 与 Cargo 工作区；基于三方摸底选用 Rust panelbt 内核，提供 numpy 输入/规则/稀疏目标、独立参考实现、随机对拍与性质测试、10 项源码变异检查和可复现性能基准；panelops 与 ashare 保持空壳。
- 方案 0.2：市场参数化、做空与保证金、期货对冲腿（4.11）、模拟盘（第 8 节）、数据层四层封装（6.1）、风险模型与组合优化（6.4）、券商接口与 miniQMT 适配（第 9 节，只做系统侧）；整体结构图 `docs/architecture.svg`。
- 数据：Tushare 全历史原始库下载完成（2007-01 至 2026-11-11，46393 个分区，2.6 GB，`data/cn`，不入库）；实测限额按接口计、每接口每分钟 500 次。实时行情原始录制任务 `com.ashare.rt-recorder`（launchd，交易日 9:05，`data/live`）。
- 模拟盘合入主干：`paperbroker`（Rust 内核的订单、撮合、账户、结算状态机，日志与快照恢复）和 `ashare.paper`（行情源、调度、目标调仓、原始录制导入、停机后补做公司行为、保留策略）。三轮独立审查与返工；180 项 Python 测试、7 项 Rust 测试；真实行情夹具放在 `data/fixtures`（不入库）。
- 根 `.gitignore` 的 `data/` 改为 `/data/`（原写法把 `src/ashare/data` 等代码目录一起忽略了）。
- 数据层合入主干（步骤 2）：Tushare 源适配、原始库（Parquet 分区 + SQLite 清单）、稠密面板（4824 × 5923，46 个字段，约 6.7 GB，只留一代）、读取接口 `ashare.data.open()`、校验报告。三轮独立审查。公司行为以源复权因子为准做对账（容差 0.5%）：按经济条款去重、候选裁决、对不上的因子变化合成等效送转、因子没变的事件否决，来源记在 `action_source`；全历史偏差超过 1% 的格数从 515 降到 0。三只换码股票的历史接到新代码；行业缺口回填并带来源标记；新增 `tradable`。全量构建 43 秒，追加一天 4 秒且与全量逐位一致。
- `panelbt` 完整版合入主干（步骤 1b）：做空与保证金、追保与强平、融资融券费用、公司行为（停牌期间估值价随除权调整）、按证券的申报单位与卖出下限、退市、资金流、诊断计数；回测与模拟盘共用的逐笔算术 `crates/tradecore`；独立参考实现、2 万组摘要夹具、与 numpy / polars / vectorbt / bt / backtrader 的对比基线。两轮审查：独立账本 37000 组 0 不符；把四条规则修正逐条关掉后 2 万组旧样本与 1a 逐位相同。遗留：完整规则 4000×5500 为 3.8 ms（目标 2 ms）、基准需在空闲机器上重测、小数股路径缩减后的零头单、4 处测试缺口（见 `docs/step1b/`）。
- 风险模型与组合优化合入主干（6.4）：结构化 (B, F, D) 风险模型（基本面型：行业加风格因子、Rust 截面回归、EWMA / Newey-West 协方差、波动状态调整、特质风险收缩；统计型：PCA 加 Ledoit-Wolf），按时点构造、追加一天与全量逐位一致，缓存无损压缩且只留一代（4000 日 0.75 GB）；组合优化 `portopt`（Clarabel，Rust 与 Python 两条路径）：约束写在 K 维因子暴露上（N=5000 单次 QP 368→186 ms）、换手、跟踪误差锥、冻结股票自动放宽个股界并逐只记录、只有明确不可行才放松约束、数值失败不动约束。两轮审查：扰动未来输入 5064 个日模型 0 变化；独立 KKT 证书通过；75 处变异全部抓到。遗留：尚未接真实行情（停牌缺价和复牌收益归属、引擎回传真实持仓两项对接事项记在 `docs/RISK_NOTES.md`）。
- 数据层第四轮：差异化分红保留公告值（`action_source = 5`），`verify` 改为独立实现。
- `panelops` 与因子层合入主干：68 个面板算子、表达式求值与缓存、首批因子与因子检验。
- `panelbt` 步骤 1c 合入主干：股指期货对冲腿并入现货主循环，输入检查挪进 Rust 内核，新增 `validate` 开关。
- 端到端剖析工具 `bench/e2e`（`make perf-profile`、`make perf-compare`）和第一份基线。

## 2026-11-13
- 境内期货数据（第 1 批）：六个交易所（中金所、上期所、大商所、郑商所、上期能源、广期所）的合约表、日线、主力映射、逐日结算参数，1995-04-17 起全部历史（`sync-futures`，按交易日分区、断点续跑）；与来源无关的统一字段（`futures_schema`，以后境外来源只需写适配器）；「交易日 × 合约」面板（按品种分块、每个合约只存存续窗口，`build-futures`）；读取入口 `ashare.data.open(root).futures()`，主力 / 次主力连续合约（来源映射、持仓量、成交量三种换月规则，不前视；不调整、差值、比例三种后复权）与换月日程表；`futures_panelbt.panelbt_inputs` 直接给出 `panelbt` 输入，中金所股指期货新旧两条路径回测逐位一致；独立校验 `verify-futures`。口径与已知问题见 `docs/FUTURES_DATA.md`。
- 境内期货数据复核返工（7 条 P1 与全部 P2）：合约乘数改为按日期取值（`multipliers` 表、面板 `multiplier` 字段；成交额反查 → 人工修正表 → 合约表，PB、FB 存续期中途改单位的合约分段，RU 2008 年前用修正表）；郑商所结算参数年份补错的 2 万多行按「当天上市且唯一」找回，对不上的计数进校验；`panelbt_inputs` 不再用以后的参数回填（缺值由 `missing` 显式给），区间内改过单位的合约默认报错、可选拆列；负手续费、整交易所整天为 0 的手续费、为 0 的价格置空；`verify-futures` 改为只认已知例外清单（逐条）、清单外不符一律 fail 并以非零状态退出，新增取值范围、引用完整性、单双边复发等检查；期货日分区加刷新保护；期货数据集不再并入股票的 `DATASETS`，股票的校验和内容版本不受期货条目影响；SCTAS（原油 TAS 指令）不进统一字段。
- 境内期货数据增量复核收尾：已知例外清单去掉由行情算出的比值，键集合按白名单测试；前结算例外改归正确原因（长假、上一日零成交、原因未查明），「原因未查明」的条目在校验报告和命令行里单独计数；`panelbt_inputs` 拆列时返回 `splits`（同一合约的前后两列与分界日）；补四个变异漏网的测试；`build-futures` 原始日线只读一次（中位 14.2 → 12.7 秒，峰值内存不变，输出逐位相同）。
- `panelbt` 声明式退出规则和限价目标（DESIGN 4.13、SPEC「Declarative exit rules and limit targets」）：`Market` 可选 `open`/`high`/`low`；`Config(rules=Rules(...))` 支持止损、止盈、移动止损（标量、每只证券或 T×N）、最长持有期、限价目标，在内核里执行，`run`、`run_batch`、`Simulator` 通用；日内先后不明的情形一律按不利一侧处理；受限顺延、卖出锁定、重新买入的冷却都照常生效；限价单默认要求当天价格穿过限价才成交（`limit_fill="cross"`，「碰到即成交」是显式选项），依据是复核在沪深 300 成分上的实测；规则计数进 `Result.diagnostics`，成交明细带 `TradeReason`。不配规则时由编译期开关去掉全部规则代码，结果与改动前逐位相同。纯 Python 参考实现对拍、手算例子三方核对、性质测试、变异检查；两个真实数据例子 `bench/rules_examples.py`（接 `ashare.backtest`，带冒烟测试）。期货列暂不支持规则（输入检查拒绝）。
- `panelbt` 逐日步进接口 `bt.Simulator`（DESIGN 4.12）：内核逐日循环拆成开盘前和成交收盘两段，`bt.run` 就是逐行调用这两段（结果逐位不变、不变慢）；`state` 只含成交前已知的信息（持仓、成本、建仓日、现金、权益、顺延订单），数组为零拷贝视图、底层缓冲区只读；`snapshot`/`restore` 存档恢复（带 CRC-32 校验，指纹含全部规则参数）；`step` 释放 GIL。每步约 4.5 µs，与证券数无关（backtrader 约 29 µs/根）。
- 归因与容量（`ashare.analysis`，`docs/DESIGN.md` 6.5、`docs/ANALYSIS_NOTES.md`）：基于风险模型的收益归因（市场 / 行业 / 风格 / 特质 / 交易 / 成本，GRAP 或 Carino 多期链接）、事前风险拆分与偏差统计、Brinson 行业归因（BF / BHB）、按冲击模型的容量与成本（解析模拟与 `panelbt` 实跑对账）、按年的成本拆解；结果都能转成列式 dict。
- 归因与容量返工：停牌中除权的收益改为后复权价整体沿用（原先在除权日记假收益、复牌日反向，沪深 300 基准 2015 年起累计被高估约 1.3 个百分点）；持仓估值改用 panelbt 的除权参考价；成本率加上红利税和融资利息。容量改为取成本曲线上升段的交点（原先报搜索下限 1 万元，真实例子现为约 7.15 千万元），另报最小可行规模，边界情况给 NaN/inf 加状态。未覆盖基准成分超过阈值时告警；诊断加停牌持仓在特质项里的部分；偏差区间改用块自助法。行情、账户规则、费用表、信号错位改用主干入口。
- 归因与容量收尾：解析模拟一次算多个规模（`simulate_many`），交点改用成批多分法，真实例子一次容量求解 15.7 s → 3.1 s，结果相对差 ≤ 2e-7；容量表里被最低佣金打穿的规模记 NaN 并加 `wiped_out` 列；诊断加分红口径差 `dividend_convention`。
- 性能优化一轮合入主干（13 项，逐项记录见 `docs/PERF_LOG.md`）：一次完整研究 189.6 → 75.9 s，改用新增的批量和并行入口 66.5 s。新增 `Evaluator.evaluate_many`、`panelops.rank_ic_many`、`optimize_sequence(parallel=True)`、`FundamentalConfig.specific_incremental`；风险模型缓存格式升到 5、因子缓存格式升到 2（旧缓存自动重算）。
- 面板新增 `can_buy_open`、`can_sell_open` 两个字段（共 48 个）。
- 开源：许可证 Apache-2.0，新增根目录 README（中英文，附对比数字和图）。
- 回测报告 `ashare.report`：`build_tearsheet` 从一次 `panelbt` 回测算出报告的全部序列和指标（口径见 `docs/REPORT_NOTES.md`），`render_html` 生成自包含、离线可打开的 HTML（共用时间轴的轨道图、十字线联动、区间切换与回撤定位、净值图上直接标注最深几次回撤、月度热力图、分年度表；打印为 A4 纵向单栏）。`tearsheet()` 一行出报告，从数据层补齐名称、行业、行业换版日和基准。在真实面板上重跑设计稿的低波策略，`summary` 与旧导出逐项一致。
- 易用性（写教程时暴露的四处绕路）：
  - 信号日 → 成交日的错位有了唯一入口 `ashare.backtest.execution_targets`（稠密或稀疏目标；末尾信号默认丢掉，`tail="error"` 报错；成交日停牌交给引擎顺延）和 `execution_days`。
  - `ashare.backtest.market_from_panel(data, start, end, exec="open"|"close"|"vwap")` 一步建好行情、板块整手和按面板日期展开的费用；板块取证券表的板块列，认不出就报错。`panelbt.markets.ashare.infer_board` 认 `302` 开头的创业板代码和 `.SH/.SZ/.BJ` 后缀。
  - `ASHARE.costs` 的费率表补到 2005-01-24（印花税和过户费每次调整，依据见 `docs/ASHARE_FEES.md`，2015 年以前的过户费标「未核实」并取保守值），全历史回测不用再手填；新增 `FeeSchedule.components`，覆盖一种过户费写法时同方向另一种清零。改动前能用的写法结果逐位不变。
  - `ashare.risk.from_panel(data, start=...)` 把面板接到风险模型（字段改名、行业重编号），行业因子用申万一级名称（`industry_银行`，新增 `FundamentalConfig.industry_names`，不给名字时缓存键不变）；`PortfolioProblem` 的 `industry_factors`、`style_factors` 可按因子名给；导出 `ashare.risk.STYLE_NAMES`。
  - `bench/e2e` 改用这些入口，真实面板上与旧手写做法逐位相同（`bench/e2e/usability_equivalence.py`）。`DESIGN.md` 3、4.3、4.4、6.1、6.3、6.4 同步，组合优化的选型改成实际的「直接调 Clarabel，cvxpy 只作后备和参考」。
- 新增 `ashare.ml`（DESIGN 6.9，说明与实测在 `docs/ML_NOTES.md`）：因子当特征 → 滚动训练 → 预测值当新因子。按回测成交约定的标签（与 `execution_days`、`market_from_panel` 同一口径）、`panelops` 截面预处理、只存股票池内样本的 float32 列存磁盘映射特征库、由标签跨度推出且只能加大的切分间隔、模型协议与注册表（岭回归、Lasso、ElasticNet、LightGBM 回归与排序、集成；第三方和以后 `nn` 组的模型登记名字即可用）、按逐日 Rank IC 提前停止、JSONL 试验账本与运行缓存、网格/随机搜索与 Bonferroni 折算、特征与置换重要性。可选依赖组 `ml`（LightGBM、scikit-learn），没装时 `test/ml` 跳过。
  - 复核后返工：真实例子补分段（全期 / 2012–2016 / 2017 起 / 2020 起）、市值最小 50 只等权基准、1 亿资金限成交量 5%（含与不含平方根冲击）和持仓市值分布，读法改写（好看的全期数字主要来自 2012–2016 年的小盘行情，相对小盘基准没有超额）；不重训、不改参数，直接读当时存下的预测。扰动测试把改动起点放进前面的折里、加一个不在折边界上的，抓到「分箱用最后一折训练集」。标签新增 `sell_blocked="carry"`（顺延卖出，最小间隔随之加大、按实际卖出日查前视）和截面标准分目标 `zscore=True`，默认不变。账本：种子与自定义模型身份规范化（qualname + 源码哈希）、库版本进运行编号和账本、失败的训练也入账；特征全缺失、某折没有训练样本、预测为常数时报错，跳过的折打日志；`search` 的 `end` 改为必填。`make dev` 默认装 `ml` 组，`make check` 跑 `test/ml`。
- 回测报告的文本版与补充内容：`print(ts)` 打印一屏摘要，`ts.text(sections, fmt="text"|"markdown"|"json", lang, start, end)` 按小节取，`save_json` / `load` 与命令行 `python -m ashare.report show|html`；自选区间按页面「切换区间」的公式重算（与页面 JS 对拍）；`warnings` 小节写出看图才看得出的问题。数据层新增对比指数（`benchmarks=`）、胜率、个股贡献、收益分布与尾部、集中度，以及多策略对比 `ashare.report.compare`；原有键和数值逐位不变，页面不嵌入新内容（HTML 逐字节不变），新内容的页面版式先出设计稿。复核后补充：提醒按自选区间重算（只能按全区间给的标明「全区间」），新增「换手或成本很高」一条（年化成本占平均权益超过 3%）；价格指数基准只在区间内收到过分红时才说超额偏高；`--from/--to` 校验日期、坏文件和形状不对的报告数据给中文报错（退出码 2）；摘要行数按折行后的实际行数守住 40 行，命令片段不折断；JSON 摘要加日超额算术年化，与信息比率反号时文本说明口径；对比表的星号不再挤歪数字列；各提醒阈值补「恰好等于 / 差一个最小量」的测试。另修 `test/risk` 一个依赖线程时序的测试（改用闸门等待）。
