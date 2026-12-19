# AShare — 项目记忆

A 股量化研究框架。方案见 `docs/DESIGN.md`，改设计先改它，再改代码。

## 结构
- `packages/` 三个独立的 Python 原生扩展包：`panelbt`（组合回测）、`paperbroker`（实时模拟盘）、`panelops`（因子算子），都不依赖 `ashare`，注释和 README 用英文（另附中文 README）
- `crates/` 这些包的 Rust 内核，以及回测和模拟盘共用的 `tradecore`；先测 numpy / polars 基线，只要 Rust 实测更快就用 Rust，对比数字留档作基线
- `src/ashare/` 研究项目本体：数据、因子、检验、合成、组合
- `test/` 测试；`docs/` 文档；`research/` 每个研究一个子目录；`data/` 不入库

## 约定
- Python 3.13 + uv，Rust stable；构建 `make dev`，全部检查 `make check`
- Tushare 密钥在环境变量 `TUSHARE_TOKEN`（`~/.config/secrets/env.zsh`），不写进仓库
- 信号与成交的错位只在 `ashare` 里统一处理；`panelbt` 不做移位
- 各条线（回测、模拟盘、数据层、因子算子、风险与组合）都由 Codex 按 `docs/DESIGN.md` 在 `.worktrees/` 里各自的分支上并行做；Claude 做独立审查（副本试验、变异检查），问题退回原会话返工，通过后由 Claude 提交并合入主干；不推送远程
- 数据在 `data/`（不入库）：`data/cn` 是 Tushare 原始库和面板，`data/live` 是实时行情的原始录制（launchd 任务 `com.ashare.rt-recorder`，交易日 9:05 启动）；每晚数据同步是 launchd 任务 `com.ashare.paper.nightly`（2026-11-14 装，18:30、20:30、次日 07:30 跑 `python -m ashare.paper daily nightly`，日志在 `data/paper/.ops/logs/`）。研究平台的 launchd 常驻服务 `com.ashare.platform` 2026-11-14 装上、当晚按用户要求撤掉（已 bootout 并删除 `~/Library/LaunchAgents` 里的定义）；要用时 `make platform-service` 重新装，见 `docs/PLATFORM.md`「常驻服务」；模拟交易任务 `com.ashare.paper.run` 没装，用户说等有好策略再开账户。Tushare 限额按接口计，每接口每分钟 500 次；同一账号只在这一台机器上用
- 公开因子库随仓库公开（2026-11-14 用户定，取代 11-13「因子库全部私有」）：Alpha158、Alpha101、国君 191 的翻译、参考实现、约定和核对报告在 `ashare.factor.alphas` 与 `docs/factors/`，作为内置因子集注册；原私有仓库 `~/Codespace/AShare-factors` 停用。论文、研报、聚宽文档的函数定义原文（`alpha101_defs.md`、`gtja191_defs.md`）不公开，只留在旧私有仓库。**自己挖出来的因子、试验记录、台账仍不进仓库**（写在 `data/mining/`）；合并和推送前检查没有这类内容进入提交
- 引擎沿用 `panelbt` 这个名字（改名 `zqbt` 已搁置），暂不发布到 PyPI
- 根 `.gitignore` 里忽略根目录的东西写成 `/name/`（`data/` 曾把 `src/ashare/data` 等代码目录一起忽略）
- 2026-11-13 起整个仓库开源：GitHub 个人公开仓库 `linzhiqin2003/AShare`，Apache-2.0，只推送 `main`（研究分支不推）。推送前先确认没有密钥、本机绝对路径和真实行情数据进入提交；每次推送仍要用户点头。发布到 PyPI 由用户提醒时再做

## 进度
- 2026-11-12 立项；步骤 1a（脚手架 + panelbt 基础版）完成并合入主干
- 2026-11-12 Tushare 全历史原始库下载完成（2007-01 至 2026-11-11，46393 个分区，2.6 GB）；实时行情录制任务装好
- 2026-11-12 模拟盘 P1/P2（`paperbroker` + `ashare.paper`）三轮审查后合入主干
- 2026-11-12 数据层（步骤 2）三轮审查后合入主干：面板 46 个字段，公司行为以复权因子为准对账（`action_source`），读取入口 `ashare.data.open()`
- 2026-11-12 数据层第四轮合入主干：差异化分红保留公告值（`action_source = 5`，72 格），`verify` 改为独立实现
- 2026-11-12 `panelbt` 完整版（步骤 1b）两轮审查后合入主干；遗留的小问题和测试缺口并入 1c 的任务书
- 2026-11-12 风险模型与组合优化（6.4，`ashare.risk`、`ashare.portfolio`、`portopt`）两轮审查后合入主干；尚未接真实行情
- 2026-11-12 `panelops` 与因子层（`ashare.factor`）两轮审查加一次小返工后合入主干：66+ 个算子、表达式求值与缓存、首批因子与检验；滑动求和一族单线程与 bottleneck 持平或更快，精度由精确有理数参考的测试守住
- 2026-11-12 `panelbt` 步骤 1c 合入主干（两次独立复核、两次返工）：期货对冲腿并入现货主循环、结构独立的参考实现、输入检查挪进 Rust 内核、`validate` 开关；主干 1072 个测试。遗留两条小事见 `docs/STEP1C_NOTES.md` 末尾
- 进行中：研究 001（红利低波）预注册 v0.2 待用户确认后冻结
- 2026-11-13 端到端性能优化一轮合入主干（13 项，三组并行，各过独立复核）：一次完整研究 189.6 → 75.9 s（默认用法），全用新增的批量和并行入口 66.5 s；主干 1395 个测试；正式面板重建为 `dbe96104…`（48 个字段，多了 `can_buy_open`、`can_sell_open`）。总表和逐项记录在 `docs/PERF_LOG.md`、`docs/perf_log.d/`
  - 三条不许退仍然有效：易用性、逻辑准确（逐位一致，做不到的事先声明容差并有测试守住）、输出质量；每项优化单独一个提交并记进 `docs/PERF_LOG.md`
  - 唯一带容差的是特质风险增量算法（P-006，相对从头算 ≤ 1e-12，`specific_incremental=False` 切回从头算）；并行优化序列（`parallel=True`）不逐位，是显式选项
  - 测量工具：`make perf-profile` 跑一遍端到端各阶段，`make perf-compare` 与 `bench/e2e/results/baseline.json`（优化前）逐阶段对比；优化后的一轮冻结在 `bench/e2e/results/round1-after.json`。**用户重启电脑后会让我再跑一轮**，届时跑这两条命令并把对比报给用户
  - 需要再放宽容差的候选见 `docs/perf_log.d/risk-suggestions.md`，做之前先问用户
- 2026-11-13 实现者改为 Opus 子代理（Codex 额度不足；当晚用户恢复用 Codex，平台和分组回测由 Codex 做）；每条线仍是独立复核后由 Claude 合入。当天合入主干：因子机制（公式库私有化后的注册与加载）、报告文本版与命令行、事件、归因与容量、引擎规则与逐步接口、境内期货数据、港股美股档案、机器学习（`ashare.ml`）、境外期货适配器、`panelops` 滚动求和精度（`exact=`）、基金与可转债数据加资产配置（`ashare.allocation`）、期货回测、因子挖掘（`ashare.factor.evaluate` / `stats` / `mining`，标签和台账在 `ashare.labels`、`ashare.ledger`）
- 2026-11-13 用户定：不做 MCP 工具层（agent 直接进仓库）；不做高频；神经网络暂不做，将来作为可选依赖
- 2026-11-13 GitHub：`main` 受规则集保护（改动走 PR、1 人批准、禁强推和删除，管理员可绕过）；有一位写权限的协作者，通过 PR 提交
- 2026-11-13 研究平台第一期合入主干（参考 WorldQuant BRAIN）：可选安装（`--extra platform`，`make dev` 默认装），FastAPI + Vue，研究台 + 因子库，`docs/PLATFORM.md`；设计稿在 `data/platform/mockups2/`。用户定：每个「表达式 + 配置」算一个因子，因子库默认不分组、可按表达式或配置分组；基准只用 `catalog.BENCHMARKS` 里的主流指数，默认上证；行情数据和结果库放本地。进行中（Codex 第五轮）：调仓周期 N、平均持仓天数、持仓明细、真实数据 4 组 3 秒目标
- 2026-11-13 分组回测（`groupbt`）改走 `panelbt` 权重模式合入主干：Rust、计算期间释放 GIL、与原实现逐位一致（416 组合成 + 384 组真实对照）；单组约 9 s → 0.3 s。改了 Rust 后要 `make dev` 重建扩展，`make check` 不会自动重建
- 待用户定：报告页设计稿（`data/research/charts/mockups_v2/`，选定前不改 `tearsheet.html` 版式）；每日信号线等模拟盘接入 `tradecore`
- 下一个工作日的目标（用户 2026-11-14 定）：补全本地测试体系，见 `docs/TESTING_PLAN.md`（单元、集成、端到端、差分、属性、变异、并发、性能回归、冒烟等各类都要有，一条命令能跑）；要看的指标是 branch coverage、test runtime、mutation score、flaky rate；然后加 GitHub Actions CI（PR 和推送 main 时跑同一套检查，合并前必须通过）
- 开发中出现的每个错误、审查发现的问题和排查中找到的可测试点，都写成回归测试（注明来源，先在旧代码上失败再修）
- 2026-11-14 GitHub Actions CI 上线（`.github/workflows/ci.yml`：检查、Rust 测试、Python 测试、前端四个 job，推送 `main` 和 PR 都跑），修完 Linux 上的跨平台差异后全绿；Rust 版本钉在 `rust-toolchain.toml`。2026-11-15 四个 job 已设为 `main` 规则集的必需检查（按 job 名匹配，改 job 名要同时改规则集，否则 PR 永远等不到检查）。推送前照常跑 `ci-local`（本机跑时设 `UV_PROJECT_ENVIRONMENT` 指向临时 venv，免得卸掉主 venv 的 mlx）
- 2026-11-15 加密货币回测（用户定：扩展 panelbt；日频和小时级；币安现货、U 本位永续、季度交割、前 N 横截面）第一批完成并合入本地主干：设计 DESIGN 4.17 / 6.10、规则 `docs/markets/BINANCE.md`、用法 `docs/CRYPTO_BACKTEST.md`、数据 `docs/CRYPTO_DATA.md`。引擎逐小时推进，现货账户与合约账户各自独立；两钱包（现货腿 + 合约腿）是第二批 C4，未开始。真实数据在 `data/crypto/`（BTC、ETH 现货与永续 2020-01 至 2026-10-31；建库用 `bench/crypto_prepare.py --data data/crypto --repair-daily --accept-spot-gaps`；全量公告抓取会被 CMS 限流，已加退避和断点续抓）
- 2026-11-15 第二批加密货币合入主干：C4 两钱包、C5 推断延伸、C6 资金费与基差因子（样本外不显著）、C7 分钟线；D1 数据存放位置：冷数据 `dev`、`crypto`、`crypto_minute` 在外置盘，原位置只留 `LOCATION.json`，一律经 `ashare.paths.dataset_dir` 读取；热数据（`cn`、`live`、`paper` 等，后台定时任务会写）留内置盘。外置盘没挂时读冷数据会报 `DataLocationError`
- 2026-11-15 用户定：BTC 因子只做 BTC 择时、不扩币池；研究计划草案在 `data/mining/btc-timing/PLAN.md`（私有），待用户确认开工
- 2026-11-16 合入本地主干（各过多轮独立复核）：C8 加密货币 metrics（v4，切换时刻登记为常量 2024-03-04，数据在外置盘 `crypto_metrics`）与单币择时评估；D2 数据源规范（`ashare.data.spec`、`docs/DATA_SPEC.md`，时点读取按「引用列值与该列自身可知时刻取最大」）；D3 筹码 `cyq_perf` 原始数据集、ETF 覆盖检查与刷新保护。筹码 `chip_*` 面板字段**仍不发布**：`his_low/his_high` 不是历史极值，复权基准「未证实」，要 `cyq_chips` 分布和跨除权快照证据。主库 `data/cn/raw/cyq_perf` 已回填 2018-01-02 起 2,150 日，夜间同步会继续增量。合并后修了三处跨分支测试失败（文件锁挪到 `ashare.locks`）。均未推送
- 2026-12-06 回测引擎第二轮全面性能优化（P-026..P-032，详见 `docs/PERF_LOG.md` 与 `docs/perf_log.d/P-026..P-032`）：24 项交替 AB/BA 配对与真实 A 股（4841×5927）全部 100% 逐位一致；真实 A 股未筛回测 18.2 s → 164 ms（110.9×）、周度 3.67 s → 45.8 ms（80.1×）、月度 493 → 12.1 ms（40.6×）；`bench/benchmark.py` `lots` 1.50 ms、`batch (K=1000)` 491 → 171 ms（2.87×，后处理 517×）；`from_dense` 48.9×、`weights_batch_11g` 4.90×、`sim_state_step_4000` 2.98×、`record_trades_d100` 2.65×、`crypto_70k` 1.86×；新增 `test/test_perf_round2_regressions.py`，`make check` 全绿（35 Rust + 6,844 pytest），已合入并推送 `main`（`3b60c45`、`6656598`）
- 2026-12-06 第三轮全系统算法级优化（P-033..P-037）与 BTC 5 分钟涨跌预测研究框架（详见 `docs/PERF_LOG.md`、`docs/perf_log.d/P-033..P-037`、`docs/CRYPTO_5M_PREDICTION.md`）：29/29 交替配对场景全部提速（`panelops` 基数排序 1.11×–1.77×、瘦高时间轴并行 + 二分 MAD + 缓存自适应 Treap 提速 BTC 5m 1.32×–41.77× 与 A 股 `ts_mad(252)` 5.86×；风险模型 FWL 4.22× + 稀疏 Gram 2.10×；组合优化固定股票精确消元 1.72×–1.75×；`panelbt` 标量零拷贝 + 稀疏日平面 2.29× + 恒定内存 `run_batch_summary` 300.5 ms/K=64）；新增多周期 `minute.aggregate("5m")`、`crypto_minute_market`、`ashare.factor.prediction` 与 `ashare.data.crypto.btc5m`（登记 `crypto_btc5m` 只读指针）；新增 70 项测试，全量检查通过（35 Rust + 6,914 pytest，0 失败）
- 2026-12-07 现金流回测引擎原语（DESIGN 4.20 / 6.14）：`panelbt` 新增 `initial_cash >= 0.0`、增量目标 `delta_cash` / `delta_shares`、零前视分红再投 `reinvest_dividends`、纯 NumPy `metrics.xirr` / `cashflow_summary` 与 `markets.home_currency_ledger`（Rust 内核 + 参考实现对拍）；`ashare.data.us_etf`（未复权历史价/真实拆股/分红本地 Parquet 缓存，登记 `us_etf`）、`ashare.backtest.cashflow` 与通用 `ashare.report` 资金流 HTML / `Tearsheet.save_png()` 一键出图；原生 Rust 复验 2018–2026 纳指回撤阶梯 TQQQ（投 37.5 万 → 183.4 万，XIRR 31.8%，MaxDD -74.4%）；全量验证通过（35 Rust + 6,935 pytest + 306 web，0 失败）
- 2026-12-12 第四轮性能攻坚（P-038..P-045，含 PR #6）+ RQAlpha 外部独立对账（步骤 4）+ 模拟盘 P3 闭环全部合入 `main`：
  - **P-038 / P-039**（PR #6，`a8b4055`）：平台回测按 `(窗口, trade_at)` 复用已校验 `Market`（6.9×），`run_batch_summary` 逐日流式聚合（永续 1.26×）
  - **P-040 / P-042**（`208e780`）：`Config.record_positions` 解耦、`TradesTable` 零拷贝列式明细（29.8 万笔 398 → 68 ms，5.83×）、稀疏 `CorporateActions` + 面板 `corporate_actions.npz` 旁路（460 MB → 1.7 MB，62.8 → 3.84 ms / 旁路 0.165 ms）
  - **P-041**（`60fb8b4`）：`panelbt-core::futures_portfolio` 原生期货换月驱动 + Rayon 共享日程批量（真实 20 品种 620 合约单次 1.75–2.57 ms、11.9×–16.9×；K=32 批量 4.70 ms、228×；240 项含真实数据测试 100% 逐位一致）
  - **P-043..045**（`3352d91`）：`portopt-core` 批量滚动描述符、批量暴露、行主序增量特质矩、正交行业压缩 SVD 特质方差与因子协方差 + 并行 `ModelCache`（真实全历史 4,846d × 5,929 股无缓存 19.97 s、含落盘 24.02 s，600d 含缓存 6.96×，精度 ≤ 3e-15）
  - **外部独立体检**（`64301f2`、`docs/RECON_RQALPHA.md`）：隔离 `.cache/rqalpha-venv`（RQAlpha 6.5.1）在本地真实 5 年 A 股 6 场景精确对账（1,379/1,379 匹配、0 股/0 元差、净值差 ≤ 0.005 bps；同数据纯内存速度实测 `panelbt` 单次快 7,800×–9,300×、100 组批量快 47,000×–81,000×）
  - **研究→模拟盘闭环 P3**（`e38b8eb`、`docs/PAPER_OPS.md`）：`paperbroker-core` 接入 `tradecore` 定点费用/整手/红利税，新增 `--callable` 自定义策略、`LiveSource` 活跃监控列表剪枝、`carry_blocked` 未成交顺延与 `daily reconcile` 影子回测四项归因（三日精确对账 0.0000 未解释差额）
  - **全量验证**：`ruff`、`cargo fmt/clippy --locked`、40 Rust + **7,333 pytest**（0 失败）+ 306 web 全绿；已过 Linux `ci-local` 4/4 并推送 `origin/main`（`5610ff6`）
- 2026-12-12 第五轮全链路无损内存优化（P-046..P-049，详见 `docs/PERF_LOG.md`，100% 逐位一致、无时间回退且普遍提速 1.6×–22.5×）：
  - **P-046（`ashare.data`）**：惰性 SQLite 清单前缀扫描 + `clonefile`/WAL 快照固定，`ad.open()` 峰值 RSS `294.4 → 90.5 MB`（−69.3%）、耗时 `208.1 → 15.2 ms`（13.7×）
  - **P-047（`ashare.risk`）**：零拷贝 mmap `PanelView` + `_CastView` + `int8/int16` 行业表 + 分块 `adjusted_returns`，600d 风险模型峰值 RSS `3,212.6 → 697.4 MB`（−78.3%，初始化 −91.9% / 22.5×）
  - **P-048（`ashare.platform` / `report`）**：零拷贝滞后 IC、256 行分块 Rust `ts_ffill`、窗口稀疏公司行为、向量化 `TradesTable` 与活跃列 `mark`/归因；4 变体研究峰值 `2,481.9 → 1,875.9 MB`（−24.4%，1.61×），`tearsheet_extras` `1,261.5 → 766.3 MB`（−39.3%，2.43×）
  - **P-049（`panelbt`）**：批量未写日平面零字节标量广播（K=1000 缓冲 `930.8 → 377.7 MB` −59.4%）、`run_batch_summary` 单序列 `SummaryClose`（500k×1 K=32 增量峰值 19.8 MB）、可选 CSR `Config.record_positions="sparse"`（`SparsePositions` + v3 归档，接入 `report`/`platform`，19 年全市场持仓 `219.2 → 3.86 MB` −98.2% 且回测提速 2.76×）；已合入远程 PR #7 并通过 Linux `ci-local` 4/4（743 s）推送 `origin/main`（`98a8434`）
- 2026-12-12 三路能力拓展（`gpt-6.3-astra` 三 worktree 并行 + 独立审计合入 `main`）：
  - **券商/行情/钩子插件化（`ashare.broker` + `ashare.paper`，`docs/BROKER_PLUGINS.md`）**：9 态订单状态机、`entry_points` 四组严格发现（内置 `paper`/`tushare_rt`/`replay`/`minute`/`audit_log`）、前置 7 项风控 `RiskGuard`（实盘默认 `dry_run=True` + 崩溃幂等 + 人工全撤/暂停）、`python -m ashare.paper plugins list` 与外部券商插件 `daily reconcile` 影子对账（`unexplained_diff=0.0`），202/202 全绿
  - **组合路径规则与轻量事件策略（`panelbt`，`SPEC.md`）**：Rust 单态零开销 `PortfolioRules`（回撤阶梯/滞回/组合止损冷却/滚动与 EWMA 目标波动率，贯穿 `run`/`run_batch`/`run_batch_summary`/`Simulator` `PBTSTEP5` 并与纯 Python 参考逐位对拍）+ 稀疏 $O(H)$ 事件接口 `Strategy`/`Context`/`run_strategy`/`StrategyRunner`（500d×2000 股 34.9 ms、严格因果不前视），41 Rust + 398 Python 全绿
  - **可转债全生命周期回测（`cb_rules` + `ashare.backtest.cb`，`docs/CB_BACKTEST.md`）**：票息现金流与利息税（防到期重计）、回售 `PutEvent`、转股期掩码、三模式（`exit`/`redemption`/`convert` 经济转股 Decimal 折股 + T+1 卖股含两代印花税）、`cb_stock_market` 联合面板、`double_low_weights` 与 `discount_arb_backtest`（真实 2020–2024 1,212 日独立对账误差 `< 1e-6` 元），45/45 全绿；已过 Linux `ci-local` 4/4 并推送 `origin/main`（`a272ed9`）
- 2026-12-12 CI 根因修复与 PR 清理合入：
  - 修复 GitHub Linux x86 AVX-512 `test_rolling_batch_checkpoint_bits` 1-ULP 失败（`portopt._rolling` / `ashare.risk.{rolling,fundamental}` 统一正步长 C 连续 `np.log1p` 入口 + 确定性回归测试）
  - 合入 PR #9（`P-050..P-052`：平台/模拟盘共用稀疏选股 `top_equal_targets` 日度选股 −91.5%、简版报告按需估值 `_sample_marks` −70.1%、稠密错位 `Targets.from_dense(first_day=...)` −54.1%，全线逐字节一致）
  - 合入 PR #8（`P-053..P-054`：`Result.to_npz(..., compact=True)` v4 只读零广播归档 + `panelbt-core` 复用当前 Rayon 池与 4 槽 LRU 显式池缓存）
  - 审查修复并合入 PR #5（`docs/notebooks/single_factor_check.ipynb` + `ashare_single_factor.py` + `test/test_single_factor_notebook.py`），关闭已被替代的 PR #4（PR #3 暂不动）
  - 合入 PR #10（`d73a290`，`P-055..P-057`：`paperbroker` 故障锁死防丢账、`panelbt` NPZ 原子落盘、平台调度防假死与持仓 503、并发预算与任务数组即时释放、`panelops`/`portopt` 空闲线程池回收、`Manifest` SQLite 连接与 WAL 泄漏修复），GitHub Actions 4/4 全绿
  - 新增阿里云 OSS 共享行情同步模块 `ashare.data.oss_sync` 与 `docs/OSS_SYNC.md`（基于 `ossutil` v2，白名单隔离私有数据、版本化面板原子发布、`sqlite3.backup()` 无 WAL 清单快照与 RAM 单桶策略模板），待用户确认是否推送及执行首次全量面板上传
- 2026-12-19 收口 8,987 字段体系 + Agent CLI 报告化 + Web 轻量报告查看器收敛：
  - **数据与 OSS**：将 `.worktrees/pit-moneyflow` 的 8,987 个 A 股扩展字段（`ashare.stock_fields/2`）与主干 `src/ashare/data/pit/`（`FinancialDB`）无损合流（`pit/matrix.py` + 双 API 重导出）；新增 `cn-fields` 按分组/年份增量拉取（`--fields-groups`、`--fields-years`）与基础面板 `cn-panel` 日度前向兼容解耦（新增日期/新股自然补 `NaN`、复合缓存版本防撞车）。
  - **Sweep GPU 与扩展字段**：修复 `OrderKeys.apply()` 未解包 `keep_where` 导致 `--gpu-full` 在屏蔽比率表达式（如 `rank(keep_where(mf_reconciled, mf_net_main_amount / amount))`）上回退 float32 排序的精度问题，缺组时 CLI 返回退出码 2 与精确拉取命令。
  - **Agent-first 上下文预算与统一报告中心**：新增全局 `--max-bytes` / `ASHARE_CLI_MAX_BYTES`（超限时完整 JSON 原子落盘 `cli_outputs/`、stdout 返回摘要与路径）、`data fields --limit/--offset/--output`、`data search --limit`；新建 `ashare.report.hub` 与 `ashare report factor / compare / list` 及 `report html --register`（产出离线交互 HTML + 高清 PNG，stdout 仅返回 `< 2 KB` 核心指标与告警）。
  - **Web 报告查看器收敛**：新增 `/api/reports`（列表/筛选/HTML/PNG/删除 + 路径安全），顶栏收敛为 `报告 / 因子库 / 数据 / 模拟盘`（默认首页 `#/reports`，保留 `#/research` 与 `#/backtest` 兼容直达），完成 1280/768/390/320 多宽度实测验收。
  - **多因子组合优化 + 跨轮正交记忆 + 扩展字段 mmap 缓存**：新增 `ashare.portfolio.pipeline` 与 `ashare portfolio combine / optimize`（样本内严格因果去重加权 `equal`/`icir`/`sharpe`/`min_corr`、接入 `ashare.risk` 与 Rust 凸优化器、自动运行 `panelbt` 真实 A 股成本回测并登记 Tearsheet 到报告中心）；`alpha sweep` 新增 `--max-library-corr`（CPU/`--gpu`/`--gpu-full` 通用）与自动写入探索记忆台账 `ashare memory status / log / note`（累计试验数与 Bonferroni t 门槛）；`ashare.data.field_cache.FieldMmapCache` 为下载版财报/资金流/个股扩展字段提供版本化只读 `.npy` mmap 缓存（带防篡改校验与 `ASHARE_FIELD_CACHE_MB` 磁盘预算淘汰）。
  - **深度学习因子融合与统一 Alpha 契约**：`ashare.ml.nn` 新增内置 `mlp`（截面残差 MLP）、`cs_attn`（ISAB 线性复杂度截面注意力）与 `gru`（消费 `FeatureStore.sequence_window` / `Batch.sequence` 严格因果 `(B, L, F)` 滑窗的掩码 GRU），支持 `ic`/`rank_ic`/`mse` 损失与 `mlx`/`torch`/`numpy` 三后端及跨后端 `.npz` 权重；`ashare.ml.blend` 新增严格因果滚动元集成 `blend_predictions`（`equal`/`rank_mean`/`rank_icir`）与统一 Alpha 面板 `.npz` 契约（`WalkResult.save_alpha`）；CLI 新增 `ashare ml fuse` 并通过 `ashare portfolio optimize --signal <NPZ>` 贯通多模型深度融合 → 风险约束组合优化 → `panelbt` 真实成本回测 → Web 报告中心。
- 机器资源：派 Codex 一律 `nice -n 15 taskpolicy -b`，优先 `gpt-6.3-astra`（复杂任务不再用 `gpt-6.2-astra`），全量测试同一时间只跑一组；卡顿时跑 `~/.local/bin/calm-agents`
- 下一步：WorldQuant BRAIN 顾问本地灵感工坊（BRAIN 指标卡 + 本地撞车去重 + Tushare PIT 财报/研报预测/资金流补厚）、P4 模拟盘常驻与实盘时段联调
