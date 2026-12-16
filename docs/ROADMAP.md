# 路线图

截至 2026-12-16。本文区分主干已有功能、尚需核验的部分和暂缓事项。实现细节见[设计](DESIGN.md)，版本变化见[更新日志](../CHANGELOG.md)。

## 主干已有功能

| 研究环节 | 已有能力 | 文档 |
|---|---|---|
| 本地工作台 | 命令行、浏览器研究台、因子库、策略回测与任务队列。样本内筛选和冻结验证分开执行 | [CLI](CLI.md) · [平台](PLATFORM.md) |
| 数据 | A 股时点面板、公司行为对账、数据包校验、冷数据指针与可选行情同步 | [数据层](DATA_NOTES.md) · [数据规范](DATA_SPEC.md) · [存储位置](DATA_LOCATIONS.md) · [OSS](OSS_SYNC.md) |
| 公开因子 | 注册 Alpha158、Alpha101 与国泰君安 191，分别提供 158、101 和 186 条可用公式，附独立参考实现与核对记录 | [约定与排除项](factors/CONVENTIONS.md) · [核对 Notebook](notebooks/single_factor_check.ipynb) |
| 因子检验与挖掘 | 分组多空与连续权重、枚举、随机、进化、LLM 研究循环、试验台账和多重检验。模板筛选与表达式搜索均可选 GPU 初筛，最终指标由 CPU 复核 | [分组回测](GROUP_BACKTEST.md) · [挖掘](MINING_NOTES.md) · [LLM](LLM_MINING.md) · [GPU](GPU_MINING.md) |
| 建模与组合 | 滚动训练、风险模型、锥规划组合优化、风险平价和目标波动率 | [机器学习](ML_NOTES.md) · [风险](RISK_NOTES.md) · [资产配置](ALLOCATION_NOTES.md) |
| 回测与分析 | 逐步模拟、事件驱动策略、路径规则、批量回测、交易成本、归因与容量。支持 HTML、PNG、JSON 和终端报告 | [引擎规范](../packages/panelbt/SPEC.md) · [事件研究](EVENTS_NOTES.md) · [归因](ANALYSIS_NOTES.md) · [报告](REPORT_NOTES.md) |
| 多市场 | 港美股档案与数据、基金与可转债、境内期货、境外期货适配器、币安现货与 U 本位永续。加密资产支持日、小时及分钟级研究 | [港美股](HKUS_DATA.md) · [可转债](CB_BACKTEST.md) · [期货](FUTURES_BACKTEST.md) · [加密资产](CRYPTO_BACKTEST.md) · [分钟线](CRYPTO_MINUTE.md) |
| 模拟交易 | 日常信号、模拟委托与结算、未成交顺延、影子回测对账以及券商、行情、钩子插件 | [每日运行](PAPER_OPS.md) · [插件](BROKER_PLUGINS.md) |
| 验证 | Python 与 Rust 测试、前端检查、GitHub Actions、跨引擎逐笔核对及性能基准 | [测试](TESTING.md) · [RQAlpha 对账](RECON_RQALPHA.md) · [性能记录](PERF_LOG.md) |

## 待核验与后续工作

- **模拟盘 P4**。多交易日常驻运行，覆盖跨日重启、断线恢复和实盘时段录制回放。内置券商只做模拟交易。miniQMT 桥接与真实券商账户联调仍是单独的工作，见[设计第 8、9 节](DESIGN.md)。
- **筹码字段**。已有 `cyq_perf` 原始数据，成本分位数的价格基准仍需跨除权快照等证据。`chip_*` 字段尚未在正式面板发布，见[筹码数据核验](D3_NOTES.md)。
- **境外期货**。Databento 和 Bloomberg 适配器的真实账号验证仍待完成，见[数据来源与限制](FOREIGN_FUTURES.md)。

## 已确认的数据权限（2026-11-13 实测）

当前 Tushare 账号可取：境内全部交易所的期货合约表、日线、主力映射、每日结算参数、分钟线（原油 SC 自 2018-03 上市起都有）；港股日线与美股日线（2010 年起可取）；基金日线；可转债日线；外汇日线。境外期货（WTI、布伦特）需另接外部来源，回测引擎本身只吃数组、不依赖数据来源。

## 暂缓事项和边界

- A 股日频平台当前按次日开盘或收盘成交。盘中固定时点回测需要对应时刻的价格和交易权限数据。加密资产分钟线的支持不代表已有 A 股全市场分钟面板。
- 不做逐笔盘口撮合、挂单排队或高频交易。外部数据中可以读取更细粒度的记录，回测可用的执行模型以各市场接口为准。
- 回测包沿用 `panelbt` 名称。研究工具通过 Python、统一命令行与本地平台提供，暂不另建 MCP 服务。

早期分批开发清单见[原始路线图](https://github.com/linzhiqin2003/AShare/blob/85bc6bb014562b9c9147495e4d27cf5fbfe83ec7/docs/ROADMAP.md)。
