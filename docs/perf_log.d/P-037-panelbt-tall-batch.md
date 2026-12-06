# P-037 `panelbt` 瘦高高频面板优化与恒定内存 `run_batch_summary`

- 提交：合入 `main`（基于 `6656598`）。
- 手段：内存访问与架构优化（专为 BTC 5 分钟 `T ≈ 700,000 × N = 1..5` 研究扫清瓶颈）。
  - **标量时间参数零拷贝**：`packages/panelbt/python/panelbt/api.py` 与 `crates/panelbt-core/src/lib.rs` 让 `T > 64` 时的 14 项标量费率/利率/保证金参数保持长度 1（`Settings::v` 支持 `len == 1 || len == t`），单次调用省去 `14 × 700,000 × 8 B = 78.4 MB` 堆分配与拷贝，并保持 `Simulator::header` 快照哈希逐字节不变。
  - **日序列输出位图 `Output.written_daily: u64`**：`set_daily`/`add_daily` 跳过 `+0.0` 写入，仅记录真实触碰过的输出平面；未触碰的约 22/33 个平面保持 OS 零页（零物理内存占用与零缺页异常），`Core::reset` 与 `run_batch_packed` 仅清零和拷贝被触碰过的平面。
  - **热路径微调**：`Core::open` 零现金流快路径、`futures::Book::settle` 零资金费率跳过、`crypto::trade` 静默 bar 与收盘保证金快路径。
  - **恒定内存批量摘要引擎 `bt.run_batch_summary`**：在 `panelbt-core` 与 Python 绑定层新增 `run_batch_summary -> SummaryBatchResult`，在线程本地 `RunScratch` 跑完后直接归约单策略标量摘要（终值净值/权益/现金、最大回撤、收益均值与标准差、总换手/手续费/滑点/资金费/清算费/穿仓缺口与全部覆盖率计数），彻底消除 `(K, T)` 巨型日张量分配。

## 独立配对计时（相对 `6656598`，3 轮交替 AB/BA 中位，T=700,000 × N=1）

| 场景 | 之前 | 之后 | 倍数 | 逐位一致 |
|---|---:|---:|---:|---|
| `btc5m_bt_batch_K64_1h`（K=64 全张量批量） | 1161.75 ms | 507.65 ms | **2.29×** | BIT-EXACT |
| `btc5m_bt_batch_K64_5m`（K=64 全张量批量） | 1155.21 ms | 663.88 ms | **1.74×** | BIT-EXACT |
| `btc5m_bt_run_spot_5m`（单次现货 5m） | 20.80 ms | 16.14 ms | **1.29×** | BIT-EXACT |
| `btc5m_bt_run_usdm_1h`（单次永续 1h 调仓） | 25.85 ms | 20.62 ms | **1.25×** | BIT-EXACT |
| `btc5m_bt_run_usdm_5m`（单次永续 5m 调仓） | 46.83 ms | 39.63 ms | **1.18×** | BIT-EXACT |
| `bt.run_batch_summary` K=64（新增恒定内存摘要） | 1155.21 ms（旧批量） | **300.5 ms**（4.70 ms/策） | **3.84×** | 与 `bt.run` 一致 |
| `bt.run_batch_summary` K=256（新增恒定内存摘要） | OOM 风险（>45 GB 全张量） | **1103.7 ms**（4.31 ms/策） | — | 与 `bt.run` 一致 |

- 一致性：现有接口 100% 逐位一致；新增 `test/test_perf_round3_panelbt.py` 验证稀疏平面、标量/数组跨快照恢复、`run_batch_summary` 在现货、两融做空、期货、U 本位永续（含强平与资金费）和退出规则下与单次 `bt.run` 精确吻合。
