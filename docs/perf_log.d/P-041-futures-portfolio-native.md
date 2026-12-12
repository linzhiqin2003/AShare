# P-041 期货组合原生 Rust 换月驱动（`FuturesBook.simulate_products`）

- 提交：`60fb8b4`（合入 `b5a1c0f`，基于 `6e37e32`）。
- 手段：消除 `ashare.backtest.futures_step` 逐日 Python/FFI 往返，把品种换月状态机下沉至 `panelbt-core`。
  - **Rust 原生驱动**：新增 `crates/panelbt-core/src/futures_portfolio.rs`（`#![forbid(unsafe_code)]`，完全市场无关），在 Rust 内直接驱动 `Stepper` 推进全部交易日，释放 GIL，复用单计划工作区避免静默日堆分配。
  - **免探针强平+到期判定**：Python 原实现在「追保强平且当日存在合约到期」时需序列化快照并重启探针 `Simulator` 跑完余下样本；Rust 驱动直接在 `stepper.step` 前后读取 `stepper.core.out.expiries` 增量，零额外拷贝实现逐位等价。
  - **共享日程批量并行**：`PreparedSchedule` 一次预计算 `first`/`owner`/`changed`/`ending_indptr`/`ending_cols`，`FuturesBook.simulate_products_batch` 与 `FuturesPortfolio.run_batch` 经 Rayon 共享日程多线程执行并按输入顺序返回确定性结果。
  - **参考保留**：原 Python 实现保留为 `futures_step.simulate_reference` 供 `trace` 跟踪与逐位对拍。

## 配对实测（真实 `data/cn/futures_panel`，20 品种 × 620 合约，2020-01-02..2025-12-31，1,455 日）

| 场景（空闲机 M5 Pro 暖中位） | Python `simulate_reference` | 原生 Rust `pf.run` / `run_batch` | 加速倍数 | 一致性 |
|---|---:|---:|---:|---|
| 月度名义权重（`notional`） | 27.77 ms | **1.85 ms** | **15.03×** | 100% 逐位一致 |
| 月度保证金权重（`margin`） | 30.86 ms | **1.83 ms** | **16.85×** | 100% 逐位一致 |
| 月度手数（`lots`） | 20.80 ms | **1.75 ms** | **11.86×** | 100% 逐位一致 |
| 日频名义权重（`daily notional`） | 31.92 ms | **2.57 ms** | **12.42×** | 100% 逐位一致 |
| 批量 K=32（4 线程 vs 4 线程） | 1,069.6 ms | **8.09 ms** | **132.2×** | 100% 逐位一致 |
| 批量 K=32（4 线程参考 vs 自动多线程） | 1,069.6 ms | **4.70 ms**（0.147 ms/策） | **227.7×** | 100% 逐位一致 |
| 扩展 2,500 日 × 1,030 合约日频名义（忙机配对） | 139.38 ms | **11.55 ms** | **12.07×** | 100% 逐位一致 |

- 回归守卫：新增 Rust 单测与 `test/backtest/test_round4_futures_native.py`（240 项测试，含全部既有确定性换月/强平场景、200 组随机压力测试、混合现货规则、`threads=1/4/0` 一致性与真实 20 品种三口径全字段逐位对拍）。
