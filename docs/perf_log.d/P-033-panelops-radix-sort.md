# P-033 `panelops-core` 截面稳定 LSD 基数排序替代比较排序

- 提交：合入 `main`（基于 `6656598`）。
- 手段：算法（$O(N \log N)$ → 稳定 $O(N)$ 线性基数排序）。
  - `crates/panelops-core/src/lib.rs`：新增 `radix_sort_pairs<T: Copy>`，按 IEEE-754 保序双射 `order_key(f64) -> u64`（负数按位取反、正数翻转符号位，与 `f64::total_cmp` 严格一致）做稳定 LSD 基数排序：`n < 128` 保留 `sort_by_key`；`128 <= n < 1024` 用 8 趟 8-bit 桶；`n >= 1024` 用 6 趟 11+11+11+11+10+10-bit 桶；单次预扫统计全部直方图并自动跳过全同位段（constant-digit skip），保持并列项原始列号相对顺序完全不变。
  - `crates/panelops-core/src/lib.rs`、`numpy_exact.rs`、`evaluation.rs`：将该基数排序接入 `rank_in_place`、`CrossScratch`、`grouped`、`RowOps::groups`（同步加速 `panelbt.run_group_weights` 阶段 0）、`order`、`labels`、`autocorr`、`turnover`、`return_order`、`rank_ic_ordered`，并在线程内复用双缓冲 `scratch`。

## 独立配对计时（相对 `6656598`，3 轮交替 AB/BA 中位）

| 场景 | 之前 | 之后 | 倍数 | 逐位一致 |
|---|---:|---:|---:|---|
| `turnover_1000x5000` | 7.37 ms | 4.16 ms | **1.77×** | BIT-EXACT |
| `group_returns_4000x5000` | 26.53 ms | 18.74 ms | **1.42×** | BIT-EXACT |
| `autocorr_rank_1000x5000` | 10.33 ms | 7.70 ms | **1.34×** | BIT-EXACT |
| `rank_ic_4000x5000` | 39.22 ms | 34.12 ms | **1.15×** | BIT-EXACT |
| `cs_rank_4000x5000` | 20.44 ms | 18.47 ms | **1.11×** | BIT-EXACT |

- 一致性：全量 `test/panelops/` 与新增 `test/panelops/test_round3_optimizations.py`（覆盖 `-0.0/+0.0`、极值、次正规数、大量并列、NaN 分离、三档长度阈值）与基线 100% 逐位一致。
