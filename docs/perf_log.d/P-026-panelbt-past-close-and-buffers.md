# P-026 `past_close` 惰性缓存、`affordable` 步进修补与主循环去重合并

- 提交：合入 `main`（基于 `c1fc005`）。
- 手段：算法与内存布局。
  1. `Market.first_close` 在 `prepare_market` 中一并计算，通过 `actions` 三元组传入内核；`Core` 新增按列惰性缓存（`past_day`、`past_val`），并在 `p.is_finite()` 且无需回溯时直接跳过 `past_close`，根治 IPO 晚上市 / 长期停牌在 `Core::trade` 中退化为 $O(T^2 N)$ 的问题。
  2. 新增 `step_down_quantity`，保证 `affordable` 与 `rules::limit_orders` 扣减循环每次严格递减，消除极小步长（如 `q = 1e8, step = 1e-8`）触发 IEEE-754 ULP 死循环的隐患。
  3. `Core::trade` 与 `crypto::trade` 改用线性双路有序归并 `merge_commands<FUT>` 取代 `weights[N]` 写入 + `sort` + `dedup`；`forced` 调仓改用二分查找；`State` 新增 `held_dirty` 标志；`run_impl` 跳过未使用的 `weights`/`forced_quantities`/`static_flow` 分配；`validate::action_index` 新增纯退市 $O(N + T)$ 快路径。

## 独立配对计时（相对 `c1fc005`，同机交替 AB/BA）

| 场景（4000 × 5500，除非另注） | 之前 | 之后（本步独立） | 最终全量配对 | 倍数 | 逐位一致 |
|---|---:|---:|---:|---:|---|
| `ipo_past_close`（阶梯 IPO 合成行情） | 237.80 ms | 3.11 ms | 2.78 ms | **83.9×** | OK |
| 真实 A 股（4841 × 5927）低频月度 100 股 | 493.44 ms | — | 12.14 ms | **40.6×** | OK |
| 真实 A 股（4841 × 5927）高频周度 500 股 | 3669.56 ms | — | 45.80 ms | **80.1×** | OK |
| 真实 A 股（4841 × 5927）全市场未筛等权 | 18195.68 ms | — | 164.08 ms | **110.9×** | OK |
| `lots_m100` | 2.04 ms | 1.78 ms | 1.80 ms | 1.24× | OK |
| `lots_m1000` | 10.51 ms | 7.72 ms | 7.08 ms | 1.42× | OK |
| `lots_d100` | 21.88 ms | 17.36 ms | 13.97 ms | 1.50× | OK |

- 一致性：与 `c1fc005` 全字段 SHA-256 逐位一致（含 `+0.0`/`-0.0`）；`_prepare` 保持 9 元组契约（`test/test_extended.py:66`）。
- 回归测试：`test_p026_affordable_fine_step_converges_without_ulp_stall`、`test_p026_staggered_ipo_past_close_matches_step_simulator`（`test/test_perf_round2_regressions.py`）。
