# P-028 报价复用、二分收敛、加密货币静默小时融合、稀疏 `wallets.close` 与指令缓存瘦身

- 提交：合入 `main`（基于 `c1fc005`）。
- 手段：内核热循环与代码体积优化。
  1. `Core.orders` / `Core.future_orders` 缓存 `Quote`（`Vec<(usize, f64, Quote)>`），新增 `fill_quote`、`projected_with_quote`、`project_any_quote` 与 `futures::project_with_quote`，每笔成交的 `quote()` 重复计算从 4–6 次降至 1 次。
  2. 去除巨型泛型函数 `Core::open` 与 `Core::trade` 上的 `#[inline(always)]`，降低 I-cache 压力（`_core.abi3.so` `__text` 在加入全部新功能后仍从 1,308,828 B 降至 1,274,768 B，净减 34 KiB；本步单独缩减 137 KiB）。
  3. 加密货币路径 `crypto.rs`：合并开盘估值检查（`open_snapshot`），静默小时跳过 `tidy` 与冗余 `value`/`exceeded` 调用，融合盘中 `exceeded(1)` 与 `slope`；`wallets::Ledger::close` 改为仅遍历 `&book.held`（$O(H)$ 取代 $O(N)$）。
  4. 单笔二分搜索增加 `mid == lo || mid == hi` 与整手离散收敛早停；全篮子二分 `open_basket` 在 `impact` 为空时预计算 L1 常驻 `SpotPrep` 数组，避免 53 次迭代内反复随机访存面板。
  5. 放弃的做法：尝试在 `open_basket` 中按「所有订单在 `lo`/`hi` 处整手数相等」早停，由介值定理在 `feasible(lo) == true && feasible(hi) == false` 时至少一单差 1 手，无法早停，已撤回并改用 `SpotPrep`。

## 独立配对计时（相对 `c1fc005`，交替 AB/BA）

| 场景 | 之前 | 之后（最终全量配对） | 倍数 | 逐位一致 |
|---|---:|---:|---:|---|
| `crypto_70k`（70000×100 加密货币小时线） | 177.03 ms | 95.19 ms | **1.86×** | OK |
| `long_short_scaled`（融资融券篮子缩放二分） | 12.89 ms | 6.43 ms | **2.01×** | OK |
| `long_short` | 4.35 ms | 3.20 ms | **1.36×** | OK |
| `lots_d100` | 20.99 ms | 13.97 ms | **1.50×** | OK |
| `lots_m1000` | 10.05 ms | 7.08 ms | **1.42×** | OK |
| `frac_m100` | 2.08 ms | 1.59 ms | **1.31×** | OK |
| `lots_m100` | 2.24 ms | 1.80 ms | **1.24×** | OK |
| `rules_sl_ts_mh` | 7.12 ms | 6.10 ms | **1.17×** | OK |

- 复核修正：本步期间 `test_crypto.py::test_independent_reference_branch_corpus` 捕获两处细微计数/开盘强平后估值差异（空订单时 `futures_margin_scaled` 计数与强平清仓后的 `open_v`），修复后 174 项加密/参考对照全通过。
