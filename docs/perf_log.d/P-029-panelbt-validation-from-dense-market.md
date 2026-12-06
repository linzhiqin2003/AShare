# P-029 输入校验单遍并行融合、`Targets.from_dense` 进内核与 `market_inputs` 提速

- 提交：合入 `main`（基于 `c1fc005`）。
- 手段：单遍扫描融合与并行化。
  1. `validate.rs` 将 `close` 校验与 `first_close` 融合为 `scan_close`，`delist` 校验与 `first_delist` 融合为带全零行快路径的 `scan_delist`，`split`/`cash_div` 校验与公司行为 CSR 构建融合为单遍并行 `action_index_checked`（并保留原有字段报错优先级 `exec_price → close → can_buy → can_sell → volume → split → cash_div → delist → can_short`）；并行块按核数粗化以消除每块分配小向量的开销。
  2. `Market.__post_init__` 的 OHLC 校验下沉为单遍并行 `_core.validate_ohlc`（保留 `open → high → low → low <= open <= high` 优先级）。
  3. `crypto::validate` 按 Rayon 行块并行化并释放 GIL（`py.detach`），消除 `% n` 除法同时保持最小错误索引的确定性报错。
  4. `Targets.from_dense` 下沉为单遍并行 `_core.from_dense`，直接产出有序只读 CSR 与 `has_negative`/`max_row_sum`，跳过重复的 `_core.check_plan`。
  5. `ashare.backtest.market.market_inputs` 将 `np.nan_to_num(cash_dividend)` 改为 `np.where(np.isnan(cash_div), 0.0, cash_div)`，既提速 1.44× 又保留 `inf` 给 `Market(validate=True)` 拒绝。

## 独立配对计时（相对 `c1fc005`，交替 AB/BA）

| 场景 | 之前 | 之后 | 倍数 | 逐位一致 |
|---|---:|---:|---:|---|
| `from_dense`（4000×5500 稠密转稀疏） | 48.62 ms | 0.995 ms | **48.9×** | OK |
| `market_crypto_val`（70000×100 加密行情校验） | 62.68 ms | 8.29 ms | **7.57×** | OK |
| `market_val_ohlc`（4000×5500 含 OHLC 校验） | 52.41 ms | 15.31 ms | **3.42×** | OK |
| `market_val_8`（4000×5500 8 面板校验） | 17.35 ms | 9.37 ms | **1.85×** | OK |
| 真实 A 股（4841×5927）`market_inputs` | 55.70 ms | 38.68 ms | **1.44×** | OK |
| 真实 A 股（4841×5927）`Market(validate=True)` | 22.07 ms | 13.96 ms | **1.58×** | OK |

- 一致性：所有合法输入输出逐位一致；所有错误提示顺序与文案不变（坏输入 `cash_dividend = inf` 现能被正确拒绝而非被 `nan_to_num` 静默截断）。
- 回归测试：`validate::tests::fused_scans_ohlc_and_from_dense_regressions`、`test_p029_validation_error_precedence_and_from_dense_and_market_inputs`。
