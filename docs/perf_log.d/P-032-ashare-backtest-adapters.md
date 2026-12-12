# P-032 `ashare.backtest` 适配层减拷贝（`TwoWallet` 静默小时免深拷贝）

- 提交：合入 `main`（基于 `c1fc005`）。
- 手段：消除不必要的状态深拷贝。
  - `src/ashare/backtest/crypto_wallets.py`：`TwoWallet.step` 原先每小时无条件调用 `_frozen(self._s.state)` 与 `_frozen(self._u.state)`（每步执行 2 次 `dataclasses.fields` 反射 + 16 个数组 `.copy()`），即使在日频策略 23/24 的非调仓小时且使用内置 `MarginBand`（不保存状态对象、无外部用户回调）时亦然。
  - 改为仅当当前小时会调用外部回调（`scheduled and target is None and callable(self.targets)` 或 `self.transfer` 非内置 `MarginBand` 精确类型）时执行完整 `_frozen`；否则直接读取只读状态，仅在需要跨 `self._s.step` 对比 `follow_spot` 持仓或下架兜底估值时复制对应的 `s.shares`/`s.last`（1–2 个小数组）。外部读取 `tw.state` 仍无条件返回冻结副本。
  - 注：`ashare.backtest.market.market_inputs` 的 `np.nan_to_num → np.where` 变更已同 P-029 一并记录（真实面板 55.70 → 38.68 ms，1.44×）。

## 独立配对计时（相对 `c1fc005`）

| 场景 | 之前 | 之后 | 倍数 | 逐位一致 |
|---|---:|---:|---:|---|
| `TwoWallet` 4800 小时（2 币，`MarginBand`，`follow_spot`，日频 `trade_hour=0`） | 229.64 ms | 167.34 ms | **1.37×** | OK |

- 一致性：联合 P-031 的 `Simulator.state_info`/`step` 提速，净值、权益、残余暴露与全部 `test_crypto_wallets*.py`（含回调冻结隔离与半行失败失效测试）逐位通过。
