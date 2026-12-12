# P-040 `panelbt` 持仓记录解耦与零拷贝列式 `TradesTable`

- 提交：`208e780`（合入 `6e37e32`，基于 `5d11cfb`）。
- 手段：消除 Python 逐笔对象装箱与强制持仓矩阵分配。
  - **持仓记录独立开关**：`Config.record_positions: bool | None = None`（默认 `None` 跟随 `record_trades` 保持向后兼容），在 `panelbt-core` 新增 `flags[9]`，全路径（`run`、`run_batch`、`Stepper`、现货/期货/加密与 Python 参考实现）独立控制 `positions` 与 `trades`；仅记录成交时（`record_trades=True, record_positions=False`）完全不分配 `T×N` 持仓矩阵（4,000×5,500 省 176 MB，真实 4,846×5,929 省 230 MB）。
  - **零拷贝列式 `TradesTable`**：Rust 侧 `trade_columns` 一次将成交记录转置为 10 个只读 1D NumPy 数组（`day`/`col` `int64`、7 列 `float64`、`reason` `uint8`）零拷贝交回 Python，`TradesTable(Sequence[Trade])` 按需惰性装箱单笔 `Trade`、切片零拷贝共享内存，`Result.to_npz` v2 直接写 `trades__*` 列数组并兼容读取 v1 JSON。
  - **挖掘摘要守恒**：`ashare.factor.mining.search._obj_digest` 省略 `record_positions is None`，冻结摘要 `mining_cpu_digest.json` 逐位不变。

## 配对实测（Apple M5 Pro，相对 `5d11cfb`）

| 场景 | 之前（`5d11cfb`） | 之后（`trades+pos`） | 之后（`trades_only`，0 持仓内存） | 倍数 | 一致性 |
|---|---:|---:|---:|---:|---|
| 合成 4,000×5,500 日频 H=100（298,168 笔，交替配对中位） | 398.31 ms | 81.25 ms | **68.33 ms** | **4.90× / 5.83×** | 逐位一致 |
| 真实 A 股 4,846×5,929 日频 H=100（539,070 笔，空闲机中位） | —（旧版约 360+ ms） | 61.47 ms | **42.28 ms**（相对无记录 28.71 ms 仅 +13.6 ms = **25 ns/笔**） | — | 逐位一致 |

- 回归守卫：`test/test_round4_trades_actions.py` 覆盖现货/两融/期货/规则/加密五类账户 6 种 `(record_trades, record_positions)` 组合、Rust vs Python 参考实现、`run_batch`、`Stepper` 快照、v1/v2 归档与冻结挖掘摘要。
