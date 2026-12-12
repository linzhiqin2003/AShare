# P-042 稀疏 `CorporateActions` 与面板旁路索引 `corporate_actions.npz`

- 提交：`208e780`（合入 `6e37e32`，基于 `5d11cfb`）。
- 手段：消除全市场 A 股 `split`/`cash_dividend` 460 MB 稠密 `np.where` 拷贝与重复全矩阵扫描。
  - **稀疏公司行为原语**：新增 `panelbt.CorporateActions(days, cols, split, cash_div, shape)` 与 Rust 并行 `extract_actions` / `action_index`；`Market(..., actions=...)` 直接构建按日稀疏索引，不再分配稠密 `T×N` 拆股/分红副本，`Market.split`/`Market.cash_div` 保留惰性只读兼容视图（正常回测、批量回测与跨稠密/稀疏旧版 `PBTSTEP2/3/4` 快照恢复均不物化稠密矩阵）。
  - **面板旁路持久化**：`ashare.data.panel.build`（全量与增量构建）同步原子生成 `corporate_actions.npz`（4,846×5,929 面板仅 51,557 条事件、约 1.7 MB）；`ashare.data.reader.Data`/`Panel` 按日期区间与任意证券子集/重排惰性切片重映射；`market_from_panel` 在旁路存在时不加载 `split.npy`/`cash_dividend.npy`，旧版面板自动回退 `CorporateActions.from_dense`。

## 配对实测（真实 `data/cn`，4,846 日 × 5,929 股，51,557 条非中性事件，空闲机 M5 Pro）

| 场景 | 之前（稠密 `np.where` / 460 MB） | 稀疏提取（`from_dense` / 1.7 MB） | 稀疏旁路（`corporate_actions.npz`） | 加速倍数 | 一致性 |
|---|---:|---:|---:|---:|---|
| 公司行为转换（纯算力，暖中位） | 62.76 ms（460 MB） | **3.84 ms**（1.7 MB） | **0.165 ms**（包装） | **16.33× / 380×** | 100% 逐位一致 |
| `bt.Market` 完整构建（含校验） | 44.61 ms | **14.83 ms** | **11.48 ms** | **3.01× / 3.89×** | 100% 逐位一致 |

- 回归守卫：`test/test_round4_trades_actions.py` 覆盖稠密 vs 稀疏回测/DRIP/退出规则/批量/跨格式快照恢复、非有限值与结构校验、增量面板旁路发布与任意证券重排投影、以及旁路存在时不触碰 `split.npy`/`cash_dividend.npy` 的静态断言。
