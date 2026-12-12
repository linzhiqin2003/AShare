# P-043..P-045 风险模型全历史重建 Rust 管线与并行缓存写入

- 提交：`3352d91`（合入 `main`，基于 `5d11cfb`）。
- 手段：全面消除 `ashare.risk` 逐日 Python 循环与稠密矩阵瓶颈，将核心数学管线整体下沉至 `crates/portopt-core`（`#![forbid(unsafe_code)]`）并优化磁盘缓存写入：
  - **P-043（批量滚动描述符与风格暴露）**：`crates/portopt-core/src/rolling.rs` 实现单遍增量 `RollingDescriptors` 批量窗口计算；`crates/portopt-core/src/exposures.rs` 实现按日并行 `exposures_batch`（在 Rust 内一次完成 Winsorize、FWL 标准化与正交化，消除 Python 线程池与逐日拷贝开销）。
  - **P-044（行主序增量特质矩与正交行业压缩 SVD）**：`crates/portopt-core/src/moments.rs` 将残差滑窗改为行主序缓存友好布局的增量 `SpecificMoments`；`crates/portopt-core/src/risk.rs` 实现 `specific_variance` 与 `factor_covariance`：利用 32 个互斥行业列正交性，将 `N×42` 结构回归精确压缩为「32 个行业均值 + 窄矩阵 `N×9` QR → `41×41` 小 SVD」，彻底避免每日 `N×42` 全量 SVD，并保持零秩亏误差。
  - **P-045（缓存并行压缩写入与零拷贝链式复权）**：`ashare.risk.cache.ModelCache` 使用多线程后台编码与无压缩/快压切换、零拷贝 `_prefix_chain` 消除全量数组重复拷贝。

## 配对实测（真实 `data/cn`，`N=5,929` 股、`K=42` 因子，Apple M5 Pro）

| 场景 | 优化前（`5d11cfb`） | 优化后（`3352d91`，空闲机） | 加速倍数 | 精度一致性 |
|---|---:|---:|---:|---|
| 300 日无缓存 | 6.101 s（同负载配对：1.253 s，4.87×） | **0.632 s** | **9.65×**（忙机配对 **4.87×**） | `max\|dB\| = 2.49e-14`，`max\|dF\| = 7.59e-19`，`max_rel\|dD\| = 3.00e-15` |
| 600 日无缓存 | ~12.2 s | **1.735 s** | **~7.0×** | 机器精度一致 |
| 600 日含 `ModelCache` 落盘 | 18.29 s（忙机配对：4.94 s，3.70×） | **2.627 s** | **6.96×** | 机器精度一致 |
| **全历史 4,846 日无缓存** | ~100+ s | **19.97 s** | **~5–6×** | 0 NaN，严格对称 `F` |
| **全历史 4,846 日含 `ModelCache` 落盘** | ~148 s（600d 线性外推；第一轮前 168.1 s） | **24.02 s** | **6.2×**（较第一轮前 **7.0×**） | 0 NaN，严格对称 `F` |

- 回归守卫：新增 `test/risk/test_round4_risk_perf.py`，`test/risk/` 全部 180 项测试通过，覆盖缺失值、行业共线性、增量滚动边界与缓存一致性。
