# P-034 `panelops-core` 瘦高面板时间轴并行、二分 MAD 与缓存自适应有序窗口

- 提交：合入 `main`（基于 `6656598`）。
- 手段：算法 + 并行 + 缓存局部性。
  - **零分配连续视图 `RowSlice<'a>`**：`crates/panelops-core/src/time.rs` 对单块/瘦高面板（如 BTC 5m `T=700,000 × N=1`）不再分配 `Vec<&mut [f64]>` 行指针表（单次调用省 11.2 MB 堆分配与 TLB 压力）。
  - **瘦高面板时间轴无损并行**：当 `pan.n < total_workers && pan.t >= 4096` 时按时间分块并行，并通过边界对齐与预热保证与单线程 100% 逐位一致：
    - `extrema`（`ts_min/max/argmax/argmin`）：按窗长对齐块；
    - `ordered`（`ts_rank/quantile/median/mad/product`）：带窗长预热；
    - `sum_rows`（`ts_sum/mean`）：`exact`/短窗任意边界，增量滑窗按 512 行重算节拍对齐并预热 `run`/`last`；
    - `DECAY_LINEAR` 与 `moments`（`ts_corr/cov/skew/kurt/slope` 等）：按 128 行节拍对齐（常值区间自动回退同步）；
    - 稠密 `std_rows`：按 512 行节拍对齐。
  - **有序统计量算法升级**：
    - `sorted_mad`：以两段单调偏差序列上的 $O(\log W)$ 二分查找替代原先 $O(W/2)$ 归并扫描；
    - `update_sorted`：合并 `remove + insert` 为单次最小区间 `copy_within` 移位（`len > 64` 走 `partition_point`）；
    - `OrderTree`（Treap）：以 `total_key: i64` 严格对齐 `f64::total_cmp` 语义，补齐 $O(\log^2 W)$ `mad()` 与 `rank()`；按实测 L2 缓存边界将阈值调定为 `QUANTILE/MEDIAN/MAD > 1024`、`RANK > 4096`（修复初版在 A 股宽面板 `W=252` 下 256 棵 Treap 击穿 L2 缓存导致回退的问题）；
    - `RANK` 融合 `less`/`equal` 为单趟 SIMD 友好扫描。

## 独立配对计时（相对 `6656598`，3 轮交替 AB/BA 中位）

| 场景 | 之前 | 之后 | 倍数 | 逐位一致 |
|---|---:|---:|---:|---|
| `btc5m_ts_mad_w288`（700k × 1） | 336.13 ms | 8.05 ms | **41.77×** | BIT-EXACT |
| `btc5m_ts_median_w288`（700k × 1） | 179.83 ms | 4.96 ms | **36.23×** | BIT-EXACT |
| `btc5m_ts_mad_w2016`（700k × 1） | 1698.85 ms | 99.60 ms | **17.06×** | BIT-EXACT |
| `btc5m_ts_product_w60`（700k × 1） | 28.98 ms | 3.13 ms | **9.25×** | BIT-EXACT |
| `btc5m_ts_rank_w2016`（700k × 1） | 176.75 ms | 19.18 ms | **9.21×** | BIT-EXACT |
| `btc5m_ts_min_w288`（700k × 1） | 9.06 ms | 1.19 ms | **7.61×** | BIT-EXACT |
| `btc5m_ts_rank_w288`（700k × 1） | 26.97 ms | 3.57 ms | **7.56×** | BIT-EXACT |
| `btc5m_ts_corr_w288`（700k × 1） | 18.90 ms | 2.76 ms | **6.84×** | BIT-EXACT |
| `ashare_ts_mad_w252`（2000 × 3000） | 300.44 ms | 51.26 ms | **5.86×** | BIT-EXACT |
| `btc5m_ts_mean_exact_w288`（700k × 1） | 23.23 ms | 4.98 ms | **4.67×** | BIT-EXACT |
| `btc5m_ts_mean_w288`（700k × 1） | 9.00 ms | 2.71 ms | **3.32×** | BIT-EXACT |
| `btc5m_ts_std_w288`（700k × 1） | 5.47 ms | 2.97 ms | **1.84×** | BIT-EXACT |
| `ashare_ts_mad_w20`（2000 × 3000） | 52.57 ms | 29.24 ms | **1.80×** | BIT-EXACT |
| `btc5m_ts_ema_w288`（700k × 1） | 2.60 ms | 1.97 ms | **1.32×** | BIT-EXACT |
| `ashare_ts_rank_w252`（2000 × 3000） | 21.27 ms | 21.13 ms | **1.01×** | BIT-EXACT |

- 一致性：15 项宽面板与瘦高面板场景全部 100% 逐位一致；新增 `test/panelops/test_round3_optimizations.py` 覆盖全部 19 个时间轴并行算子（含常值段、NaN、`-0.0`）以及 `W=1200`/`W=4200` Treap 路径。
