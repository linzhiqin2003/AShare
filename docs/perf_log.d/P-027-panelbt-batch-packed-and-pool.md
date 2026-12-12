# P-027 批量紧致张量输出、每线程 `RunScratch`、Rayon 线程池缓存与校验顺序修补

- 提交：合入 `main`（基于 `c1fc005`）。
- 手段：数据布局与并行调度。
  1. 新增 `BatchOutput` 与 `_core.run_batch`：各线程直接写入预分配的连续数组 `daily_f64 (n_f64, K, T)`、`daily_i64 (5, K, T)`、`margin_call (K, T)`、`contribution (K, N)`、`counts (K, count_len)`、`positions (K, T, N)`，消除 `K` 次 `PyDict` 构造、`np.stack` 与 `.astype` 拷贝，所有输出均为 C 连续 `(K, T)`。
  2. `run` 与 `run_batch_packed` 统一复用每线程 `RunScratch`（配合 `dirty` 标志跳过首次清零），`K = 1000` 仅分配 `min(threads, K)` 份工作区而非 1000 份。
  3. `with_pool` 在 `threads == 0` 时直接复用 Rayon 全局池，显式 `threads > 0` 时缓存 `OnceLock<Mutex<HashMap<usize, Arc<ThreadPool>>>>`，并将实际工作数限制为 `workers.min(tasks)`。
  4. 新增 `check_plans`：在 `py.detach` 中先完成 CSR 指针/长度结构校验再调用 `validate::check_context`，修补畸形 `indptr` 可能触发越界 panic 的隐患并消除重复持 GIL 扫描。

## 独立配对计时（相对 `c1fc005`）

| 场景 | 之前 | 之后 | 倍数 | 逐位一致 |
|---|---:|---:|---:|---|
| `bench/benchmark.py` `batch`（K=1000, 4000×5500, 15t） | 491.1 ms | 171.0 ms | **2.87×** | OK |
| 其中 `batch` 后处理 `post_s` | 213.9 ms | 0.414 ms | **517×** | OK |
| `paired_bench` `batch_k1000_15t`（交替 AB/BA） | 321.22 ms | 172.79 ms | **1.86×** | OK |
| `paired_bench` `batch_k64_h1000_15t`（交替 AB/BA） | 65.14 ms | 41.64 ms | **1.56×** | OK |
| `paired_bench` `batch_k2_small_15t`（线程池复用） | 0.674 ms | 0.338 ms | **2.00×** | OK |
| `paired_bench` `batch_k1000_small_15t`（交替 AB/BA） | 40.81 ms | 23.70 ms | **1.72×** | OK |

- 一致性：`run_batch` 与逐个 `bt.run` 在现货、融资融券、期货、退出规则、加密货币钱包与 `record_trades=True` 上全字段逐位一致；`_batch_result` 兼容旧版 `list[dict]`。
- 回归测试：`test_p027_core_run_rejects_malformed_indptr_without_panic`、`test_p027_run_batch_packed_matches_single_run_bitwise`（`test/test_perf_round2_regressions.py`）。
