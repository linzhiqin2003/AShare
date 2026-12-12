# P-030 纯权重模式多组合并行与分组回测 `PriceTile` 列分块并行

- 提交：合入 `main`（基于 `c1fc005`）。
- 手段：数据并行、L2 缓存局部性与算法短路。
  1. `weights::Engine::step_opt` 增加 `need_held: bool`：不保留持仓权重时跳过 `scratch.held` 清零与写入；保留时通过 `held_dirty` 仅清理上日脏列（仍写入 `-0.0` 以维持 IEEE-754 负零逐位一致）；长多组专用二路有序归并 `RowTarget::Groups`。
  2. `weights::Scratch::advance` 在 `|target| <= 1e280` 时第 0 轮直接短路（无冻结列时 `sl = ss = 1.0` 在 IEEE-754 下精确成立），无受限日跳过全部 6 次 `selected_sum` 扫描；有冻结时若某侧总权重为 0 则跳过该侧求和。
  3. `weights::run_batch` 多组合（`plans.len() > 1`）改按 64 行工作块在 Rayon 上并行：每日标签扫描与各独立账本均并行推进，保留逐日严格顺序与 `NumpyDot` 精确求和。
  4. `group_weights` 将原本串行的阶段 1（`Prices::advance` + `returns` + `risk[0..3]`）改为 256 列分块 `PriceTile` 并行推进（每块 241 行历史环约 493 KB 常驻 L2 缓存）；仅对 `decay > 1` 的加权组分配 `past`/`decayed`；将最重的多空组排在 `states` 首位以优先调度到主线程 P-core；`holdings` 快照改为直接遍历 `live_entries`（$O(H)$）。

## 独立配对计时（相对 `c1fc005`，交替 AB/BA）

| 场景 | 之前 | 之后 | 倍数 | 逐位一致 |
|---|---:|---:|---:|---|
| `weights_batch_11g`（2000×3000，11 组） | 135.22 ms | 27.62 ms | **4.90×** | OK |
| `group_weights_10g`（2000×3000，10 组行业中性） | 121.56 ms | 74.98 ms | **1.62×** | OK |
| 其中 `group_weights_10g` 阶段 1（价格/收益/风险） | 22.31 ms | 9.85 ms | **2.26×** | OK |
| 其中 `group_weights_10g` 阶段 3（账本推进） | 69.88 ms | 43.84 ms | **1.59×** | OK |
| 真实 A 股 `group_weights`（2000×5927，10 组） | 352.14 ms | 300.73 ms | **1.17×** | OK |
| 其中真实 A 股阶段 1（241 行×5927 列） | 68.02 ms | 25.85 ms | **2.63×** | OK |

- 复核修正：首轮测试中 `test_weight_mode.py::test_dense_bitwise` 捕获 3 处 `cur == -0.0` 未写入 `scratch.held` 导致的负零位差，改为在 `need_held` 分支无条件写回 `scratch.held[col] = cur` 后全部 31 项权重测试与 1567 项 `test/factor/` 测试逐位通过。
- 回归测试：`weights::tests::parallel_batch_matches_serial_and_preserves_signed_zero`、`test_p030_group_weights_multi_tile_matches_small_reference`。
