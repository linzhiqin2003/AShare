# P-036 组合优化固定股票精确消元预处理与 `solve_many` 零克隆

- 提交：合入 `main`（基于 `6656598`）。
- 手段：算法（精确数学归约缩减内点法问题维度）。
  - `src/ashare/portfolio/canonical.py`、`solvers.py`：在生成锥规划 `(P, q, A, b)` 之前精确识别上下界相等（`lower == upper`，如停牌、涨跌停冻结或零目标权重冻结）的固定股票集合，将其固定主动权重与固定换手精确折叠进：
    - 因子暴露等式与非因子暴露上下界常数项；
    - 投资预算常数项；
    - 换手 L1 约束上界；
    - 跟踪误差二阶锥（SOC）的单个标量聚合行 $s_{\text{fix}} = \sqrt{\sum_{i \in \text{fix}} D_i a_i^2}$；
    - 目标函数线性项与 `update_vectors` 增量更新块；
    - 全冻结特例（$n_f = 0$）直接做可行性判定，免调用锥求解器；
    - 求解后由 `ConicData.reconstruct` 精确拼回完整权重向量。
  - `crates/portopt-core/src/lib.rs`：新增借用切片的 `solve_refs`，让 `solve_many` 多线程批量求解共享同一个只读 `(P, A)` CSC 矩阵而不再为每个子问题克隆一遍。

## 独立配对计时（相对 `6656598`，3 轮交替 AB/BA 中位）

| 场景 | 之前 | 之后 | 倍数 | 数值差异 |
|---|---:|---:|---:|---|
| `portfolio_N2000_40pctFixed_clarabel`（N=2000, 40% 冻结, 全约束） | 76.61 ms | 43.87 ms | **1.75×** | `dw = 2.56e-7, dobj = 1.17e-13` |
| `portfolio_N2000_40pctFixed_rust`（N=2000, 40% 冻结, 全约束） | 81.92 ms | 47.53 ms | **1.72×** | `dw = 2.56e-7, dobj = 1.17e-13` |

- 一致性：权重差 $2.56 \times 10^{-7}$、目标函数差 $1.17 \times 10^{-13}$，完全落在锥求解器容差（$10^{-7}$）内；全量 `test/portfolio/` 与新增 `test/risk/test_round3_risk_portfolio.py`（覆盖固定变量对比未消元、全冻结可行/不可行回退、`update_vectors` 复用、`solve_many` 零克隆对照）全绿。
