# P-035 风险模型 FWL 闭式标准化与稀疏行 Gram 因子回归

- 提交：合入 `main`（基于 `6656598`）。
- 手段：算法（利用 one-hot 行业哑变量稀疏结构，消除 $O(N K^2)$ 稠密 SVD）。
  - `src/ashare/risk/fundamental.py`：
    - `standardize` 识别互斥 one-hot 行业矩阵（并支持 `exposures_at` 预传 `group_ids`），利用 Frisch–Waugh–Lovell 定理将「行业截距 + 单列市值」最小二乘缺失值填充降为 $O(N)$ `np.bincount` 闭式解；单样本行业、未观测行业与非 one-hot 软权重自动回退原 `lstsq` 逻辑。
    - `orthogonalize` 改为正规方程 + 对称特征值条件数检验（$\lambda_{\min} > 10^{-18}\lambda_{\max}$ 走 `np.linalg.solve`，否则回退加权 SVD `lstsq`）。
  - `crates/portopt-core/src/lib.rs`：`regress` 每日截面回归不再对含 30+ 稀疏行业哑变量的 $N \times K$ 矩阵盲目物化加权矩阵做全量 SVD，而是逐行仅对非零列（约 12 个而非 42 个）累加 $K \times K$ 上三角加权 Gram 矩阵，再以对称特征值条件数检验决定直接特征分解求解还是回退原 SVD（仅罕见秩亏日物化加权矩阵）；线程结果顺序严格确定。

## 独立配对计时（相对 `6656598`，3 轮交替 AB/BA 中位）

| 场景 | 之前 | 之后 | 倍数 | 数值差异 |
|---|---:|---:|---:|---|
| `risk_standardize_N4500_x10`（10 因子 × 4500 股 × 32 行业） | 13.96 ms | 3.31 ms | **4.22×** | `max_diff = 6.88e-15` |
| `risk_regress_250x4500x42`（250 日 × 4500 股 × 42 因子） | 35.58 ms | 16.93 ms | **2.10×** | `df = 1.04e-17, du = 2.34e-17` |

- 一致性：机器精度级一致（$10^{-15}$–$10^{-17}$）；全量 `test/risk/` 与新增 `test/risk/test_round3_risk_portfolio.py`（覆盖单股行业、空行业、软行业权重、近共线与秩亏日回退、多线程确定性）全部通过。
