# GPU 粗筛、全量回测与 CPU 复核

默认使用 CPU。模板回测可对所有配置使用 GPU，也可以先粗筛再用 CPU 精算。

| 任务 | 启用方式 | GPU 判断依据 | CPU 负责 |
|---|---|---|---|
| [逐组回测已有模板](#alpha-全量连续权重回测) | `ashare alpha sweep --gpu-full` | 受限权重账本和主池、子池指标 | 行情准备、按标量筛选和可选复核 |
| [批量比较已有模板](CLI.md#选择精算范围) | `ashare alpha sweep --gpu` | 样本内理想权重收益、换手等门槛，可限制入围数量 | 重新求值，按交易限制复核和去重 |
| 在表达式空间内搜索 | Python `mine(..., screen="gpu")` | 训练段 Rank IC 的 t 值 | 复算、回测、统计检验和台账 |

下文先介绍 `mine`。模板用户可直接查看[批量测速](#批量模板测速)和[命令行参数](CLI.md#brain-模板批量筛选)。

选型与探针测量见 `docs/GPU_PROBE.md`；本文是正式实现的用法、精确性约定和测量。

## 用法

```bash
# 在项目开发环境加装 MLX，macOS 使用 Metal，Linux 使用 CUDA 12
uv sync --all-packages --group dev --group ml --extra platform --extra gpu --inexact
.venv/bin/python -c 'from ashare.factor.mining.gpu import available; print(available())'
```

```python
from tempfile import TemporaryDirectory
from ashare.factor.mining import Random, Split, mine
from ashare.factor.mining.synthetic import market

panel = market(t=900, n=150, strength=0.003)
split = Split.recent(panel.dates, holdout_years=1, valid_years=1)
with TemporaryDirectory() as root:
    result = mine(panel, split=split, strategy=Random(n=32, seed=1),
                  screen="gpu", root=root)
    print(result.summary["gpu"])
```

示例使用合成行情和临时台账。正式研究应指定持久化的私有目录。要调整参数，可从 `ashare.factor.mining.gpu` 导入 `GpuScreen` 并传入 `screen=GpuScreen(margin=0.5, chunk=64, memory_limit=8 * 2**30)`。

`screen="cpu"`（默认）与加入 GPU 之前逐位相同。GPU 不可用（没装 MLX、看不到 GPU、内核编译失败）时
`mine(screen="gpu")` 抛 `GpuUnavailable`，不退回 CPU。

## 精确性约定

两阶段：GPU 上 float32 只决定一个候选送不送 CPU；送去的由 CPU 按 float64 复算并照常判定（过线的回测）。
进台账、统计检验和结果里的数字全部来自 CPU。

- **门槛**：GPU 训练段 t 值 ≥ `min(screen_t, z₁₋α) − margin` 的送 CPU（`gate_threshold`）。
  `margin` 默认 `GPU_SCREEN_T_MARGIN = 0.3`：探针在真实面板一代 256 个上测得三种 GPU 写法的最大 t 误差
  0.25（MLX 自定义内核 0.062），0.3 大于全部实测。z₁₋α 一项保证训练段 IC 单侧 p ≤ α 的候选也全部复算——
  粗筛掉的候选的 p 值照样进 Holm / BH / BY 计数，Student t 的单侧 p 不小于正态的，t < z₁₋α 的 p 一定大于 α，
  所以不复算的候选不改变任何计数。α ≥ 0.5 时全部复算。
- **一律交给 CPU 的**：GPU t 不是有限数；算子或参数 GPU 不支持（`ts_median`、`min_periods ≠ window`、
  整数或广播字段、常量根）；某个乘除结果超出 float32 安全范围（有限值绝对值 > 1e15、非零值 < 1e-15、非零
  相乘下溢成 0，字段上传时同样检查）；排序主要由舍入决定（每天排好序的因子值里，非零相邻差不超过 1e-6 倍
  绝对值的占比 > 0.2，例如数学上恒为常数的 `ts_corr(low, -low)`：float32 与 float64 的排序都是噪声，小面板上
  t 差 1.24）；GPU 上出错。
- **台账**：没送复算的记一次 `stage="gpu_screen"`、`metrics=None` 的试验，`gpu` 字段只有设备、内核编号
  （`KERNEL_ID`，内核正文的摘要）、边际、门槛、决定和原因，没有任何 float32 数字；之后复用台账时这些记录
  按当次的设置在 CPU 上重算。送了复算的记录与纯 CPU 路径相同，只多一个 `gpu` 字段。
- **可复现**：每个线程的累加顺序、线程组内规约顺序固定，平均秩对排序是否稳定不敏感；同一设备上重复跑逐位相同。
  跨设备（Metal 与 CUDA）末位可能不同，不影响口径。

语义与 panelops 对齐（`packages/panelops/SPEC.md`）：非有限即缺失、窗口含今天且要满窗、常数窗口逐位判定
（标准差恰为 0，z 分、相关、偏度为缺失）、平均秩、Rank IC 在交集上分别求秩。

## 结构

| 模块 | 内容 |
|---|---|
| `kernels.py` | 18 个核心内核正文（一份源码经 `source(body, "metal" / "cuda")` 替换占位符）：O(1) 均值锚定滑动窗口（`ash_ts`、`ash_corr`，带漂移与离群值退出重锚守卫）、Van Herk O(1) 极值（`ash_ts_minmax_vh`）、打包 `2·lt+eq` 宽窗排名（`ash_ts_rank_wide`）、EMA、4 路 ILP 移位与逐元素算子链解释器（`ash_elem`）、单趟共享内存 `ash_cs_zscore`、精确 IEEE-754 RNE `ash_f64_upload` / `ash_f32_clean_flag`，以及紧凑展开 4 趟 8-bit WLMS 基数排序 `ash_ret_prep` / `ash_rank_ic` / `ash_cs_rank`；全部形状/窗口经运行时 `int32 params` 传入；`KERNEL_ID` |
| `backend.py` | `Backend` 接口与 `MLXBackend`（`mx.fast.metal_kernel` / `mx.fast.cuda_kernel`），对外复用共享 `cs_rank(normalize/pct)` 与 `upload_panel`/`upload_panels`（Metal 统一内存 GPU 位转换 + 4 线程 `mx.async_eval` 流水线，CUDA 走 L2 主机预检 + GPU 清洗）；`probe()` 运行时探测，失败抛 `GpuUnavailable` |
| `screen.py` | `Screener`：字段按批并行上传并复用、整批共享子树（`engine._schedule`）、按设备内存分批（`engine._split`）、逐元素链融合、顶层 `negate` 剥离去重、Python 静态 `range_flag` 传播与 OOB 短路、`root_flush=8` + `mx.async_eval` 双缓冲异步取回日 IC；`pipeline`：GPU 粗筛第 k+1 块时后台线程在 CPU 上复算第 k 块（默认每块 64 个） |
| `sweep_kernels.py` / `sweep.py` | `ashare alpha sweep --gpu` 专用扩展融合内核（19 个 Metal/CUDA 双目标共用正文内核）与两级粗筛流水线，复用 `MLXBackend.cs_rank`、`upload_panels` 与核心窗口内核 |
| `search.py` 的 `mine(screen=...)` | 门槛、复算、台账字段、`summary["gpu"]` |

`mine` 里 GPU 只算到验证段起点（`rows=v`）：粗筛只看训练段的 t 值。

### 内核要点

- **O(1) 滑动窗口与极值**：`ts_mean`/`ts_sum`/`ts_decay_linear`/`ts_std`/`ts_zscore`/`ts_slope`/`ts_corr` 使用固定块高（`TS_BLOCK_T=128`，保证 `rows=k` 前缀逐位一致）的 O(1) 滑动更新；方差/协方差类采用均值锚定（`ref = v + mean(x - v)`）并在相消或大离群值滑出窗口时精确重锚，避免 float32 漂移。`ts_min`/`ts_max` 采用无分支 Van Herk O(1) 算法（Metal `W <= 256` / CUDA `W <= 128`）；宽窗 `ts_rank`（`W > 20`）将 `lt`/`eq` 打包为单一 `2·lt+eq` 累加器以 `BT=8` 零共享内存扫描。偏度先除以标准差再立方防溢出。
- **逐元素链**：预编译 4 路合并访存 ILP 解释器内核（`ash_elem`），后缀指令与常量经运行时数据/共享内存传入，避免按算子链重新编译；中间结果不落显存，并按需融合线程组级范围检查（`CHECK_RANGE=0/1`）。
- **WLMS 基数排序 Rank IC 与 `cs_rank`**：一天一个线程组（Metal 与 CUDA 均默认 512 线程；截面 ≤ 8192 只，超限退回 argsort）。先压缩有效样本并通过 `k_or ^ k_and` 跳过常量字节与全常行；4 趟 8-bit 线程束本地多位分割（WLMS）基数排序使用编译期 `#pragma unroll` 消除栈溢出、`uint16` 线程束直方图、`s_v16` 单栅栏散射/收集与 `WARP_SYNC`（CUDA `__syncwarp()`）防 SM ≥ 7.5 独立线程调度竞争；排完后原地线性并列均秩，零二分查找。收益仅预排一次产出 `uint16 posr` + `uint32 ret_grp`（按股票池缓存掩码），绝大多数非并列股跳过 `ret_grp` 显存读。`ash_cs_rank` 复用同一内核输出原始/归一化/百分位排名。

## 测试

`test/factor/gpu/`（没装 MLX 或没有 GPU 时 GPU 部分 skip，CPU 部分照跑）：

| 文件 | 守住什么 |
|---|---|
| `test_gpu_differential.py` | 每个算子、逐元素链、Rank IC 对 panelops float64：缺失位置逐格一致；容差（`MEAN_TOL` 1e-5、`SPREAD_TOL` 1e-3、`DELTA_TOL` 3e-3、排名不同的格子 ≤ 0.1%、Rank IC 日值 ≤ 1e-3，探针实测放宽一个量级）；数据含停牌、上市前、退市后、常数窗口、大量并列、正负无穷、零；截面宽度跨 32、1024、8192 |
| `test_gpu_screen.py` | 整代粗筛：t 值误差 × 1.2 ≤ 边际（两块合成面板上 300 个随机表达式）；共享、分批、逐个求值逐位相同；重复跑逐位相同；不支持、超范围、舍入并列都交给 CPU；`rows` 前缀与整段一致 |
| `test_gpu_mine.py` | `screen="cpu"` 与改动前的冻结摘要逐位相同（`fixtures/mining_cpu_digest.json`，只在生成它的平台上比）且不加载 MLX；选择不变性（四组策略、种子、门槛：候选、适应度、入选、汇总、台账、指纹与收益序列文件全同，且 GPU 真的判掉了一些、也送了一些）；GPU 不可用时报错；台账里没有 float32 数字、之后可在 CPU 上复用；GPU 给不出有限 t 时一律复算 |

变异检查（每个都先确认能被抓到）：标准差的 ddof、Rank IC 的平均秩、取大的缺失传播、门槛的符号、复算判定、
z₁₋α 一项、CPU 路径的计数、舍入并列检查、范围检查、非有限 t 不复算——共 10 个，全部被抓到。

## 性能（本机 Apple M5 Pro，Metal）

真实面板 2016-01 至 2025-12（`2430 × 5929`，float32 每张面板 `57.63 MB`），MLX 0.32.4 Metal，本机实测设备内存带宽 `241.6–258.2 GB/s`（1 GiB 数组 `a + 1`）。

**整代粗筛（`Screener`，真实种群 256 / 1024 / 4096，3 轮中位数，整段 2430 行）**：

| 一代 | 旧版双调基线 | 优化后（WLMS + O(1) 窗） | 提速 | 每个表达式 | 按带宽下限效率 | MLX 峰值内存 |
|---|---:|---:|---:|---:|---:|---:|
| **256** | 3.109 s（12.15 ms） | **1.284 s**（首轮 1.79 s） | **2.42×** | **5.01 ms**（199.4 expr/s） | 13.7% → **33.3%**（LB 0.43 s） | 4.63 GiB |
| **1024** | 13.720 s（13.40 ms） | **4.936 s**（首轮 5.68 s） | **2.78×** | **4.82 ms**（207.5 expr/s） | 11.4% → **31.6%**（LB 1.56 s） | 8.92 GiB |
| **4096** | 73.791 s（18.02 ms） | **19.754 s**（首轮 20.95 s） | **3.74×** | **4.82 ms**（207.4 expr/s） | 7.9% → **29.7%**（LB 5.86 s） | 9.19 GiB |

**分阶段与关键窗口微基准（真实 `2430 × 5929`）**：

- **`size=1024` 同步分阶段**：`rank_ic` `9.45 → 3.09 ms/expr`（**3.06×**，`42.0 GB/s`）、表达式求值总计 `9.969 → 2.462 s`（**4.05×**，`99.3 GB/s`）、日 IC 回读 `51.5 → 18.6 ms`（**2.77×**）、`cs_rank` **`2.98 ms/call`**；8 个 float64 字段批量上传（`upload_panels` 热路径）降至 `23.5 ms`（旧版 `1,009.7 ms`）。
- **核心窗口微基准（`W=60 / W=120`，5 轮中位数）**：

| 算子 | `W=60` 基线 → 优化后 | `W=120` 基线 → 优化后 |
|---|---:|---:|
| `ts_corr` | 10.81 → **1.57 ms**（**6.88×**，110 GB/s） | 27.63 → **2.79 ms**（**9.92×**） |
| `ts_decay_linear` | 3.56 → **0.88 ms**（**4.07×**，132 GB/s） | 10.17 → **1.18 ms**（**8.63×**） |
| `ts_std` | 3.57 → **1.10 ms**（**3.26×**，105 GB/s） | 10.13 → **1.60 ms**（**6.34×**） |
| `ts_zscore` | 4.26 → **1.14 ms**（**3.73×**，101 GB/s） | 10.04 → **1.68 ms**（**5.97×**） |
| `ts_mean` | 4.06 → **0.84 ms**（**4.83×**，137 GB/s） | 6.86 → **1.15 ms**（**5.96×**） |
| `ts_max` | 5.82 → **1.14 ms**（**5.13×**，102 GB/s） | 9.98 → **2.17 ms**（**4.59×**） |
| `ts_rank` | 3.74 → **2.50 ms**（**1.50×**） | 9.63 → **3.79 ms**（**2.54×**） |

**`mine` 端到端**（`bench/gpu/mine_e2e.py`：`Split.standard()`、`Evolution(256, 1 代)`，即初代 256 + 第 1 代 256 共 512 候选，CPU 4 线程）：

| 模式 | 初代 | 第 1 代 | 合计 | 粗筛掉 / 回测 | GPU 粗筛段耗时 |
|---|---:|---:|---:|---:|---:|
| CPU 粗筛 | 43.3 s | 54.6 s | 99.1 s | 384 / 128 | — |
| GPU 粗筛 + CPU 复算 | **22.6 s** | **36.3 s** | **59.9 s**（**1.65×**） | 384 / 128 | **3.46 s**（前版 6.29 s，**1.82×**） |

GPU 共粗筛 512 个表达式用 `3.46 s`（含冷编译与 `0.46 s` 字段上传，峰值设备内存 `1.99 GiB`，0 报错/0 不支持），送 CPU 复算 140 个（含 10 个舍入并列），`same_selection=True`、`same_significant=True`、`same_backtested=True`（与纯 CPU 完全一致）。端到端耗时大头已转到过线候选的 CPU 精算与回测（`56.8 s`）。

**剩余瓶颈**：4096 规模已稳定在 `4.82 ms/expr`（带宽下限的 `29.7%`），其中 `rank_ic` 占 `55.5%`（`3.09 ms/expr`，受制于 4 趟 8-bit 桶统计与散射栅栏），表达式求值占 `43.2%`（已达约 `100–115 GB/s` 有效带宽）。端到端要再快需在 `mine` 上层减少过线候选的 CPU 回测数量（会改变选择集合，不属于选择不变优化）。

## CUDA

2026-11-14 在 GCE 上实测通过：L4（24 GB，SM 8.9，驱动 580，Ubuntu 22.04 / glibc 2.35，深度学习镜像
`common-cu129-ubuntu-2204-nvidia-580`，g2-standard-8 抢占式）。`test/factor/gpu` 123 过、4 个 skip（冻结摘要只在
生成它的平台上比）；合成面板（与真实面板同规模）一代 256 个 2.35 s（本机 M5 Pro Metal 真实面板 3.0 s）、
1024 个 9.0 s；设备带宽实测 235 GB/s。结果在 `bench/gpu/results/verify_cuda.json`、
`screen_profile_cuda_synthetic.json`。

在一台 NVIDIA Linux 机器上（x86_64 或 aarch64、glibc ≥ 2.35、驱动 ≥ 550、算力 ≥ SM 7.5、C 编译器、
Rust stable、uv），仓库根目录：

```bash
bash bench/gpu/verify_cuda.sh               # 合成面板（与真实面板同规模）
REAL=1 ASHARE_DATA_DIR=... bash bench/gpu/verify_cuda.sh   # 另测真实面板
```

它记录显卡、驱动、glibc；`uv sync --all-packages --group dev --extra gpu`；确认 MLX 在 GPU 上、全部内核能编译；
跑 `test/factor/gpu`（差分、整代粗筛、选择不变性、确定性）；合成面板 256、1024 个一代的计时与分阶段耗时；
汇总写到 `bench/gpu/results/verify_cuda.json`（步骤状态、测试计数和失败名单、带宽、耗时），任何一步失败非零退出。

GCE 上的准备（第一次实测踩到的）：

- 项目的 22 端口只对 IAP 开放，`gcloud compute ssh/scp` 加 `--tunnel-through-iap`；
- 深度学习镜像只有 `gcc` 没有 `cc`，Rust 扩展链接失败：先 `sudo apt-get update && sudo apt-get install -y build-essential`
  （脚本开头会检查 `cc`、`cargo`、`uv`、`nvidia-smi`）；
- 实例用 `--max-run-duration 3h --instance-termination-action DELETE` 兜底，测完手动删掉。

- 2026-12-16 在 Google Colab **Tesla T4 High-RAM**（15 GiB GDDR6，SM 7.5，驱动 `580.82.07`，8 vCPU / 50 GiB RAM，CUDA 13 + `mlx[cuda13]==0.32.4`）实测：`test/factor/gpu` + `test/cli/test_sweep_gpu.py` 共 **371 过、4 skip、0 失败**；零均值 `W=120` `ts_mean`/`ts_sum`/`ts_decay_linear` 由 38.6–42.1 ms 降至 **1.61–1.70 ms**，`sweep ts_cov` 降至 **3.51 ms**；CUDA 启用 `rank_group=512` 较 256 使 `rank_ic` 快 35.7%（13.75 → 10.13 ms）、`cs_rank` 快 27.0%（13.74 → 10.82 ms），`N=8192` 误差 `0.0`；合成 2,439 × 5,929 面板下 48,000 组 GPU Stage-1 耗时 **95.07 s**（505 组/秒、峰值显存恒定 **4.88 GiB**，与同机 450 组 CPU 93.77 s 同墙钟），24,000 组 `--gpu-top 60` 真实端到端 **75.13 s**；15 GiB 显存多进程并发上限为 `C=3`（`nvidia-smi` 峰值 14.56 GiB，`C=4` 撞显存墙）。
- **CUDA 13 头文件主机**：若系统 `/usr/local/cuda/include/cuda_fp4.hpp` 存在且驱动 ≥ 580，`mlx[cuda12]` 的 NVRTC 会报错退出；`bench/gpu/verify_cuda.sh` 自动切换为同版本 `mlx[cuda13]`，`MLXBackend` 启动报错时也会给出明确提示。

可能与 Metal 不同的地方：

- 内核正文一份，占位符换成 CUDA 写法（`blockIdx`/`threadIdx`、`__shared__`、`__syncthreads()`、
  `__shfl_*_sync`、`__any_sync`、`isfinite`、`sqrtf`、`logf`），假定 warp 为 32；全 warp 掩码 `0xffffffffu` 的 shuffle 严禁放在 `lane` 条件分支内以免 SM ≥ 7.5 死锁（静态回归测试守卫）。
- Rank IC / `cs_rank` 单线程组内核每天的线程数：Metal 与 CUDA 均默认取 **512**（`MLXBackend.rank_group`），全内核使用 `WARP_SYNC`（`__syncwarp()`）满足 SM ≥ 7.5 独立线程调度安全；差分测试覆盖 `512 / 256 / 64`，静态测试覆盖全部 `18 核心 + 19 扫描` 内核的 CUDA/Metal 展开与共享内存上限（Metal ≤ 32 KB、CUDA ≤ 48 KB）。
- 若 MLX 的 CUDA 编译开了快速数学（`--use_fast_math`），`isfinite` 可能被优化掉，差分测试的缺失位置会不一致——
  这正是差分测试要抓的。
- 独立显存：字段经 PCIe 上传一次（8 个 float32 字段约 0.46 GB）；设备内存预算取 `device_info()` 给出的一半。

## Alpha 全量连续权重回测

安装方式见上方用法。CPU 仍为默认后端。`--gpu` 继续执行两级筛选，只有放行的候选才在 CPU 上执行受限权重账本。

```bash
ashare alpha sweep --file templates.txt --rebalance 1,5 --gpu-full --json
ashare alpha sweep --file templates.txt --gpu-full --cpu-verify 100 --top 20 --json
ashare alpha sweep --file templates.txt --gpu-full --cpu-verify all --json
```

`--gpu-full` 对每条表达式的每个 IS 配置执行 GPU 账本。主机读取原始数据、准备交易日和权限、分配批次、应用标量门槛、稳定排序与序列化。设备端完成表达式、全市场中性化、抽池、归一化、衰减、调仓、冻结和再分配、逐日损益、双边换手、主池及嵌套子池统计和相关性。以 T 日信号在下一交易日开盘或收盘成交。离池受限持仓继续计价，非调仓日保留实际持仓。相关性只使用双方共同有效的至少三天。默认不进入 CPU 因子求值和权重回测。

- 每池压缩后最多 8,192 列。表达式沿用粗筛算子白名单，不支持的算子、越界、设备不可用时显式报错，不能把不支持的表达式算作落选。需要时去掉 GPU 参数重新运行 CPU。
- 主计算和输出指标使用 float32。原始字段的低位用于设备上的整数排序键、阈值及短窗口差值，以减少并列和零方差判断偏差。极端值、窗口内近常数、接近门槛的组合仍可能改变名单。详见[精度实验](perf_log.d/gpu-signal-precision.md)。
- 复核会重新计算 CPU 指标、执行门槛和相关性去重。正整数 N 在 GPU 选拔后截取复核范围，`all` 从整个原始网格开始。完整复核的总耗时包含两套计算。最终输出按 `--top` 截取。两次结果的差异汇总见 `data.gpu.verification`。
- 只支持连续权重研究，不含十组分组报告、整数手、现金和交易成本。`--validate-top K` 在名单冻结后另行使用 CPU 跑验证期，默认关闭，没有 TEST 入口。
- `timing.gpu_full` 含市场准备与筛选。设备内存取 MLX 当前进程峰值。基准命令与对照结果见[全量回测性能记录](perf_log.d/gpu-full-sweep.md)。

## 批量模板测速

2026-12-16 在 `85bc6bb0` 上复测。Apple M5 Pro、24 GiB 统一内存、MLX 0.32.4 Metal、Python 3.13。真实 A 股样本内 2016–2024 年共 2,187 日 × 5,929 股，主池 TOP1800 带 TOP800 子池，次日开盘成交。输入组合数按去重表达式与配置的笛卡尔积计算，子池不重复计数。

### 从启动命令到返回结果

每轮用独立进程，在同一台机器上串行运行。下表的 GPU 阶段来自 `data.timing.gpu_screen`，CPU 列为求值与回测之和。墙钟从启动命令到进程退出，另含解析、读盘、筛选、去重与结果输出。前两档各跑三轮，GPU、CPU 和总耗时分别取中位数，可能来自不同轮次。24,000 组只跑了一轮。

| 模板 × 窗口 | 去重表达式 | 组合 | GPU 阶段 | CPU 求值和回测 | 墙钟 | 各轮墙钟（秒） | CPU 复核（含强制复核） |
|---|---:|---:|---:|---:|---:|---|---:|
| 32 条，混合窗口 | 250 | 3,000 | 5.07 s | 12.59 s | 17.77 s | 16.49 / 20.94 / 17.77 | 60（0） |
| 125 × 8 | 1,000 | 12,000 | 13.97 s | 21.47 s | 35.87 s | 34.59 / 40.70 / 35.87 | 132（72） |
| 1,000 × 2 | 2,000 | 24,000 | 24.39 s | 21.47 s | 47.55 s | 47.55 | 84（24） |

3,000 组采用仓库基准的 `wide_plus` 模板。12,000 组采用 25 条标准模板再加 100 条量价组合，每条取 8 个窗口。24,000 组用 25 个量价序列、10 个条件序列和 4 种组合算子生成 1,000 条模板，取 10 日和 60 日两个窗口。各组的子式复用率、强制复核量不同。前两档的名单和指标在各自三轮中完全一致。

用本地 UTF-8 模板文件复测同一组配置。下例的 12 种配置来自两种中性化、三种衰减和两种调仓周期。

```bash
time .venv/bin/ashare alpha sweep --file templates.txt --universe TOP1800 \
  --neutralize industry,cap+industry --decay 0,6,12 --rebalance 1,5 \
  --min-sharpe 0.5 --min-coverage 0.8 --max-turnover 0.5 --max-corr 0.70 \
  --gpu --gpu-top 60 --top 20 --workers 4 --threads 8 --foreground --json
```

**为什么 CPU 复核会超过 60 组？** 常规入围上限不含强制复核。12,000 组中 11,928 组由 GPU 成功评分，另有 6 条短窗口 `ts_cov` 表达式的 72 组触发 float32 范围保护。CPU 实际复核 60 + 72 = 132 组，最终 20 组中有 2 组来自保护分支。24,000 组中有 24 组触发同类保护，CPU 复核 84 组。

### 用同批 CPU 全量结果检查漏选

用基准的 25 条模板 × 3 个窗口 × 6 套配置，沿用上面的门槛，改为 `--rebalance 1`。各模式单次实测。纯 CPU 共 322 组过线，相关去重后返回 17 组。召回按表达式、股票池、中性化、衰减和调仓周期同时匹配。

| 模式 | CPU 精算数 | 墙钟 | 返回数 | 命中 CPU 前五 | 命中 CPU 最终名单 |
|---|---:|---:|---:|---:|---:|
| CPU 全量 | 450 | 44.84 s | 17 | 5/5 | 17/17 |
| GPU 仅门槛 | 364 | 54.52 s | 17 | 5/5 | 17/17 |
| GPU Top 120 | 120 | 32.75 s | 15 | 5/5 | 14/17 |
| GPU Top 60 | 60 | 17.16 s | 13 | 4/5 | 9/17 |

仅门槛模式本次与全量名单及指标相同，耗时更长。限制名额可以减少精算量，也可能漏掉高排名组合。这组对照无法推算其他模板的召回率。下文保留了内核优化时的另一组 450 组合对照，筛选门槛与本节不同。

### 只测 GPU 粗筛

```bash
.venv/bin/python bench/gpu/sweep_profile.py --real --scales 3000,450,1200,2400 \
  --no-stages --repeat 3 --out .cache/sweep-profile.json
```

省略 `--real` 可用合成面板（环境变量 `REAL` 也需未设置）。`cold_total` 包括新建后端、编译、初始化、上传和粗筛。`warm_full` 复用后端但重新初始化和上传。`warm_screen` 复用已驻留的字段。**三者都不含 CPU 精算**。本次 3,000 组依次为 9.26、3.60、3.03 秒。12,000 组另用 `--scales 2400 --templates templates.txt` 和 125 条模板复测，三项为 13.23、13.55、12.23 秒，驻留吞吐约 982 组/秒，MLX 峰值 4.04 GiB。自定义输入时按输出的 `sims` 和 `exprs` 读取实际规模，`--scales` 选择的是展开方式与配置网格。

## BRAIN 模板批量筛选两级漏斗（`ashare alpha sweep --gpu`）

`ashare.factor.mining.gpu.sweep` 将上述 `MLXBackend` 复用到 BRAIN 风格的模板批量筛选（`ashare alpha sweep`），作为**默认关闭的可选模式**（不传 `--gpu` 时不加载 MLX，输出与纯 CPU 路径逐位一致）。

```bash
ashare alpha sweep --file templates.txt --min-sharpe 1.0 --min-fitness 0.5 --max-corr 0.70 --gpu --json
ashare alpha sweep --file templates.txt --max-corr 0.70 --top 20 --gpu --gpu-top 120 --gpu-margin 0.25 --json
```

第一条命令使用**仅门槛模式**。省略 `--gpu-top` 且设置了夏普、适应度或子池夏普下限中的至少一项，才会把过线组合分批交给 CPU，不限制常规入围数量。若三项下限都未设，省略 `--gpu-top` 仍有默认名额。第二条命令将常规入围数限定为 120 组，不支持的算子与触发数值保护的组合另计。

### 两级口径与安全兜底

1. **一级 GPU 粗筛（float32，无交易限制）**：
   - 仅读取 IS 窗口及本批表达式所需最大 `lookback` 预热行，绝不触碰 VALIDATION / TEST；与二级 IS 精算共享同一截断 `CutPanel`，不重复打开磁盘映射。
   - 直接复用 `MLXBackend` 的共享 `cs_rank(normalize/pct)`、`upload_panels`/`upload_panel`（Metal GPU 位转换 + 4 线程 `async_eval` 流水线）、`cs_zscore` 与 O(1) 窗口/相关内核，并在 `sweep_kernels.py`（`SweepKernelSuite`，19 个 Metal/CUDA 双目标共用正文内核；热路径仅按需编译 13 个 Metal 内核）与 `sweep.py` 中提供：
     - **AST 窥孔降阶（`_Lowerer`）**：将 `ops.cs_pct_rank`（`dsl.rank`）降阶为单趟 `cs_rank(pct=True)`（消除第二次全 1 排序）、将满窗 `ops.ts_pct_rank`（`dsl.ts_rank`）的分母 `ts_sum(valid(x), w, mp=1)` 化简为精确常量 `w`、合并 `not_(is_nan(x))`，并在根节点剥离/去重顶层 `negate`（`+E`/`-E` 共享一次求值与权重回测）。
     - **超融合中性化 + 双池归一化（`neut_pool_norm`）**：零 `(T, N)` 中性化面板落盘，使用紧凑 `int8`/`int16`/`int32` 行业组号、两阶段确定性补偿居中与 `logcap_anchor` 单趟偏移 OLS（带自动双趟精确回退守卫），单次启动同时输出主池与前缀嵌套子池（如 `TOP1800` + `TOP800`）的 L1 归一化权重及末日覆盖率。
     - **零栈溢出展开权重回测（`weight_backtest`）**：配置数组常驻 `TG_SHARED`，按 `MAX_NC ∈ {4,8,16}`、`MAX_ND ∈ {2,4,8,16}` 模板分桶 `#pragma unroll`，单遍流式推进全部 `(decay, rebalance)` 组合（含 `abs_acc` 精确相消守卫、块边界连续性及 `uint8` `part_act`），零 `(T, M)` 衰减/持仓中间矩阵。
     - **单趟扩展算子与 2 维逐元素融合**：28 算子 6 输入扩展融合解释器（2 维 `(CHECK_RANGE, ELEM_MODE)` 模板减少冷编译变体）、单趟 `cs_scale`、带 `peak_xy` 离群退出重锚的 `ts_cov`、O(1) `ts_count`、二维列分块 `ts_sum(min_periods <= w)` 与 `ts_sumif`。
     - **流式双缓冲与 Stage-1/Stage-2 重叠**：`_MarketState` 4 线程并发准备，求值/评分以 `score_flush = 4`（回退 `1`）配合 `mx.async_eval` 双缓冲重叠执行；仅门槛模式（`--gpu-top` 未设）将一级放行块通过后台线程流式喂给二级 Rust 复核。
   - 放宽门槛（`sharpe >= min_sharpe - margin`、`fitness >= min_fitness - margin * 0.5`、`turnover <= max_turnover + 0.05`、`sub_sharpe >= min_sub_sharpe - margin`、`coverage >= min_coverage - 0.02`，默认 `margin=0.25`）过滤明显不达标候选；当指定 `--gpu-top`（或未给质量门槛而按默认预算截断）且带 `--max-corr` 时，按聚焦 `top` 的多轮多样性上限优先保留高夏普头部族及其低换手/中性化备选。Metal 上过线数达到 2,048 时按需计算 `P @ P.T` 行块，小批量和 CUDA 使用整矩阵。见[相关性预筛的分块、边界与实测](perf_log.d/gpu-sweep-correlation.md)。
   - **一律放行至二级复算**：GPU 不支持的算子/字段、上传前/幂运算/算子超出 float32 安全范围（`RANGE_HIGH`/`RANGE_LOW`）、`r_exec` 溢出、GPU 运行异常或任一主指标/已启门槛次级指标非有限的候选，绝不静默丢弃。
2. **二级 Rust 精确复核（float64，含 A 股交易限制）**：
   - 仅对一级放行候选运行现有 `Evaluator` + `groupbt.run_many`（含开/收盘涨跌停与停牌冻结）及后续 `--validate-top`。
   - 多批 `_simulate` 与 `--gpu` 流式复核通过 `groupbt.SharedCache` 上下文跨批复用同一只读 `panel` 的市值对数、股票池掩码、涨跌停权限、连续价格视图、以及 512 MiB 预算内 `with_prices` 价格/暴露块（不保存单批因子矩阵或向量，IS 结束后立即关闭释放，与未共享调用 0-ULP 逐位一致）。
   - `survivors`、`passed_count` 和最终指标来自 CPU 复核。`data.gpu` 汇总一级筛选统计，`data.timing.gpu_screen` 记录一级耗时。详见[计数口径](CLI.md#读懂-gpu-计数与耗时)。

### 内核优化前后对照与 Top-K 召回（Apple M5 Pro 24 GB，MLX 0.32.4 Metal）

使用 `bench/gpu/sweep_profile.py --real` 在真实 `data/cn` 样本内（`4618 × 5929`、`IS = (2187, 5929)`、`eval = (2310..2325, 5929)`、`TOP1800` 3,176 活跃列 + 嵌套 `TOP800` 1,402 活跃列、18 个字段 940.4 MiB float32，峰值带宽 `258.2 GB/s`，3 轮中位数）测得：

| 规模 | 表达式数 | 组合数（含嵌套子池） | 前版 GPU（R1 前） | 最终 `warm_full` | 最终 `warm_screen` | GPU 内存峰值 |
|---|---:|---:|---:|---:|---:|---:|
| **450** | 75 | 450（900） | 3.060 s / 1.717 s | **0.847 s**（531.2 sims/s，**3.61×**） | **0.663 s**（679.2 sims/s，**2.59×**） | **2.84 GiB** |
| **1200** | 200 | 1,200（2,400） | 6.132 s / 4.719 s | **2.012 s**（596.4 sims/s，**3.05×**） | **1.775 s**（676.2 sims/s，**2.66×**） | **3.33 GiB** |
| **2400** | 200 | 2,400（4,800） | 6.797 s / 5.165 s | **2.507 s**（957.2 sims/s，**2.71×**） | **2.220 s**（**1,081.1 sims/s**，**2.33×**） | **3.38 GiB** |
| **3000** | 250 | 3,000（6,000） | 7.907 s / 6.478 s | **3.504 s**（856.2 sims/s，**2.26×**） | **2.767 s**（**1,084.1 sims/s**，**2.34×**） | **3.99 GiB** |

- **冷启动总耗时（450 组合，含新建 `MLXBackend` + Metal JIT + 初始化 + 上传 + 粗筛）**：`19.04 s → 6.556 s → 2.475 s`（较前版再快 **2.65×**，累计 **7.7×**）。
- **关键分阶段（450 组合）**：
  - `_MarketState` 初始化：`205.2 ms → 143.3 ms`；18 字段上传（940.4 MiB f32）：`263.9 ms`（热 `upload_panels` 55.8 ms）；
  - 表达式同步求值：`329.3 ms`（`gpu_cs_pct_rank 2.79 ms`、`ts_corr 1.16 ms` = 141.6 GB/s、`ts_mean 1.31 ms`、`ts_delay 0.57 ms` = 193.1 GB/s）；
  - 权重回测（`batch_k=4` 折算 75 表达式）：`491.6 ms`，其中 `weight_backtest` 3 配置 `1.69 ms/call`、6 配置（`rebalance=1,5`）`2.80 ms/call`、`neut_pool_norm` `2.68 ms/call`。
- **端到端 Stage-1 GPU + Stage-2 Rust（含 `groupbt.SharedCache`，真实 `data/cn`、`--gpu-top 60`、`min_sharpe=0.5`）**：
  - `450` 组合：`32.27 → 13.70 s`（**2.36×**，Stage-2 Rust 回测 `13.10 → 4.48 s` **2.92×**，13 入选全同）；
  - `1200` 组合：`31.18 → 12.22 s`（**2.55×**，Stage-2 Rust 回测 `12.31 → 4.12 s` **2.99×**，15 入选全同）；
  - `2400` 组合：`15.09 → 11.92 s`（**1.27×**，Stage-1 `5.87 → 4.37 s`，13 入选全同）；
  - `3000` 组合：`17.95 → 11.70 s`（**1.53×**，Stage-2 Rust 回测 `6.38 → 3.73 s`，12 入选全同）；
  - 纯 `groupbt.run_many` 分批 A/B（真实 `data/cn` 4 批 × 24 组合 = 96 组合，`weights_only=True`，4 线程）：未共享 `6,205.1 ms → SharedCache 3,029.6 ms`（**2.05×**，0-ULP 逐位一致）。
- **真实 450 组合 Top-K 召回（对照纯 CPU 精算，172 过线 / 11 入选，0 回退）**：

| `--gpu-top` | 一级放行（剪枝率） | Top-5 召回 | 全部 11 入选召回 |
|---|---:|---:|---:|
| 不截断（仅门槛） | 294 / 450（−35%） | **5 / 5（100.0%）** | **11 / 11（100.0%，0-ULP 一致）** |
| `120` | 120 / 450（−73%） | **5 / 5（100.0%）** | **10 / 11（90.9%）** |
| `100` | 100 / 450（−78%） | **5 / 5（100.0%）** | **10 / 11（90.9%）** |
| `60` | 60 / 450（−87%） | 4 / 5（80.0%） | 7 / 11（63.6%） |
