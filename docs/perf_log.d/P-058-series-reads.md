# P-058　按需读取研究平台序列

基线 `d73a290`，实现 `bc5b496`。每次试验只有一个 NPZ，图表与相关性计算原本会重复打开归档或解压未用的成员。单视图现在只在上下文内读取所需的列，`Store.series` 仍提供完整字典。基准对照仅在同一请求内、同一个指数收益映射且日期轴相同的情况下复用对齐结果。对比页的曲线与矩阵来自同一次读取，任务收尾只取样本内日期和多空收益。

两个日期轴同类型、相同且严格递增时，交集就是原序列。其他情况沿用 `intersect1d`，保留去重、取首次出现位置和排序的行为。有效样本筛选、方差、相关系数和四舍五入规则不变。

## 实测

Apple M5 Pro，24 GB，macOS arm64，Python 3.13.14，NumPy 2.5.4，release 扩展。交替 AB、BA 共 9 对独立进程，A 为基线。每进程取 5 次耗时中位数，收尾只运行 1 次，随后单独用 tracemalloc 测 1 次含返回对象的可追踪分配峰值。表中为各版进程中位数。分配指标不含全部原生内存与文件页，不能等同于 RSS。

| 场景 | 耗时 ms | 峰值分配 B | SHA-256 前缀 |
|---|---:|---:|---|
| 四个未缓存的图表请求 | 42.25 → 28.05 | 1,635,459 → 1,617,471 | `6ba1b1396c67` |
| 8 个试验的指数对照 | 64.80 → 31.21 | 1,961,916 → 1,213,353 | `8487bb190b78` |
| 8 个因子的对比页 | 47.97 → 23.01 | 3,542,820 → 2,865,488 | `f14161c20147` |
| 8 × 8 相关矩阵 | 29.86 → 14.03 | 1,443,520 → 981,498 | `ab2312b923ed` |
| 单个因子与库内条目的相关性 | 13.81 → 8.98 | 808,364 → 321,718 | `ae272a9ec1d3` |
| 8 个试验的任务收尾 | 78.38 → 37.19 | 1,745,894 → 534,701 | `2be46cdc9e40` |

[逐轮原始值](P-058-series-reads.jsonl)包含每个场景的完整摘要。54 对观测均耗时和分配峰值同时降低。每个场景序列化后的 SHA-256 在所有进程中一致。图表计入 TestClient 请求和响应解码，其他项直接测服务方法。夹具用两批相同的 8 个变体，固定试验 ID 和随机数种子，指数映射在计时前准备。没有计入数据导入、冷磁盘延迟或网络传输。

## 复跑

在各自工作树中用相同的 Python 和 release 扩展，让 `script` 指向实现版的 `bench/platform/series_reads.py` 绝对路径，再按上述顺序分别执行以下命令。

```sh
export PYTHONPATH="$PWD/src:$PWD/packages/panelbt/python:$PWD/packages/panelops/python:$PWD/packages/paperbroker/python:$PWD"
export ASHARE_PLATFORM_OPS_THREADS=2 RAYON_NUM_THREADS=4 POLARS_MAX_THREADS=4
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -P "$script"
```

`test/platform/test_series_projection.py` 逐字节核对每种图表并计数实际解压成员，包括可选权重和子样本。另测乱序、重复、缺日、常量、非有限值、不同成交时点及日期变化，按 `float.hex()` 核对未舍入的相关系数。旧版对两个试验做收尾读取 54 个成员，新版只读 4 个。
