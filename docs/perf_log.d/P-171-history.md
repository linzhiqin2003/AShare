# P-171 让工具缓存命中免于查询最新版

## 现象和范围

静态检查和 Python 作业的 `setup-uv` 在工具已经存在时仍先查询外部清单。一次改动的本地 Linux 检查因两处清单都超时，连续四次停在此处。基线 `6cc0a31`，修改 `2e30a1e`，只在两处 action 输入中添加完全相同的精确版本。解析 YAML 后移除这两处输入，4 个作业、24 个步骤、权限、超时、缓存及其余配置均一致。

- [71 棵文件树的 142 个本地作业](P-171-history.jsonl)全部安装同一版本 0.13.15。命中工具缓存 141 次，命中时仍请求清单 166 次，含 25 次重试。未命中 1 次。只数作业日志中实际出现的请求，不含上述四次中断。
- [基线 GitHub 记录](P-171-hosted.jsonl)来自[静态检查](https://github.com/linzhiqin2003/AShare/actions/runs/49546783213/job/152550034881)和[Python 测试](https://github.com/linzhiqin2003/AShare/actions/runs/49546783213/job/152550034999)。两者也都安装 0.13.15，均为冷缓存。未计托管端节时。
- [官方版本配置](https://docs.astral.sh/uv/guides/integration/github/)允许指定精确版本。当前固定的 action [先解析版本，再找工具缓存](https://github.com/astral-sh/setup-uv/blob/68559e99cc807c1eb7e9238fd43a15bba460eec2/src/setup-uv.ts#L138-L170)，[精确版本直接解析](https://github.com/astral-sh/setup-uv/blob/68559e99cc807c1eb7e9238fd43a15bba460eec2/src/version/resolve.ts#L31-L49)。未命中时仍由[原下载流程](https://github.com/astral-sh/setup-uv/blob/68559e99cc807c1eb7e9238fd43a15bba460eec2/src/download/download-version.ts#L35-L93)按版本查找产物和校验信息。以后升级 uv 需同步更新两处版本。

## 独立对照

使用本地核验的 Linux amd64 镜像、Node 24.22.2、一个逻辑 CPU 和只读工具缓存。每次启动全新容器，用 `node dist/setup/index.cjs` 执行对应 SHA 的实际入口，预先核对入口文件字节。A 使用仓库原有输入，B 在相同输入上加入 `version: "0.13.15"`。不提供凭据，测试目录只有合成脚本与同一份项目配置。

1. [断网复现](P-171-offline.jsonl)。保留作业中的 `enable-cache: true`，Python 作业另设 `python-version: "3.13"`。两项各五对 AB / BA 交替。A 在获取清单时 10 次均失败，合计 60 次请求。B 全部成功、清单请求为 0。检查写入路径、实际执行的版本和文件 SHA-256。移除工具缓存再测 B，两次均在离线环境失败。该测试只验证设置工具，不代表可以离线完成 CI。A 中途退出约 6.83 秒，B 完成后续处理约 11.13 秒，完成范围不同，不能作为提速证据。
2. [成功路径](P-171-paired.jsonl)。为单独量化工具解析，A、B 都关闭无关的包缓存步骤，使用 `manifest-file` 指向本容器回环地址上的单行测试清单，版本 0.13.15，产物列表为空。工具缓存只读且已备好。每次由外层 HTTP 服务独立计数，另核对 Python 运行的工具路径、版本与摘要。两配置各 13 对 AB / BA。52 次均命中相同可执行文件，A 每次请求 1 次，B 为 0 次。没有给响应添加延迟。

| 设置步骤 | CPU 中位数（ms） | 墙钟中位数（ms） | 峰值 RSS 中位数（MB） | RSS 下降对数 |
|---|---:|---:|---:|---:|
| 静态检查 | 1,090.17 → 1,073.73 | 1,199.85 → 1,182.91 | 124.99 → 120.44 | 13/13 |
| Python | 716.01 → 649.52 | 824.22 → 750.30 | 124.45 → 120.07 | 13/13 |

计时覆盖 Node 设置进程。并行负载、架构模拟和本机清单均会影响结果。此处确定的收益是工具命中时不再依赖外部版本查询，不外推到整条流水线。
