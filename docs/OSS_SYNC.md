# 阿里云 OSS 共享行情数据同步指南

用阿里云 OSS 存放共享行情面板与原始表，本机按需同步、研究员随时拉取，不依赖持续运行的云数据库。传输底层直接复用官方 **`ossutil` v2**（支持断点续传、分片并发与 CRC 校验），`ashare.data.oss_sync` 负责白名单边界、原子发布顺序与 SQLite 清单无 WAL 一致性快照。

## 1. 共享边界（绝不上传私有数据）

`python -m ashare.data.oss_sync` 只允许同步显式白名单内的公开行情数据：

| 范围项 | 本地路径 | OSS 对象前缀 | 说明 |
|---|---|---|---|
| `cn-panel` | `data/cn/panel/` | `oss://<bucket>/cn/panel/` | A 股 48 字段只读面板（含 `corporate_actions.npz`） |
| `cn-fund` | `data/cn/fund_panel/{cb,fund}/` | `oss://<bucket>/cn/fund_panel/{cb,fund}/` | 场内基金与可转债面板 |
| `cn-futures` | `data/cn/futures_panel/` | `oss://<bucket>/cn/futures_panel/` | 境内期货合约面板 |
| `us-etf` | `data/us_etf/` | `oss://<bucket>/us_etf/` | 美股 ETF 缓存（Parquet + 元数据） |
| `cn-raw` | `data/cn/raw/` + `manifest.sqlite3` | `oss://<bucket>/cn/raw/` + `cn/manifest.sqlite3` | 原始 Parquet 分区与无 WAL 清单快照（仅 `--scope full`/`all` 或显式指定） |
| `live-raw` | `data/live/raw/` | `oss://<bucket>/live/raw/` | 盘中实时行情原始录制（不含 `logs/` 与 `recorder.lock`） |
| `fixtures` | `data/fixtures/` | `oss://<bucket>/fixtures/` | 回归测试夹具 |
| `crypto-btc5m` | `crypto_btc5m`（按 `ashare.paths` 解析） | `oss://<bucket>/crypto_btc5m/` | BTC 5 分钟研究缓存 |

预设组合：
- **`--scope panels`（默认）**：`cn-panel` + `cn-fund` + `cn-futures` + `us-etf`，足够支撑全部 A 股 / 基金 / 可转债 / 期货 / 美股 ETF 回测与因子研究。
- **`--scope full`**：在 `panels` 基础上再同步 `cn-raw`，供需要直接读原始表或本地重建面板的机器使用。
- **`--scope all`**：全部可共享行情数据集（`full` + `live-raw` + `fixtures` + `crypto-btc5m`）。

**永不同步**：`data/mining/`（自研挖掘因子与台账）、`data/paper/`（模拟盘账户）、`data/platform/`（平台个人实验库）、`data/research/`、`data/live/logs/`、`data/cn/account.json`、`*.lock`、`*-wal`、`*-shm`。

## 2. 原子发布与一致性保证

- **版本化面板**：`push` 时先 `ossutil sync` 同步 `<version>/` 数据目录，**最后**上传 `current.json`；`pull` 时先读远端 `current.json`，同步完整个 `<version>/` 后再用 `os.replace` 原子切换本地 `current.json`。并发拉取的研究员永远不会读到半成品版本。
- **SQLite 清单（WAL 模式）**：`push` 时调用 Python 标准库 `sqlite3.backup()` 生成无 WAL 的独立快照再上传，不锁写入也不漏 WAL 页；`pull` 时原子替换本地 `manifest.sqlite3` 并清理过期 `-wal`/`-shm`。

## 3. Bucket 安全基线

新建或复用 Bucket 时建议满足：
1. **读写权限**：`私有（private）` + 开启 **阻止公共访问（BlockPublicAccess）**。
2. **服务端加密**：开启免费的 `AES256`（SSE-OSS）。
3. **生命周期**：配置 7 天自动清理未完成分片上传（避免异常中断产生孤儿分片存储费）。
4. **本地凭据权限**：`chmod 600 ~/.ossutilconfig`。

## 4. RAM 最小权限自定义策略模板

不要把全账号 `AliyunOSSFullAccess` 长期挂在数据子账号上。在阿里云 RAM 控制台 **权限管理 → 权限策略 → 创建权限策略（脚本编辑）** 分别创建以下两条策略（将 `<YOUR-BUCKET>` 替换为实际桶名）：

### 4.1 管理员单桶读写（给负责每日推送的 `ashare-oss` 子账号）

```json
{
  "Version": "1",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": [
        "oss:ListObjects",
        "oss:ListObjectsV2",
        "oss:GetBucketInfo",
        "oss:GetBucketLocation",
        "oss:GetBucketStat",
        "oss:ListMultipartUploads"
      ],
      "Resource": "acs:oss:*:*:<YOUR-BUCKET>"
    },
    {
      "Effect": "Allow",
      "Action": [
        "oss:GetObject",
        "oss:PutObject",
        "oss:DeleteObject",
        "oss:AbortMultipartUpload",
        "oss:ListParts"
      ],
      "Resource": "acs:oss:*:*:<YOUR-BUCKET>/*"
    }
  ]
}
```

### 4.2 研究员单桶只读（给只拉取数据的 `ashare-researcher` 子账号）

```json
{
  "Version": "1",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": [
        "oss:ListObjects",
        "oss:ListObjectsV2",
        "oss:GetBucketLocation"
      ],
      "Resource": "acs:oss:*:*:<YOUR-BUCKET>"
    },
    {
      "Effect": "Allow",
      "Action": [
        "oss:GetObject"
      ],
      "Resource": "acs:oss:*:*:<YOUR-BUCKET>/*"
    }
  ]
}
```

> 换绑步骤：给 `ashare-oss` 授权上述 4.1 自定义策略后，再移除原来的 `AliyunOSSFullAccess`，该 AK 就再也看不到、动不到账号下其他任何 Bucket。

## 5. 常用命令

先安装官方 `ossutil` v2 并完成 `ossutil config`（密钥存于 `~/.ossutilconfig`，不要写进仓库），可把桶名写入环境变量 `export ASHARE_OSS_BUCKET=oss://<YOUR-BUCKET>`：

```bash
# 查看本地与远端各面板当前版本
uv run --no-sync python -m ashare.data.oss_sync status --bucket oss://<YOUR-BUCKET>

# 演练推送计划（不传输字节）
uv run --no-sync python -m ashare.data.oss_sync push --bucket oss://<YOUR-BUCKET> --scope panels --dry-run

# 管理员推送全部共享面板（A 股 + 基金/可转债 + 期货 + 美股 ETF）
uv run --no-sync python -m ashare.data.oss_sync push --bucket oss://<YOUR-BUCKET> --scope panels

# 管理员推送全量（含原始表与 SQLite 清单快照）
uv run --no-sync python -m ashare.data.oss_sync push --bucket oss://<YOUR-BUCKET> --scope full

# 研究员一键拉取到本地数据目录（配合 ASHARE_DATA_DIR）
export ASHARE_DATA_DIR=~/ashare-data
uv run --no-sync python -m ashare.data.oss_sync pull --bucket oss://<YOUR-BUCKET> --scope panels
```
