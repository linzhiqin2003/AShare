# 阿里云 OSS 共享行情数据同步指南

用阿里云 OSS 存放共享行情面板与原始表，本机按需同步、研究员随时拉取，不依赖持续运行的云数据库。传输底层直接复用官方 **`ossutil` v2**（支持断点续传、分片并发与 CRC 校验），`ashare.data.oss_sync` 负责白名单边界、原子发布顺序与 SQLite 清单无 WAL 一致性快照。

## 1. 共享边界（绝不上传私有数据）

`python -m ashare.data.oss_sync` 只允许同步显式白名单内的公开行情数据：

| 范围项 | 本地路径 | OSS 对象前缀 | 说明 |
|---|---|---|---|
| `cn-panel` | `data/cn/panel/` | `oss://<bucket>/cn/panel/` | A 股 48 字段只读面板（含 `corporate_actions.npz`） |
| `cn-fields` | `data/cn/stock_fields/` | `oss://<bucket>/cn/stock_fields/` | 只读个股研究产品，含财报、资金流、事件及质量表 |
| `cn-fund` | `data/cn/fund_panel/{cb,fund}/` | `oss://<bucket>/cn/fund_panel/{cb,fund}/` | 场内基金与可转债面板 |
| `cn-futures` | `data/cn/futures_panel/` | `oss://<bucket>/cn/futures_panel/` | 境内期货合约面板 |
| `us-etf` | `data/us_etf/` | `oss://<bucket>/us_etf/` | 美股 ETF 缓存（Parquet + 元数据） |
| `cn-raw` | `data/cn/raw/` + `manifest.sqlite3` | `oss://<bucket>/cn/raw/` + `cn/manifest.sqlite3` | 原始 Parquet 分区与无 WAL 清单快照（仅 `--scope full`/`all` 或显式指定） |
| `live-raw` | `data/live/raw/` | `oss://<bucket>/live/raw/` | 盘中实时行情原始录制（不含 `logs/` 与 `recorder.lock`） |
| `fixtures` | `data/fixtures/` | `oss://<bucket>/fixtures/` | 回归测试夹具 |
| `crypto-btc5m` | `crypto_btc5m`（按 `ashare.paths` 解析） | `oss://<bucket>/crypto_btc5m/` | BTC 5 分钟研究缓存 |

预设组合：
- **`--scope panels`（默认）**：`cn-panel` + `cn-fund` + `cn-futures` + `us-etf`，不包含独立的研究字段包。
- **`--scope full`**：在 `panels` 基础上再同步 `cn-raw`，供需要直接读原始表或本地重建面板的机器使用。
- **`--scope all`**：全部可共享行情数据集（`full` + `live-raw` + `fixtures` + `crypto-btc5m` + `cn-fields`）。

**永不同步**：`data/mining/`（自研挖掘因子与台账）、`data/paper/`（模拟盘账户）、`data/platform/`（平台个人实验库）、`data/research/`、`data/live/logs/`、`data/cn/account.json`、`*.lock`、`*-wal`、`*-shm`。

### 团队共享财报和资金流

本产品单独指定 `cn-fields`，也包含在 `all`。默认的 `panels` 和 `full` 保持原范围。研究员使用既有只读凭据，并设置团队提供的 `ASHARE_OSS_BUCKET` 和本地 `ASHARE_DATA_DIR`。首次下载请用独立的数据目录。

```sh
ashare data oss status --scope cn-panel,cn-fields --json
# 全量拉取（第二版约 127 GB，含 1m/5m 分时）
ashare data oss pull --scope cn-panel,cn-fields --json
# 按需分组/年份拉取（推荐：先拉核心财报+资金流，或排除分时）
ashare data oss pull --scope cn-fields --fields-groups core --json
ashare data oss pull --scope cn-fields --fields-groups non-minute --fields-years 2020:2026 --json
ashare data fields --summary --json
ashare data fields --tier 高覆盖候选 --varying-only --names-only --limit 50 --json
ashare data field fi_profit_dedt --json
```

**按需子集拉取与基础面板前向兼容**：
- `--fields-groups` 支持预设（`meta`、`core`、`non-minute`、`minute`、`all`）及逗号分隔的精确分组（`financial`、`moneyflow`、`context`、`audit`、`equity:<group>` 或分组短名，如 `fina_audit`、`minute_5`），多次拉取会自动增量叠加到同一版本目录（并在齐备后自动升级为完整版）；表达式用到未下载分组时，CLI 返回退出码 `2` 并提示精确拉取命令。
- `--fields-years` 支持年份或区间（如 `2020:2026`、`2024,2025`），仅下载目标年份的资金流与个股扩展 Parquet，其余年份在面板中自然留 `NaN`（零前视）。
- 基础面板 `cn-panel` 每日向前增量更新后，只要历史日期前缀一致且证券集合向前扩展，已有 `cn-fields` 仍可直接对齐读取（新增交易日/新股自动补 `NaN`，缓存版本自动合成为复合摘要防撞车），无需为日常行情更新重拉 127 GB 扩展字段。

检查返回中两项的 `status` 均为 `pulled`。各版本目录先完整写入，再原子替换指针。两个目录的指针分别切换；如基础面板回退或结构不兼容，扩展读取仍会明确报错。已打开的句柄继续使用原版本，更新后重新打开。

```python
import ashare.data as ad
ds = ad.open(stock_fields="published")
p = ds.panel(["close", "fi_profit_dedt", "fi_assets_turn",
              "mf_net_main_amount", "mf_reconciled"],
             start="20240101", end="20241231", include_actions=False)
print(p.shape, p.version, p["fi_profit_dedt"].shape)
```

`ad.open()` 在本地无研究清单且已拉取时自动使用下载版。有研究清单时默认走原档，可用 `stock_fields="raw"` 或 `"published"` 明确选择。扩展版本取发布清单摘要，清单另含原始回放版本 `research_version` 和基础面板版本 `panel_version`。下载版只支持预置字段、历史披露代理和 270 天期限。自定义科目、严格观测、原始事件与长表需要本地档案。

旧版命令行尚无 `cn-fields` 时，可直接用官方 ossutil v2 在空目录下载独立 Parquet。读取 `current.json` 得到 64 位十六进制版本号，将下面的 VERSION 替换为该值。

```sh
ossutil cat -q "$ASHARE_OSS_BUCKET/cn/stock_fields/current.json"
ossutil sync "$ASHARE_OSS_BUCKET/cn/stock_fields/VERSION/" ./stock-fields/ -f
```

`fields.csv` 是全部字段的口径与非空计数。基础字段存放于独立的 `cn-panel`。财报按字段分文件，交易日区间包含首尾。区间之间的空档不填充。资金流每年一份日频文件，含对账标记，缺失值不补零。详见版本目录的 README.md、axes.json 和 manifest.json。

第二版共登记 8,987 个个股面板名。使用支持 `ashare.stock_fields/2` 的读取代码。旧读取器仅理解第一版 293 列的白名单，无法直接打开第二版。查询字段数、异常标记和独立附表见 [Tushare 字段与质量说明](TUSHARE_FIELDS.md)。原先核对的 115 项可在 `fields.csv` 和 `financial_checks.csv` 中筛选“原115项”为“是”。低覆盖和全空字段随包保留，下载完成不能保证每列在研究区间都有值。

`quality.csv` 与 `annual.csv` 以在市股票日为分母。`equity/分组/年份.parquet` 保存按可用日投影的稀疏记录。`context/` 和 `audit/` 独立存放市场序列、现况和核查数据。不要把市场表当作独立个股特征，也不要把今天的快照倒填。核查接口和未取列看 `scope.csv`、`columns.csv` 和 `sources.csv`。

发布者先在已同步的机器核对原始版本，使用独立的发布目录。以下 STAGE 替换为该目录，命令均在已配置目标桶的环境执行。

```sh
ashare data verify-research --start 20100104 --all-fields --json
ashare data export-fields --extended --inventory --only-gaps --json
ashare data export-fields --extended --output-root STAGE --json
python bench/data/check_extended_fields.py --root SOURCE --fields-root STAGE
ashare data oss push --root STAGE --scope cn-fields --dry-run --json
ashare data oss push --root STAGE --scope cn-fields --json
```

发布前复核报告警告，尤其检查整市场缺日和双侧成交额偏差。导出按固定的源清单构造 Parquet 和静态说明，不传源目录、SQLite、研究记录、凭据及账户。发布白名单精确到文件名，拒绝额外文件、软链接、损坏文件和错误的基础面板版本。`SOURCE` 指匹配的基础面板数据根，`STAGE` 只作本次导出数据根。第二版全量检查会复算数值、年度和截面统计。下载后再以实际下载数据根替换上述两处路径核查。使用 `data oss status --scope cn-panel,cn-fields` 确认双方版本。省略 `--extended` 只导出第一版，避免用旧命令替换第二版下载指针。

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
