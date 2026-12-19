# A 股时点财务库

`ashare.data.pit` 提供三张合并报表的历史版本、日终截面、批量时点查询和字段来源。原始行情库始终只读。研究目录下的归档按版本发布，不加入行情日更、模拟盘或 Git。Python、Polars 沿用本项目环境。

## 建库与日常更新

在项目根目录执行。下面的示例使用一个独立研究目录，首条命令直接导入本地三表，不需要联网。

```sh
db=data/mining/pit-cn
.venv/bin/python -m ashare.data.pit build "$db"
.venv/bin/python -m ashare.data.pit verify "$db"
```

有 Tushare 相应接口权限时，可再补抓最新合并报表和调整前报表。只从环境变量读取凭据。每次新抓取使用新目录，中断续传使用同一目录和相同参数。成功完成全部分区后才会生成 `batch.json`。同一批次只允许一个下载进程。

```sh
batch="$db/batches/$(date +%Y%m%d-%H%M%S)"
.venv/bin/python -m ashare.data.pit fetch "$batch" --kinds 1 5
.venv/bin/python -m ashare.data.pit build "$db" --batch "$batch"
.venv/bin/python -m ashare.data.pit verify "$db"
```

`fetch` 使用本地利润表清单的季末集合，可用 `--first 20240331 --last 20260930` 限制**报告期**。如原始库尚未登记新季度，先依照项目数据层流程维护原始库。仅更新最近几季会漏掉跨年更正，定期全历史复查。空的类型 5 分区可以是正常结果，类型 1 空分区会中止下载。每次新抓取用独立批次。即使同一记录被反复获取，首次观测时刻也不会后移。数据供应商撤回而未发布后续更正的行仍作为已观察历史保留，不能将一次缺失解释为删除。

发布时按本库锁串行，校验原始文件及补抓文件，将旧版本的观测凭证和新输入合并，写入独立版本目录。分区摘要、行数和清单核验通过后原子替换 `CURRENT`。旧读者固定在原版本。可传 `--version` 指定已发布的 64 位十六进制摘要。

## 查询

```sh
.venv/bin/python -m ashare.data.pit asof "$db" 20240430 600519.SH --clock disclosed
```

```python
from ashare.data.pit import FinancialDB
import polars as pl

db = FinancialDB("data/mining/pit-cn", clock="disclosed", verify=True)
snapshot = db.asof("20240430", ["600519.SH", "000001.SZ"])
print(snapshot.select("symbol", "period", "usable", "income_date", "revenue_ttm", "profit_assets"))
query = pl.DataFrame({"symbol": ["300144.SZ"] * 2,
                      "asof": ["20240425", "20240426"],
                      "period": ["20221231"] * 2})
print(db.lookup(query, max_age=None).select("asof", "n_income_ttm"))
trace = db.trace("300144.SZ", "20240426", period="20221231")
print(trace["income"].filter(pl.col("selected")).select(
    "period", "report_type", "disclosed", "first_seen_at", "record_hash"))
```

- 默认 `observed` 要求公告已经发布、系统也已实际获取。回填历史不等于过去实时可见。上海时间日终为截断点，抓取时刻以 UTC 记录。
- `disclosed` 适用于历史研究，取公告日和实际公告日的较晚者，只有一个日期时采用它。它不能恢复供应商已覆盖的原始版本、缺失的更正或精确发布时刻。历史版本不全必须在研究中披露。任何时钟都不按报告期末提前生效。
- `asof` 接收自然日，按日终查询。用交易日收盘信号做研究时只请求交易日，周末公告因此进入下一个交易日的信号。信号至下一交易日的错位只由 `ashare.backtest.execution_targets` 处理一次。历史日期按 `YYYYMMDD` 输入，金额单位为元，比例为小数。
- 批量查询以 `symbol` 和 `asof` 为键，`period` 可选，保留重复请求和顺序。缺省取当时已知的最大报告期，任何一表推进便切换，不回退到旧三表。未披露、错期、距期末超过 270 天或非一般工商业合并报表时，`usable` 为假。该字段为真仅表示三张表均适用，具体科目和历史依赖仍可为空。关闭过期过滤只用于指明口径的历史追溯。
- `history(table)` 返回未按时点裁剪的惰性档案，不可直接作为信号。原代码和规范证券代码同时保留。内容摘要包含财务表种、两个日期、报表类型、公司类型、更新标志和选取的科目。每次观测另留批次摘要和抓取时刻。按 `batch` 可在清单的 `sources` 中查文件指纹。同一披露日的不同非空值不取平均、不按最终更新标志选值，只使有冲突的科目失效。`trace` 给出参与计算的候选期间与可见凭证，`selected` 表示入选披露组，仍须结合冲突和过期判断使用。
- `kinds=("1",)` 可单独回放类型 1。常规同时使用类型 1（最新合并）与 5（调整前合并）。未将类型 4 的上年度比较列当作上一年原始公告。接口定义见 Tushare 的[利润表](https://tushare.pro/document/2?doc_id=33)、[现金流量表](https://tushare.pro/document/2?doc_id=44)和[资产负债表](https://tushare.pro/document/2?doc_id=36)。

## 科目及运算

`ITEMS` 是导入列的完整列表。保留供应商字段名便于对账。利润表和现金流量表为流量，资产负债表为存量。

| 取值 | 含义 |
|---|---|
| `*_ytd`、`*_q`、`*_ttm` | 本年累计、单季、过去十二个月。首季直接用累计，年末直接用全年。其他季度 TTM 为当年累计加上年全年减上年同期 |
| `*_yoy` | 存量或累计流量相对上年同期的变化量除以上年同期，基数必须为正 |
| `revenue_ttm_yoy` | 两个相距一年的滚动十二个月收入计算的同比 |
| `profit_assets`、`cashflow_assets` | 滚动合并净利润、经营现金流净额分别除以期末总资产 |
| `accruals_assets` | 上述净利润与现金流之差除以期末总资产 |
| `gross_margin`、`roe_end` | 滚动毛利率、滚动归母净利润除以期末归母权益 |
| `liabilities_assets`、`cash_after_capex` | 期末资产负债率、经营现金流净额减去购建长期资产的现金支出 |

出现分母非正、缺失依赖项时不填零。单季等于当季累计减上季累计，两期均按同一查询日取值。资产负债表不做流量加总。银行、保险和券商的报表保留在档案中，同一套工商业派生指标不适用。

## 验证

`test/test_data_financial_pit.py` 在临时目录构造数据，覆盖迟到更正、首次观测日跨上海午夜、同日冲突、错误报告期、过期、单季和 TTM、失败发布、批次续传及篡改检测。真实档案另用 `verify` 做全量文件校验。备份时保留所需的版本目录、对应批次与清单。
