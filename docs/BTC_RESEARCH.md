# BTC 单币因子研究

用一个永续合约的小时面板进行探索。其他市场只提供信号，不加入交易池。研究结果、试验名单和数据都放在本地。这里没有内置实盘账户或自动下载任务。

## 从一个表达式开始

不需要行情即可看目录、所需字段、回看长度和展开结果。

```sh
ashare btc catalog --json
ashare btc catalog --family position --json
ashare btc catalog --expr 'close/ts_delay(close,[24,72,168])-1' --json
```

七族 50 个基础公式，各有 24、72、168、336、720 小时五个版本。它们是待检验的参数组合，不能当作 250 个相互独立的信号。原有[资金费与基差因子](CRYPTO_FACTORS.md)的口径保持不变。

| --family | 数量 | 例子 | 额外输入 |
|---|---:|---|---|
| price | 50 | momentum_168h、range_location_24h | 无 |
| volatility | 30 | realized_72h、downside_168h | 无 |
| flow | 40 | cvd_24h、spot_divergence_24h | 现货背离需要现货 |
| position | 40 | oi_change_24h、position_gap_72h | 合约指标 |
| derivatives | 30 | mark_premium_mean_24h、quarter_rank_168h | 部分需要现货或季度基差 |
| cross_exchange | 20 | spread_24h、dispersion_72h | 两所同口径日资金费 |
| market | 40 | breadth_change_24h、relative_strength_168h | 市场状态，部分需要本所日资金费 |

表达式使用原始小时价格和成交量。支持滚动、四则运算、条件、局部赋值及每式最多 8 个展开结果。禁用股票专用字段和截面算子。窗口单位是小时，沿用 DSL 对非整数窗口向下取整的约定。多次指定 `--name`、`--family`、`--expr` 或用 `--file` 每行一式，按规范计算图去重。多处共用同一个参数时，可直接使用内置模板或逐行给出明确的数值。

## 研究设定与命令

沿用[单标的择时评估](TIMING_EVAL.md)的私有设定。示意文件 `study.json` 如下。按数据范围事先选定三段和调仓钟点，台账路径相对配置文件解析。已有研究应沿用原文件和台账。

```json
{
  "ledger": "ledger.jsonl",
  "symbol": "BTCUSDT",
  "trade_hour": 0,
  "horizon": 7,
  "stages": {
    "mining": ["2020-01-01", "2023-01-01"],
    "validation": ["2023-01-01", "2024-01-01"],
    "confirmation": ["2024-01-01", "2025-01-01"]
  },
  "validation_hash": null,
  "confirmation_hash": null
}
```

以下命令使用已构建的[小时数据](CRYPTO_DATA.md)，可显式加 `--data DIR --version VERSION`。风险规则缺档时默认拒绝回测，假设须在研究设定中事先声明。

```sh
ashare timing check study.json --json
ashare btc sweep study.json --family price --family volatility --hours 1,4,24,168 --targets return,volatility,downside --max-corr 0.85 --top 5 --json
ashare btc evaluate study.json --name momentum_168h --json
ashare btc combine study.json --name momentum_168h --expr '-ts_std(returns,72)' --method ridge --train-days 365 --refit-days 30 --positions --json
```

- **sweep** 只取挖掘期。小时 i 收盘产生信号，下一小时开盘入场，持有 h 小时。收益为固定一币开盘价差扣除期间实际结算的资金费现金，再除以入场价。该标签未扣交易费。波动为期间逐小时开盘对数收益平方和的平方根。下行风险为持有期间最低价相对入场价的非负跌幅。坏行情不跨缺口拼接，最后无完整标签的时点剔除。按每种目标、期限分别计算带符号 Spearman IC，绝对值从高到低排序。默认至少 100 个有效观测。可按因子值的绝对 Pearson 相关去重，相关不可估时保守拒绝。未提供的字段列在 unavailable，全部缺少时拒绝。eligible 只统计样本足够且 IC 可估的公式。
- **evaluate** 按设定的日频调仓钟点和持有天数，逐个运行 Study 的前缀自检、Hodrick 检验与保守模拟，输出 test_hash、描述 IC、p 和 BH 校正值。不可估的数值为 null。小时探索的每个公式、目标、期限和每个组合配置都在计算前登记，没有正式 p 值，保留在 BH 分母中。同一尝试重复运行只计一次。探索记录不能用于验证预约。
- **combine** 仅在挖掘期内部滚动拟合，结果属于样本内研究。训练尾部与预测段隔开 horizon 天，每一条用于训练的标签都在首次预测前结算。每折按训练期有效值计算均值、样本标准差。缺值给中性分数，少于三个有效观测或退化列权重为零。equal 按给定的表达式方向等权，ic 用训练期与日频未来收益的 Spearman 相关系数，ridge 用中心化收益和正惩罚系数拟合。权重绝对值和归一，得分截在 [−1,1]，可用 `--long-only` 禁止做空。按每日信号时刻交易，三条策略均从第一折预测开始计费回测。输出每折权重和收益、回撤、费用与资金费，可选附 UTC 毫秒可交易时刻和目标仓位。用全挖掘期排名筛选输入会带来选择偏差，不能当成独立样本外证据。

## 可选数据

- `--spot` 从同版本小时面板取同标的现货。按时间严格匹配，异常价格留空。
- `--metrics-root DIR` 读取冻结的合约指标版本。每个小时只用恰好在整点可知的五分钟观测，量比核对失败则屏蔽该字段。更细粒度的研究见[五分钟研究](CRYPTO_5M_PREDICTION.md)。
- `--source 23=venue.parquet` 可多次指定。每张宽表有严格递增、唯一的 `available_at`（UTC 毫秒 Int64）及一组数值列。时间必须是实际可用时刻，包含发布延迟。取不晚于决策的最新一行，年龄超过给定小时数时不再使用，0 代表精确匹配。新行的空值覆盖旧值。不同来源不能重名。可输入现货的 spot_close、spot_quote_volume、spot_taker_buy_quote_volume，合约指标的 open_interest、open_interest_value、top_account_ratio、top_position_ratio、global_account_ratio、taker_buy_sell_ratio，以及 basis_q、bn_funding_1d、hl_funding_1d 和下列市场状态列。资金费需要先按同一 UTC 日汇总为小数，跨所价差按币安减另一所计算。
- `--market 23=universe.parquet` 输入长表 available_at、symbol、return_1d、funding_1d。每个发布时刻每个标的一行，输入方须保证当时可观察的成员和同一发布批次。按有效成员计算上涨比例 breadth、等权收益 market_return、资金费均值 market_funding、正费率占比 funding_breadth、费率样本标准差 funding_dispersion。两类数据分别要求至少两个有效成员，不使用未来成员补历史。若各列发布时间不同，应分表处理后按各自可知时刻传入。

```sh
ashare btc sweep study.json --spot --metrics-root METRICS --family flow --family position --json
ashare btc sweep study.json --source 23=venue.parquet --market 23=universe.parquet --family cross_exchange --family market --json
```

## Python 与正式检验

```python
import polars as pl
from ashare.data import crypto
from ashare.factor import btc
from ashare.factor.timing import Settings, Study

obs = btc.Observations(pl.read_parquet("venue.parquet"), max_age_ms=23 * 3600000)
study = Study(Settings.load("study.json"), crypto.open(), features=btc.Features((obs,)))
rows = btc.select(names=["spread_24h"], expressions=["ts_delta(close,[24,168])"])
quick = btc.sweep(study, rows, horizons=(4, 24))
daily = btc.evaluate(study, rows)
combo = btc.combine(study, rows, method="ic")
```

外部列内容、最大年龄和原生来源开关进入数据身份。变动后要重新做深评，原配置的试验次数不会因此重置。候选的 `row.factor` 是普通择时 Factor，可以用 `study.test_hash(row.factor)` 生成名单项。验证和确认仍须通过原有名单及一次性闸门。正式确认组合沿用冻结的等权口径，未把挖掘期优选的滚动模型带入封存期。
