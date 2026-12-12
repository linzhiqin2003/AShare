# 券商、行情与生命周期插件

`ashare.broker` 定义插件契约。`ashare.paper daily run` 负责交易日历、目标权重、申报前风控和归档。券商 SDK、登录、会话管理与平台相关依赖留在外部包中。当前内置执行端只有本地模拟盘。

## 从模拟账户开始

```sh
python -m ashare.paper plugins list
python -m ashare.paper plugins list --json
python -m ashare.paper account create demo --expression 'rank(close)' --broker paper --feed tushare_rt --hook audit_log
python -m ashare.paper daily run --account demo --dry-run
python -m ashare.paper daily reconcile --account demo
```

账户与目标生成步骤见 [每日运行](PAPER_OPS.md)。演练命令不会生成可供对账的正式日报。已有 v1 账户无需迁移。下列字段可按需并入 `strategy.json`，未设置的字段省略。

```json
{
  "broker": "desk",
  "broker_options": {"profile": "simulation"},
  "feed": "desk_quotes",
  "feed_options": {"interval": 6},
  "hooks": ["audit_log", "desk_observer"],
  "risk": {
    "dry_run": true,
    "max_order_notional": 50000,
    "max_position_weight": 0.1,
    "max_daily_orders": 2000,
    "max_orders_per_second": 5,
    "max_price_deviation": 0.05,
    "check_sellable": true,
    "blacklist": []
  }
}
```

`desk` 等名字仅用于展示外部包的写法。选项按关键字传给各自工厂，钩子按列表顺序构造、调用。**密钥只由外部包从环境变量读取**。策略文件和命令输出可见，选项只放非敏感参数。只安装可信插件，发现时会执行其 Python 代码。

- `paper` 与别名 `paperbroker` 使用本地账本。默认组合 `paper` + `tushare_rt` 无附加配置时直接走原来的 `LiveRunner`。启用风控或钩子时仍复用原实时行情、公司行为、竞价、日线结算与账本恢复，在调仓处接入守卫。
- `tushare_rt` 由调度器注入共享的 `client` 和证券表。独立使用 `create_feed` 时自行传入客户端并负责关闭。自定义行情、`minute` 和 `replay` 单独运行时无需启动 Tushare。
- `minute` 需要 `records` 分钟记录，可给 `limits` 和 `suspended`。`replay` 读取 `directory` 中的快照 Parquet，按 `day` 过滤；应传入录制时的完整 `symbols` 顺序。回放和合成行情按注入的时钟推进，测试用临时目录与对应日期的时钟。自定义行情配模拟盘时按收到的快照撮合并结算，不会另行联网补公司行为或收盘价。
- `audit_log` 在正式运行时写 `ops/audit/<日>-hooks.jsonl`，独立创建时可传 `path`。守卫另写 `ops/audit/<日>.jsonl`，只记录申报字段、编号、阶段、规则与错误类型，不保存原始异常、上下文和自由文本。

## 外部包注册

每个单项入口指向同步工厂、类或同名规格对象。也可用一个组合入口调用 `register(hub)`。同一插件只选一种注册方式。

```toml
[project.entry-points."ashare.mods"]
desk = "desk.plugin:register"
```

```python
from ashare.broker import BaseHook, BrokerPlugin, FeedPlugin, HookPluginSpec
from .adapters import DeskBroker, DeskFeed


class Observer(BaseHook):
    name = "desk_observer"

    def on_before_order(self, order, context):
        return order


def register(hub):
    hub.add_broker(BrokerPlugin("desk", DeskBroker, "柜台", is_live=True))
    hub.add_feed(FeedPlugin("desk_quotes", DeskFeed, "柜台行情"))
    hub.add_hook(HookPluginSpec("desk_observer", Observer, "委托观察"))
```

单项入口的等价写法如下。

```toml
[project.entry-points."ashare.brokers"]
desk = "desk.adapters:DeskBroker"

[project.entry-points."ashare.feeds"]
desk_quotes = "desk.adapters:DeskFeed"

[project.entry-points."ashare.hooks"]
desk_observer = "desk.plugin:Observer"
```

`discover()` 先登记内置项，再按入口名加载。各组内名称须为有效标识符，不得覆盖。导入、签名、注册或冲突错误带组名、入口名和导入目标。只缓存完整发现结果，安装新插件后可用 `discover(refresh=True)`。`create_broker`、`create_feed`、`create_hook` 在实例化时检查协议。没有安装外部插件时同样可以列出全部内置项。

## 适配器契约

**连接与查询。** 两类适配器都要显式 `connect()` 和 `close()`。断线后 `status()` 返回断开或错误状态，等待上层处理，禁止后台自行重连。查询失败抛 `BrokerQueryError`，成功无记录返回 `[]`。柜台返回 `None` 时须按该接口的明确语义处理，无法确认成功就报错。推送线程只入队，不能在回调里同步查询。调度线程消费 `events()` 并用当日完整的 `trades()` 核实成交，按客户号和成交编号去重。外部钩子如有持久化副作用，应按成交编号自行保证跨进程幂等。

**证券与资金。** 协议金额用元，数量用股，时间戳为毫秒。`positions()` 返回按证券合并的总股数、可卖数、冻结量、成本与市值。`cash()` 返回可用现金、冻结现金、总权益，可另给市值、含开户资金的累计净流入 `flows`、当日税后分红 `dividend` 和利息 `interest`。每笔 `Fill` 分别给出增量佣金、税和其他费用。柜台要返回当日所有订单和成交，包括已结束的订单、已卖空持仓的成交。建议使用专用账户，调仓将目标中漏掉的持仓视为目标零。没有目标文件时只盯市和结算。

**订单。** `submit(OrderRequest)` 返回非空、最长 24 个 ASCII 字符的客户编号。同号重试必须查回原委托，废单也不能重复发送。外部适配器须自行持久化柜台映射。模拟适配器用 `Broker.order()`，市价单用保护价或参考价。可通过 `.broker` 驱动时段、快照和结算。包装已有账本时由原持有者关闭账本。

| 查询状态 | 处理 |
|---|---|
| `PENDING`、`SUBMITTED`、`PARTIAL`、`CANCELING` | 活动中，等待柜台确认，避免重复调仓 |
| `FILLED`、`CANCELED`、`PARTIAL_CANCELED`、`REJECTED` | 终态，依据实际持仓计算差额 |
| `UNKNOWN` | 停止申报并核查，不能当作已撤 |

`cancel()` 的布尔值只表示请求是否受理。撤单等待期间仍可能成交。外部适配器要正确映射状态码并保留未知状态。模拟内核的撤单确认是同步的。

**行情。** `subscribe(symbols)` 接收目标与持仓列表，`poll()` 返回 `ashare.paper.source.Batch` 或暂时无数据的 `None`。行号按 `Batch.symbols` 解释，缺省按订阅顺序。`ashare.paper.market.normalize` 可将行情记录转换为 `paperbroker.COLUMNS` 约定的 18 列定点快照。调度器按北京时间交易时段与 `at`、`until`、`rebalance_seconds` 推进。先卖后买，按可用现金、板块最小申报量和步长分配数量，通过原生费用接口计入最低佣金。非 A 股市场的合约乘数、多币种、做空和交易时段仍需各自执行与对账规则。

## 风控与对账

`RiskGuard(adapter, config, hooks, clock=..., audit_path=...)` 先依次调用 `on_before_order`。返回 `None` 否决并记日志，返回修改后的请求须保留客户号。随后检查禁止名单、可卖数量、价格偏离、单笔金额、含挂单的单股权重、每日笔数和滚动速率。金额、权重默认不限，其他默认值见上例。偏离按限价相对参考价计算，两者齐备时生效。数值上限传 `null` 可关闭。拒单抛出携带规则和原因的 `RiskRejectedError`。守卫可用 `pause()`、`resume()` 控制申报，人工调用 `cancel_all()` 会向柜台发出撤单请求，仍须查询确认。

- `is_live=True` 默认演练。只有人工在账户配置中明确写入布尔值 `risk.dry_run=false` 才允许提交。模拟适配器未指定该开关时可以撮合。命令行 `--dry-run` 对外部账户强制演练，对内置模拟账户使用账本副本，均不写账户目录。
- 演练记录 `dry_run` 后返回客户号。实际申报前先写 `sending`，返回编号后写 `submitted` 并调用 `on_after_order`。同日重启从审计恢复计数。柜台响应中断时，同号重试先查订单，未确认前不重发。成交、结算和错误通知分别经 `on_fill`、`on_day_settled`、`on_error`。
- 插件日终写 `days/<日>.json`、`reports/<日>.json` 和 `latest.json`。v2 与 `runner.report` 一致，交易日在 `account.day`，全量持仓行号为稳定证券 ID，金额为万分之一元。原有 v3 归档使用显式 `symbol_id`。未成交目标沿用 `ops/runs` 和 `carry_blocked`。
- `daily reconcile` 用实际目标和研究面板重跑 `panelbt`，分解价格、费用税收、成交残余、分红和资金流。未解释差额按开户资金归一化。成交丢失、资金流水缺失和权益不一致须排查。该影子回测只负责归因，真实柜台交割单核对和次日交易授权仍由接入方负责。

## 联调清单

1. 先在隔离账户核对开户资金、持仓、费用、证券代码、交易日和时钟。验证断线后无自动重连，重连由上层管理会话号、次数和当日订单恢复。
2. 逐时段核对集合竞价、连续竞价、午休、收盘、停牌、涨跌停和实际盘口档数。记录柜台真实流控阈值及客户号跨日有效性。
3. 验证查询为空、查询失败、重复推送、迟到成交、撤单未成、部分成交后撤单、拒单、提交超时及重启重放。核对同号无重复申报。
4. 演练暂停、全撤和恢复，核对当日交割、未成交顺延、公司行为和影子归因。正式接入前由账户负责人核实券商授权及申报限额。仓库测试仅使用模拟柜台与测试行情。
