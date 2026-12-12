# BTC 5 分钟涨跌预测研究指南

本框架已完整打通 BTC（及主流币安 USDT 品种）5 分钟级数据聚合、真实规则回测与严格防前视的涨跌预测研究链路，核心模块包括：

1. **多周期分钟聚合**：`ashare.data.crypto.minute`（`aggregate`、`resampled_bars`、`parse_interval`）；
2. **5 分钟回测市场**：`ashare.backtest.crypto.crypto_minute_market`（现货与 U 本位永续）；
3. **预测研究工具包**：`ashare.factor.prediction`（标签、防泄露切分、向量化指标、并行阈值扫描与因果自检）。

## 1. 数据聚合、只读外部引用与 5 分钟市场构建

### 1.1 只读引用高颗粒度 BTC / Polymarket 数据（`crypto_btc5m`）

本地若已有币安 1s/1m 现货归档及 Polymarket 5m 历史合约/L2 盘口目录，可通过 git 忽略的指针 `data/crypto_btc5m/LOCATION.json` 零拷贝只读挂载，由 `ashare.data.crypto.btc5m` 统一加载（绝不修改来源目录）：

```python
from ashare.data.crypto import btc5m
from ashare.backtest.crypto import crypto_minute_market

info = btc5m.status()
# 1) 币安 1m/5m 现货 K 线（2024-01 ~ 2026-12-05）与 1s 秒线（2026-08 ~ 2026-12-05）
bars_5m = btc5m.load_spot_bars("2026-11-01", "2026-12-06", interval="5m")
bars_1s = btc5m.load_spot_bars("2026-11-28T18:00:00", "2026-12-06", interval="1s")
# 2) Polymarket 5m 历史合约结算（含 Chainlink 60s TWAP 参考价与费率）
contracts = btc5m.load_polymarket_contracts("2026-09-01", "2026-12-06", twap_window_s=60)
# 3) 双边 L2 盘口深度曲线（1,112.8 万条快照，支持 lazy=True 惰性扫描）与逐笔成交
l2_lf = btc5m.load_polymarket_l2("2026-11-28T18:00:00", "2026-12-06", lazy=True)
trades = btc5m.load_polymarket_trades("2026-12-03T08:00:00", "2026-12-03T09:00:00")
# 4) 直接接入 5 分钟回测市场
mkt_spot = crypto_minute_market(["BTCUSDT"], "2026-11-01", "2026-12-06", kind="spot", interval="5m", frames={"BTCUSDT": bars_5m})
```

### 1.2 从 `crypto_minute` 归档聚合与永续市场构建

`ashare.data.crypto.minute` 支持将 `crypto_minute` 1 分钟归档（或内存 1m DataFrame）无损聚合到 `"1m" / "5m" / "15m" / "30m" / "1h"`，并在缺分钟时显式标记 `complete=False`，默认在回测构建期拒绝不完整 bar：

```python
from ashare.backtest.crypto import crypto_minute_market

# 从本地已同步的 crypto_minute + hourly_ds（或离线 frames）构建 BTC 5m U 本位永续市场
mkt = crypto_minute_market(
    ["BTCUSDT"],
    "2024-01-01T00:00:00",
    "2025-01-01T00:00:00",
    kind="usdm",
    interval="5m",
    hourly_ds=ds,           # 可选：提供真实历史资金费与合约规格；亦可传 funding_rates=0.0001
    fee_rate=0.0002,        # 可选：覆盖默认吃单费率做 maker/VIP 敏感性分析
    assume="conservative",
)
```

关键口径与防前视守则：
- **唯一移位**：`panelbt` 在 bar 左端按 `open[t]` 撮合，`mkt.signal_prices[t] == close[t-1]`（首行 NaN）；在 `close[t]` 产生的预测信号通过 `positions_to_targets(..., lag=1)` 在 `open[t+1]` 成交。
- **精确 8h 资金费边界**：资金费仅落在真实结算右边界子 bar（如 UTC `07:55`、`15:55`、`23:55` 的 5m bar），绝不均摊到每根 5m bar。
- **5 分钟标记价强平与年化口径**：U 本位强平按 5 分钟标记价 OHLC 实时检测；`mkt.periods_per_year == 105_120`（`365 × 288`），`mkt.daily_result(res)` 按 UTC 自然日归并并统计每日 bar 数。
- **5 分钟微结构数据对齐**：已有 `ashare.data.crypto.metrics` 同样采用 `300_000 ms`（5m）网格与 `available_at`，可直接按时间戳与 5m K 线左对齐拼接。

## 2. 涨跌预测研究流水线（`ashare.factor.prediction`）

```python
import panelops as po
from ashare.factor.prediction import (
    assert_causal,
    direction_labels,
    evaluate_predictions,
    forward_returns,
    funding_rates_from_market,
    purged_walk_forward,
    sweep_thresholds,
)

# 1) 构建特征并通过前缀截断因果自检（零前视）
close = mkt.arrays["close"][:, 0]
def make_score(d):
    c = d["close"][:, None]
    r = c.copy(); r[0] = float("nan"); r[1:] = c[1:] / c[:-1] - 1.0
    med = po.ts_median(r, 288)
    mad = po.ts_mad(r, 288)
    return ((r - med) / mad)[:, 0]

assert_causal(make_score, {"close": close})
score = make_score({"close": close})

# 2) 构建严格可交易未来收益与方向标签（open[t+1] -> open[t+1+h]，含精确区间资金费扣除）
fr = funding_rates_from_market(mkt)[:, 0]
fwd = forward_returns(mkt.arrays["open"][:, 0], close, horizon=3, execution="open", funding_rate=fr)
y = direction_labels(fwd, deadzone=0.0002)

# 3) 防泄露 Walk-Forward 切分（默认 purge = horizon，支持额外 embargo）
splits = purged_walk_forward(len(close), train_size=288 * 90, test_size=288 * 30, horizon=3, embargo=6)

# 4) 向量化预测评估（精确并列 ROC-AUC、IC、Newey-West HAC、无重叠相位 t 检验、十分位收益差）
rep = evaluate_predictions(score, fwd, labels=y, horizon=3)

# 5) 滞回阈值 + 恒定内存并行扫描（底层调用 panelbt.run_batch_summary）
grid = [
    dict(enter_long=el, exit_long=xl, enter_short=-el, exit_short=-xl, size=1.0)
    for el in (1.5, 2.0, 2.5, 3.0)
    for xl in (0.0, 0.5, 1.0)
]
rows = sweep_thresholds(mkt, score, grid, rebalance="on_change")
```

## 3. 700,000 bar（约 6.66 年 BTC 5m）实测性能（Apple M5 Pro）

| 阶段 | 耗时 | 说明 |
|---|---:|---|
| `crypto_minute_market` 构建（USDM + 8h 资金费 + 5m 强平） | **94.8 ms** | 整点规则查询 + $O(T)$ 映射，诊断段不膨胀 |
| `panelops` 滚动特征（`ts_median` + `ts_mad` + `ts_rank`，`w=288`） | **19.7 ms** | 相对基线 543 ms 提速 **27.6×**，逐位一致 |
| `forward_returns` + `direction_labels` + `evaluate_predictions` | **193.3 ms** | 含 70 万点 ROC-AUC、Spearman IC、HAC 与相位检验 |
| `sweep_thresholds` K=64（完整币安永续规则，稀疏目标 + `run_batch_summary`） | **760.9 ms** | 11.9 ms/策略（低换手策略纯内核仅 **4.7 ms/策略**） |
| `sweep_thresholds` K=256（约 3,800 万笔撮合） | **3.24 s** | 12.7 ms/策略，免分配 `(K, T)` 巨型日张量 |
