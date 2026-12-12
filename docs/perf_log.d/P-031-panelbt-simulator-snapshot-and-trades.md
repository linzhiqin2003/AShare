# P-031 `Simulator` 零堆分配步进、惰性市场摘要、零拷贝快照编解码与 `Trade` 直构

- 提交：合入 `main`（基于 `c1fc005`）。
- 手段：消除跨语言边界分配、算法查表与惰性求值。
  1. `codec.rs`：`crc32` 从逐位循环改为 `const` Slice-by-4 查表；新增 `put_slice`/`put_option_slice`。`Stepper::encode` 预估容量并彻底消除 32 处 `.clone()`/`.to_vec()`，快照字节流与 `PBTSTEP2/3/4` 格式逐字节完全一致。
  2. `Settings.vectors` 改为固定数组 `[&[f64]; 16]`，`Simulator` 的 `floats`/`masks`/`vectors` 改为栈定长数组，`with_market!` 在现货路径上实现零堆 `Vec` 分配。
  3. `Simulator` 新增聚合方法 `state_info(legacy_wallet)`：将 `scalars` + `pending` + `wallet` 合并为单次 PyO3 调用，现货账户完全跳过面板借用，空 `pending`/`entry_price` 复用只读空数组缓存；`step` 直接返回精确长度 `PyTuple`，Python 侧以 `DayRecord._make` 构造，消除额外 `self.day` 跨界调用与列表切片；`State` 启用 `slots=True` 与直写槽位构造。
  4. `_market_digest` 在 `full=True` 时改用 `memoryview(flat).cast("B")` 零拷贝送入 `blake2b`，并在 `Simulator` 中惰性计算（仅在首次 `snapshot()`/`restore()` 时计算一次并缓存）。
  5. `Trade` / `DelistEvent` / `LiquidationEvent` / `ExpiryEvent` 启用 `slots=True`；`output_dict` 与 `batch_dict` 新增 `TradeFactory`，在 Rust 侧直接通过 `object.__new__` 与槽位描述符构造真实 `Trade` dataclass 实例，省去数十万个临时 Python 9-tuple 与 `dict(reasons)`。

## 独立配对计时（相对 `c1fc005`，交替 AB/BA）

| 场景 | 之前 | 之后 | 倍数 | 逐位一致 |
|---|---:|---:|---:|---|
| `sim_init_full`（4000×5500 `fingerprint="full"`） | 688.73 ms | 0.161 ms | **4269×** | OK |
| `sim_state_step_4000`（4000 次 `state` + `step(None)`） | 20.55 ms | 6.90 ms | **2.98×** | OK |
| `sim_snapshot_roundtrip`（快照 + 恢复） | 27.71 ms | 12.59 ms | **2.20×** | OK |
| `record_trades_d100`（4000×5500 日调 100 股，约 40 万笔成交） | 293.52 ms | 110.81 ms | **2.65×** | OK |
| `record_trades_m100`（4000×5500 月调 100 股） | 21.15 ms | 11.09 ms | **1.91×** | OK |

- 一致性：快照二进制与旧版逐字节兼容，全部 `test_step.py` 与 `test_crypto_wallets*` 通过；`Trade` 保持标准 `@dataclass(frozen=True, slots=True)`，兼容 `is_dataclass`/`astuple`/`asdict`/`replace`。
- 回归测试：`codec::tests::crc32_matches_zlib`（含 0..33 字节余数与 4 KB 逐位对照）、`test_p031_simulator_lazy_digest_state_info_and_trade_dataclass_api`。
