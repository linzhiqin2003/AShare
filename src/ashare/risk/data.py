"""独立于真实数据层的最小读取协议及统一字段表。"""

import mmap
from dataclasses import dataclass
from typing import Protocol

import numpy as np

FIELDS = {
    "close": "未复权收盘价，元，收盘可知",
    "adj_factor": "当日可知的累计复权因子，不能用未来修订值",
    "total_mv": "总市值，元",
    "circ_mv": "流通市值，元",
    "turnover_rate": "日换手率，小数（1% 输入 0.01）",
    "pb": "市净率，倍；允许负值，零视为缺失",
    "pe_ttm": "滚动市盈率，倍；允许负值，零视为缺失",
    "industry": "申万一级行业整数编码，未知使用 -1",
    "is_suspended": "当天是否停牌，布尔",
    "is_listed": "当天是否上市，布尔；包含退市证券",
    "risk_free": "可选，无风险日收益，小数；缺省为零",
}


class _CastView:
    """保留紧凑的只读底层数组，仅将实际读取的切片转成模型使用的类型。"""

    def __init__(self, raw, dtype):
        self._raw = raw
        self.dtype = np.dtype(dtype)
        self.shape = raw.shape

    def __len__(self):
        return len(self._raw)

    def __getitem__(self, index):
        result = np.asarray(self._raw[index], dtype=self.dtype)
        result.flags.writeable = False
        return result

    def __array__(self, dtype=None, copy=None):
        if copy is False:
            raise ValueError("转换字段类型需要复制")
        result = np.asarray(self[:], dtype=dtype)
        result.flags.writeable = False
        return result


def _readonly_field(value, dtype):
    raw = np.asarray(value)
    # 只读标志仅保护当前视图，须追溯到不可写的缓冲区才能与调用方共享。
    base = raw
    while isinstance(base, (np.ndarray, memoryview)):
        if isinstance(base, memoryview):
            base = base.obj
        elif not base.flags.writeable and base.base is not None:
            base = base.base
        else:
            break
    if not isinstance(base, (bytes, mmap.mmap)) or not memoryview(base).readonly:
        # 对象数组要立即提取数值，浅拷贝仍会引用调用方的可变对象。
        raw = np.array(
            raw, dtype=dtype if raw.dtype.hasobject else raw.dtype, copy=True
        )
    else:
        raw = raw.view()
    raw.flags.writeable = False
    return raw if raw.dtype == dtype else _CastView(raw, dtype)


class PanelSource(Protocol):
    dates: np.ndarray
    symbols: tuple[str, ...]
    version: str

    def __getitem__(self, field: str) -> np.ndarray | _CastView: ...


@dataclass
class MemoryPanel:
    dates: np.ndarray
    symbols: tuple[str, ...]
    version: str
    fields: dict[str, np.ndarray | _CastView]

    def __post_init__(self):
        self.dates = np.asarray(self.dates).astype(str)
        self.symbols = tuple(map(str, self.symbols))
        if self.dates.ndim != 1 or np.any(self.dates[1:] <= self.dates[:-1]):
            raise ValueError("dates: 必须严格升序")
        if len(set(self.symbols)) != len(self.symbols) or not self.symbols:
            raise ValueError("symbols: 必须非空且唯一")
        self.fields = {k: self._freeze(v) for k, v in self.fields.items()}
        for key, a in self.fields.items():
            if a.shape != (len(self.dates), len(self.symbols)):
                raise ValueError(f"{key}: 必须为 T×N")

    @staticmethod
    def _freeze(value):
        a = np.array(value, copy=True)
        a.flags.writeable = False
        return a

    def __getitem__(self, field):
        return self.fields[field]


class _ReadOnlyPanel(MemoryPanel):
    @staticmethod
    def _freeze(value):
        # risk_inputs 已核实缓冲区的所有权并冻结字段。
        return value


def adjusted_returns(source, end):
    """只读取截至 end 的前缀；每块多取前一日以覆盖块间收益。"""
    close, adj, listed = source["close"], source["adj_factor"], source["is_listed"]
    stop = slice(None, end + 1).indices(len(close))[1]
    shape = (stop, close.shape[1])
    if stop < 2:
        return np.full(shape, np.nan)
    for first in range(1, stop, 256):
        last = min(first + 256, stop)
        rows = slice(first - 1, last)
        price = np.asarray(close[rows], dtype=float) * np.asarray(
            adj[rows], dtype=float
        )
        if first == 1:
            # 与原价格面板保持同一内存顺序，供下游 NumPy 按原顺序归约。
            r = np.full_like(price, np.nan, shape=shape)
        valid = (price > 0) & np.isfinite(price) & np.asarray(listed[rows], dtype=bool)
        block = r[first:last]
        np.divide(price[1:], price[:-1], out=block, where=valid[1:] & valid[:-1])
        block -= 1
        del price
    return r


def _wide_listing_panel(days, symbols):
    # 小面板和窄面板保留 NumPy 整体累计，避免逐行调用的开销。
    return symbols >= 2048 and days * symbols >= 1024 * 1024


def _listing_ages(source, end):
    """用最终的 int32 缓冲区累计上市日数，避免 cumsum 内部再升型整份输入。"""
    listed = source["is_listed"]
    ages = np.empty((end, listed.shape[1]), dtype=np.int32)
    wide = _wide_listing_panel(*ages.shape)
    for first in range(0, end, 256):
        rows = slice(first, min(first + 256, end))
        ages[rows] = np.asarray(listed[rows], dtype=bool)
        if wide:
            # 趁这一块仍在缓存里，按连续行推进同一列的 int32 前缀和。
            for i in range(max(first, 1), rows.stop):
                np.add(ages[i - 1], ages[i], out=ages[i])
    if wide:
        return ages
    return np.cumsum(ages, axis=0, dtype=np.int32, out=ages)
