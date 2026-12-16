"""分组回测的入口：全市场因子矩阵 → 股票池 → 权重 → 分组与多空 → 绩效、风险暴露和图。

口径见 `docs/GROUP_BACKTEST.md`。时点：因子第 t 行只用到 t 日收盘及以前的数据，t+1 日成交
（`trade_at="open"` 按开盘价，`"close"` 按收盘价），持有到 t+2 日同一时点。结果按成交日记账。
"""

import mmap
import threading
from contextlib import ExitStack
from dataclasses import dataclass, field

import numpy as np
import panelbt
import panelops
from panelbt.markets.ashare import price_permissions

from ..windows import IS, TEST, VALIDATION  # noqa: F401
from . import metrics, plot, portfolio
from .rank_ic import cumulative as _rank_ic_cumulative
from .rank_ic import series as _rank_ic_series

UNIVERSES = {
    "TOP800": ("member_csi300", "member_csi500"),
    "TOP1800": ("member_csi300", "member_csi500", "member_csi1000"),
    "ALL": (),
}
# 用大池时一并检测的小池。
NESTED = {"ALL": ("TOP1800", "TOP800"), "TOP1800": ("TOP800",), "TOP800": ()}
FIELDS = (
    "open",
    "close",
    "adj_factor",
    "upper_limit",
    "lower_limit",
    "total_market_cap",
    "industry",
    "is_listed",
    "is_suspended",
    "has_quote",
    "can_buy_open",
    "can_sell_open",
    "member_csi300",
    "member_csi500",
    "member_csi1000",
)
# 中证1000 的成分数据从 2014 年 11 月才有；涉及 TOP1800 的回测统一从这一天起算。
TOP1800_START = "20150101"
PERIODS = 240  # 一年按 240 个交易日


def universe_mask(panel, name, start=None):
    """股票池的 (T, N) 布尔面板。`start`（YYYYMMDD）之前的行为空；TOP1800 固定从
    `TOP1800_START` 起，且在中证1000 有成分数据之前为空。"""
    mask = _members(panel, name)
    if name == "TOP1800":
        start = max(start or "", TOP1800_START)
    if start:
        mask[np.asarray(panel.dates) < start] = False
    return mask


def _aligned_members(listed, parts):
    return (
        len(parts) >= 2
        and listed.ndim == 2
        and listed.flags.c_contiguous
        and all(p.shape == listed.shape and p.flags.c_contiguous for p in parts)
    )


def _members(panel, name):
    if name not in UNIVERSES:
        raise ValueError(f"universe 只能是 {tuple(UNIVERSES)}，得到 {name!r}")
    listed = np.asarray(panel["is_listed"], dtype=bool)
    if name == "ALL":
        return listed.copy()
    parts = [np.asarray(panel[f], dtype=bool) for f in UNIVERSES[name]]
    if listed.size >= 64 * 1024 and _aligned_members(listed, parts):
        # 直接合并到结果，不把所有成分表另堆成三维数组。覆盖取决于原始成分。
        mask = np.logical_or(parts[0], parts[1])
        for part in parts[2:]:
            np.logical_or(mask, part, out=mask)
        covered = np.logical_and.reduce([p.any(axis=1) for p in parts])
        mask &= listed
        mask[~covered] = False
        return mask
    # 小表保留归约，其他布局保留原有步长和广播规则。
    mask = np.logical_or.reduce(parts)
    covered = np.logical_and.reduce([p.any(axis=1) for p in parts])
    return mask & listed & covered[:, None]


def industry_groups(panel):
    """申万一级行业编码 → 0 起的连续组号；没有行业的为 -1。"""
    code = np.asarray(panel["industry"]).astype(np.int64)
    known = np.unique(code[code > 0])
    out = np.searchsorted(known, code)
    return np.where(code > 0, out, -1)


def _adjusted(panel, name):
    """复权价；停牌或缺价的日子沿用上一个有效价（持仓在停牌期间收益为 0，复牌时一次体现）。"""
    # ufunc 以 float64 运算，但不先把两份输入各展开成完整的 float64 副本。
    px = np.multiply(panel[name], panel["adj_factor"], dtype=np.float64)
    px[~(np.isfinite(px) & (px > 0))] = np.nan
    return panelops.ts_ffill(np.ascontiguousarray(px))


def _forward_return(price):
    """第 s 行：s 日到 s+1 日同一时点的收益；最后一行为 NaN。"""
    out = np.full(price.shape, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        np.divide(price[1:], price[:-1], out=out[:-1])
        out[:-1] -= 1.0
    return out


def close_masks(panel):
    """收盘价成交的可买、可卖：未停牌且有行情；收盘在涨停价不能买，在跌停价不能卖。"""
    close = np.asarray(panel["close"], dtype=np.float64)
    up = np.asarray(panel["upper_limit"], dtype=np.float64)
    down = np.asarray(panel["lower_limit"], dtype=np.float64)
    stop = np.asarray(panel["is_suspended"], dtype=bool) | ~np.asarray(
        panel["has_quote"], dtype=bool
    )
    with np.errstate(invalid="ignore"):
        return price_permissions(close, up, down, stop)


class _Until:
    """面板截到第 stop 行为止的只读视图：之后的行在回测里读不到。"""

    def __init__(self, panel, stop, first=0):
        self._panel, self._stop, self._first = panel, stop, first
        self.dates = np.asarray(panel.dates)[first:stop]
        self.symbols = panel.symbols

    def __getitem__(self, name):
        return self._panel[name][self._first : self._stop]

    @property
    def shape(self):
        return len(self.dates), len(self.symbols)


def _shift(x):
    """信号行 → 成交行：整体下移一行，第一行为空。"""
    out = np.full(x.shape, np.nan)
    out[1:] = x[:-1]
    return out


def _factor_window(x):
    """只对底层缓冲区不可写的连续数组免拷贝；flags 本身不能排除可写别名。"""
    if x.flags.c_contiguous and not x.flags.writeable:
        base = x
        while isinstance(base, (np.ndarray, memoryview)):
            if isinstance(base, memoryview):
                # toreadonly() 只限制该视图，必须继续追到真实缓冲区所有者。
                base = base.obj
            else:
                if base.flags.writeable or base.base is None:
                    break
                base = base.base
        if isinstance(base, (bytes, mmap.mmap)) and memoryview(base).readonly:
            return x
    return x.copy(order="C")


@dataclass
class GroupBacktest:
    """一个股票池的结果。`subs` 是嵌套小池的同样结果。"""

    universe: str
    trade_at: str
    n_groups: int
    dates: np.ndarray
    group_pnl: np.ndarray  # (n_groups, T)，第 0 行是 top 组
    pnl: dict  # 名字 → 日盈亏：long_short、top，可选 weights
    turnover: dict
    exposure: dict  # 风险因子 → 多空组合的逐日暴露
    by: str = "year"
    subs: dict = field(default_factory=dict)
    holdings: dict | None = None
    # 名字 → 逐日 RankIC：long_short（全池）、top（top 1/10 组内）
    rank_ic: dict | None = None

    @property
    def weights_only(self):
        return "long_short" not in self.pnl

    def _require_book(self, name):
        if self.weights_only and name != "weights":
            raise ValueError(
                "weights_only=True 时仅有 weights 组合，无法使用分组或多空结果"
            )

    def table(self, name="long_short", by=None):
        """绩效表：行是年份或季度加全历史，列是 return、sharpe、turnover、maxdrawdown、margin。"""
        self._require_book(name)
        return metrics.summary_table(
            self.pnl[name], self.turnover[name], self.dates, by or self.by, PERIODS
        )

    def curves(self, name="long_short"):
        self._require_book(name)
        return metrics.curves(self.pnl[name])

    def exposure_mean(self):
        return {k: float(np.nanmean(v)) for k, v in self.exposure.items()}

    def rank_ic_mean(self):
        """两个 RankIC 序列的全历史均值；没有算 RankIC 时返回 None。"""
        if not self.rank_ic:
            return None
        mean = {}
        for name, values in self.rank_ic.items():
            if np.isfinite(values).any():
                value = float(np.nanmean(values))
                mean[name] = value if np.isfinite(value) else None
            else:
                mean[name] = None
        return mean

    def chart(self, title=None, weights_line=None, long_only=False):
        """分组累计盈亏线和多空线的 SVG。

        `weights_line` 默认在算了全池权重组合时画出。`long_only=True` 时把纯多头
        top 10%（只支持 10 分组，第 1 组就是 top 10%）从分组线里拿出来，单独用绿色
        实线画在多空线旁边；默认保持原来的画法，公开输出逐位不变。
        """
        self._require_book("long_short")
        extra = None
        show = ("weights" in self.pnl) if weights_line is None else weights_line
        if show:
            if "weights" not in self.pnl:
                raise ValueError("没有全池权重组合：运行时传 weights_portfolio=True")
            extra = {"weights": np.cumsum(np.nan_to_num(self.pnl["weights"]))}
        long_only_line = None
        groups = self.group_pnl
        labels = None
        if long_only:
            if self.n_groups != 10:
                raise ValueError("long_only 只支持 n_groups=10（第 1 组即 top 10%）")
            long_only_line = np.cumsum(np.nan_to_num(self.pnl["top"]))
            groups = self.group_pnl[1:]
            labels = [f"G{i + 2}" for i in range(self.n_groups - 1)]
        return plot.pnl_chart(
            [np.cumsum(np.nan_to_num(g)) for g in groups],
            np.cumsum(np.nan_to_num(self.pnl["long_short"])),
            self.dates,
            title=self.universe if title is None else title,
            extra=extra,
            long_only=long_only_line,
            group_labels=labels,
        )

    def rank_ic_chart(self, title=None):
        """累计 RankIC 的 SVG：多空（全池）与 top 10%（组内）两条线。"""
        if not self.rank_ic:
            raise ValueError("没有 RankIC：运行时传 rank_ic=True")
        series = {
            (
                "L/S 多空 RankIC" if name == "long_short" else "Top 10% 多头 RankIC"
            ): _rank_ic_cumulative(values)
            for name, values in self.rank_ic.items()
        }
        return plot.rank_ic_chart(
            series,
            self.dates,
            title=f"{self.universe} 累计 RankIC" if title is None else title,
        )

    def to_dict(self):
        out = {
            "universe": self.universe,
            "trade_at": self.trade_at,
            "n_groups": self.n_groups,
        }
        for name in ("weights",) if self.weights_only else ("long_short", "top"):
            out[name] = self.table(name).to_dicts()
        out["exposure_mean"] = self.exposure_mean()
        if self.rank_ic:
            out["rank_ic_mean"] = self.rank_ic_mean()
        if self.subs:
            out["subs"] = {k: v.to_dict() for k, v in self.subs.items()}
        return out

    def text(self):
        """两张绩效表和风险暴露均值的纯文本。"""
        lines = [f"{self.universe}  trade_at={self.trade_at}  n_groups={self.n_groups}"]
        for name in ("weights",) if self.weights_only else ("long_short", "top"):
            lines += ["", name, _format(self.table(name))]
        if self.exposure:
            lines += ["", "risk exposure (mean)"]
        lines += [f"  {k:<12}{v:>10.4f}" for k, v in self.exposure_mean().items()]
        mean_ic = self.rank_ic_mean()
        if mean_ic:
            lines += ["", "rank_ic (mean)"]
            lines += [
                f"  {k:<12}{('—' if v is None else f'{v:.4f}'):>10}"
                for k, v in mean_ic.items()
            ]
        for sub in self.subs.values():
            lines += ["", "-" * 60, sub.text()]
        return "\n".join(lines)

    def html(self, long_only=False):
        """所有股票池的图和表拼成一页（自包含，不依赖外部文件）。"""
        parts = [
            "<meta charset='utf-8'><style>body{font:14px -apple-system,Helvetica,Arial,sans-serif;"
            "margin:24px;color:#222}table{border-collapse:collapse;margin:8px 32px 24px 0}"
            "td,th{padding:3px 10px;text-align:right;border-bottom:1px solid #eee}"
            "th{color:#666;font-weight:500}.t{display:inline-block;vertical-align:top}</style>"
        ]
        for res in (self, *self.subs.values()):
            parts.append(res.chart(long_only=long_only))
            if res.rank_ic:
                parts.append(res.rank_ic_chart())
            for name in ("long_short", "top"):
                parts.append(
                    f"<div class='t'><b>{name}</b>{_html_table(res.table(name))}</div>"
                )
        return "\n".join(parts)


def _cells(frame):
    rows = [list(frame.columns)]
    for r in frame.iter_rows():
        period, ret, sharpe, turn, dd, margin = r
        rows.append(
            [
                period,
                "" if ret is None else f"{ret:.2%}",
                "" if sharpe is None else f"{sharpe:.2f}",
                "" if turn is None else f"{turn:.2%}",
                "" if dd is None else f"{dd:.2%}",
                "" if margin is None else f"{margin:.1f}",
            ]
        )
    return rows


def _format(frame):
    return "\n".join(
        "  " + r[0].ljust(8) + "".join(c.rjust(13) for c in r[1:])
        for r in _cells(frame)
    )


def _html_table(frame):
    head, *body = _cells(frame)
    cell = "".join
    return (
        "<table><tr>"
        + cell(f"<th>{c}</th>" for c in head)
        + "</tr>"
        + cell("<tr>" + cell(f"<td>{c}</td>" for c in r) + "</tr>" for r in body)
        + "</table>"
    )


def run(
    factor,
    panel,
    universe,
    *,
    trade_at="open",
    trade_limitation=True,
    n_groups=10,
    group_neutralize=None,
    vector_neut=None,
    decay=0,
    rebalance=1,
    record_holdings=False,
    by="year",
    weights_portfolio=False,
    weights_only: bool = False,
    sub_universes=True,
    rank_ic=False,
    window=IS,
):
    """分组回测。`factor` 是在全市场上算好的 (T, N) 因子矩阵，行列与 `panel` 对齐，值越大越做多。

    - universe：`"TOP800"`（沪深300 + 中证500）、`"TOP1800"`（再加中证1000）、`"ALL"`。
      `TOP1800` 从 2015-01-01 起回测（带的 `TOP800` 小池同样）。
    - trade_at：`"open"` 或 `"close"`，都是信号日的下一个交易日成交。
    - trade_limitation：停牌不交易；涨停只能卖、跌停只能买；冻结的持仓占着额度。
    - group_neutralize：`None`、`"industry"`、`"cap"`、`"cap+industry"`，在全市场上做。
    - rebalance：正整数交易日数；窗口首日为第一个信号日，下一交易日成交，验证单独起算。
    - record_holdings：可选记录主池多空的稀疏实际持仓，仅保存调仓成交日。
    - vector_neut：一个或一组 (T, N) 风险向量，依次做截面正交。
    - weights_portfolio：另算一个直接按全池归一化权重持仓的多空组合。
    - weights_only：仅计算全池权重组合，省去分组、多空和暴露，不支持持仓快照及 RankIC。
    - sub_universes：用大池时把嵌套的小池各跑一遍，放在结果的 `subs` 里。
    - rank_ic：额外算逐日 RankIC（全池一条、top 1/10 组内一条），存到
      `result.rank_ic`；默认不算，免得给批量回测增加开销。

    - window：`(起, 止)`，YYYYMMDD，含起不含止，默认样本内 `IS`（2016-01-01 至 2025-01-01）。
      止日及以后的行情、因子一概不读；起日之前的数据只用来算滚动窗口，不产生持仓。
      样本外窗口 `VALIDATION`、`TEST` 要显式传入才会用到。

    `panel` 需要 `FIELDS` 里的字段（`ashare.data.open().panel(FIELDS)`）。分不出 `n_groups`
    组的交易日会抛 `GroupingError`。调用期间不要修改任何输入（包括共享底层内存的
    其他视图）；内核会释放 GIL。有效窗口的因子独立复制，底层缓冲区不可写的连续输入
    （如只读 mmap）免拷贝；其他传入内核的视图临时只读。
    """
    prepared = _prepare(**locals())
    return prepared.finish(
        panelbt.run_group_weights(*prepared.args, **prepared.options)
    )


_PANEL_SENTINEL = ("__panel__",)
_DEFAULT_PRICE_BUDGET = 512 * 1024**2


def _readonly_array(arr):
    arr.flags.writeable = False
    return arr


def _readonly_pair(pair):
    a, b = pair
    a.flags.writeable = False
    b.flags.writeable = False
    return a, b


class SharedCache:
    """跨 `run_many` 批次复用只读市场状态与价格/暴露缓存的上下文管理器。

    仅缓存严格由同一 `panel` 派生的不可变对象（市值对数、股票池掩码、收盘涨跌停权限、
    连续价格视图、RankIC 远期收益、以及 `GroupExposureCache` 与受预算约束的
    `with_prices` 块）；不保存单次调用的因子矩阵或中性化向量，杜绝跨批内存泄漏与
    `id()` 复用污染。作用域内不得修改 `panel` 底层数组，结束后通过 `with` 退出或
    `close()` 立即释放内存并归还只读借用锁。
    """

    def __init__(self, panel=None, *, price_budget: int = _DEFAULT_PRICE_BUDGET):
        if (
            isinstance(price_budget, bool)
            or not isinstance(price_budget, int)
            or price_budget < 0
        ):
            raise ValueError("price_budget 必须为非负整数")
        self._panel = panel
        self._lock = threading.RLock()
        self._entries: dict = {}
        self._bound: dict = {}
        self._budget = price_budget
        self._stack = ExitStack()
        self._active = 0
        self._closed = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def close(self):
        """释放全部缓存与价格只读借用锁；可幂等重复调用。"""
        with self._lock:
            if self._closed:
                return
            if self._active > 0:
                raise RuntimeError(
                    "SharedCache 仍有正在执行的 run_many 调用，无法提前关闭"
                )
            self._closed = True
            try:
                self._stack.close()
            finally:
                self._bound.clear()
                self._entries.clear()
                self._panel = None

    def _enter_call(self, panel):
        with self._lock:
            if self._closed:
                raise ValueError("SharedCache 已关闭，不可继续复用")
            if self._panel is None:
                self._panel = panel
            elif panel is not self._panel:
                raise ValueError("SharedCache 只能用于同一个 panel 实例")
            self._active += 1

    def _exit_call(self):
        with self._lock:
            self._active -= 1

    def get_or_create(self, key, build):
        with self._lock:
            if self._closed:
                raise ValueError("SharedCache 已关闭，不可继续复用")
            if key not in self._entries:
                self._entries[key] = build()
            return self._entries[key]

    def bind_prices(self, cache, price, execution_start, *, weights_only, size):
        with self._lock:
            if self._closed:
                raise ValueError("SharedCache 已关闭，不可继续复用")
            bound = self._bound.get(cache)
            if bound is not None:
                return bound
            if size > 0 and size <= self._budget:
                bound = self._stack.enter_context(
                    cache.with_prices(price, execution_start, weights_only=weights_only)
                )
                self._bound[cache] = bound
                self._budget -= size
                return bound
            return cache


def _prepare(
    factor,
    panel,
    universe,
    *,
    trade_at="open",
    trade_limitation=True,
    n_groups=10,
    group_neutralize=None,
    vector_neut=None,
    decay=0,
    rebalance=1,
    record_holdings=False,
    by="year",
    weights_portfolio=False,
    weights_only: bool = False,
    sub_universes=True,
    rank_ic=False,
    window=IS,
    _shared=None,
    _call_shared=None,
):
    if not isinstance(weights_only, (bool, np.bool_)):
        raise ValueError("weights_only 必须为布尔值")
    if weights_only and (record_holdings or rank_ic):
        raise ValueError("weights_only=True 不支持 record_holdings 或 rank_ic")
    if trade_at not in ("open", "close"):
        raise ValueError("trade_at 只能是 'open' 或 'close'")
    if (
        isinstance(rebalance, (bool, np.bool_))
        or not isinstance(rebalance, (int, np.integer))
        or rebalance < 1
    ):
        raise ValueError("rebalance 必须为正整数")
    if n_groups not in (5, 10):
        raise ValueError("n_groups 只能是 5 或 10")
    if by not in ("year", "quarter"):
        raise ValueError("by 只能是 'year' 或 'quarter'")
    if universe not in UNIVERSES:
        raise ValueError(f"universe 只能是 {tuple(UNIVERSES)}，得到 {universe!r}")
    x = np.asarray(factor, dtype=np.float64)
    if x.shape != panel.shape:
        raise ValueError(f"factor 形状 {x.shape} 与面板 {panel.shape} 不一致")
    start, stop = (str(d) for d in window)
    if not start < stop:
        raise ValueError(f"window 的起日 {start} 要早于止日 {stop}")
    history = _Until(panel, int(np.searchsorted(np.asarray(panel.dates), stop)))
    dates = history.dates
    # 窗口之前不可能持仓；因子的中性化均为逐截面运算，不需要历史行。
    # 价格仍从全历史前填，风险因子单独保留所需的 240 行历史。
    first = int(np.searchsorted(dates, start))
    first = min(first, max(len(dates) - 1, 0))
    panel = _Until(history, len(dates), first)
    shared = {} if _shared is None else _shared
    call_shared = (
        (shared if isinstance(shared, dict) else {})
        if _call_shared is None
        else _call_shared
    )

    if isinstance(shared, SharedCache):
        reuse = shared.get_or_create
    else:

        def reuse(key, build):
            if key not in shared:
                shared[key] = build()
            return shared[key]

    def reuse_call(key, build):
        if key not in call_shared:
            call_shared[key] = build()
        return call_shared[key]

    x = reuse_call(
        ("factor", id(factor), first, len(dates)),
        lambda: _factor_window(x[first : len(dates)]),
    )
    if vector_neut is not None:
        many = isinstance(vector_neut, (list, tuple))
        cut = [
            reuse_call(
                ("vector", id(v), first, len(dates)),
                lambda v=v: np.asarray(v)[first : len(dates)],
            )
            for v in (vector_neut if many else [vector_neut])
        ]
        vector_neut = cut if many else cut[0]
    if group_neutralize not in (None, "industry", "cap", "cap+industry"):
        raise ValueError(f"无法识别的 group_neutralize 取值：{group_neutralize!r}")

    def make_logcap():
        logcap = np.array(panel["total_market_cap"], dtype=np.float64, copy=True)
        logcap[~(logcap > 0)] = np.nan
        with np.errstate(invalid="ignore", divide="ignore"):
            np.log(logcap, out=logcap)
        logcap.flags.writeable = False
        return logcap

    window_key = (first, len(dates))
    logcap = reuse(("logcap", window_key), make_logcap)
    industry = None
    if group_neutralize in ("industry", "cap+industry"):
        industry = panel["industry"]
    if not trade_limitation:
        can_buy = can_sell = None
    elif trade_at == "open":
        can_buy, can_sell = panel["can_buy_open"], panel["can_sell_open"]
    else:
        can_buy, can_sell = reuse(
            ("close-masks", window_key), lambda: _readonly_pair(close_masks(panel))
        )
    names = [universe, *(NESTED[universe] if sub_universes else ())]
    pool_start = max(start, TOP1800_START) if universe == "TOP1800" else start
    masks = [
        reuse(
            ("pool", window_key, name, pool_start),
            lambda name=name: _readonly_array(universe_mask(panel, name, pool_start)),
        )
        for name in names
    ]
    vectors = (
        []
        if vector_neut is None
        else (vector_neut if isinstance(vector_neut, (list, tuple)) else [vector_neut])
    )

    # ashare 显式指定信号行和成交行的错位；引擎不推断交易时点。
    def prices(name):
        if _shared is None:
            return history[name]

        def contiguous():
            raw = np.asarray(history[name])
            dtype = raw.dtype if raw.dtype in (np.float32, np.float64) else np.float64
            return np.ascontiguousarray(raw, dtype=dtype)

        return reuse(("prices", name, len(dates)), contiguous)

    args = (x, prices(trade_at), prices("close"), prices("adj_factor"), logcap, masks)
    # 旧入口把 <=1 的衰减视为不衰减，且接受 3.0 这类整数值。
    if decay <= 1:
        decay = 0
    elif int(decay) != decay:
        raise ValueError("decay 必须为整数")
    options = dict(
        signal_start=first,
        execution_start=first + 1,
        industry=industry,
        industry_zero_missing=True,
        vectors=vectors,
        can_buy=can_buy,
        can_sell=can_sell,
        n_groups=n_groups,
        neutralize=group_neutralize,
        decay=int(decay),
        weighted=weights_portfolio or weights_only,
        weights_only=weights_only,
        rebalance=rebalance,
        record_holdings=record_holdings,
    )
    if _shared is not None:
        options["exposure_cache"] = reuse(
            ("exposure", window_key, tuple(names), pool_start, trade_at, weights_only),
            lambda: panelbt.GroupExposureCache(logcap, masks, args[2], args[3], first),
        )
    key = (
        id(x),
        window_key,
        tuple(names),
        pool_start,
        trade_at,
        trade_limitation,
        n_groups,
        group_neutralize,
        tuple(id(v) for v in vectors),
        weights_only,
    )

    def make_ic_forward():
        ret = _forward_return(_adjusted(history, trade_at))
        ret.flags.writeable = False
        return ret

    ic_forward = (
        reuse(("rank-ic-forward", window_key, trade_at), make_ic_forward)
        if rank_ic
        else None
    )

    def finish(runs):
        ic_series = {}
        if rank_ic:
            for name, mask in zip(names, masks, strict=True):
                ic_series[name] = _rank_ic_series(x, mask, ic_forward, first)
        results = []
        for name, out in zip(names, runs, strict=True):
            if out["bad_rows"]:
                raise portfolio.GroupingError(out["bad_rows"])
            p, turn = out["pnl"], out["turnover"]
            for arr in (p, turn):
                arr[:, : out["first_live"]] = np.nan
                arr[:, -1:] = np.nan
            p = np.pad(p, ((0, 0), (first, 0)), constant_values=np.nan)
            turn = np.pad(turn, ((0, 0), (first, 0)), constant_values=np.nan)
            exp = np.pad(out["exposure"], ((0, 0), (first, 0)), constant_values=np.nan)
            pnl = {} if weights_only else {"long_short": p[n_groups], "top": p[0]}
            turnover = (
                {} if weights_only else {"long_short": turn[n_groups], "top": turn[0]}
            )
            if weights_portfolio or weights_only:
                pnl["weights"], turnover["weights"] = p[-1], turn[-1]
            holdings = out.get("holdings")
            if holdings is not None:
                # 仅稀疏地摘取调仓信号，不展开每日全证券权重。
                signal_rows = holdings["days"].astype(np.int64) - 1
                repeated = np.repeat(
                    signal_rows, np.diff(holdings["offsets"]).astype(np.int64)
                )
                columns = holdings["columns"]
                holdings["factor"] = x[repeated, columns]
                holdings["industry"] = np.asarray(panel["industry"])[
                    repeated, columns
                ].astype(np.int32)
                holdings["signal_dates"] = dates[signal_rows + first]
                holdings["dates"] = dates[holdings["days"] + first]
                holdings["days"] = holdings["days"] + first
                holdings["symbols"] = np.asarray(panel.symbols)
            results.append(
                GroupBacktest(
                    universe=name,
                    trade_at=trade_at,
                    n_groups=n_groups,
                    dates=dates,
                    group_pnl=p[: 0 if weights_only else n_groups].copy(),
                    pnl=pnl,
                    turnover=turnover,
                    exposure={}
                    if weights_only
                    else dict(
                        zip(
                            ("size", "reversal_20", "reversal_60", "momentum"),
                            exp,
                            strict=True,
                        )
                    ),
                    by=by,
                    holdings=holdings,
                    rank_ic=(
                        {"long_short": ic_series[name][0], "top": ic_series[name][1]}
                        if rank_ic
                        else None
                    ),
                )
            )
        results[0].subs = dict(zip(names[1:], results[1:], strict=True))
        return results[0]

    return _Prepared(args, options, finish, key)


@dataclass
class _Prepared:
    args: tuple
    options: dict
    finish: object
    key: tuple


def run_many(
    factors,
    panel,
    configurations,
    *,
    workers=1,
    on_result=None,
    executor=None,
    weights_only: bool = False,
    _shared=None,
):
    """一次任务的多个回测，按输入顺序返回；参数字典与 run 相同（不含 factor/panel）。

    每个因子都与同一面板对齐。weights_only 是各配置的默认值。任务内共享窗口市值、股票池、收益及风险，
    workers 控制独立回测的并发数。on_result(index, result) 在调用线程按完成顺序通知，
    供下游统计与剩余回测重叠执行；返回值仍按输入顺序排列。调用期间不得修改任何输入及其底层别名。
    可传入由调用方管理的线程池 executor，让回测与下游统计共用同一并发预算。
    可选 `_shared`（`SharedCache` 上下文或 `dict`）供同一 `panel` 的多次分批调用复用只读市场状态
    （不保存单批因子与中性化向量）。
    """
    from collections import Counter
    from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

    factors, configurations = list(factors), list(configurations)
    if len(factors) != len(configurations):
        raise ValueError("factors 与 configurations 数量必须一致")
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("workers 必须为正整数")
    if not isinstance(weights_only, (bool, np.bool_)):
        raise ValueError("weights_only 必须为布尔值")
    if _shared is not None and not isinstance(_shared, (SharedCache, dict)):
        raise TypeError("_shared 必须为 None、SharedCache 或 dict")

    is_cache_obj = isinstance(_shared, SharedCache)
    if is_cache_obj:
        _shared._enter_call(panel)
        market_shared = _shared
    elif _shared is None:
        market_shared = {}
    else:
        owner = _shared.get(_PANEL_SENTINEL)
        if owner is None:
            _shared[_PANEL_SENTINEL] = panel
        elif owner is not panel:
            raise ValueError("_shared 缓存只能用于同一个 panel 实例")
        market_shared = _shared

    try:
        call_shared = {}
        prepared = [
            _prepare(
                factor,
                panel,
                **{"weights_only": weights_only, **config},
                _shared=market_shared,
                _call_shared=call_shared,
            )
            for factor, config in zip(factors, configurations, strict=True)
        ]

        batches = {}
        for i, p in enumerate(prepared):
            batches.setdefault(p.key, []).append((i, p))

        def execute(batch):
            p = batch[0][1]
            if len(batch) == 1:
                outputs = [panelbt.run_group_weights(*p.args, **p.options)]
            else:
                ledger = {"rebalance", "weighted", "record_holdings", "decay"}
                outputs = panelbt.run_group_weights_batch(
                    *p.args,
                    **{k: v for k, v in p.options.items() if k not in ledger},
                    variants=[
                        {k: item.options[k] for k in ledger} for _, item in batch
                    ],
                )
            return [
                (i, item.finish(out))
                for (i, item), out in zip(batch, outputs, strict=True)
            ]

        ordered = [None] * len(prepared)

        def collect(batch):
            for i, result in batch:
                ordered[i] = result
                if on_result is not None:
                    on_result(i, result)

        def dispatch(pool):
            iterator = iter(batches.values())
            pending = set()

            def refill():
                while len(pending) < workers:
                    batch = next(iterator, None)
                    if batch is None:
                        break
                    pending.add(pool.submit(execute, batch))

            refill()
            while pending:
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                pending.difference_update(done)
                for future in done:
                    collect(future.result())
                # 回调可先提交统计，再排下一批回测，避免队列中所有回测挡住统计。
                refill()

        # 只为有第二批使用者的行情分配缓存（跨批 SharedCache 则直接跨调用绑定）。按整次任务限额，超限继续流式推进。
        heads = [batch[0][1] for batch in batches.values()]
        # 每个大面板批次内部已用 Rayon 并行。仅收紧自建线程池，外部执行器遵照调用方预算。
        if executor is None and any(p.args[0].size >= 1_000_000 for p in heads):
            workers = min(workers, 4)
        counts = Counter(p.options["exposure_cache"] for p in heads)
        budget = _DEFAULT_PRICE_BUDGET
        bound = {}
        with ExitStack() as stack:
            for p in heads:
                cache = p.options["exposure_cache"]
                only = p.options["weights_only"]
                size = p.args[0].size * (8 if only else 32)
                if is_cache_obj:
                    p.options["exposure_cache"] = _shared.bind_prices(
                        cache,
                        p.args[1],
                        p.options["execution_start"],
                        weights_only=only,
                        size=size,
                    )
                    continue
                if counts[cache] < 2:
                    continue
                if cache not in bound and size <= budget:
                    bound[cache] = stack.enter_context(
                        cache.with_prices(
                            p.args[1], p.options["execution_start"], weights_only=only
                        )
                    )
                    budget -= size
                if cache in bound:
                    p.options["exposure_cache"] = bound[cache]
            if executor is not None:
                dispatch(executor)
            elif workers == 1:
                for batch in batches.values():
                    collect(execute(batch))
            else:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    dispatch(pool)
        return ordered
    finally:
        if is_cache_obj:
            _shared._exit_call()
