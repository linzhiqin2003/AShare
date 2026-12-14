"""AShare 单因子检查：表达式 -> 因子矩阵 -> 组合/IC -> plotly 图。

给定因子表达式与运行配置，返回 ``{"summary", "figures", "pnl", "ic", "rank_ic"}``，
适合在 Jupyter Notebook 中交互式查看分组收益、TopN 收益、IC/RankIC 与覆盖率。

口径：
- 因子第 s 行（面板日期轴）产生信号，s+1 成交（``open`` 或 ``close``），持有到 s+2 同价点；
- 分组为池内等权纯多头，``longshort = 0.5 * 第 1 组 - 0.5 * 最后一组``（总敞口 1.0），
  ``pure_long = 第 1 组``；
- 累计收益用**加法 cumsum**，不扣交易成本；带成本的完整 A 股回测请走 ``panelbt`` 路径。
"""

from __future__ import annotations

import ast
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ASHARE_DIR = Path(__file__).resolve().parents[2]  # docs/notebooks -> 仓库根目录
if not (ASHARE_DIR / "src" / "ashare").is_dir():
    ASHARE_DIR = Path(os.environ.get("ASHARE_REPO", Path.cwd()))
_DEFAULT_DATA_DIR = ASHARE_DIR.parent / "ashare-data"
DATA_DIR = Path(os.environ.get("ASHARE_DATA_DIR", _DEFAULT_DATA_DIR))
if str(ASHARE_DIR / "src") not in sys.path:
    sys.path.insert(0, str(ASHARE_DIR / "src"))


def _default_data_root() -> Path | None:
    configured = os.environ.get("ASHARE_DATA_DIR")
    if configured is None:
        return _DEFAULT_DATA_DIR
    # 空值交给公共入口按当前环境报错。直接转 Path 会把空串变成当前目录。
    return Path(configured) if configured.strip() else None


ANN_FACTOR = 240  # 与 ashare.factor.groupbt.PERIODS 一致

_LAYOUT = {
    "legend": {
        "x": 0.02,
        "y": 0.98,
        "xanchor": "left",
        "yanchor": "top",
        "bgcolor": "rgba(255,255,255,0.5)",
    },
    "showlegend": True,
    "margin": {"l": 40, "r": 40, "t": 40, "b": 40},
    "height": 320,
}


def _import_plotly_go():
    try:
        import plotly.graph_objects as go
    except ImportError as exc:
        raise ImportError(
            "画图需要可选依赖 plotly，请执行：uv pip install plotly nbformat"
        ) from exc
    return go


def _series_fig(series_dict, title, ylabel="Value"):
    go = _import_plotly_go()
    fig = go.Figure()
    for name, series in series_dict.items():
        if series is None:
            continue
        clean = pd.Series(series).dropna()
        fig.add_trace(
            go.Scatter(x=clean.index, y=clean.values, name=name, mode="lines")
        )
    fig.update_layout(**_LAYOUT, title=title, xaxis_title="Date", yaxis_title=ylabel)
    return fig


def _cum(series):
    series = pd.Series(series).astype(float).replace([np.inf, -np.inf], np.nan)
    return series.cumsum().where(series.notna())


def _pearson(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if x.size < 2:
        return np.nan
    x0 = x - x.mean()
    y0 = y - y.mean()
    den = np.sqrt((x0 * x0).sum() * (y0 * y0).sum())
    return float((x0 * y0).sum() / den) if den > 0 else np.nan


def _rank(x):
    """平均秩（midrank），避免同值按列号顺序引入偏差。"""
    return rankdata(np.asarray(x, float), method="average")


def _spearman(x, y):
    return _pearson(_rank(x), _rank(y))


class _PanelSlice:
    """面板的 [start, stop) 只读视图，给 Evaluator 与股票池过滤使用。"""

    def __init__(self, panel, start=0, stop=None):
        self._panel, self._start = panel, start
        self._stop = len(panel.dates) if stop is None else stop
        self.dates = np.asarray(panel.dates)[start : self._stop]
        self.symbols = np.asarray(panel.symbols)
        self.version = f"{getattr(panel, 'version', 'panel')}:{start}-{self._stop}"

    def __getitem__(self, name):
        return np.asarray(self._panel[name][self._start : self._stop])

    @property
    def shape(self):
        return len(self.dates), len(self.symbols)


def _forward_returns(view, trade_at):
    """基于复权价（停牌/缺价沿用前值）计算第 d 日到 d+1 日的持有期收益。"""
    import panelops

    px = np.multiply(view[trade_at], view["adj_factor"], dtype=np.float64)
    px[~(np.isfinite(px) & (px > 0))] = np.nan
    filled = panelops.ts_ffill(np.ascontiguousarray(px))
    out = np.full(filled.shape, np.nan, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        np.divide(filled[1:], filled[:-1], out=out[:-1])
        out[:-1] -= 1.0
    return out


# ---- 表达式：平台 DSL 优先，BRAIN 风格兜底 ---------------------------------


def _expression_names():
    from ashare.factor import FIELDS as FACTOR_FIELDS
    from ashare.factor import field
    from ashare.factor.formula import dsl

    names = {name: field(name) for name in FACTOR_FIELDS}
    names.update(
        returns=dsl.returns,
        cap=dsl.cap,
        close=dsl.close,
        open=dsl.open,
        high=dsl.high,
        low=dsl.low,
        vwap=dsl.vwap,
        volume=dsl.volume,
        amount=dsl.amount,
    )
    return names


def _brain_build(node, names):
    from ashare.factor import call, constant
    from ashare.factor.formula import ops_extra

    if isinstance(node, ast.Constant):
        return constant(node.value)
    if isinstance(node, ast.Name):
        if node.id not in names:
            raise ValueError(f"未知字段/变量：{node.id}")
        return names[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return call("multiply", constant(-1.0), _brain_build(node.operand, names))
    binary = {
        ast.Add: "add",
        ast.Sub: "subtract",
        ast.Mult: "multiply",
        ast.Div: "divide",
        ast.Pow: "power",
    }
    if isinstance(node, ast.BinOp) and type(node.op) in binary:
        return call(
            binary[type(node.op)],
            _brain_build(node.left, names),
            _brain_build(node.right, names),
        )
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        op = node.func.id
        args = [
            arg.value if isinstance(arg, ast.Constant) else _brain_build(arg, names)
            for arg in node.args
        ]
        kwargs = {
            kw.arg: (
                kw.value.value
                if isinstance(kw.value, ast.Constant)
                else _brain_build(kw.value, names)
            )
            for kw in node.keywords
        }
        if op == "winsorize":
            warnings.warn(
                "winsorize 在 AShare 里没有实现，已忽略（建议直接用 zscore/rank）",
                stacklevel=2,
            )
            return args[0]
        if op in ops_extra.FORMULAS and op in ops_extra.BUILDERS:
            return ops_extra.build(op, *args, **kwargs)
        from ashare.platform import language

        if op in language.OPERATORS:
            return language.OPERATORS[op](*args, **kwargs)
        raise ValueError(f"不支持的算子：{op}")
    raise ValueError(f"不支持的写法：{type(node).__name__}")


def _parse_expression(text):
    from ashare.platform import language

    try:
        variants = language.parse(text)
        if variants:
            return variants[0].expression
    except language.ExpressionError:
        pass
    names = _expression_names()
    return _brain_build(ast.parse(text, mode="eval").body, names)


# ---- 组合 -------------------------------------------------------------------


def _portfolio_weights(factor_row, mask_row, n_groups, top_n_list):
    base = np.asarray(mask_row, bool) & np.isfinite(factor_row)
    idx = np.flatnonzero(base)
    out = {}
    if idx.size < 2:
        return out
    order = np.argsort(-np.asarray(factor_row)[idx], kind="stable")
    sorted_idx = idx[order]
    count = len(sorted_idx)

    members = [[] for _ in range(n_groups)]
    for rank, col in enumerate(sorted_idx):
        members[rank * n_groups // count].append(int(col))
    for g, group in enumerate(members):
        if group:
            out[f"group_{g + 1}"] = {col: 1.0 / len(group) for col in group}

    top, bottom = members[0], members[-1]
    weights = {}
    for col in top:
        weights[col] = weights.get(col, 0.0) + 0.5 / len(top)
    for col in bottom:
        weights[col] = weights.get(col, 0.0) - 0.5 / len(bottom)
    out["longshort"] = {col: w for col, w in weights.items() if w != 0.0}
    out["pure_long"] = out.get("group_1", {})

    for n in top_n_list:
        head = sorted_idx[: min(n, count)]
        tail = sorted_idx[-min(n, count) :]
        out[f"top{n}_head"] = {int(col): 1.0 / len(head) for col in head}
        out[f"top{n}_tail"] = {int(col): 1.0 / len(tail) for col in tail}
    return out


def _turnover(previous, current):
    """单边换手率：0.5 * sum(|w_t - w_{t-1}|)；建仓前视为空仓。"""
    prev = previous or {}
    curr = current or {}
    if not prev and not curr:
        return 0.0
    universe = set(prev) | set(curr)
    total = sum(abs(curr.get(col, 0.0) - prev.get(col, 0.0)) for col in universe)
    return 0.5 * total


def _stats(pnl, turnover):
    pnl_s = pd.Series(pnl, dtype=float)
    keep = pnl_s.notna()
    clean = pnl_s[keep]
    if clean.empty:
        return {
            "return_": np.nan,
            "sharpe": np.nan,
            "max_drawdown": np.nan,
            "turnover": np.nan,
        }
    annual = float(clean.mean() * ANN_FACTOR)
    std = float(clean.std()) if len(clean) > 1 else np.nan
    vol = std * np.sqrt(ANN_FACTOR) if np.isfinite(std) else np.nan
    sharpe = float(annual / vol) if np.isfinite(vol) and vol > 0 else np.nan
    cum = clean.cumsum()
    drawdown = float((cum - cum.cummax()).min())
    turn_s = pd.Series(turnover, index=pnl_s.index, dtype=float)[keep].dropna()
    return {
        "return_": annual,
        "sharpe": sharpe,
        "max_drawdown": drawdown,
        "turnover": float(turn_s.mean()) if not turn_s.empty else np.nan,
    }


def _series_ir(series):
    if len(series) < 2:
        return np.nan
    std = float(series.std())
    if not np.isfinite(std) or std <= 0:
        return np.nan
    return float(series.mean() / std)


def run_single_factor(
    expression,
    *,
    universe="TOP1800",
    start="2016-01-01",
    end="2025-01-01",
    trade_at="open",
    n_groups=10,
    top_n_list=(5, 10, 20, 50),
    rebalance=1,
    show_figures=True,
    build_figures=True,
    panel=None,
):
    """单因子检查：返回 {"summary", "figures", "pnl", "ic", "rank_ic"}。"""
    import ashare.data
    from ashare.factor import FIELDS as FACTOR_FIELDS
    from ashare.factor import Evaluator, groupbt

    if trade_at not in ("open", "close"):
        raise ValueError(f"trade_at 只能是 'open' 或 'close'，得到 {trade_at!r}")
    n_groups = int(n_groups)
    if n_groups < 2:
        raise ValueError(f"n_groups 必须 >= 2，得到 {n_groups}")
    rebalance = int(rebalance)
    if rebalance < 1:
        raise ValueError(f"rebalance 必须 >= 1，得到 {rebalance}")
    top_n_list = tuple(int(n) for n in top_n_list)
    if any(n <= 0 for n in top_n_list):
        raise ValueError(f"top_n_list 中的数量必须为正整数，得到 {top_n_list!r}")

    if panel is None:
        data = ashare.data.open(_default_data_root())
        fields = sorted(
            set(FACTOR_FIELDS)
            | set(groupbt.FIELDS)
            | {"volume", "split", "cash_dividend", "delist", "high", "low"}
        )
        panel = data.panel(fields)

    dates = np.asarray(panel.dates).astype(str)
    stop = int(np.searchsorted(dates, str(end).replace("-", "")))
    start_i = int(np.searchsorted(dates, str(start).replace("-", "")))
    if stop - start_i < 3:
        raise ValueError("窗口内交易日不足")

    view = _PanelSlice(panel, 0, stop)
    expr = _parse_expression(expression)
    history = np.asarray(Evaluator().evaluate(expr, view), dtype=float)
    alpha = history[start_i:stop]
    mask = np.asarray(groupbt.universe_mask(view, universe))[start_i:stop]

    forward = _forward_returns(view, trade_at)
    ret = forward[start_i:stop]
    dates_w = pd.to_datetime([str(d) for d in dates[start_i:stop]])

    names = (
        [f"group_{i + 1}" for i in range(n_groups)]
        + ["longshort", "pure_long"]
        + [f"top{n}_head" for n in top_n_list]
        + [f"top{n}_tail" for n in top_n_list]
    )
    pnl = {name: np.full(len(dates_w), np.nan) for name in names}
    turnover = {name: np.zeros(len(dates_w)) for name in names}
    previous = dict.fromkeys(names)

    signal_rows = set(range(0, len(dates_w) - 1, rebalance))
    for d in range(1, len(dates_w)):
        s = d - 1
        if s in signal_rows:
            weights = _portfolio_weights(alpha[s], mask[s], n_groups, top_n_list)
            for name in names:
                current = weights.get(name)
                if current is not None:
                    turnover[name][d] = _turnover(previous[name], current)
                    previous[name] = current
        row = ret[d]
        for name in names:
            weights = previous[name]
            if not weights:
                continue
            cols = np.fromiter(weights.keys(), dtype=np.int64)
            w = np.fromiter(weights.values(), dtype=float)
            values = row[cols]
            keep = np.isfinite(values)
            if keep.any():
                pnl[name][d] = float(np.sum(values[keep] * w[keep]))

    ic = np.full(len(dates_w), np.nan)
    ric = np.full(len(dates_w), np.nan)
    for s in sorted(signal_rows):
        d = s + 1
        base = mask[s] & np.isfinite(alpha[s]) & np.isfinite(ret[d])
        x = alpha[s][base]
        y = ret[d][base]
        if x.size >= 10:
            ic[d] = _pearson(x, y)
            ric[d] = _spearman(x, y)

    valid_in_mask = mask & np.isfinite(alpha)
    coverage = valid_in_mask.sum(1) / np.maximum(mask.sum(1), 1)
    unique = np.array(
        [
            np.unique(alpha[row][valid_in_mask[row]]).size
            / max(int(valid_in_mask[row].sum()), 1)
            for row in range(len(dates_w))
        ]
    )

    pnl_series = {
        name: pd.Series(values, index=dates_w) for name, values in pnl.items()
    }
    turnover_series = {
        name: pd.Series(values, index=dates_w) for name, values in turnover.items()
    }
    ic_series = pd.Series(ic, index=dates_w).dropna()
    ric_series = pd.Series(ric, index=dates_w).dropna()
    coverage_series = pd.Series(coverage, index=dates_w)
    unique_series = pd.Series(unique, index=dates_w)

    figures = {}
    if build_figures:
        figures["group_and_longshort_cum_pnl"] = _series_fig(
            {
                **{
                    f"group_{i + 1}": _cum(pnl_series[f"group_{i + 1}"])
                    for i in range(n_groups)
                },
                "longshort": _cum(pnl_series["longshort"]),
                "pure_long": _cum(pnl_series["pure_long"]),
            },
            title="Grouped Cumulative Returns and Long-Short / Pure-Long Cumulative Return",
            ylabel="Cumulative Return Rate",
        )
        figures["group_and_longshort_pnl"] = _series_fig(
            {
                **{
                    f"group_{i + 1}": pnl_series[f"group_{i + 1}"]
                    for i in range(n_groups)
                },
                "longshort": pnl_series["longshort"],
                "pure_long": pnl_series["pure_long"],
            },
            title="Grouped Daily Returns and Long-Short / Pure-Long Return",
            ylabel="Return Rate",
        )
        figures["top_head_cum_pnl"] = _series_fig(
            {f"Top {n}": _cum(pnl_series[f"top{n}_head"]) for n in top_n_list},
            title="Head Top-N Cumulative Returns",
            ylabel="Cumulative Return Rate",
        )
        figures["top_tail_cum_pnl"] = _series_fig(
            {f"Tail {n}": _cum(pnl_series[f"top{n}_tail"]) for n in top_n_list},
            title="Tail Top-N Cumulative Returns",
            ylabel="Cumulative Return Rate",
        )
        figures["cum_ic_rank_ic"] = _series_fig(
            {"cum_ic": ic_series.cumsum(), "cum_rank_ic": ric_series.cumsum()},
            title="Cumulative IC and RankIC",
            ylabel="Cumulative Value",
        )
        figures["daily_rank_ic"] = _series_fig(
            {"RIC": ric_series, "RIC_MA20": ric_series.rolling(20).mean()},
            title="Daily RankIC",
            ylabel="RankIC",
        )
        figures["coverage"] = _series_fig(
            {
                "coverage": coverage_series,
                "coverage_MA20": coverage_series.rolling(20).mean(),
            },
            title="Coverage",
            ylabel="Coverage",
        )
        figures["unique_ratio"] = _series_fig(
            {
                "unique_ratio": unique_series,
                "unique_MA20": unique_series.rolling(20).mean(),
            },
            title="Unique Value Ratio",
            ylabel="Unique Ratio",
        )

    longshort_stats = _stats(pnl_series["longshort"], turnover_series["longshort"])
    pure_long_stats = _stats(pnl_series["pure_long"], turnover_series["pure_long"])
    head_stats = {
        f"top{n}": _stats(pnl_series[f"top{n}_head"], turnover_series[f"top{n}_head"])
        for n in top_n_list
    }
    summary = {
        "coverage_mean": float(coverage_series.mean()),
        "unique_ratio_mean": float(unique_series.mean()),
        "ic_mean": float(ic_series.mean()) if not ic_series.empty else np.nan,
        "rank_ic_mean": float(ric_series.mean()) if not ric_series.empty else np.nan,
        "ir": _series_ir(ic_series),
        "rank_ir": _series_ir(ric_series),
        "cum_ic_mean": (
            float(ic_series.cumsum().mean()) if not ic_series.empty else np.nan
        ),
        "cum_rank_ic_mean": (
            float(ric_series.cumsum().mean()) if not ric_series.empty else np.nan
        ),
        "longshort_sharpe": longshort_stats["sharpe"],
        "longshort_turnover": longshort_stats["turnover"],
        "longshort_return": longshort_stats["return_"],
        "longshort_max_drawdown": longshort_stats["max_drawdown"],
        "pure_long_sharpe": pure_long_stats["sharpe"],
        "pure_long_turnover": pure_long_stats["turnover"],
        "pure_long_return": pure_long_stats["return_"],
        "pure_long_max_drawdown": pure_long_stats["max_drawdown"],
        "period_start": str(dates_w[0].date()),
        "period_end": str(dates_w[-1].date()),
        "universe": universe,
        "trade_at": trade_at,
        "n_groups": n_groups,
        "expression": expression,
    }
    for n, stats in head_stats.items():
        summary[f"{n}_sharpe"] = stats["sharpe"]
        summary[f"{n}_return"] = stats["return_"]
        summary[f"{n}_turnover"] = stats["turnover"]

    if show_figures and build_figures:
        for figure in figures.values():
            figure.show()

    return {
        "summary": summary,
        "figures": figures,
        "pnl": pnl_series,
        "ic": ic_series,
        "rank_ic": ric_series,
    }


def show_figures(result):
    for figure in result["figures"].values():
        figure.show()
