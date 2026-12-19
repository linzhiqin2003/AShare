"""因子评估报告与多因子对比报告：数据构建、离线 HTML 渲染与 PNG 总览图。

所有指标均来自平台与 ``groupbt``，严格止于验证期末（不触碰 TEST 留出段）。
"""

from __future__ import annotations

import io
import json
import math
from datetime import datetime
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np

NEUTRALIZE_LABELS = {
    None: "不中性化",
    "none": "不中性化",
    "industry": "行业中性",
    "cap": "市值中性",
    "cap+industry": "市值+行业中性",
}

TRADE_AT_LABELS = {
    "open": "开盘价成交",
    "close": "收盘价成交",
}

EXPOSURE_LABELS = {
    "size": "市值",
    "reversal_20": "20日反转",
    "reversal_60": "60日反转",
    "momentum": "动量",
    "volatility": "波动率",
    "liquidity": "流动性",
    "value": "估值",
    "turnover": "换手",
}

COMPARE_PALETTE = (
    "#3b4bd8",
    "#cf713d",
    "#0f766e",
    "#b45309",
    "#7c3aed",
    "#be123c",
    "#0369a1",
    "#4d7c0f",
    "#9333ea",
    "#c2410c",
    "#0e7490",
    "#4338ca",
)


def _finite(value: Any) -> float | None:
    if value is None:
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _round_val(value: Any, digits: int = 5) -> float | None:
    v = _finite(value)
    return None if v is None else round(v, digits)


def _round_list(values: Any, digits: int = 5) -> list[float | None]:
    if values is None:
        return []
    out: list[float | None] = []
    for item in values:
        v = _finite(item)
        out.append(None if v is None else round(v, digits))
    return out


def _fmt_date(value: Any) -> str:
    text = str(value).strip()
    if len(text) == 8 and text.isdigit():
        return f"{text[:4]}-{text[4:6]}-{text[6:8]}"
    return text


def _neutralize_label(value: str | None) -> str:
    return NEUTRALIZE_LABELS.get(value, str(value or "不中性化"))


def _settings_summary(settings: dict[str, Any]) -> dict[str, Any]:
    neutral = settings.get("group_neutralize")
    weights_mode = bool(settings.get("weights_portfolio"))
    decay = int(settings.get("decay") or 0)
    rebalance = int(settings.get("rebalance") or 1)
    trade_at = str(settings.get("trade_at") or "open")
    mode_label = (
        f"连续权重 · 衰减 {decay} 日"
        if weights_mode and decay > 1
        else ("连续权重" if weights_mode else "十分组多空")
    )
    return {
        "universe": str(settings.get("universe") or "TOP1800"),
        "neutralize": neutral,
        "neutralize_label": _neutralize_label(neutral),
        "rebalance": rebalance,
        "decay": decay,
        "weights_portfolio": weights_mode,
        "mode_label": mode_label,
        "trade_at": trade_at,
        "trade_at_label": TRADE_AT_LABELS.get(trade_at, trade_at),
    }


def _cumulative_and_drawdown(pnl: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if len(pnl) == 0:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)
    clean = np.nan_to_num(np.asarray(pnl, dtype=np.float64), nan=0.0)
    cum = np.cumsum(clean)
    peak = np.maximum.accumulate(np.maximum(cum, 0.0))
    dd = cum - peak
    return cum, dd


def _rolling_mean(
    values: np.ndarray, window: int = 20, min_periods: int = 5
) -> np.ndarray:
    n = len(values)
    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return out
    arr = np.asarray(values, dtype=np.float64)
    valid = np.isfinite(arr)
    filled = np.where(valid, arr, 0.0)
    csum = np.concatenate(([0.0], np.cumsum(filled)))
    ccnt = np.concatenate(([0], np.cumsum(valid.astype(np.int64))))
    idx = np.arange(1, n + 1)
    left = np.maximum(0, idx - window)
    sums = csum[idx] - csum[left]
    cnts = ccnt[idx] - ccnt[left]
    ok = cnts >= min_periods
    out[ok] = sums[ok] / cnts[ok]
    return out


def _ic_summary(
    ic: np.ndarray | None,
) -> tuple[float | None, float | None, float | None]:
    if ic is None or len(ic) == 0:
        return None, None, None
    arr = np.asarray(ic, dtype=np.float64)
    valid = arr[np.isfinite(arr)]
    if len(valid) == 0:
        return None, None, None
    mean = float(np.mean(valid))
    std = float(np.std(valid, ddof=1)) if len(valid) > 1 else 0.0
    icir = (mean / std * math.sqrt(240.0)) if std > 1e-12 else None
    pos_ratio = float(np.mean(valid > 0.0))
    return _finite(mean), _finite(icir), _finite(pos_ratio)


def _decile_annual(groups: np.ndarray | None) -> list[float | None]:
    if groups is None or getattr(groups, "ndim", 0) != 2 or groups.shape[1] == 0:
        return []
    out: list[float | None] = []
    for row in groups:
        valid = row[np.isfinite(row)]
        out.append(_round_val(float(np.mean(valid)) * 240.0, 5) if len(valid) else None)
    return out


def _part_metrics(
    part_summary: dict[str, Any] | None,
    ic_arr: np.ndarray | None,
    deciles: list[float | None],
) -> dict[str, Any]:
    s = part_summary or {}
    ic_mean, icir, ic_pos = _ic_summary(ic_arr)
    years = [y for y in (s.get("years") or []) if _finite(y.get("return")) is not None]
    pos_years = sum(1 for y in years if float(y["return"]) > 0.0)
    return {
        "return": _round_val(s.get("return"), 5),
        "sharpe": _round_val(s.get("sharpe"), 4),
        "maxdrawdown": _round_val(s.get("maxdrawdown"), 5),
        "turnover": _round_val(s.get("turnover"), 5),
        "margin": _round_val(s.get("margin"), 2),
        "fitness": _round_val(s.get("fitness"), 4),
        "t": _round_val(s.get("t"), 3),
        "ic": _round_val(s.get("ic") if s.get("ic") is not None else ic_mean, 5),
        "icir": _round_val(icir, 3),
        "ic_pos_ratio": _round_val(ic_pos, 4),
        "coverage": _round_val(s.get("coverage"), 4),
        "holding_days": _round_val(s.get("holding_days"), 2),
        "g1_return": deciles[0] if deciles else None,
        "pos_years": pos_years,
        "total_years": len(years),
        "n": int(s.get("n") or 0),
    }


def _factor_alerts(
    metrics: dict[str, dict[str, Any]],
    yearly: list[dict[str, Any]],
    deciles: dict[str, list[float | None]],
) -> list[dict[str, str]]:
    alerts: list[dict[str, str]] = []
    m_is = metrics.get("is") or {}
    m_va = metrics.get("validation") or {}

    margin = m_is.get("margin")
    if margin is not None and margin < 15.0:
        alerts.append(
            {
                "level": "warn",
                "title": "换手收益空间偏薄",
                "detail": f"样本内单次换手收益仅 {margin:.1f} bp（低于 15 bp 警戒线），扣减真实交易成本后净收益可能明显收窄。",
            }
        )

    turn = m_is.get("turnover")
    if turn is not None and turn > 0.60:
        alerts.append(
            {
                "level": "warn",
                "title": "换手率偏高",
                "detail": f"样本内单边日均换手 {turn * 100:.1f}%，建议结合衰减（decay）或调仓周期测试成本敏感度。",
            }
        )

    sh_is, sh_va = m_is.get("sharpe"), m_va.get("sharpe")
    if sh_is is not None and sh_va is not None and sh_is > 0.5:
        ratio = sh_va / sh_is
        if sh_va <= 0.0:
            alerts.append(
                {
                    "level": "warn",
                    "title": "验证期收益转负",
                    "detail": f"样本内夏普 {sh_is:.2f}，但验证期降至 {sh_va:.2f}，需警惕过拟合或近期风格失效。",
                }
            )
        elif ratio < 0.5:
            alerts.append(
                {
                    "level": "warn",
                    "title": "样本外衰减明显",
                    "detail": f"验证期夏普（{sh_va:.2f}）仅为样本内（{sh_is:.2f}）的 {ratio * 100:.0f}%，低于 50% 稳健门槛。",
                }
            )

    cov = m_is.get("coverage")
    if cov is not None and cov < 0.85:
        alerts.append(
            {
                "level": "warn",
                "title": "有效覆盖率偏低",
                "detail": f"样本内池内覆盖率 {cov * 100:.1f}%（低于 85%），组合集中于部分有值标的，请核查缺失来源。",
            }
        )

    tot_y = m_is.get("total_years") or 0
    pos_y = m_is.get("pos_years") or 0
    if tot_y >= 4 and pos_y / tot_y < 0.6:
        alerts.append(
            {
                "level": "warn",
                "title": "年度胜率偏低",
                "detail": f"样本内仅 {pos_y}/{tot_y} 个年度录得正收益，收益稳定性不足。",
            }
        )

    is_years = [
        y for y in yearly if y.get("split") == "样本内" and y.get("return") is not None
    ]
    if len(is_years) >= 3:
        total_ret = sum(float(y["return"]) for y in is_years)
        best = max(is_years, key=lambda y: float(y["return"]))
        if total_ret > 0.05 and float(best["return"]) / total_ret > 0.50:
            alerts.append(
                {
                    "level": "info",
                    "title": "收益集中在单一年度",
                    "detail": f"{best['year']} 年贡献了样本内累计年化收益的 {float(best['return']) / total_ret * 100:.0f}%，需核查非极端年份表现。",
                }
            )

    is_dec = [v for v in (deciles.get("is") or []) if v is not None]
    if len(is_dec) >= 5 and is_dec[0] <= is_dec[-1]:
        alerts.append(
            {
                "level": "warn",
                "title": "多空方向或单调性异常",
                "detail": f"样本内最高组 G1 年化（{is_dec[0] * 100:.1f}%）未高于最低组 G{len(is_dec)}（{is_dec[-1] * 100:.1f}%），请确认因子方向。",
            }
        )
    return alerts


def _benchmark_curve(
    data: Any,
    raw_dates: list[str],
    trade_at: str,
    symbol: str = "000001.SH",
) -> tuple[list[float | None] | None, str | None]:
    if data is None or not raw_dates:
        return None, None
    try:
        from ashare.platform.benchmarks import Benchmarks

        daily = Benchmarks(data=data).daily(symbol, trade_at)
    except Exception:
        return None, None
    if not daily:
        return None, None
    vals = np.array([daily.get(d, np.nan) for d in raw_dates], dtype=np.float64)
    if not np.isfinite(vals).any():
        return None, None
    cum = np.cumsum(np.nan_to_num(vals, nan=0.0))
    return _round_list(cum, 5), "上证指数"


def build_factor_payload(
    *,
    title: str,
    expression: str,
    summary: dict[str, Any],
    arrays: dict[str, Any],
    settings: dict[str, Any],
    data: Any = None,
    entry_id: str | None = None,
    rewrites: list[dict[str, Any]] | None = None,
    compare_summary: dict[str, Any] | None = None,
    compare_arrays: dict[str, Any] | None = None,
    compare_label: str | None = None,
) -> dict[str, Any]:
    """把一次因子回测结果整理为自包含 HTML/PNG 报告所需的完整数据结构。"""
    settings_info = _settings_summary(settings)

    is_dates = [str(d) for d in arrays.get("is.dates", [])]
    va_dates = [str(d) for d in arrays.get("validation.dates", [])]
    raw_dates = is_dates + va_dates
    fmt_dates = [_fmt_date(d) for d in raw_dates]
    split_index = len(is_dates) if (is_dates and va_dates) else None

    is_ls = np.asarray(arrays.get("is.pnl.long_short", []), dtype=np.float64)
    va_ls = np.asarray(arrays.get("validation.pnl.long_short", []), dtype=np.float64)
    all_ls = (
        np.concatenate([is_ls, va_ls]) if (len(is_ls) or len(va_ls)) else np.array([])
    )
    cum_ls, dd_ls = _cumulative_and_drawdown(all_ls)

    is_groups = arrays.get("is.groups")
    va_groups = arrays.get("validation.groups")
    g1_parts = []
    if (
        is_groups is not None
        and getattr(is_groups, "ndim", 0) == 2
        and is_groups.shape[0] > 0
    ):
        g1_parts.append(np.asarray(is_groups[0], dtype=np.float64))
    if (
        va_groups is not None
        and getattr(va_groups, "ndim", 0) == 2
        and va_groups.shape[0] > 0
    ):
        g1_parts.append(np.asarray(va_groups[0], dtype=np.float64))
    g1_all = np.concatenate(g1_parts) if g1_parts else np.array([])
    cum_g1, _ = _cumulative_and_drawdown(g1_all)

    is_ic = (
        np.asarray(arrays["is.ic"], dtype=np.float64)
        if "is.ic" in arrays
        else np.full(len(is_dates), np.nan)
    )
    va_ic = (
        np.asarray(arrays["validation.ic"], dtype=np.float64)
        if "validation.ic" in arrays
        else np.full(len(va_dates), np.nan)
    )
    all_ic = (
        np.concatenate([is_ic, va_ic]) if (len(is_ic) or len(va_ic)) else np.array([])
    )
    roll_ic = _rolling_mean(all_ic, window=20, min_periods=5)
    cum_ic = np.cumsum(np.nan_to_num(all_ic, nan=0.0)) if len(all_ic) else np.array([])

    deciles = {
        "is": _decile_annual(is_groups),
        "validation": _decile_annual(va_groups),
    }

    metrics = {
        "is": _part_metrics(summary.get("is"), is_ic, deciles["is"]),
        "validation": _part_metrics(
            summary.get("validation"), va_ic, deciles["validation"]
        ),
    }

    yearly: list[dict[str, Any]] = []
    for part, label in (("is", "样本内"), ("validation", "验证期")):
        for row in (summary.get(part) or {}).get("years") or []:
            yearly.append(
                {
                    "year": str(row.get("period") or ""),
                    "split": label,
                    "return": _round_val(row.get("return"), 5),
                    "sharpe": _round_val(row.get("sharpe"), 3),
                    "maxdrawdown": _round_val(row.get("maxdrawdown"), 5),
                    "turnover": _round_val(row.get("turnover"), 5),
                    "margin": _round_val(row.get("margin"), 2),
                }
            )

    subs_raw = (summary.get("is") or {}).get("subs") or {}
    subs = [
        {
            "universe": name,
            "sharpe": _round_val(info.get("sharpe"), 3),
            "return": _round_val(info.get("return"), 5),
            "maxdrawdown": _round_val(info.get("maxdrawdown"), 5),
            "turnover": _round_val(info.get("turnover"), 5),
            "margin": _round_val(info.get("margin"), 2),
        }
        for name, info in subs_raw.items()
        if isinstance(info, dict)
    ]

    exp_raw = (summary.get("is") or {}).get("exposure") or {}
    exposure = [
        {
            "key": k,
            "label": EXPOSURE_LABELS.get(k, k),
            "value": _round_val(v, 4),
        }
        for k, v in exp_raw.items()
        if _finite(v) is not None
    ]

    bench_curve, bench_name = _benchmark_curve(
        data, raw_dates, settings_info["trade_at"]
    )

    compare_block = None
    if compare_summary is not None and compare_arrays is not None:
        c_is = np.asarray(compare_arrays.get("is.pnl.long_short", []), dtype=np.float64)
        c_va = np.asarray(
            compare_arrays.get("validation.pnl.long_short", []), dtype=np.float64
        )
        c_all = (
            np.concatenate([c_is, c_va]) if (len(c_is) or len(c_va)) else np.array([])
        )
        c_cum, _ = _cumulative_and_drawdown(c_all)
        compare_block = {
            "label": compare_label or "对比口径",
            "sharpe_is": _round_val((compare_summary.get("is") or {}).get("sharpe"), 3),
            "sharpe_val": _round_val(
                (compare_summary.get("validation") or {}).get("sharpe"), 3
            ),
            "long_short": _round_list(c_cum, 5),
        }

    alerts = _factor_alerts(metrics, yearly, deciles)

    return {
        "kind": "factor",
        "meta": {
            "title": title,
            "expression": expression,
            "entry": entry_id,
            "rewrites": list(rewrites or []),
            "settings": settings_info,
            "is_range": f"{_fmt_date(is_dates[0])} ~ {_fmt_date(is_dates[-1])}"
            if is_dates
            else None,
            "val_range": f"{_fmt_date(va_dates[0])} ~ {_fmt_date(va_dates[-1])}"
            if va_dates
            else None,
            "benchmark_name": bench_name,
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        },
        "metrics": metrics,
        "alerts": alerts,
        "curves": {
            "dates": fmt_dates,
            "split_index": split_index,
            "long_short": _round_list(cum_ls, 5),
            "drawdown": _round_list(dd_ls, 5),
            "g1": _round_list(cum_g1, 5) if len(cum_g1) == len(fmt_dates) else None,
            "benchmark": bench_curve,
            "compare": compare_block,
        },
        "deciles": deciles,
        "ic_series": {
            "dates": fmt_dates,
            "daily": _round_list(all_ic, 4),
            "rolling20": _round_list(roll_ic, 4),
            "cum": _round_list(cum_ic, 3),
        },
        "yearly": yearly,
        "subs": subs,
        "exposure": exposure,
    }


def render_factor_html(payload: dict[str, Any]) -> str:
    template = (
        resources.files("ashare.report")
        .joinpath("templates/factor_report.html")
        .read_text(encoding="utf-8")
    )
    encoded = json.dumps(
        payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).replace("<", "\\u003c")
    title = (
        str(payload["meta"].get("title") or "因子评估报告")
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )
    return template.replace("__FACTOR_TITLE__", title).replace(
        "__FACTOR_DATA__", encoded
    )


def _setup_matplotlib():
    import warnings

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [
                "PingFang SC",
                "Hiragino Sans GB",
                "Noto Sans CJK SC",
                "Source Han Sans SC",
                "Microsoft YaHei",
                "DejaVu Sans",
            ],
            "axes.unicode_minus": False,
            "font.size": 9.5,
        }
    )
    warnings.filterwarnings("ignore", message="Glyph .* missing from font")
    return plt


def render_factor_png(payload: dict[str, Any], path: str | Path | None = None) -> bytes:
    """生成 2×2 因子评估高清 PNG 总览图，返回字节并可选落盘。"""
    plt = _setup_matplotlib()
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(
        2, 2, figsize=(13.5, 7.6), gridspec_kw={"width_ratios": [1.85, 1.0]}
    )
    fig.patch.set_facecolor("#ffffff")
    fig.subplots_adjust(
        left=0.065, right=0.96, bottom=0.08, top=0.86, wspace=0.26, hspace=0.34
    )

    meta = payload["meta"]
    title = meta.get("title") or "因子评估报告"
    expr = meta.get("expression") or ""
    s = meta.get("settings") or {}
    fig.suptitle(
        title,
        x=0.065,
        y=0.955,
        ha="left",
        fontsize=15,
        fontweight="bold",
        color="#16181d",
    )
    fig.text(
        0.065,
        0.912,
        f"{expr[:96]}   |   {s.get('universe', '')} · {s.get('neutralize_label', '')} · 调仓 {s.get('rebalance', 1)} 日",
        fontsize=9,
        color="#4a505c",
    )

    ax_curve, ax_dec, ax_ic, ax_info = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # 1. Cumulative return curve
    curves = payload["curves"]
    dates = curves.get("dates") or []
    x = np.arange(len(dates))
    split = curves.get("split_index")
    if len(dates):
        if split is not None and 0 < split < len(dates):
            ax_curve.axvspan(split, len(dates) - 1, color="#f4f5f8", zorder=0)
            ax_curve.axvline(
                split, color="#cfd3da", linestyle="--", linewidth=0.9, zorder=1
            )
        ls = np.array(
            [np.nan if v is None else v for v in curves["long_short"]], dtype=float
        )
        ax_curve.plot(x, ls, color="#3b4bd8", lw=1.7, label="多空累计")
        if curves.get("compare"):
            cmp_y = np.array(
                [np.nan if v is None else v for v in curves["compare"]["long_short"]],
                dtype=float,
            )
            ax_curve.plot(
                x,
                cmp_y,
                color="#cf713d",
                lw=1.4,
                linestyle="--",
                label=curves["compare"]["label"],
            )
        if curves.get("benchmark"):
            bm = np.array(
                [np.nan if v is None else v for v in curves["benchmark"]], dtype=float
            )
            ax_curve.plot(
                x,
                bm,
                color="#9da2ab",
                lw=1.1,
                label=meta.get("benchmark_name") or "基准",
            )
        ticks = np.unique(
            np.linspace(0, len(dates) - 1, min(6, len(dates))).astype(int)
        )
        ax_curve.set_xticks(ticks, [dates[i][:7] for i in ticks])
        ax_curve.legend(frameon=False, loc="upper left", fontsize=8.5)
    ax_curve.set_title(
        "多空累计收益", loc="left", fontsize=11, fontweight="bold", color="#16181d"
    )
    ax_curve.yaxis.set_major_formatter(PercentFormatter(1))

    # 2. Deciles
    is_d = payload["deciles"].get("is") or []
    va_d = payload["deciles"].get("validation") or []
    k = max(len(is_d), len(va_d))
    if k:
        gx = np.arange(1, k + 1)
        is_v = [0.0 if v is None else v for v in is_d] + [0.0] * max(0, k - len(is_d))
        va_v = [0.0 if v is None else v for v in va_d] + [0.0] * max(0, k - len(va_d))
        ax_dec.bar(gx - 0.19, is_v, width=0.36, color="#3b4bd8", label="样本内")
        if any(v is not None for v in va_d):
            ax_dec.bar(gx + 0.19, va_v, width=0.36, color="#cf713d", label="验证期")
        ax_dec.axhline(0, color="#c8ccd4", lw=0.8)
        ax_dec.set_xticks(gx, [f"G{i}" for i in gx], fontsize=8.5)
        ax_dec.legend(frameon=False, loc="upper right", fontsize=8.5)
    ax_dec.set_title(
        "十分组年化收益（G1 最高）",
        loc="left",
        fontsize=11,
        fontweight="bold",
        color="#16181d",
    )
    ax_dec.yaxis.set_major_formatter(PercentFormatter(1))

    # 3. Rank IC
    ic_dates = payload["ic_series"].get("dates") or []
    if len(ic_dates):
        ix = np.arange(len(ic_dates))
        if split is not None and 0 < split < len(ic_dates):
            ax_ic.axvspan(split, len(ic_dates) - 1, color="#f4f5f8", zorder=0)
        daily = np.array(
            [np.nan if v is None else v for v in payload["ic_series"]["daily"]],
            dtype=float,
        )
        roll = np.array(
            [np.nan if v is None else v for v in payload["ic_series"]["rolling20"]],
            dtype=float,
        )
        stride = max(1, len(ix) // 320)
        ax_ic.bar(
            ix[::stride],
            np.nan_to_num(daily[::stride], nan=0.0),
            width=max(1.0, stride * 0.8),
            color=np.where(np.nan_to_num(daily[::stride]) >= 0, "#b8c0f0", "#b6dfc5"),
            zorder=1,
        )
        ax_ic.plot(ix, roll, color="#3b4bd8", lw=1.5, label="20日滚动 IC", zorder=2)
        ax_ic.axhline(0, color="#c8ccd4", lw=0.8)
        ticks = np.unique(
            np.linspace(0, len(ic_dates) - 1, min(6, len(ic_dates))).astype(int)
        )
        ax_ic.set_xticks(ticks, [ic_dates[i][:7] for i in ticks])
        ax_ic.legend(frameon=False, loc="upper left", fontsize=8.5)
    ax_ic.set_title(
        "截面 Rank IC 与 20 日滚动",
        loc="left",
        fontsize=11,
        fontweight="bold",
        color="#16181d",
    )
    ax_ic.yaxis.set_major_formatter(PercentFormatter(1))

    for ax in (ax_curve, ax_dec, ax_ic):
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#d8dbe2")
        ax.grid(axis="y", color="#eef0f4", linewidth=0.6)
        ax.set_axisbelow(True)

    # 4. Summary text card
    ax_info.axis("off")
    m_is, m_va = payload["metrics"]["is"], payload["metrics"]["validation"]

    def _p(v, d=1):
        return "—" if v is None else f"{v * 100:+.{d}f}%"

    def _pa(v, d=1):
        return "—" if v is None else f"{v * 100:.{d}f}%"

    def _n(v, d=2):
        return "—" if v is None else f"{v:.{d}f}"

    def _bp(v):
        return "—" if v is None else f"{v:.1f} bp"

    lines = [
        ("指标", "样本内", "验证期"),
        ("夏普比率", _n(m_is.get("sharpe")), _n(m_va.get("sharpe"))),
        ("年化收益", _p(m_is.get("return")), _p(m_va.get("return"))),
        ("最大回撤", _pa(m_is.get("maxdrawdown")), _pa(m_va.get("maxdrawdown"))),
        ("单边换手", _pa(m_is.get("turnover")), _pa(m_va.get("turnover"))),
        ("换手收益", _bp(m_is.get("margin")), _bp(m_va.get("margin"))),
        ("Rank IC", _p(m_is.get("ic"), 2), _p(m_va.get("ic"), 2)),
        ("ICIR", _n(m_is.get("icir")), _n(m_va.get("icir"))),
        ("覆盖率", _pa(m_is.get("coverage")), _pa(m_va.get("coverage"))),
    ]
    ax_info.text(
        0.0,
        1.0,
        "核心指标对比",
        fontsize=11,
        fontweight="bold",
        color="#16181d",
        va="top",
    )
    y_pos = 0.87
    for idx, (k_lbl, v1, v2) in enumerate(lines):
        fw = "bold" if idx == 0 else "normal"
        col = "#7d8490" if idx == 0 else "#16181d"
        ax_info.text(
            0.0, y_pos, k_lbl, fontsize=9.2, fontweight=fw, color=col, va="center"
        )
        ax_info.text(
            0.62,
            y_pos,
            v1,
            fontsize=9.2,
            fontweight="bold" if idx > 0 else "bold",
            color=col,
            ha="right",
            va="center",
        )
        ax_info.text(
            0.98,
            y_pos,
            v2,
            fontsize=9.2,
            fontweight=fw,
            color=col,
            ha="right",
            va="center",
        )
        y_pos -= 0.088
    alerts = payload.get("alerts") or []
    if alerts:
        ax_info.text(
            0.0,
            max(0.02, y_pos - 0.02),
            "提示：" + "；".join(a["title"] for a in alerts[:3]),
            fontsize=8.5,
            color="#b45309",
            va="top",
            wrap=True,
        )

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=180)
    plt.close(fig)
    raw = buf.getvalue()
    if path is not None:
        Path(path).write_bytes(raw)
    return raw


def _blend_stats(daily_matrix: np.ndarray) -> dict[str, Any]:
    """对 N 条对齐日收益计算等权组合（仅用有效日均值）的核心表现。"""
    if daily_matrix.size == 0 or daily_matrix.shape[1] == 0:
        return {"return": None, "sharpe": None, "maxdrawdown": None, "cum": []}
    with np.errstate(invalid="ignore"):
        valid_counts = np.isfinite(daily_matrix).sum(axis=0)
        sums = np.nansum(daily_matrix, axis=0)
        blend = np.where(valid_counts > 0, sums / np.maximum(valid_counts, 1), np.nan)
    valid = blend[np.isfinite(blend)]
    if len(valid) < 2:
        cum, _ = _cumulative_and_drawdown(blend)
        return {
            "return": None,
            "sharpe": None,
            "maxdrawdown": None,
            "cum": _round_list(cum, 5),
        }
    mean_d = float(np.mean(valid))
    std_d = float(np.std(valid, ddof=1))
    ann_ret = mean_d * 240.0
    sharpe = (mean_d / std_d * math.sqrt(240.0)) if std_d > 1e-12 else None
    cum, dd = _cumulative_and_drawdown(blend)
    max_dd = float(abs(np.min(dd))) if len(dd) else None
    return {
        "return": _round_val(ann_ret, 5),
        "sharpe": _round_val(sharpe, 4),
        "maxdrawdown": _round_val(max_dd, 5),
        "cum": _round_list(cum, 5),
    }


def build_compare_payload(
    *,
    items: list[dict[str, Any]],
    dates: list[str],
    daily_series: dict[str, list[float | None]],
    correlation: list[list[float | None]],
    include_validation: bool = False,
    title: str | None = None,
) -> dict[str, Any]:
    """构建多因子横向对比报告数据（含等权组合与高相关因子对诊断）。"""
    from ashare.factor.windows import VALIDATION

    fmt_dates = [_fmt_date(d) for d in dates]
    split_index = None
    if include_validation and dates:
        for idx, d in enumerate(dates):
            if str(d) >= VALIDATION[0]:
                split_index = idx
                break

    curves: dict[str, list[float | None]] = {}
    matrix_rows = []
    formatted_items = []
    for item in items:
        eid = item["id"]
        s_info = _settings_summary(item.get("settings") or {})
        raw = np.array(
            [np.nan if v is None else float(v) for v in daily_series.get(eid, [])],
            dtype=np.float64,
        )
        cum, _ = _cumulative_and_drawdown(raw)
        curves[eid] = _round_list(cum, 5)
        if len(raw) == len(dates):
            matrix_rows.append(raw)
        entry_out: dict[str, Any] = {
            "id": eid,
            "name": item.get("name") or eid,
            "source": item.get("source") or "",
            "settings_label": f"{s_info['universe']} · {s_info['neutralize_label']} · 调仓 {s_info['rebalance']} 日",
            "is": item.get("is") or {},
        }
        if include_validation:
            entry_out["validation"] = item.get("validation") or {}
        formatted_items.append(entry_out)

    mat = np.vstack(matrix_rows) if matrix_rows else np.empty((0, len(dates)))
    is_slice = mat[:, :split_index] if split_index is not None else mat
    va_slice = mat[:, split_index:] if split_index is not None else np.empty((0, 0))
    blend_all = _blend_stats(mat)
    blend_is = _blend_stats(is_slice)
    blend_va = (
        _blend_stats(va_slice) if include_validation and split_index is not None else {}
    )
    curves["__blend__"] = blend_all["cum"]

    # High correlation pairs & average pairwise correlation
    high_pairs: list[dict[str, Any]] = []
    off_diag: list[float] = []
    n = len(formatted_items)
    clean_corr: list[list[float | None]] = []
    for i in range(n):
        row_out: list[float | None] = []
        row = correlation[i] if i < len(correlation) else []
        for j in range(n):
            v = _round_val(row[j] if j < len(row) else None, 4)
            row_out.append(v)
            if j > i and v is not None:
                off_diag.append(abs(v))
                if abs(v) >= 0.70:
                    high_pairs.append(
                        {
                            "a_id": formatted_items[i]["id"],
                            "a_name": formatted_items[i]["name"],
                            "b_id": formatted_items[j]["id"],
                            "b_name": formatted_items[j]["name"],
                            "corr": v,
                        }
                    )
        clean_corr.append(row_out)

    high_pairs.sort(key=lambda p: abs(p["corr"]), reverse=True)
    singles = [
        float(it["is"]["sharpe"])
        for it in formatted_items
        if _finite((it.get("is") or {}).get("sharpe")) is not None
    ]
    best_single = max(singles) if singles else None
    sharpe_gain = (
        round(blend_is["sharpe"] - best_single, 4)
        if blend_is["sharpe"] is not None and best_single is not None
        else None
    )
    avg_corr = round(sum(off_diag) / len(off_diag), 4) if off_diag else None

    blend_summary = {
        "sharpe": blend_is["sharpe"],
        "return": blend_is["return"],
        "maxdrawdown": blend_is["maxdrawdown"],
        "best_single_sharpe": _round_val(best_single, 4),
        "sharpe_gain": sharpe_gain,
        "avg_pairwise_corr": avg_corr,
        "val_sharpe": blend_va.get("sharpe") if include_validation else None,
        "val_return": blend_va.get("return") if include_validation else None,
    }

    alerts: list[dict[str, str]] = []
    if high_pairs:
        top = high_pairs[0]
        alerts.append(
            {
                "level": "warn",
                "title": f"发现 {len(high_pairs)} 对高相关因子（|r| ≥ 0.70）",
                "detail": f"最高为「{top['a_name']}」与「{top['b_name']}」（r = {top['corr']:+.2f}），同时纳入组合会重复计权。",
            }
        )
    elif sharpe_gain is not None and sharpe_gain > 0.15:
        alerts.append(
            {
                "level": "info",
                "title": "组合分散化增益显著",
                "detail": f"等权组合样本内夏普较最优单因子提升 +{sharpe_gain:.2f}，平均两两相关 {avg_corr:.2f}。",
            }
        )

    default_title = (
        f"多因子对比（{n} 个因子）"
        if n > 2
        else " vs ".join(it["name"] for it in formatted_items)
    )
    return {
        "kind": "compare",
        "meta": {
            "title": title or default_title,
            "count": n,
            "include_validation": bool(include_validation),
            "date_range": f"{fmt_dates[0]} ~ {fmt_dates[-1]}" if fmt_dates else None,
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        },
        "items": formatted_items,
        "dates": fmt_dates,
        "split_index": split_index,
        "curves": curves,
        "blend": blend_summary,
        "correlation": clean_corr,
        "high_corr_pairs": high_pairs,
        "alerts": alerts,
    }


def render_compare_html(payload: dict[str, Any]) -> str:
    template = (
        resources.files("ashare.report")
        .joinpath("templates/compare_report.html")
        .read_text(encoding="utf-8")
    )
    encoded = json.dumps(
        payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).replace("<", "\\u003c")
    title = (
        str(payload["meta"].get("title") or "多因子对比报告")
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )
    return template.replace("__COMPARE_TITLE__", title).replace(
        "__COMPARE_DATA__", encoded
    )


def render_compare_png(
    payload: dict[str, Any], path: str | Path | None = None
) -> bytes:
    """生成 1×2 多因子对比高清 PNG 图（累计收益曲线 + 相关性矩阵热力图）。"""
    plt = _setup_matplotlib()
    from matplotlib.ticker import PercentFormatter

    fig, (left, right) = plt.subplots(
        1, 2, figsize=(13.5, 5.4), gridspec_kw={"width_ratios": [1.8, 1.0]}
    )
    fig.patch.set_facecolor("#ffffff")
    fig.subplots_adjust(left=0.065, right=0.965, bottom=0.14, top=0.82, wspace=0.26)
    fig.suptitle(
        payload["meta"]["title"],
        x=0.065,
        y=0.94,
        ha="left",
        fontsize=15,
        fontweight="bold",
        color="#16181d",
    )

    dates = payload.get("dates") or []
    items = payload.get("items") or []
    x = np.arange(len(dates))
    split = payload.get("split_index")
    if len(dates):
        if split is not None and 0 < split < len(dates):
            left.axvspan(split, len(dates) - 1, color="#f4f5f8", zorder=0)
            left.axvline(split, color="#cfd3da", linestyle="--", lw=0.9)
        for i, item in enumerate(items):
            col = COMPARE_PALETTE[i % len(COMPARE_PALETTE)]
            y = np.array(
                [
                    np.nan if v is None else v
                    for v in payload["curves"].get(item["id"], [])
                ],
                dtype=float,
            )
            left.plot(x, y, color=col, lw=1.6, label=f"F{i + 1} {item['name'][:14]}")
        if payload["curves"].get("__blend__"):
            by = np.array(
                [np.nan if v is None else v for v in payload["curves"]["__blend__"]],
                dtype=float,
            )
            left.plot(x, by, color="#16181d", lw=2.0, linestyle="--", label="等权组合")
        ticks = np.unique(
            np.linspace(0, len(dates) - 1, min(6, len(dates))).astype(int)
        )
        left.set_xticks(ticks, [dates[i][:7] for i in ticks])
        left.legend(frameon=False, loc="upper left", fontsize=8.2, ncol=2)
    left.set_title("多空累计收益对比", loc="left", fontsize=11, fontweight="bold")
    left.yaxis.set_major_formatter(PercentFormatter(1))
    left.spines[["top", "right"]].set_visible(False)
    left.spines[["left", "bottom"]].set_color("#d8dbe2")
    left.grid(axis="y", color="#eef0f4", lw=0.6)

    # Correlation heatmap
    corr = payload.get("correlation") or []
    n = len(items)
    if n:
        mat = np.array(
            [
                [
                    0.0 if (j >= len(corr[i]) or corr[i][j] is None) else corr[i][j]
                    for j in range(n)
                ]
                for i in range(n)
            ],
            dtype=float,
        )
        right.imshow(mat, cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="auto")
        labels = [f"F{i + 1}" for i in range(n)]
        right.set_xticks(np.arange(n), labels, fontsize=8.5)
        right.set_yticks(np.arange(n), labels, fontsize=8.5)
        for i in range(n):
            for j in range(n):
                val = corr[i][j] if i < len(corr) and j < len(corr[i]) else None
                txt = "—" if val is None else f"{val:.2f}"
                color = (
                    "#ffffff" if (val is not None and abs(val) > 0.65) else "#16181d"
                )
                right.text(
                    j,
                    i,
                    txt,
                    ha="center",
                    va="center",
                    fontsize=8.2,
                    color=color,
                    fontweight="bold"
                    if i != j and val is not None and abs(val) >= 0.7
                    else "normal",
                )
    right.set_title("样本内日收益相关矩阵", loc="left", fontsize=11, fontweight="bold")

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=180)
    plt.close(fig)
    raw = buf.getvalue()
    if path is not None:
        Path(path).write_bytes(raw)
    return raw
