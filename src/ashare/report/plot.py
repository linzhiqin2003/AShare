"""通用回测图表导出：从任意 `Tearsheet` 数据一键生成高清 PNG（DESIGN 6.14）。

自动识别两种模式：
1. **现金流模式**（`data["cashflow"]` 存在）：
   - 上图：组合市值 vs 累计投入本金（虚线）+ 可选同口径对照曲线 + 峰值/谷底与右侧终点标注；
   - 中图（存在 `ref_series` 或 `events` 时）：参照指数相对历史高点回撤 + 按档位着色的加仓落点；
   - 下图：组合水下权益回撤（策略 vs 对照）。
2. **标准净值模式**（A 股/纯多头无外部现金流回测）：
   - 上图：策略净值 vs 基准净值 + 最深回撤区间阴影 + 右侧终值与年化/夏普标注；
   - 下图：水下净值回撤（策略 vs 基准）+ 最大回撤标注。
"""

from __future__ import annotations

import datetime as dt
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

_CJK_CANDIDATES = (
    "PingFang SC",
    "Hiragino Sans GB",
    "Noto Sans CJK SC",
    "Source Han Sans SC",
    "Microsoft YaHei",
    "Arial Unicode MS",
    "DejaVu Sans",
)

_PALETTE = {
    "bg": "#FFFFFF",
    "ink": "#111827",
    "ink2": "#4B5563",
    "ink3": "#6B7280",
    "grid": "#E5E7EB",
    "spine": "#D1D5DB",
    "strat": "#1D4ED8",
    "comp1": "#0D9488",
    "comp2": "#D97706",
    "comp3": "#7C3AED",
    "cost": "#475569",
    "bench": "#9CA3AF",
    "dd_red": "#DC2626",
    "dd_amber": "#D97706",
    "dd_blue": "#2563EB",
    "ref_line": "#334155",
}


@lru_cache(maxsize=1)
def _load_matplotlib() -> tuple[Any, Any]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    avail = {f.name for f in font_manager.fontManager.ttflist}
    chosen = [name for name in _CJK_CANDIDATES if name in avail]
    if not chosen:
        chosen = ["DejaVu Sans"]
    plt.rcParams["font.sans-serif"] = chosen
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["text.parse_math"] = False
    return plt, mdates


def _parse_dates(dates: list[str]) -> list[dt.datetime]:
    return [dt.datetime.fromisoformat(d[:10]) for d in dates]


def _style_axis(ax: Any, *, show_x: bool = False) -> None:
    ax.set_facecolor(_PALETTE["bg"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(_PALETTE["spine"])
    ax.spines["bottom"].set_color(_PALETTE["spine"])
    ax.grid(axis="y", color=_PALETTE["grid"], linestyle="-", linewidth=0.7, alpha=0.85)
    ax.grid(axis="x", color="#F3F4F6", linestyle="-", linewidth=0.6)
    ax.tick_params(colors=_PALETTE["ink2"], labelsize=9.5, length=3)
    if not show_x:
        ax.tick_params(labelbottom=False)


def _format_money_scale(max_val: float, currency: str) -> tuple[float, str, str]:
    ccy = (currency or "").upper()
    if ccy in ("CNY", "RMB"):
        if max_val >= 2e4:
            return 1e4, "万元 (CNY)", "万"
        return 1.0, "元 (CNY)", "元"
    if ccy == "USD":
        if max_val >= 2e4:
            return 1e3, "千美元 (k USD)", "k"
        return 1.0, "美元 (USD)", ""
    if max_val >= 2e4:
        return 1e4, f"万 ({ccy})", "万"
    return 1.0, ccy or "金额", ""


def _spread_y_labels(
    items: list[tuple[float, str, str, int]],
    y_min: float,
    y_max: float,
    min_gap_frac: float = 0.085,
) -> list[tuple[float, str, str, int]]:
    """避免右侧线尾标签纵向重叠。"""
    if not items:
        return []
    span = max(y_max - y_min, 1e-6)
    min_gap = span * min_gap_frac
    ordered = sorted(items, key=lambda x: x[0])
    ys = [x[0] for x in ordered]
    for i in range(1, len(ys)):
        if ys[i] - ys[i - 1] < min_gap:
            ys[i] = ys[i - 1] + min_gap
    top_limit = y_max * 0.98
    if ys[-1] > top_limit and len(ys) > 1:
        shift = ys[-1] - top_limit
        ys = [y - shift for y in ys]
        for i in range(len(ys) - 2, -1, -1):
            if ys[i + 1] - ys[i] < min_gap:
                ys[i] = ys[i + 1] - min_gap
    return [
        (max(y_min * 1.01, ys[i]), ordered[i][1], ordered[i][2], ordered[i][3])
        for i in range(len(ordered))
    ]


def _plot_cashflow(data: dict[str, Any], path: Path, dpi: int, figsize) -> Path:
    plt, mdates = _load_matplotlib()
    cf = data["cashflow"]
    s = cf["summary"]
    dates = data["daily"]["date"]
    xs = _parse_dates(dates)
    eq = np.asarray(cf["daily"]["equity"], dtype=float)
    cost = np.asarray(cf["daily"]["cumulative_cost"], dtype=float)
    dd = np.asarray(cf["daily"]["equity_drawdown"], dtype=float) * 100.0
    comps = cf.get("comparisons") or []
    ref = cf.get("ref_series")
    events = cf.get("events") or []
    has_mid = ref is not None or bool(events)

    all_max = max(
        float(np.nanmax(eq)),
        float(np.nanmax(cost)),
        *(float(np.nanmax(c["equity"])) for c in comps),
    )
    scale, y_unit, suffix = _format_money_scale(all_max, cf.get("currency", "CNY"))
    eq_s = eq / scale
    cost_s = cost / scale

    fig_size = figsize or ((13.8, 10.2) if has_mid else (13.2, 7.8))
    if has_mid:
        fig, axes = plt.subplots(
            3,
            1,
            figsize=fig_size,
            dpi=dpi,
            gridspec_kw={"height_ratios": [2.25, 1.15, 1.0], "hspace": 0.14},
            sharex=True,
        )
        ax1, ax2, ax3 = axes
    else:
        fig, (ax1, ax3) = plt.subplots(
            2,
            1,
            figsize=fig_size,
            dpi=dpi,
            gridspec_kw={"height_ratios": [2.2, 1.0], "hspace": 0.14},
            sharex=True,
        )
        ax2 = None
    fig.patch.set_facecolor(_PALETTE["bg"])

    # Header title + KPI subtitle
    title = str(data["meta"].get("title") or "资金流回测报告")
    xirr_str = f"{s['xirr'] * 100:.1f}%" if s.get("xirr") is not None else "—"
    mdd_str = (
        f"{s['equity_max_drawdown'] * 100:.1f}%"
        if s.get("equity_max_drawdown") is not None
        else "—"
    )
    mult_str = (
        f"{s['return_multiple']:.2f}x" if s.get("return_multiple") is not None else "—"
    )
    sub = (
        f"{dates[0]} .. {dates[-1]}  |  累计投入 {s['total_invested'] / scale:.2f}{suffix}"
        f"  |  期末市值 {s['final_equity'] / scale:.2f}{suffix} ({mult_str})"
        f"  |  XIRR {xirr_str}  |  实盘最大回撤 {mdd_str}"
    )
    fig.suptitle(
        title,
        x=0.06,
        y=0.978,
        ha="left",
        fontsize=15.5,
        fontweight=600,
        color=_PALETTE["ink"],
    )
    fig.text(0.06, 0.942, sub, ha="left", fontsize=10.2, color=_PALETTE["ink2"])

    # Right margin extension for clean non-overlapping end labels
    span_days = max((xs[-1] - xs[0]).days, 30)
    x_right = xs[-1] + dt.timedelta(days=int(span_days * 0.21))

    # Panel A: Equity vs Cumulative Cost + Comparisons
    _style_axis(ax1, show_x=False)
    ax1.fill_between(
        xs,
        cost_s,
        eq_s,
        where=(eq_s >= cost_s),
        color="#DBEAFE",
        alpha=0.35,
        interpolate=True,
    )
    ax1.fill_between(
        xs,
        cost_s,
        eq_s,
        where=(eq_s < cost_s),
        color="#FEE2E2",
        alpha=0.45,
        interpolate=True,
    )
    ax1.plot(xs, eq_s, color=_PALETTE["strat"], lw=2.2, label="策略市值", zorder=5)
    comp_colors = (_PALETTE["comp1"], _PALETTE["comp2"], _PALETTE["comp3"])
    end_labels: list[tuple[float, str, str, int]] = [
        (
            float(eq_s[-1]),
            f"策略  {eq_s[-1]:.1f}{suffix} (XIRR {xirr_str})",
            _PALETTE["strat"],
            700,
        ),
        (
            float(cost_s[-1]),
            f"累计本金  {cost_s[-1]:.1f}{suffix}",
            _PALETTE["cost"],
            500,
        ),
    ]
    for idx, comp in enumerate(comps):
        col = comp_colors[idx % len(comp_colors)]
        cs = np.asarray(comp["equity"], dtype=float) / scale
        ax1.plot(
            xs,
            cs,
            color=col,
            lw=1.6,
            linestyle="--" if idx % 2 == 0 else "-.",
            label=comp["name"],
            zorder=4,
        )
        cx = f" ({comp['xirr'] * 100:.1f}%)" if comp.get("xirr") is not None else ""
        end_labels.append(
            (float(cs[-1]), f"{comp['name']}  {cs[-1]:.1f}{suffix}{cx}", col, 600)
        )
    ax1.step(
        xs,
        cost_s,
        where="post",
        color=_PALETTE["cost"],
        lw=1.4,
        linestyle=":",
        label="累计投入本金",
        zorder=3,
    )

    ymax = (
        max(
            float(np.nanmax(eq_s)),
            *(float(np.nanmax(c["equity"])) / scale for c in comps),
            1e-6,
        )
        * 1.14
    )
    ax1.set_ylim(0.0, ymax)
    ax1.set_xlim(xs[0] - dt.timedelta(days=max(int(span_days * 0.02), 5)), x_right)
    ax1.set_ylabel(y_unit, fontsize=10, color=_PALETTE["ink2"])
    ax1.legend(
        loc="upper left", frameon=False, fontsize=9.2, ncol=min(len(comps) + 2, 4)
    )

    # Annotate all-time peak & worst drawdown trough on Panel A
    pk_all = int(np.argmax(eq_s))
    ax1.scatter([xs[pk_all]], [eq_s[pk_all]], color=_PALETTE["strat"], s=28, zorder=6)
    ax1.annotate(
        f"峰值 {dates[pk_all][:7]}: {eq_s[pk_all]:.1f}{suffix}",
        xy=(xs[pk_all], eq_s[pk_all]),
        xytext=(-14 if pk_all > len(xs) * 0.65 else 14, 10),
        textcoords="offset points",
        ha="right" if pk_all > len(xs) * 0.65 else "left",
        fontsize=8.8,
        fontweight=600,
        color=_PALETTE["strat"],
        bbox=dict(boxstyle="round,pad=0.18", fc="#FFFFFF", ec="none", alpha=0.85),
    )
    date_to_idx = {d: i for i, d in enumerate(dates)}
    tr_idx = date_to_idx.get(s.get("equity_trough_date", ""))
    if tr_idx is not None and s.get("equity_max_drawdown", 0.0) < -0.10:
        ax1.scatter(
            [xs[tr_idx]], [eq_s[tr_idx]], color=_PALETTE["dd_red"], s=28, zorder=6
        )
        # Put trough label below the curve when near the bottom, or slightly above with crisp arrow & white pill
        below_ok = eq_s[tr_idx] > ymax * 0.16
        ax1.annotate(
            f"谷底 {dates[tr_idx][:7]}: {eq_s[tr_idx]:.1f}{suffix} ({mdd_str})",
            xy=(xs[tr_idx], eq_s[tr_idx]),
            xytext=(0, -24 if below_ok else 32),
            textcoords="offset points",
            ha="center",
            va="top" if below_ok else "bottom",
            fontsize=8.5,
            fontweight=600,
            color=_PALETTE["dd_red"],
            bbox=dict(
                boxstyle="round,pad=0.22",
                fc="#FFFFFF",
                ec="#FCA5A5",
                lw=0.7,
                alpha=0.94,
            ),
            arrowprops=dict(arrowstyle="-", color=_PALETTE["dd_red"], lw=0.8),
            zorder=7,
        )

    for y_pos, txt, col, weight in _spread_y_labels(end_labels, 0.0, ymax):
        ax1.text(
            xs[-1] + dt.timedelta(days=max(int(span_days * 0.015), 5)),
            y_pos,
            txt,
            fontsize=8.8,
            fontweight=600 if weight >= 650 else "normal",
            color=col,
            va="center",
            ha="left",
        )

    # Panel B: Reference Index Drawdown + Trigger Buy Markers
    if ax2 is not None:
        _style_axis(ax2, show_x=False)
        if ref is not None:
            rdd = np.asarray(ref["drawdown"], dtype=float) * 100.0
            ax2.fill_between(xs, rdd, 0.0, color="#E2E8F0", alpha=0.55)
            ax2.plot(
                xs,
                rdd,
                color=_PALETTE["ref_line"],
                lw=1.25,
                label=f"{ref['name']} 相对高点回撤",
            )
            y2_min = min(float(np.nanmin(rdd)) * 1.15, -12.0)
        else:
            rdd = dd
            y2_min = min(float(np.nanmin(dd)) * 1.15, -12.0)

        # Group events by tier_label dynamically (supports any custom tiers!)
        tier_order = list(dict.fromkeys(e.get("tier_label", "买入") for e in events))
        tier_styles = [
            (_PALETTE["dd_blue"], "o", 38),
            (_PALETTE["dd_amber"], "s", 48),
            (_PALETTE["dd_red"], "D", 62),
            ("#7C3AED", "^", 54),
        ]
        for tidx, tlab in enumerate(tier_order):
            t_evs = [e for e in events if e.get("tier_label", "买入") == tlab]
            col, marker, size = tier_styles[tidx % len(tier_styles)]
            ex_xs = []
            ex_ys = []
            thr = None
            for e in t_evs:
                i = e.get("exec_idx")
                if i is None:
                    i = date_to_idx.get(e.get("exec_date", ""))
                if i is not None and 0 <= i < len(xs):
                    ex_xs.append(xs[i])
                    sig_i = date_to_idx.get(e.get("signal_date", ""), i)
                    ex_ys.append(float(rdd[sig_i]))
                    if thr is None and e.get("tier_drawdown"):
                        thr = -float(e["tier_drawdown"]) * 100.0
            if thr is not None and thr < 0:
                ax2.axhline(thr, color=col, lw=0.8, linestyle=":", alpha=0.55)
                y2_min = min(y2_min, thr - 4.0)
            if ex_xs:
                ax2.scatter(
                    ex_xs,
                    ex_ys,
                    color=col,
                    marker=marker,
                    s=size,
                    edgecolors="#FFFFFF",
                    linewidths=0.8,
                    label=f"{tlab} ({len(ex_xs)}次)",
                    zorder=6,
                )
        ax2.set_ylim(y2_min, 3.0)
        ax2.set_ylabel("参照回撤 (%)", fontsize=9.8, color=_PALETTE["ink2"])
        ax2.legend(
            loc="lower left",
            frameon=False,
            fontsize=8.8,
            ncol=min(len(tier_order) + 1, 5),
        )

    # Panel C: Underwater Equity Drawdown
    _style_axis(ax3, show_x=True)
    ax3.fill_between(xs, dd, 0.0, color="#FECACA", alpha=0.45)
    ax3.plot(
        xs,
        dd,
        color=_PALETTE["dd_red"],
        lw=1.45,
        label=f"策略权益回撤 (最大 {mdd_str})",
    )
    if comps:
        c0 = comps[0]
        c0_dd = np.asarray(c0["drawdown"], dtype=float) * 100.0
        ax3.plot(
            xs,
            c0_dd,
            color=_PALETTE["comp1"],
            lw=1.25,
            linestyle="--",
            label=f"{c0['name']} (最大 {float(np.nanmin(c0_dd)):.1f}%)",
        )
    ax3.set_ylim(min(float(np.nanmin(dd)) * 1.12, -10.0), 3.0)
    ax3.set_ylabel("持仓回撤 (%)", fontsize=9.8, color=_PALETTE["ink2"])
    ax3.legend(loc="lower left", frameon=False, fontsize=8.8, ncol=2)
    ax3.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.subplots_adjust(left=0.065, right=0.98, top=0.915, bottom=0.055)
    fig.savefig(path, dpi=dpi, facecolor=_PALETTE["bg"])
    plt.close(fig)
    return path


def _plot_standard(
    data: dict[str, Any], path: Path, dpi: int, figsize, *, return_pct: bool = False
) -> Path:
    plt, mdates = _load_matplotlib()
    dl = data["daily"]
    s = data["summary"]
    dates = dl["date"]
    xs = _parse_dates(dates)
    nav = np.asarray(dl["nav"], dtype=float)
    dd = np.asarray(dl["drawdown"], dtype=float) * 100.0
    bnav = (
        np.asarray(dl["benchmark_nav"], dtype=float)
        if dl.get("benchmark_nav")
        else None
    )
    bdd = (
        np.asarray(dl["benchmark_drawdown"], dtype=float) * 100.0
        if dl.get("benchmark_drawdown")
        else None
    )
    bname = (data["meta"].get("benchmark") or {}).get("name") or "基准"
    y_strat = (nav - 1.0) * 100.0 if return_pct else nav
    y_bench = (
        ((bnav - 1.0) * 100.0 if return_pct else bnav) if bnav is not None else None
    )

    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=figsize or (13.2, 7.8),
        dpi=dpi,
        gridspec_kw={"height_ratios": [2.25, 1.0], "hspace": 0.14},
        sharex=True,
    )
    fig.patch.set_facecolor(_PALETTE["bg"])

    title = str(data["meta"].get("title") or "回测报告")
    ar = (
        f"{s['annual_return'] * 100:.1f}%"
        if s.get("annual_return") is not None
        else "—"
    )
    sh = f"{s['sharpe']:.2f}" if s.get("sharpe") is not None else "—"
    mdd = (
        f"{s['max_drawdown'] * 100:.1f}%" if s.get("max_drawdown") is not None else "—"
    )
    cum_r = (nav[-1] - 1.0) * 100.0
    sub = (
        f"{dates[0]} .. {dates[-1]}  |  终值 {nav[-1]:.2f}x ({cum_r:+.1f}%)"
        f"  |  年化 {ar}  |  夏普 {sh}  |  最大回撤 {mdd}"
    )
    fig.suptitle(
        title,
        x=0.065,
        y=0.968,
        ha="left",
        fontsize=15.0,
        fontweight=600,
        color=_PALETTE["ink"],
    )
    fig.text(0.065, 0.920, sub, ha="left", fontsize=10.0, color=_PALETTE["ink2"])

    span_days = max((xs[-1] - xs[0]).days, 30)
    x_right = xs[-1] + dt.timedelta(days=int(span_days * 0.22))

    _style_axis(ax1, show_x=False)
    if return_pct:
        ax1.axhline(0.0, color=_PALETTE["spine"], lw=0.9, linestyle="--", zorder=2)
    ax1.plot(
        xs,
        y_strat,
        color=_PALETTE["strat"],
        lw=2.0,
        label="策略收益率" if return_pct else "策略净值",
        zorder=5,
    )
    labels = [
        (
            float(y_strat[-1]),
            f"策略  {cum_r:+.1f}% ({nav[-1]:.2f}x)"
            if return_pct
            else f"策略  {nav[-1]:.2f}x ({cum_r:+.1f}%)",
            _PALETTE["strat"],
            700,
        )
    ]
    if y_bench is not None and bnav is not None:
        valid = np.isfinite(y_bench)
        ax1.plot(
            xs,
            np.where(valid, y_bench, np.nan),
            color=_PALETTE["bench"],
            lw=1.5,
            label=bname,
            zorder=4,
        )
        last_b_nav = float(bnav[valid][-1]) if valid.any() else 1.0
        last_b_y = float(y_bench[valid][-1]) if valid.any() else 0.0
        b_cum = (last_b_nav - 1.0) * 100.0
        labels.append(
            (
                last_b_y,
                f"{bname}  {b_cum:+.1f}% ({last_b_nav:.2f}x)"
                if return_pct
                else f"{bname}  {last_b_nav:.2f}x ({b_cum:+.1f}%)",
                _PALETTE["ink3"],
                500,
            )
        )

    pk_i = int(np.argmax(y_strat))
    pk_nav = float(nav[pk_i])
    ax1.scatter([xs[pk_i]], [y_strat[pk_i]], color=_PALETTE["strat"], s=28, zorder=6)
    ax1.annotate(
        f"峰值 {dates[pk_i][:7]}: {(pk_nav - 1.0) * 100:+.0f}% ({pk_nav:.2f}x)"
        if return_pct
        else f"峰值 {dates[pk_i][:7]}: {pk_nav:.2f}x ({(pk_nav - 1.0) * 100:+.0f}%)",
        xy=(xs[pk_i], y_strat[pk_i]),
        xytext=(-14 if pk_i > len(xs) * 0.6 else 14, 8),
        textcoords="offset points",
        ha="right" if pk_i > len(xs) * 0.6 else "left",
        fontsize=8.8,
        fontweight=600,
        color=_PALETTE["strat"],
        bbox=dict(boxstyle="round,pad=0.18", fc="#FFFFFF", ec="none", alpha=0.85),
    )

    lo_raw = min(
        float(np.nanmin(y_strat)),
        float(np.nanmin(y_bench)) if y_bench is not None else float(np.nanmin(y_strat)),
    )
    hi_raw = max(
        float(np.nanmax(y_strat)),
        float(np.nanmax(y_bench)) if y_bench is not None else float(np.nanmax(y_strat)),
    )
    pad_y = max((hi_raw - lo_raw) * 0.12, 5.0 if return_pct else 0.1)
    ymin = lo_raw - pad_y * 0.5 if return_pct else max(0.0, lo_raw - pad_y * 0.4)
    ymax = hi_raw + pad_y
    ax1.set_ylim(ymin, ymax)
    ax1.set_xlim(xs[0] - dt.timedelta(days=max(int(span_days * 0.02), 5)), x_right)
    ax1.set_ylabel(
        "累计收益率 (%)" if return_pct else "单位净值 (倍)",
        fontsize=10,
        color=_PALETTE["ink2"],
    )
    ax1.legend(loc="upper left", frameon=False, fontsize=9.2, ncol=2)
    for y_pos, txt, col, weight in _spread_y_labels(labels, ymin, ymax):
        ax1.text(
            xs[-1] + dt.timedelta(days=max(int(span_days * 0.015), 5)),
            y_pos,
            txt,
            fontsize=8.8,
            fontweight=600 if weight >= 650 else "normal",
            color=col,
            va="center",
            ha="left",
        )

    _style_axis(ax2, show_x=True)
    ax2.fill_between(xs, dd, 0.0, color="#DBEAFE", alpha=0.45)
    ax2.plot(xs, dd, color=_PALETTE["strat"], lw=1.4, label=f"策略回撤 ({mdd})")
    if bdd is not None:
        ax2.plot(
            xs,
            bdd,
            color=_PALETTE["bench"],
            lw=1.2,
            linestyle="--",
            label=f"{bname} 回撤 (最大 {float(np.nanmin(bdd)):.1f}%)",
        )
    ax2.set_ylim(min(float(np.nanmin(dd)) * 1.12, -5.0), 3.0)
    ax2.set_ylabel("水下回撤 (%)", fontsize=9.8, color=_PALETTE["ink2"])
    ax2.legend(loc="lower left", frameon=False, fontsize=8.8, ncol=2)
    ax2.xaxis.set_major_formatter(
        mdates.DateFormatter("%Y-%m" if span_days < 600 else "%Y")
    )

    fig.subplots_adjust(left=0.072, right=0.98, top=0.88, bottom=0.065)
    fig.savefig(path, dpi=dpi, facecolor=_PALETTE["bg"])
    plt.close(fig)
    return path


def plot_tearsheet(
    data: dict[str, Any],
    path: str | Path,
    *,
    dpi: int = 240,
    figsize: tuple[float, float] | None = None,
    return_pct: bool = False,
) -> Path:
    """把 `build_tearsheet` 的输出渲染为高清 PNG 图片并返回路径。"""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if data.get("cashflow") is not None:
        return _plot_cashflow(data, out, dpi, figsize)
    return _plot_standard(data, out, dpi, figsize, return_pct=return_pct)


__all__ = ["plot_tearsheet"]
