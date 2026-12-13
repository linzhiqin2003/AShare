"""研究图：累加多空收益、上证基准、验证底色和十分组。"""

from pathlib import Path


def alpha_chart(rows, data, path, title):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.ticker import PercentFormatter

    from ashare.factor.windows import VALIDATION
    from ashare.platform.benchmarks import Benchmarks

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["PingFang SC", "Hiragino Sans GB"],
            "axes.unicode_minus": False,
            "font.size": 10,
        }
    )
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(15, 5.4), gridspec_kw={"width_ratios": [2.2, 1]}
    )
    fig.subplots_adjust(left=0.065, right=0.98, bottom=0.13, top=0.82, wspace=0.30)
    fig.suptitle(title, x=0.065, ha="left", fontsize=17)
    colors = ("#3366a3", "#cf713d")
    endpoints = []
    dates = np.concatenate([rows[0][2][f"{p}.dates"] for p in ("is", "validation")])
    x = np.arange(len(dates))
    split = int(np.searchsorted(dates, VALIDATION[0]))
    left.axvspan(split, len(dates) - 1, color="#f1f2f3", zorder=0)
    left.text(
        (split + len(dates) - 1) / 2,
        0.04,
        "验证期",
        transform=left.get_xaxis_transform(),
        ha="center",
        va="bottom",
        color="#707070",
    )
    for i, (config, summary, arrays) in enumerate(rows):
        label = "行业中性" if config["group_neutralize"] else "不中性化"
        pnl = np.concatenate(
            [arrays[f"{p}.pnl.long_short"] for p in ("is", "validation")]
        )
        curve = np.cumsum(np.nan_to_num(pnl))
        left.plot(x, curve, color=colors[i], lw=1.7)
        a, b = summary["is"]["sharpe"], summary["validation"]["sharpe"]

        def score(value):
            return "—" if value is None else f"{value:.3f}"

        endpoints.append(
            (curve[-1], f"{label}\n夏普 {score(a)} / {score(b)}", colors[i])
        )
        groups = np.concatenate(
            [arrays[f"{p}.groups"] for p in ("is", "validation")], axis=1
        )
        right.bar(
            np.arange(1, len(groups) + 1) + (i - 0.5) * 0.36,
            np.nanmean(groups, axis=1) * 240,
            width=0.34,
            color=colors[i],
        )
        right.text(
            0.01,
            1.08 - i * 0.055,
            label,
            transform=right.transAxes,
            color=colors[i],
            ha="left",
        )
    benchmarks = Benchmarks(data=data)
    daily = benchmarks.daily("000001.SH", rows[0][0]["trade_at"])
    if not daily:
        from .core import CLIError

        plt.close(fig)
        raise CLIError(
            "本地没有上证指数 000001.SH 行情，无法生成指定基准图", 2, "data_unavailable"
        )
    baseline = np.cumsum(np.nan_to_num([daily.get(str(day), np.nan) for day in dates]))
    left.plot(x, baseline, color="#a3a6aa", lw=1.2, zorder=1)
    endpoints.append((baseline[-1], "上证指数", "#7c8085"))
    low, high = left.get_ylim()
    gap = (high - low) * 0.15
    ordered = sorted(endpoints)
    positions = []
    for y, _, _ in ordered:
        positions.append(max(y, positions[-1] + gap) if positions else y)
    shift = max(0, positions[-1] - high)
    for (y, text, color), target in zip(ordered, positions, strict=True):
        left.annotate(
            text,
            xy=(x[-1], y),
            xytext=(len(x) * 1.025, target - shift),
            color=color,
            ha="left",
            va="center",
            fontsize=10,
            arrowprops={"arrowstyle": "-", "color": color, "lw": 0.7},
        )
    left.set_xlim(0, len(x) * 1.32)
    ticks = np.unique(np.linspace(0, len(x) - 1, 6).astype(int))
    left.set_xticks(
        ticks, [str(dates[i])[:4] + "-" + str(dates[i])[4:6] for i in ticks]
    )
    left.set_title("多空累计收益 · 日收益简单累加", loc="left", pad=14)
    right.set_title("十分组年化收益 · G1 最高", loc="left", pad=35)
    right.set_xticks(np.arange(1, 11), [f"G{i}" for i in range(1, 11)])
    right.tick_params(axis="x", labelsize=9)
    for axis in (left, right):
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.spines[["top", "right"]].set_visible(False)
        axis.spines[["left", "bottom"]].set_color("#dedede")
        axis.grid(axis="y", color="#eeeeee", linewidth=0.6)
        axis.set_axisbelow(True)
    path = Path(path)
    fig.savefig(path, dpi=180)
    plt.close(fig)
