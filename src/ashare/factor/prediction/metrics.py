"""向量化涨跌预测与重叠收益评估指标（无额外第三方依赖）。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np

from ashare.factor.stats import variance_ratio

_NORMAL = NormalDist()


def _valid_binary_pairs(y_true, y_score) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y_true, dtype=np.float64).ravel()
    s = np.asarray(y_score, dtype=np.float64).ravel()
    if y.shape != s.shape:
        raise ValueError(f"y_true 长度 {y.size} 与 y_score 长度 {s.size} 不一致")
    mask = np.isfinite(y) & np.isfinite(s)
    y = y[mask]
    s = s[mask]
    if y.size and not np.all((y == 0.0) | (y == 1.0)):
        raise ValueError("二分类标签仅允许 0、1 或 NaN")
    return y, s


def _average_ranks(x: np.ndarray) -> np.ndarray:
    """向量化 1-based 平均秩（与 scipy/sklearn 并列处理一致）。"""
    n = x.size
    order = np.argsort(x, kind="mergesort")
    sx = x[order]
    change = np.empty(n + 1, dtype=bool)
    change[0] = True
    change[1:n] = sx[1:] != sx[:-1]
    change[n] = True
    edges = np.flatnonzero(change)
    starts = edges[:-1]
    ends = edges[1:]
    avg = 0.5 * (starts + ends + 1.0)
    sorted_ranks = np.repeat(avg, ends - starts)
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = sorted_ranks
    return ranks


def roc_auc(y_true, y_score) -> float:
    """向量化精确 ROC-AUC（Mann-Whitney U，严格平均秩处理并列值）。"""
    y, s = _valid_binary_pairs(y_true, y_score)
    n = y.size
    if n < 2:
        return math.nan
    order = np.argsort(s, kind="mergesort")
    ss = s[order]
    sy = y[order]
    change = np.empty(n + 1, dtype=bool)
    change[0] = True
    change[1:n] = ss[1:] != ss[:-1]
    change[n] = True
    edges = np.flatnonzero(change)
    starts = edges[:-1]
    ends = edges[1:]
    avg_ranks = 0.5 * (starts + ends + 1.0)
    csum_y = np.empty(n + 1, dtype=np.float64)
    csum_y[0] = 0.0
    np.cumsum(sy, out=csum_y[1:])
    n_pos = float(csum_y[n])
    n_neg = float(n) - n_pos
    if n_pos == 0.0 or n_neg == 0.0:
        return math.nan
    pos_in_run = csum_y[ends] - csum_y[starts]
    rank_sum = float(np.dot(avg_ranks, pos_in_run))
    return (rank_sum - n_pos * (n_pos + 1.0) * 0.5) / (n_pos * n_neg)


def brier_score(y_true, y_prob) -> float:
    """概率预测 Brier 分数（均方误差，越小越好；无信息基准为 p(1-p)）。"""
    y, p = _valid_binary_pairs(y_true, y_prob)
    if y.size == 0:
        return math.nan
    diff = p - y
    return float(np.mean(diff * diff))


def log_loss(y_true, y_prob, *, eps: float = 1e-15) -> float:
    """二分类对数损失（交叉熵，越小越好）。"""
    y, p = _valid_binary_pairs(y_true, y_prob)
    if y.size == 0:
        return math.nan
    pc = np.clip(p, eps, 1.0 - eps)
    return float(-np.mean(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc)))


def hit_rate(y_true, y_score, *, threshold: float = 0.0) -> float:
    """方向命中率（``y_score > threshold`` 判涨，``y_score < threshold`` 判跌，恰好等于阈值不计入）。"""
    y, s = _valid_binary_pairs(y_true, y_score)
    active = s != threshold
    if not active.any():
        return math.nan
    pred = (s[active] > threshold).astype(np.float64)
    return float(np.mean(pred == y[active]))


def balanced_accuracy(y_true, y_score, *, threshold: float = 0.0) -> float:
    """涨跌类别平衡准确率（正类召回率与负类召回率的均值，不受牛熊单边基准偏斜影响）。"""
    y, s = _valid_binary_pairs(y_true, y_score)
    active = s != threshold
    if not active.any():
        return math.nan
    ya = y[active]
    pred = s[active] > threshold
    pos = ya == 1.0
    neg = ya == 0.0
    if not pos.any() or not neg.any():
        return math.nan
    tpr = float(np.mean(pred[pos]))
    tnr = float(np.mean(~pred[neg]))
    return 0.5 * (tpr + tnr)


def information_coefficient(y_score, fwd_ret, *, method: str = "spearman") -> float:
    """预测分数与未来收益的 Pearson 或 Spearman 相关系数。"""
    if method not in ("pearson", "spearman"):
        raise ValueError("method 只能是 'pearson' 或 'spearman'")
    s = np.asarray(y_score, dtype=np.float64).ravel()
    r = np.asarray(fwd_ret, dtype=np.float64).ravel()
    if s.shape != r.shape:
        raise ValueError("y_score 与 fwd_ret 长度不一致")
    mask = np.isfinite(s) & np.isfinite(r)
    if int(np.count_nonzero(mask)) < 3:
        return math.nan
    x = s[mask]
    y = r[mask]
    if method == "spearman":
        x = _average_ranks(x)
        y = _average_ranks(y)
    dx = x - x.mean()
    dy = y - y.mean()
    nx = float(np.dot(dx, dx))
    ny = float(np.dot(dy, dy))
    if nx <= 0.0 or ny <= 0.0:
        return math.nan
    return float(np.dot(dx, dy) / math.sqrt(nx * ny))


def newey_west_tstat(
    x,
    lags: int | None = None,
    *,
    floor: bool = True,
) -> tuple[float, float]:
    """均值为零假设下的 Newey-West (Bartlett 核) HAC t 统计量与双侧渐近 p 值。

    复用 ``ashare.factor.stats.variance_ratio``：默认 ``floor=True`` 使负自相关不放宽显著性。
    """
    v = np.asarray(x, dtype=np.float64).ravel()
    v = v[np.isfinite(v)]
    n = v.size
    if n < 3:
        return math.nan, math.nan
    mean = float(v.mean())
    sd = float(v.std(ddof=1))
    if not sd > 0.0:
        return math.nan, math.nan
    lag_count = int(4 * (n / 100.0) ** (2.0 / 9.0)) if lags is None else int(lags)
    lag_count = max(0, min(lag_count, n - 2))
    q = variance_ratio(v, lags=lag_count, floor=floor)
    if not (math.isfinite(q) and q > 0.0):
        return math.nan, math.nan
    se = sd * math.sqrt(q / n)
    t_stat = mean / se
    p_val = 2.0 * (1.0 - _NORMAL.cdf(abs(t_stat)))
    return float(t_stat), float(p_val)


def non_overlapping_tstat(x, step: int) -> dict[str, object]:
    """将重叠 ``step`` 步的收益序列拆成 ``step`` 条无重叠相位子序列并分别检验。

    多 bar 预测（如 5m 序列预测未来 15m/30m/1h 涨跌）相邻样本高度重叠，
    单看普通 t 值会严重虚高；按全部 ``step`` 个起始相位分别计算 t 值，同时看中位与最差相位。
    """
    if not isinstance(step, (int, np.integer)) or step < 1:
        raise ValueError("step 须为正整数")
    step = int(step)
    v = np.asarray(x, dtype=np.float64).ravel()
    tstats = np.full(step, np.nan, dtype=np.float64)
    pvals = np.full(step, np.nan, dtype=np.float64)
    means = np.full(step, np.nan, dtype=np.float64)
    for phase in range(step):
        sub = v[phase::step]
        sub = sub[np.isfinite(sub)]
        if sub.size < 3:
            continue
        m = float(sub.mean())
        sd = float(sub.std(ddof=1))
        means[phase] = m
        if sd > 0.0:
            ts = m / (sd / math.sqrt(sub.size))
            tstats[phase] = ts
            pvals[phase] = 2.0 * (1.0 - _NORMAL.cdf(abs(ts)))
    valid_t = tstats[np.isfinite(tstats)]
    if valid_t.size == 0:
        return dict(
            step=step,
            median_tstat=math.nan,
            mean_tstat=math.nan,
            min_abs_tstat=math.nan,
            phase_tstats=tstats,
            phase_pvalues=pvals,
            phase_means=means,
        )
    idx_min = int(np.argmin(np.abs(valid_t)))
    return dict(
        step=step,
        median_tstat=float(np.median(valid_t)),
        mean_tstat=float(np.mean(valid_t)),
        min_abs_tstat=float(valid_t[idx_min]),
        phase_tstats=tstats,
        phase_pvalues=pvals,
        phase_means=means,
    )


@dataclass(frozen=True)
class PredictionReport:
    """高频涨跌预测单次评估报告。"""

    n_total: int
    n_valid: int
    n_direction: int
    up_rate: float
    auc: float
    hit_rate: float
    balanced_accuracy: float
    brier: float
    log_loss: float
    pearson_ic: float
    spearman_ic: float
    signed_ret_mean: float
    signed_ret_nw_tstat: float
    signed_ret_nw_pvalue: float
    non_overlapping_median_tstat: float
    non_overlapping_min_tstat: float
    top_decile_ret: float
    bottom_decile_ret: float
    spread_ret: float


def evaluate_predictions(
    scores,
    fwd_ret,
    *,
    labels=None,
    threshold: float | None = None,
    deadzone: float = 0.0,
    horizon: int = 1,
    is_prob: bool = False,
    lags: int | None = None,
) -> PredictionReport:
    """一次性输出分类质量、排序 IC、HAC t 值、无重叠相位检验与十分位收益差。"""
    from .labels import direction_labels

    s = np.asarray(scores, dtype=np.float64).ravel()
    r = np.asarray(fwd_ret, dtype=np.float64).ravel()
    if s.shape != r.shape:
        raise ValueError("scores 与 fwd_ret 形状不一致")
    y = (
        direction_labels(r, deadzone=deadzone)
        if labels is None
        else np.asarray(labels, dtype=np.float64).ravel()
    )
    if y.shape != s.shape:
        raise ValueError("labels 与 scores 形状不一致")

    thr = (0.5 if is_prob else 0.0) if threshold is None else float(threshold)
    valid_sr = np.isfinite(s) & np.isfinite(r)
    valid_sy = np.isfinite(s) & np.isfinite(y)
    n_total = int(s.size)
    n_valid = int(np.count_nonzero(valid_sr))
    n_dir = int(np.count_nonzero(valid_sy))
    up_rate = float(np.mean(y[valid_sy])) if n_dir > 0 else math.nan

    auc_val = roc_auc(y, s)
    hr_val = hit_rate(y, s, threshold=thr)
    ba_val = balanced_accuracy(y, s, threshold=thr)
    brier_val = brier_score(y, s) if is_prob else math.nan
    ll_val = log_loss(y, s) if is_prob else math.nan
    pic = information_coefficient(s, r, method="pearson")
    sic = information_coefficient(s, r, method="spearman")

    # 符号方向收益保留原时间轴位置（缺失或等于阈值记 NaN），以便 HAC 和相位采样对齐真实 bar 间隔。
    signed = np.full(n_total, np.nan, dtype=np.float64)
    sign = np.sign(s - thr)
    active = valid_sr & (sign != 0.0)
    signed[active] = sign[active] * r[active]
    signed_mean = float(np.mean(signed[active])) if active.any() else math.nan
    nw_lags = max(int(horizon) - 1, 0) if lags is None and horizon > 1 else lags
    nw_t, nw_p = newey_west_tstat(signed, lags=nw_lags)
    no = non_overlapping_tstat(signed, step=max(int(horizon), 1))

    if n_valid >= 10:
        sv = s[valid_sr]
        rv = r[valid_sr]
        q10, q90 = np.quantile(sv, [0.1, 0.9])
        top = rv[sv >= q90]
        bot = rv[sv <= q10]
        top_ret = float(top.mean()) if top.size else math.nan
        bot_ret = float(bot.mean()) if bot.size else math.nan
        spread = (
            top_ret - bot_ret
            if math.isfinite(top_ret) and math.isfinite(bot_ret)
            else math.nan
        )
    else:
        top_ret = bot_ret = spread = math.nan

    return PredictionReport(
        n_total=n_total,
        n_valid=n_valid,
        n_direction=n_dir,
        up_rate=up_rate,
        auc=auc_val,
        hit_rate=hr_val,
        balanced_accuracy=ba_val,
        brier=brier_val,
        log_loss=ll_val,
        pearson_ic=pic,
        spearman_ic=sic,
        signed_ret_mean=signed_mean,
        signed_ret_nw_tstat=nw_t,
        signed_ret_nw_pvalue=nw_p,
        non_overlapping_median_tstat=float(no["median_tstat"]),
        non_overlapping_min_tstat=float(no["min_abs_tstat"]),
        top_decile_ret=top_ret,
        bottom_decile_ret=bot_ret,
        spread_ret=spread,
    )
