"""多模型因果滚动集成与统一 Alpha 面板契约（.npz）。

不管上游融合模型是线性（Ridge）、树模型（LightGBM）还是深度网络（MLP / CS-Attn / GRU），
只要产出 ``(T, N)`` 预测面板即可通过本模块做严格因果的滚动集成，并保存为统一 Alpha 面板
``.npz`` 交给 ``ashare portfolio optimize --signal`` 做风险约束组合优化。
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import panelops

BLEND_METHODS = ("equal", "rank_mean", "rank_icir")


def _norm_dates(dates) -> np.ndarray:
    return np.asarray([str(d).replace("-", "") for d in dates], dtype="<U16")


def save_alpha_panel(
    path: str | Path,
    dates,
    symbols,
    alpha: np.ndarray,
    *,
    meta: dict[str, Any] | None = None,
) -> Path:
    """将 ``(T, N)`` 综合 Alpha 面板写入统一 ``.npz`` 契约。"""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    d_arr = _norm_dates(dates)
    s_arr = np.asarray([str(s) for s in symbols])
    a_arr = np.asarray(alpha, dtype=np.float64)
    if a_arr.shape != (len(d_arr), len(s_arr)):
        raise ValueError(
            f"alpha 形状 {a_arr.shape} 与 (dates={len(d_arr)}, symbols={len(s_arr)}) 不一致"
        )
    payload: dict[str, Any] = {
        "dates": d_arr,
        "symbols": s_arr,
        "alpha": a_arr,
    }
    if meta is not None:
        payload["meta_json"] = np.asarray(
            json.dumps(meta, ensure_ascii=False, allow_nan=False)
        )
    np.savez_compressed(dest, **payload)
    return dest


def load_alpha_panel(
    path: str | Path,
    *,
    target_dates=None,
    target_symbols=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """读取统一 Alpha 面板 ``.npz``，可选对齐到目标 ``(target_dates, target_symbols)`` 网格。"""
    src = Path(path)
    if not src.is_file():
        raise FileNotFoundError(f"Alpha 信号文件不存在：{src}")
    with np.load(src, allow_pickle=False) as saved:
        for key in ("dates", "symbols", "alpha"):
            if key not in saved.files:
                raise ValueError(f"Alpha 信号文件缺少必需键 {key!r}")
        dates = _norm_dates(saved["dates"])
        symbols = np.asarray([str(s) for s in saved["symbols"]])
        alpha = np.asarray(saved["alpha"], dtype=np.float64)
        meta: dict[str, Any] = {}
        if "meta_json" in saved.files:
            raw_meta = saved["meta_json"]
            text = (
                raw_meta.item() if getattr(raw_meta, "ndim", 0) == 0 else str(raw_meta)
            )
            try:
                parsed = json.loads(text)
                if isinstance(parsed, dict):
                    meta = parsed
            except ValueError:
                meta = {}
    if alpha.ndim != 2 or alpha.shape != (len(dates), len(symbols)):
        raise ValueError(
            f"alpha 形状 {alpha.shape} 与 (dates={len(dates)}, symbols={len(symbols)}) 不一致"
        )
    if target_dates is None and target_symbols is None:
        return dates, symbols, alpha, meta

    t_dates = _norm_dates(target_dates) if target_dates is not None else dates
    t_syms = (
        np.asarray([str(s) for s in target_symbols])
        if target_symbols is not None
        else symbols
    )
    out = np.full((len(t_dates), len(t_syms)), np.nan, dtype=np.float64)
    d_pos = {str(d): i for i, d in enumerate(dates)}
    s_pos = {str(s): j for j, s in enumerate(symbols)}
    src_r, dst_r = [], []
    for i, d in enumerate(t_dates):
        hit = d_pos.get(str(d))
        if hit is not None:
            src_r.append(hit)
            dst_r.append(i)
    src_c, dst_c = [], []
    for j, s in enumerate(t_syms):
        hit = s_pos.get(str(s))
        if hit is not None:
            src_c.append(hit)
            dst_c.append(j)
    if not src_r or not src_c:
        raise ValueError("Alpha 信号文件与当前面板的日期或证券完全没有交集")
    block = alpha[np.ix_(src_r, src_c)]
    out[np.ix_(dst_r, dst_c)] = block
    return t_dates, t_syms, out, meta


def _cross_section_standardize(panel: np.ndarray, *, mode: str = "rank") -> np.ndarray:
    arr = np.ascontiguousarray(panel, dtype=np.float64)
    if mode == "rank":
        ranked = panelops.cs_rank(arr)
        return np.where(np.isfinite(arr), (ranked - 0.5) * math.sqrt(12.0), np.nan)
    # z-score fallback（保留原相对分布）
    out = np.full_like(arr, np.nan)
    for t in range(arr.shape[0]):
        row = arr[t]
        valid = np.isfinite(row)
        if valid.sum() < 2:
            continue
        vals = row[valid]
        std = float(np.std(vals))
        if std > 1e-12:
            out[t, valid] = (vals - float(np.mean(vals))) / std
    return out


@dataclass
class BlendResult:
    """多模型集成结果：含最终 ``(T, N)`` 面板、逐日模型权重轨迹与最终均值权重。"""

    alpha: np.ndarray
    names: tuple[str, ...]
    method: str
    weights_by_day: np.ndarray  # (T, K)
    mean_weights: dict[str, float]
    model_ic: dict[str, float | None]


def blend_predictions(
    predictions: dict[str, Any],
    *,
    method: str = "rank_mean",
    forward_returns: np.ndarray | None = None,
    lookback: int = 60,
    min_periods: int = 20,
    purge_lag: int = 2,
) -> BlendResult:
    """将多个模型的 ``(T, N)`` 预测面板（或 ``WalkResult``）按严格因果方式融合。

    参数：
    - ``method="equal"``：各模型按日截面 z-score 标准化后等权平均。
    - ``method="rank_mean"``：各模型按日截面百分位秩映射后等权平均（推荐默认，对不同量纲鲁棒）。
    - ``method="rank_icir"``：严格因果滚动 ICIR 加权——第 ``t`` 日权重仅使用截至
      ``t - purge_lag``（包含标签持有期间隔）的过去 ``lookback`` 日已实现 Rank IC，
      样本不足 ``min_periods`` 或全为非正时退回等权，绝不前视。
    """
    if method not in BLEND_METHODS:
        raise ValueError(f"method 须为 {BLEND_METHODS} 之一，收到 {method!r}")
    if not predictions:
        raise ValueError("predictions 不能为空")
    if lookback < 5 or min_periods < 2 or purge_lag < 1:
        raise ValueError("lookback >= 5、min_periods >= 2、purge_lag >= 1")

    names = tuple(predictions.keys())
    raw_panels = []
    for name in names:
        item = predictions[name]
        mat = item.pred if hasattr(item, "pred") else item
        arr = np.asarray(mat, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"模型 {name!r} 预测不是二维 (T, N) 面板")
        raw_panels.append(arr)
    shape = raw_panels[0].shape
    for name, arr in zip(names, raw_panels, strict=True):
        if arr.shape != shape:
            raise ValueError(
                f"模型 {name!r} 形状 {arr.shape} 与首个模型 {shape} 不一致"
            )

    t_len, n_cols = shape
    k = len(names)
    std_mode = "zscore" if method == "equal" else "rank"
    normed = np.stack(
        [_cross_section_standardize(p, mode=std_mode) for p in raw_panels], axis=0
    )  # (K, T, N)

    daily_ics = np.full((k, t_len), np.nan, dtype=np.float64)
    model_ic: dict[str, float | None] = {name: None for name in names}
    if forward_returns is not None:
        fwd = np.asarray(forward_returns, dtype=np.float64)
        if fwd.shape != shape:
            raise ValueError(
                f"forward_returns 形状 {fwd.shape} 与预测面板 {shape} 不一致"
            )
        for m_idx, name in enumerate(names):
            ic_vec = panelops.rank_ic(
                np.ascontiguousarray(raw_panels[m_idx], dtype=np.float64),
                np.ascontiguousarray(fwd, dtype=np.float64),
            )
            daily_ics[m_idx] = ic_vec
            valid = ic_vec[np.isfinite(ic_vec)]
            model_ic[name] = float(np.mean(valid)) if len(valid) else None

    weights_by_day = np.full((t_len, k), 1.0 / k, dtype=np.float64)
    if method == "rank_icir":
        if forward_returns is None:
            raise ValueError(
                "method='rank_icir' 需要提供 forward_returns（严格按 purge_lag 滞后）"
            )
        for t in range(t_len):
            end = t - purge_lag + 1  # 切片 [:end] 的最大索引是 t - purge_lag
            if end < min_periods:
                continue
            start = max(0, end - lookback)
            scores = np.zeros(k, dtype=np.float64)
            for m_idx in range(k):
                win = daily_ics[m_idx, start:end]
                valid = win[np.isfinite(win)]
                if len(valid) < min_periods:
                    continue
                mean_ic = float(np.mean(valid))
                std_ic = float(np.std(valid, ddof=1)) if len(valid) > 1 else 0.0
                if mean_ic > 0.0:
                    scores[m_idx] = mean_ic / max(std_ic, 0.01)
            total = float(scores.sum())
            if total > 0.0:
                weights_by_day[t] = scores / total

    # 仅在有效模型上按当日权重归一化，缺失单模型不拉偏其他模型
    finite_mask = np.isfinite(normed)  # (K, T, N)
    w_exp = weights_by_day.T[:, :, None]  # (K, T, 1)
    num = np.where(finite_mask, normed * w_exp, 0.0).sum(axis=0)
    den = np.where(finite_mask, w_exp, 0.0).sum(axis=0)
    alpha = np.where(den > 0.0, num / np.where(den > 0.0, den, 1.0), np.nan)

    active_rows = np.any(np.isfinite(alpha), axis=1)
    if active_rows.any():
        avg_w = weights_by_day[active_rows].mean(axis=0)
    else:
        avg_w = np.full(k, 1.0 / k, dtype=np.float64)
    mean_weights = {name: round(float(avg_w[i]), 5) for i, name in enumerate(names)}
    return BlendResult(
        alpha=alpha,
        names=names,
        method=method,
        weights_by_day=weights_by_day,
        mean_weights=mean_weights,
        model_ic=model_ic,
    )
