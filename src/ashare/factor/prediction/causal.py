"""特征/信号生成器的前缀截断防前视自检。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl


def _panel_length(panel) -> int:
    if isinstance(panel, np.ndarray):
        return int(panel.shape[0])
    if isinstance(panel, pl.DataFrame):
        return int(panel.height)
    if isinstance(panel, dict):
        if not panel:
            raise ValueError("panel 字典不能为空")
        lengths = {_panel_length(v) for v in panel.values()}
        if len(lengths) != 1:
            raise ValueError(f"panel 字典内各字段时间长度不一致: {sorted(lengths)}")
        return next(iter(lengths))
    raise TypeError(f"不支持的 panel 类型: {type(panel).__name__}")


def _slice_prefix(panel, cut: int):
    if isinstance(panel, np.ndarray):
        return panel[:cut].copy()
    if isinstance(panel, pl.DataFrame):
        return panel.slice(0, cut)
    if isinstance(panel, dict):
        return {k: _slice_prefix(v, cut) for k, v in panel.items()}
    raise TypeError(f"不支持的 panel 类型: {type(panel).__name__}")


@dataclass(frozen=True)
class CausalCheckResult:
    """前缀截断防前视检查结果。"""

    ok: bool
    cuts_checked: tuple[int, ...]
    first_violation_cut: int | None
    first_violation_index: int | None
    max_abs_diff: float
    message: str


def check_causal(
    fn,
    panel,
    *,
    n_cuts: int = 5,
    min_prefix: int | None = None,
    seed: int = 42,
    rtol: float = 0.0,
    atol: float = 0.0,
) -> CausalCheckResult:
    """检验 ``fn(panel)`` 是否严格因果（截断未来数据后前缀输出完全一致）。

    支持 ``np.ndarray``、``pl.DataFrame`` 或由它们构成的 ``dict``。
    默认采用 ``rtol=0.0, atol=0.0`` 的逐比特严格比较（含 NaN 掩码一致）；
    对存在浮点非结合误差的递推模型可显式放宽 ``atol``。
    """
    t_len = _panel_length(panel)
    if t_len < 4:
        raise ValueError("时间序列长度须 >= 4 才能进行截断自检")
    low = max(2, t_len // 5) if min_prefix is None else int(min_prefix)
    if low >= t_len:
        raise ValueError("min_prefix 须小于序列总长度")

    full = np.asarray(fn(panel), dtype=np.float64)
    if full.shape[0] != t_len:
        raise ValueError(f"fn 输出第一维长度 {full.shape[0]} 与输入长度 {t_len} 不一致")

    anchors = {
        low,
        max(low, (low + t_len) // 2),
        t_len - 1,
    }
    rng = np.random.default_rng(seed)
    while len(anchors) < min(int(n_cuts), t_len - low):
        anchors.add(int(rng.integers(low, t_len)))
    cuts = tuple(sorted(anchors))

    worst_diff = 0.0
    for cut in cuts:
        sub = np.asarray(fn(_slice_prefix(panel, cut)), dtype=np.float64)
        ref = full[:cut]
        if sub.shape != ref.shape:
            return CausalCheckResult(
                ok=False,
                cuts_checked=cuts,
                first_violation_cut=cut,
                first_violation_index=0,
                max_abs_diff=float("inf"),
                message=f"截断到 {cut} 后输出形状 {sub.shape} 与预期 {ref.shape} 不一致",
            )
        nan_sub = np.isnan(sub)
        nan_ref = np.isnan(ref)
        if not np.array_equal(nan_sub, nan_ref):
            diff_pos = np.flatnonzero(
                (nan_sub != nan_ref).any(axis=tuple(range(1, ref.ndim)))
                if ref.ndim > 1
                else (nan_sub != nan_ref)
            )
            idx = int(diff_pos[0])
            return CausalCheckResult(
                ok=False,
                cuts_checked=cuts,
                first_violation_cut=cut,
                first_violation_index=idx,
                max_abs_diff=float("inf"),
                message=f"疑似前视泄露：截断到 {cut} 后在位置 {idx} 出现 NaN 掩码不一致",
            )
        both_valid = ~nan_ref
        if both_valid.any():
            abs_diff = np.abs(sub[both_valid] - ref[both_valid])
            cur_max = float(abs_diff.max())
            worst_diff = max(worst_diff, cur_max)
            if rtol == 0.0 and atol == 0.0:
                equal = np.array_equal(sub[both_valid], ref[both_valid])
            else:
                equal = bool(
                    np.allclose(
                        sub[both_valid],
                        ref[both_valid],
                        rtol=rtol,
                        atol=atol,
                        equal_nan=False,
                    )
                )
            if not equal:
                bad = np.zeros(ref.shape, dtype=bool)
                if rtol == 0.0 and atol == 0.0:
                    bad[both_valid] = sub[both_valid] != ref[both_valid]
                else:
                    bad[both_valid] = ~np.isclose(
                        sub[both_valid], ref[both_valid], rtol=rtol, atol=atol
                    )
                row_bad = (
                    bad.any(axis=tuple(range(1, ref.ndim))) if ref.ndim > 1 else bad
                )
                idx = int(np.flatnonzero(row_bad)[0])
                return CausalCheckResult(
                    ok=False,
                    cuts_checked=cuts,
                    first_violation_cut=cut,
                    first_violation_index=idx,
                    max_abs_diff=cur_max,
                    message=(
                        f"疑似前视泄露：截断到 {cut} 后在位置 {idx} 数值偏离"
                        f"（max_abs_diff={cur_max:.3e}）"
                    ),
                )

    return CausalCheckResult(
        ok=True,
        cuts_checked=cuts,
        first_violation_cut=None,
        first_violation_index=None,
        max_abs_diff=worst_diff,
        message=f"通过 {len(cuts)} 处前缀截断检验（max_abs_diff={worst_diff:.3e}）",
    )


def assert_causal(
    fn,
    panel,
    *,
    n_cuts: int = 5,
    min_prefix: int | None = None,
    seed: int = 42,
    rtol: float = 0.0,
    atol: float = 0.0,
) -> CausalCheckResult:
    """断言 ``fn(panel)`` 通过防前视前缀截断自检，不通过则抛出 ``AssertionError``。"""
    res = check_causal(
        fn,
        panel,
        n_cuts=n_cuts,
        min_prefix=min_prefix,
        seed=seed,
        rtol=rtol,
        atol=atol,
    )
    if not res.ok:
        raise AssertionError(res.message)
    return res
