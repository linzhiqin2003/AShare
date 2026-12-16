"""回测、模拟盘与组合优化共用的信号日目标构建，不依赖求解器。"""

import numpy as np


def _select_rows(scores, eligible, days, count):
    import panelops

    if (
        scores.dtype == np.float64
        and scores.flags.c_contiguous
        and eligible.dtype == bool
        and eligible.flags.c_contiguous
    ):
        return panelops.targets(scores, days=days, k=count, mask=eligible)
    # float32 行情及跨步视图只转换实际调仓行，限制单次升精度的临时空间。
    if (
        days.ndim != 1
        or np.any(days < 0)
        or np.any(days >= len(scores))
        or np.any(np.diff(days) <= 0)
    ):
        raise ValueError("days: 需要面板内严格升序的行号")
    if scores.ndim != 2 or scores.shape != eligible.shape:
        raise ValueError("scores/eligible: 需要同形状的二维数组")
    ptr = np.zeros(len(days) + 1, dtype=np.int64)
    parts = []
    for start in range(0, len(days), 128):
        rows = days[start : start + 128]
        part = panelops.targets(
            np.ascontiguousarray(scores[rows], dtype=np.float64),
            k=count,
            mask=np.ascontiguousarray(eligible[rows], dtype=bool),
        )
        ptr[start + 1 : start + len(rows) + 1] = ptr[start] + part.indptr[1:]
        parts.append(part)
    return panelops.SparseTargets(
        days.copy(),
        ptr,
        np.concatenate([p.cols for p in parts]) if parts else np.empty(0, np.int64),
        np.concatenate([p.weights for p in parts]) if parts else np.empty(0),
    )


def top_equal_targets(scores, eligible, days, count):
    """按信号日选前 N 名，保留空行及旧版 top_equal + to_targets 的逐位权重。"""
    scores = np.asarray(scores)
    plan = _select_rows(
        scores, np.asarray(eligible), np.ascontiguousarray(days, dtype=np.int64), count
    )
    if plan.cols.size:
        # 旧版在所有信号日的入选列并集上求和。零的位置也影响 NumPy
        # 的成对求和顺序，不能只对非零权重求和或事先丢掉末尾信号。
        selected = np.zeros(scores.shape[1], dtype=bool)
        selected[plan.cols] = True
        column = selected.cumsum() - 1
        block = np.zeros((min(32, len(plan.days)), int(column[-1]) + 1))
        for start in range(0, len(plan.days), len(block)):
            ptr = plan.indptr[start : start + len(block) + 1]
            span = slice(ptr[0], ptr[-1])
            rows = np.repeat(np.arange(len(ptr) - 1), np.diff(ptr))
            block.fill(0)
            block[rows, column[plan.cols[span]]] = plan.weights[span]
            sums = block[: len(ptr) - 1].sum(axis=1)
            over = np.flatnonzero(sums > 1)
            # 等权时第一个非零列就是旧版 argmax 选中的列。
            plan.weights[ptr[over]] -= sums[over] - 1
    return plan


def weight_arrays(days, weights, columns=None):
    """校验调仓面板并按行列排序，返回 days、indptr、cols 和 weights。"""
    d = np.asarray(days)
    w = np.asarray(weights, dtype=float).copy()
    if (
        d.ndim != 1
        or d.dtype.kind not in "iu"
        or np.any(d < 0)
        or np.any(np.diff(d) <= 0)
    ):
        raise ValueError("days: 需要非负严格升序整数")
    if (
        w.ndim != 2
        or len(w) != len(d)
        or not np.isfinite(w).all()
        or np.any(w < 0)
        or np.any(w.sum(axis=1) > 1 + 1e-7)
    ):
        raise ValueError("weights: 需要非负、总和不超过 1 的调仓面板")
    # 消除求解容差带来的极小超额，使 Targets 满足严格的现金约束。
    for row in w:
        if row.sum() > 1:
            row[np.argmax(row)] -= row.sum() - 1
    mapping = (
        np.arange(w.shape[1], dtype=np.int64)
        if columns is None
        else np.asarray(columns)
    )
    if (
        mapping.shape != (w.shape[1],)
        or mapping.dtype.kind not in "iu"
        or np.any(mapping < 0)
        or len(np.unique(mapping)) != len(mapping)
    ):
        raise ValueError("columns: 必须是长度 N、唯一且非负的全市场整数下标")
    rows, cols = np.nonzero(w)
    values = w[rows, cols]
    cols = mapping[cols]
    order = np.lexsort((cols, rows))
    rows, cols, values = rows[order], cols[order], values[order]
    counts = np.bincount(rows, minlength=len(d))
    return (
        d.astype(np.int64),
        np.r_[0, np.cumsum(counts)].astype(np.int64),
        cols.astype(np.int64),
        values,
    )
