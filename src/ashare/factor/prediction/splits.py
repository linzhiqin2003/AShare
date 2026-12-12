"""面向重叠标签时间序列的防泄露交叉验证与 Walk-Forward 切分。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Split:
    """单个训练/测试折，支持 ``train_idx, test_idx = split`` 解包。"""

    fold: int
    train_idx: np.ndarray
    test_idx: np.ndarray

    def __iter__(self):
        yield self.train_idx
        yield self.test_idx


def purged_walk_forward(
    n_samples: int,
    *,
    train_size: int,
    test_size: int,
    step: int | None = None,
    horizon: int = 1,
    purge: int | None = None,
    embargo: int = 0,
    expanding: bool = False,
) -> list[Split]:
    """生成带 purge / embargo 隔离带的滚动或扩展 Walk-Forward 切分。

    对每一折测试区间 ``[test_start, test_end)``：
    - 训练集严格截止于 ``train_end = test_start - gap``（``gap = purge + embargo``），
      默认 ``purge = horizon``，确保最后一个训练样本的未来标签完全结算于测试首 bar 之前，
      与测试区间零价格重叠。
    - ``expanding=False`` 使用固定长度 ``train_size`` 的滚动窗口；``expanding=True`` 从 0 扩展。
    """
    if n_samples <= 0:
        raise ValueError("n_samples 须为正整数")
    if train_size <= 0 or test_size <= 0:
        raise ValueError("train_size 与 test_size 须为正整数")
    if horizon < 1:
        raise ValueError("horizon 须为正整数")
    purge_bars = horizon if purge is None else int(purge)
    if purge_bars < 0 or embargo < 0:
        raise ValueError("purge 与 embargo 不能为负")
    step_bars = test_size if step is None else int(step)
    if step_bars <= 0:
        raise ValueError("step 须为正整数")

    gap = purge_bars + int(embargo)
    splits: list[Split] = []
    fold = 0
    test_start = train_size + gap
    while test_start < n_samples:
        test_end = min(test_start + test_size, n_samples)
        train_end = test_start - gap
        train_start = 0 if expanding else (train_end - train_size)
        if train_start < 0 or train_end <= train_start:
            break
        splits.append(
            Split(
                fold=fold,
                train_idx=np.arange(train_start, train_end, dtype=np.int64),
                test_idx=np.arange(test_start, test_end, dtype=np.int64),
            )
        )
        fold += 1
        test_start += step_bars
    return splits


def purged_kfold(
    n_samples: int,
    n_splits: int = 5,
    *,
    horizon: int = 1,
    purge: int | None = None,
    embargo: int = 0,
) -> list[Split]:
    """带前后 purge 与尾部 embargo 的时序 K-Fold（López de Prado AFML 第 7 章）。

    - 测试折 ``[t0, t1)`` 左侧剔除 ``[max(0, t0 - purge), t0)``（消除训练集尾部标签跨入测试区）；
    - 测试折右侧剔除 ``[t1, min(n_samples, t1 + purge + embargo))``（消除测试尾部标签与序列相关泄露到后续训练集）。
    """
    if n_samples <= 0:
        raise ValueError("n_samples 须为正整数")
    if n_splits < 2 or n_splits > n_samples:
        raise ValueError("n_splits 须在 [2, n_samples] 之间")
    if horizon < 1:
        raise ValueError("horizon 须为正整数")
    purge_bars = horizon if purge is None else int(purge)
    if purge_bars < 0 or embargo < 0:
        raise ValueError("purge 与 embargo 不能为负")

    edges = np.linspace(0, n_samples, n_splits + 1, dtype=np.int64)
    splits: list[Split] = []
    for fold in range(n_splits):
        t0 = int(edges[fold])
        t1 = int(edges[fold + 1])
        left_end = max(0, t0 - purge_bars)
        right_start = min(n_samples, t1 + purge_bars + int(embargo))
        left = np.arange(0, left_end, dtype=np.int64)
        right = np.arange(right_start, n_samples, dtype=np.int64)
        train_idx = np.concatenate([left, right])
        test_idx = np.arange(t0, t1, dtype=np.int64)
        splits.append(Split(fold=fold, train_idx=train_idx, test_idx=test_idx))
    return splits
