"""分析与事件研究共用的沿时间轴填充。有效值口径由各调用方提供。"""

import numpy as np


def carry_in_buffer(values, valid):
    """用最近一次有效观测补齐缺口。values 必须是调用方独占、可覆盖的浮点缓冲。"""
    t = len(values)
    n = values.shape[1]
    if (
        n >= 256
        and values.size >= 8192
        and values.ndim == 2
        and values.flags.c_contiguous
        and valid.shape == values.shape
    ):
        # 一行只依赖上一行，首个有效值之前统一填 NaN。
        values[0] = np.where(valid[0], values[0], np.nan)
        for i in range(1, t):
            values[i] = np.where(valid[i], values[i], values[i - 1])
        return values

    # 窄面板逐行调用的成本高。用 -1 同时表示尚无观测，免去第二次累计。
    index = np.where(valid, np.arange(t)[:, None], -1)
    np.maximum.accumulate(index, axis=0, out=index)
    out = values[index, np.arange(n)]
    out[index < 0] = np.nan
    return out
