"""公式型因子和模拟盘的一级行业编码。"""

import numpy as np


def industry_l1(codes):
    """正数是行业代码，其余为 −1。结果必须是独立的 int64 数组。"""
    # 广播等非连续视图的转换顺序会影响结果步幅，保留原路径。
    if (
        type(codes) in (np.ndarray, np.memmap)
        and codes.ndim == 2
        and codes.dtype == np.uint32
        and codes.flags.c_contiguous
    ):
        # uint32 只有零表示缺失。在 int64 中只给零减一，正码（含 2**32-1）原样保留。
        return np.subtract(codes, np.logical_not(codes), dtype=np.int64)
    # 其余输入保留先转换再判断的顺序，特别是浮点截断和 uint64 上界。
    codes = codes.astype(np.int64)
    return np.where(codes > 0, codes, -1)
