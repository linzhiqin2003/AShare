"""成品因子的截面刻度复核。只描述可用日实际存储的数值，不推定供应商公式。"""

from collections import defaultdict

import numpy as np
import pyarrow.parquet as pq

from .equity_fields import GROUPS

# 取相同分母。两档为 0 和 1 时，同时计入少档位。
CHECKS = (
    ("百分秩吻合日数", "呈百分秩特征"),
    ("二至十档日数", "截面档位少"),
    ("零一两档日数", "截面仅零一两档"),
)


def _count(values, breaks):
    eligible = ranks = few = binary = 0
    for row in np.split(values, breaks):
        x = row[np.isfinite(row)]
        n = len(x)
        if n < 100:
            continue
        eligible += 1
        x.sort()
        cuts = np.flatnonzero(x[1:] != x[:-1]) + 1
        if len(cuts) == 0:
            continue
        if len(cuts) < 10:
            few += 1
            binary += int(len(cuts) == 1 and x[0] == 0 and x[-1] == 1)
        elif len(cuts) >= 19:
            # 有效记录从 1 开始排名。并列段 [a, b) 统一使用 (a + 1 + b) / 2。
            edges = np.r_[0, cuts, n]
            expected = (edges[:-1] + 1 + edges[1:]) / (2 * n)
            if np.max(np.abs(x[edges[:-1]] - expected)) <= 1e-8:
                ranks += 1
    return eligible, ranks, few, binary


def _annual(path, names):
    """按列分块，复用日期排列。文件中同日记录可以跨越行组。"""
    with pq.ParquetFile(path) as f:
        dates = f.read(["trade_date"], use_threads=False).column(0).combine_chunks()
        if dates.null_count:
            raise ValueError("成品因子缺可用日")
        day = dates.dictionary_encode().indices.to_numpy()
        order = np.argsort(day, kind="stable")
        ordered = day[order]
        breaks = np.flatnonzero(ordered[1:] != ordered[:-1]) + 1
        for start in range(0, len(names), 8):
            block = f.read(names[start : start + 8], use_threads=False)
            for key, col in zip(block.column_names, block.columns, strict=True):
                yield key, _count(col.to_numpy()[order], breaks)


def scales(folder, years):
    names = list(GROUPS["factor_value"].items)
    result = defaultdict(dict)
    for y in years:
        path = folder / "equity" / "factor_value" / f"{y}.parquet"
        for name, totals in _annual(path, names):
            result[name][y] = totals
    if set(result) != set(names):
        raise ValueError("成品因子刻度复核缺列")
    return dict(result)


def add_scales(meta, score, items, details):
    """在质量表中给出总天数和触发年份。未检查的其他来源留空。"""
    targets = details.get(meta["字段"])
    if targets is None and meta["分组"] == "factor_value":
        raise ValueError("缺少成品因子刻度复核")
    if targets is not None and set(targets) != {r["年份"] for r in items}:
        raise ValueError("成品因子刻度复核年度不齐")
    for row in items:
        eligible, *counts = (
            targets[row["年份"]] if targets is not None else (None, None, None, None)
        )
        if eligible is not None and eligible != row["至少100只日数"]:
            raise ValueError("成品因子刻度复核与在市截面日数不符")
        for (col, _), value in zip(CHECKS, counts, strict=True):
            row[col] = value
    for col, label in CHECKS:
        score[col] = sum(r[col] for r in items) if targets is not None else None
        years = [
            r["年份"]
            for r in items
            if r[col] is not None
            and r["至少100只日数"] >= 60
            and r[col] * 5 >= 4 * r["至少100只日数"]
        ]
        score[col.removesuffix("日数") + "年份"] = "、".join(years)
        if years:
            score["质量标记"] += "、" + label
            meta["注意事项"] += f"。{label}的年份为{'、'.join(years)}"
            score["注意事项"] = meta["注意事项"]
