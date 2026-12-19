"""发布前核对完全相同的可变数值。只检查当日在市范围，同样缺失也属于相同观测。"""

from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import polars as pl

from .catalog import FIELDS
from .equity_fields import EQUITY_FIELDS
from .equity_read import KEYS, coordinates
from .field_quality import TRADE_ONLY
from .moneyflow import FLOW_HELP
from .pit_fields import ALL_PIT
from .stock_fields import PublishedMatrix


def _candidates(stats):
    groups = defaultdict(list)
    for name, annual in stats.items():
        if name in TRADE_ONLY:
            continue
        rows = [v for _, v in sorted(annual.items()) if v.count]
        if not rows or min(v.low for v in rows) == max(v.high for v in rows):
            continue
        # 摘要只缩小搜索范围，两个相同均值或范围的字段可能分布在不同股票上。
        key = tuple(
            (y, v.count, v.top, v.zeros, v.days, v.low, v.high, v.varying20)
            for y, v in sorted(annual.items())
            if v.count
        )
        groups[key].append(name)
    for key, names in groups.items():
        if len(names) > 1:
            yield sorted(names), [row[0] for row in key]


def _values(data, folder, year, window, names):
    grouped = defaultdict(list)
    for name in names:
        if name in FIELDS:
            grouped["base"].append(name)
        elif name in ALL_PIT:
            grouped["financial"].append(name)
        elif name in FLOW_HELP:
            grouped["moneyflow"].append(name)
        else:
            grouped["equity/" + EQUITY_FIELDS[name].group].append(name)
    for group, fields in grouped.items():
        if group in ("base", "financial"):
            if group == "base":
                panel = data.panel(
                    fields, start=window.start, end=window.end, include_actions=False
                )
                if not np.array_equal(panel.dates, window.dates) or not np.array_equal(
                    panel.symbols, window.symbols
                ):
                    raise ValueError("同值核查面板坐标不符")
            else:
                panel = PublishedMatrix(
                    SimpleNamespace(file=folder.joinpath), window, fields
                )
            for name in fields:
                yield name, np.asarray(panel[name][window.listed], dtype=np.float64)
        else:
            f = pl.read_parquet(
                folder / group / (year + ".parquet"), columns=[*KEYS, *fields]
            )
            f, r, c = coordinates(f, window)
            if len(f) != np.unique(r.astype(np.int64) * len(window.symbols) + c).size:
                raise ValueError("同值核查发现重复证券日")
            dense = np.full(window.listed.shape, np.nan)
            for name in fields:
                dense[r, c] = f[name].to_numpy()
                yield name, dense[window.listed]


def equivalents(data, sample, folder, stats):
    """只标注实际存在同值伙伴的字段。分批比较，发现差异的组按年继续拆分。"""
    aliases = {}
    for candidates, years in _candidates(stats):
        groups = [candidates]
        # 先查覆盖最广的年度，通常能尽早排除碰巧有相同极值的列。
        for y in sorted(years, key=lambda y: -stats[candidates[0]][y].count):
            if not groups:
                break
            next_groups = []
            for group in groups:
                representatives = []
                for name, vector in _values(data, folder, y, sample.windows[y], group):
                    if np.count_nonzero(np.isfinite(vector)) != stats[name][y].count:
                        raise ValueError(f"同值核查观测数不符 {name}/{y}")
                    for reference, names in representatives:
                        if np.array_equal(reference, vector, equal_nan=True):
                            names.append(name)
                            break
                    else:
                        representatives.append((vector, [name]))
                next_groups.extend(
                    sorted(names) for _, names in representatives if len(names) > 1
                )
            groups = next_groups
        for names in groups:
            aliases.update(dict.fromkeys(names, min(names)))
    return aliases
