"""成品因子刻度与按年风险提示。"""

import numpy as np
import polars as pl
import pytest

from ashare.data.field_scales import _annual, add_scales
from bench.data.check_factor_scales import check


def test_average_ranks_and_ties_by_available_day(tmp_path):
    # 每天 100 个有限值，最后一天少一只。打散日期并把同日记录分散到多个行组。
    idx = np.arange(100)
    ranks = ((idx // 5) * 5 + 3) / 100
    changed = ranks.copy()
    changed[5:10] += 2e-8
    less = ranks.copy()
    less[0] = np.inf
    tick = np.arange(1, 101) / 100
    tol = tick.copy()
    tol[-1] += 5e-9
    grid = np.stack(
        [
            ranks,
            changed,
            less,
            tick,
            tol,
            idx % 2,
            idx % 10,
            idx % 11,
            idx * 0,
            idx % 2 - 1,
        ]
    )
    frame = pl.DataFrame(
        {
            "trade_date": np.tile(np.arange(len(grid)).astype(str), 100),
            "a": grid.T.ravel(),
            "b": np.full(grid.size, np.nan),
            "c": np.zeros(grid.size),
        }
    )
    frame = frame.with_columns(
        pl.when(pl.col("trade_date") == "1")
        .then(None)
        .otherwise(pl.col("b"))
        .alias("b")
    )
    path = tmp_path / "sample.parquet"
    frame.write_parquet(path, row_group_size=37)
    expected = {"a": (9, 3, 3, 1), "b": (0, 0, 0, 0), "c": (10, 0, 0, 0)}
    assert dict(_annual(path, list(expected))) == expected
    assert check(path, list(expected)) == expected


def test_scale_flags_require_sufficient_annual_evidence():
    meta = {"字段": "tq_test", "分组": "factor_value", "注意事项": "保留原刻度"}
    score = {"质量标记": "成品因子", "筛选层": "需复核"}
    data = {
        "2018": (59, 59, 0, 0),
        "2019": (60, 48, 0, 0),
        "2020": (60, 47, 0, 0),
        "2021": (100, 0, 81, 80),
    }
    items = [{"年份": y, "至少100只日数": v[0]} for y, v in data.items()]
    add_scales(meta, score, items, {"tq_test": data})
    assert score["质量标记"] == "成品因子、呈百分秩特征、截面档位少、截面仅零一两档"
    assert score["筛选层"] == "需复核"
    assert score["百分秩吻合日数"] == 154
    assert score["百分秩吻合年份"] == "2019"
    assert score["二至十档年份"] == "2021"
    assert score["零一两档年份"] == "2021"
    assert score["注意事项"] == meta["注意事项"]
    assert "呈百分秩特征的年份为2019" in score["注意事项"]
    assert items[3]["零一两档日数"] == 80
    assert items[3]["二至十档日数"] == 81
    with pytest.raises(ValueError, match="缺少成品因子"):
        add_scales(meta, score, items, {})
    with pytest.raises(ValueError, match="年度不齐"):
        add_scales(meta, score, items[:-1], {"tq_test": data})
    items[0]["至少100只日数"] = 58
    with pytest.raises(ValueError, match="在市截面日数不符"):
        add_scales(meta, score, items, {"tq_test": data})


def test_scales_reject_missing_date(tmp_path):
    path = tmp_path / "faulty.parquet"
    pl.DataFrame({"trade_date": ["20241230", None], "x": [1.0, 2.0]}).write_parquet(
        path
    )
    with pytest.raises(ValueError, match="缺可用日"):
        list(_annual(path, ["x"]))
