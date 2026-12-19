"""逐字段量额核对。缺失、失败、零成交和跨文件行序要分别处理。"""

from types import SimpleNamespace

import numpy as np
import polars as pl
import pyarrow as pa
import pytest

from ashare.data.field_populations import _cross_checks, _daily
from ashare.data.field_quality import _tier
from ashare.data.field_support import GroupSupport, append_support, reference_for


def _axes():
    w = SimpleNamespace(
        dates=np.array(["20241230", "20241231"]),
        symbols=np.array(["000001.SZ", "600001.SH", "600002.SH"]),
        listed=np.ones((2, 3), bool),
    )
    return SimpleNamespace(
        windows={"2024": w},
        limits={"2024": (0, 2)},
        recent_start=1,
        top=np.array([[1, 1, 0], [1, 0, 1]], bool),
    )


def test_partial_minute_joins_by_security_and_day_and_checks_price_separately(tmp_path):
    sample = _axes()
    w = sample.windows["2024"]
    days = w.dates.repeat(3)
    symbols = np.tile(w.symbols, 2)
    price = "m1_close_1501"
    names = [price, "m1_vol_1501", "m1_high_1501", "m1_amount_1501"]
    data = pl.DataFrame(
        dict(
            trade_date=days,
            ts_code=symbols,
            m1_close_1501=[1.0, None, 3.0, 4.0, 5.0, 6.0],
            m1_vol_1501=[0.0, 2.0, 3.0, 4.0, None, 6.0],
            m1_high_1501=[1.0, 2.0, 3.0, 4.0, 5.0, None],
            m1_amount_1501=[0.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        )
    )
    data.write_parquet(tmp_path / "part.parquet", row_group_size=2)
    folder = tmp_path / "equity/minute_1"
    folder.mkdir(parents=True)
    ref = pl.DataFrame(
        dict(
            trade_date=days,
            ts_code=symbols,
            m1_volume_ok_1501=[1.0, 1.0, 0.0, None, 1.0, 1.0],
            m1_volume_ok=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            m1_volume_ok_1530=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        )
    )
    ref[[5, 1, 4, 2, 0]].write_parquet(folder / "2024.parquet")
    cols = _cross_checks(tmp_path, "minute_1_post", names, "2024", w)
    assert list(cols) == ["m1_volume_ok_1501"]
    assert np.isnan(cols["m1_volume_ok_1501"][1, 0])
    support = GroupSupport("minute_1_post", names, sample, "2024", cols)
    n = _daily(
        tmp_path / "part.parquet", names, w.symbols, np.array([0, 2, 2]), support
    )
    assert n.sum(axis=1).tolist() == [5, 5, 5, 6]
    assert support.totals[0].tolist() == [[5, 1, 3, 1], [3, 0, 2, 1], [3, 0, 2, 1]]
    assert support.totals[1].tolist() == [[5, 1, 3, 0], [4, 0, 3, 0], [2, 0, 1, 0]]
    assert support.totals[2].tolist() == [[5, 1, 3, 1], [3, 0, 2, 1], [2, 0, 1, 0]]
    assert support.totals[3].tolist() == [[6, 1, 4, 0], [4, 0, 3, 0], [3, 0, 2, 0]]
    ref[[1, 1]].write_parquet(folder / "2024.parquet")
    with pytest.raises(ValueError, match="重复"):
        _cross_checks(tmp_path, "minute_1_post", names, "2024", w)


def test_in_batch_check_missing_not_zero():
    sample = _axes()
    names = ["mf_net_main_amount", "mf_reconciled"]
    a = GroupSupport("moneyflow", names, sample, "2024", {})
    keys = (np.array([0, 0, 0, 1]), np.array([0, 1, 2, 0]))
    batch = pa.record_batch(
        dict(
            mf_net_main_amount=[0.0, None, 4.0, 5.0],
            mf_reconciled=[None, 1.0, 0.0, 1.0],
        )
    )
    a.add(batch.slice(0, 2), *(k[:2] for k in keys))
    a.add(batch.slice(2, 2), *(k[2:] for k in keys))
    assert a.totals[0].tolist() == [[3, 1, 1, 0], [2, 0, 1, 0], [1, 0, 1, 0]]
    assert a.totals[1, 0].tolist() == [3, 1, 2, 0]
    with pytest.raises(ValueError, match="重复"):
        a.add(batch, *keys)
    bad = pa.record_batch(dict(mf_net_main_amount=[1.0], mf_reconciled=[0.5]))
    with pytest.raises(ValueError, match="零一"):
        GroupSupport("moneyflow", names, sample, "2024", {}).add(
            bad, np.array([1]), np.array([2])
        )


@pytest.mark.parametrize(
    ("observed", "passed", "active", "expected"),
    [
        (80, 80, 80, []),
        (80, 80, 79, ["同刻正量覆盖不足"]),
        (80, 79, 79, ["核对后覆盖不足"]),
        (79, 78, 40, []),
        (10, 0, 0, []),
        (10, 1, 0, ["训练期核对后无同刻正量", "近期核对后无同刻正量"]),
        (
            80,
            80,
            0,
            ["同刻正量覆盖不足", "训练期核对后无同刻正量", "近期核对后无同刻正量"],
        ),
    ],
)
def test_threshold_uses_same_denominator_and_keeps_unchecked_separate(
    observed, passed, active, expected
):
    score = {
        "字段": "m5_open_1505",
        "核对参照": "m5_volume_ok_1505",
        "在市格数": 100,
        "非空格数": observed,
        "训练期TOP1800格数": 100,
        "训练期TOP1800有值": observed,
        "近252日格数": 100,
        "近252日有值": observed,
    }
    row = {
        "字段": score["字段"],
        "年份": "2024",
        "在市格数": 100,
        "有值格数": observed,
        "TOP1800格数": 100,
        "TOP1800有值": observed,
    }
    counts = {"2024": np.array([[observed, 0, passed, active]] * 3)}
    flags = append_support(score, [row], counts)
    assert flags == expected
    assert row["有值且无法核对"] == observed - passed
    assert row["TOP1800有值且核对未过"] == 0
    assert score["同刻成交量字段"] == "m5_vol_1505"
    assert score["近252日通过且同刻量正覆盖率"] == active / 100
    assert score["训练期TOP1800核对后覆盖率"] == passed / 100
    tier = _tier(score["字段"], flags, 1, observed / 100, observed / 100)
    assert tier == (
        "需复核" if expected else "高覆盖候选" if observed >= 80 else "按样本使用"
    )
    with pytest.raises(ValueError, match="年度不全"):
        append_support(score, [row], {"2025": counts["2024"]})
    counts["2024"][0, 0] -= 1
    with pytest.raises(ValueError, match="交集"):
        append_support(score, [row], counts)


def test_separate_training_recent_and_zero_denominator():
    rows = [
        {
            "字段": "x",
            "年份": year,
            "在市格数": 10,
            "有值格数": 10,
            "TOP1800格数": 8,
            "TOP1800有值": 8,
        }
        for year in ["2015", "2016", "2025"]
    ]
    score = {
        "字段": "x",
        "核对参照": "check",
        "在市格数": 30,
        "非空格数": 30,
        "训练期TOP1800格数": 8,
        "训练期TOP1800有值": 8,
        "近252日格数": 0,
        "近252日有值": 0,
    }
    counts = {
        y: np.array([[10, 0, n, 0], [8, 0, n, 0], [0, 0, 0, 0]])
        for y, n in zip(["2015", "2016", "2025"], [1, 8, 3], strict=True)
    }
    assert append_support(score, rows, counts) == []
    assert (
        score["训练期TOP1800有值且核对通过"] == 8 and score["全期有值且核对通过"] == 12
    )
    assert score["近252日核对后覆盖率"] is None and score["全期通过且同刻量正"] is None
    assert reference_for("minute_1_post", "m1_open_1519") == "m1_volume_ok_1530"
    assert reference_for("minute_1_post", "m1_open_1505") == "m1_volume_ok_1505"
    assert reference_for("minute_5", "m5_open_1500") == "m5_volume_ok"
    assert reference_for("minute_5", "m5_open_1505") == "m5_volume_ok_1505"
    assert reference_for("base", "close") is None
