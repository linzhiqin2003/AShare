"""两种分钟频率的共同分母、区间位置和股票日偏差不能互相替代。"""

import numpy as np
import polars as pl
import pytest

from ashare.data import field_frequency as freq
from ashare.data.field_quality import _frequency_notes


def _bars(segment, step, n=2):
    result = {}
    for field in freq.BARS:
        for t in freq._labels(segment, step):
            scale = 1 if t == "0930" else step
            v = {"vol": 100 * scale, "amount": 1000 * scale}.get(field, 10)
            result[f"m{step}_{field}_{t}"] = [float(v)] * n
    return result


def test_exact_grid_all_traded_and_open_only_once():
    assert len(freq.CLOCKS) == len(set(freq.CLOCKS)) == 55
    assert freq.CLOCKS[0:2] == ("0930", "0935")
    assert freq.CLOCKS[24:26] == ("1130", "1305")
    assert freq.CLOCKS[-7:] == ("1500", "1505", "1510", "1515", "1520", "1525", "1530")
    for segment in freq.SECTIONS:
        one, five = (pl.DataFrame(_bars(segment, s)) for s in (1, 5))
        flags = freq._compare(one, five, segment)
        expected = sum(
            1 << i for i, t in enumerate(freq.CLOCKS) if t in freq._labels(segment, 5)
        )
        for key in freq.MASKS:
            assert flags[key].dtype == np.uint64
            assert flags[key].tolist() == (
                [0, 0] if key.endswith("_diff") else [expected] * 2
            )


def test_missing_zero_volume_rounding_and_active_price_are_separate():
    one = _bars("am", 1)
    five = _bars("am", 5)
    one["m1_amount_0930"] = [1010.0, 1010.01]
    one["m1_vol_0930"] = [99.0, 98.99]
    one["m1_amount_0931"] = [0.0, 0.0]
    one["m1_vol_0931"] = [0.0, 0.0]
    five["m5_amount_0935"] = [4000.0, 4000.0]
    five["m5_vol_0935"] = [400.0, 400.0]
    one["m1_open_0931"] = [9.0, 9.0]
    five["m5_open_0935"] = [10.0, 9.0]
    one["m1_open_0936"] = [None, 8.0]
    one["m1_close_0940"] = [9.0, 8.0]
    for t in range(941, 946):
        one[f"m1_vol_{t:04d}"] = [0.0, 0.0]
    five["m5_vol_0945"] = [0.0, 500.0]
    one["m1_low_0942"] = [5.0, 8.0]
    flags = freq._compare(pl.DataFrame(one), pl.DataFrame(five), "am")
    # 首列刚好在量额绝对容差内。09:35 两套合并方法分别能消除和引入偏差。
    assert flags["volume_diff"].tolist() == [0, 9]
    assert flags["amount_diff"].tolist() == [0, 1]
    assert flags["price_diff"].tolist() == [2, 12]
    assert flags["active_price_diff"].tolist() == [0, 6]
    assert (flags["comparable"] & 15).tolist() == [11, 15]
    assert (flags["traded"] & 15).tolist() == [3, 15]
    assert (flags["active_comparable"] & 15).tolist() == [3, 7]


def test_frequency_tables_rejoin_by_key_and_keep_last_bit(tmp_path):
    labels = dict(ts_code=["600001.SH"] * 2, trade_date=["20210823", "20210824"])
    frames = {"minute_1": pl.DataFrame(labels | {"m1_valid": [None, 1.0]})}
    five = labels | {"m5_valid": [1.0, 1.0]}
    for segment in freq.SECTIONS:
        five.update(_bars(segment, 5))
        one = labels | _bars(segment, 1)
        if segment == "post":
            one["m1_vol_1530"] = [100.0, 70.0]
            one["m1_close_1530"] = [10.0, 12.0]
        if segment == "am":
            one["m1_amount_0930"] = [1.0, 1000.0]
            one["m1_open_0930"] = [11.0, 10.0]
        frames["minute_1_" + segment] = pl.DataFrame(one).reverse()
    frames["minute_5"] = pl.DataFrame(five)
    paths = {k: tmp_path / (k + ".parquet") for k in frames}
    for key, f in frames.items():
        f.write_parquet(paths[key])
    table = freq.compare_year(paths, block=1)
    assert table.equals(freq.compare_year(paths))
    assert table["volume_diff"].to_list() == [0, 1 << 54]
    assert table["price_diff"].to_list() == [1, 1 << 54]
    assert freq.view(table, "1530")["both_price_diff"].to_list() == [False, True]
    assert freq.view(table, "0930")["flow_diff"].to_list() == [True, False]
    assert freq.view(table)["flow_diff"].to_list() == [1, 1]
    daily = freq.daily(table)
    assert daily["双通过"].to_list() == [0, 1]
    assert daily["双通过仍量额偏差"].to_list() == [0, 1]
    assert daily["双通过仍两法价差股票日占比"].to_list() == [None, 1.0]
    assert daily["偏差提示"].to_list() == ["", ""]
    assert freq.group_alerts(daily) == {"2021": [0, 0]}
    for t in ("1135", "0931", "1300", "09:35", 935):
        with pytest.raises(ValueError, match="五分钟"):
            freq.view(table, t)
    with pytest.raises(ValueError, match="无符号"):
        freq.view(table.with_columns(pl.col("price_diff").cast(pl.Float64)))
    for y in ("../2021", "２０２１", "21", None):
        with pytest.raises(ValueError, match="四位"):
            freq.read_checks(lambda _: pytest.fail(), y)
    frames["minute_1"].clear().write_parquet(paths["minute_1"])
    none = freq.compare_year(paths)
    assert not len(none) and freq.daily(none).schema == daily.schema
    assert freq.group_alerts(freq.daily(none)) == {}


def test_concentration_is_at_exchange_and_day_level():
    data = {
        "ts_code": [f"{i:06d}.SH" for i in range(100)]
        + [f"{i:06d}.SZ" for i in range(99)],
        "trade_date": ["20210810"] * 199,
        "m1_valid": [True] * 199,
        "m5_valid": [True] * 199,
    }
    for k in freq.MASKS:
        if k in ("volume_diff", "amount_diff"):
            values = [3] * 5 + [0] * 95 + [1] * 99
        elif k.endswith("_diff"):
            values = [1] * 4 + [0] * 195
        else:
            values = [3] * 199
        data[k] = pl.Series(k, values, dtype=pl.UInt64)
    daily = freq.daily(pl.DataFrame(data))
    assert daily["量额偏差区间"].to_list() == [10, 99]
    assert daily["量额偏差股票日"].to_list() == [5, 99]
    assert daily["偏差提示"].to_list() == ["量额偏差集中、双通过仍量额偏差集中", ""]
    alerts = freq.group_alerts(daily)
    assert alerts == {"2021": [1, 0]}
    rows = [{"年份": y} for y in ("2020", "2021")]
    meta = {"类别": "日内分时", "注意事项": ""}
    score = {"质量标记": "分时统计"}
    _frequency_notes(meta, score, rows, alerts)
    assert rows[0]["双频量额偏差集中市场日数"] is None
    assert rows[1]["双频量额偏差集中市场日数"] == 1
    assert score["双频量额偏差集中年份"] == "2021"
    assert score["质量标记"] == "分时统计、分时组双频量额偏差集中"
    assert "frequency_days.csv" in meta["注意事项"]
    other = {"质量标记": "未触发阈值"}
    _frequency_notes({"类别": "日频数值"}, other, rows, alerts)
    assert rows[1]["双频量额偏差集中市场日数"] is None
    assert other["双频量额偏差集中年份"] == ""
    assert other["质量标记"] == "未触发阈值"
