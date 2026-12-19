"""市场表只能按当时已知版本构造历史。"""

import polars as pl
import pytest

from ashare.data.equity_sources import MARKET_CONTEXT
from ashare.data.market_asof import MARKET_KEYS, visible_history

DAYS = ("20240506", "20240507", "20240508", "20240509", "20240510")


def observations():
    return pl.DataFrame(
        {
            "source_date": [DAYS[0], DAYS[1], DAYS[0], DAYS[0], DAYS[0]],
            "available_on": [DAYS[3], DAYS[2], DAYS[1], None, DAYS[1]],
            "exchange_id": ["SSE", "SSE", "SZSE", "SSE", "SSE"],
            "first_seen": [DAYS[2], DAYS[4], DAYS[4], DAYS[4], DAYS[4]],
            "snapshot": [1, 0, 0, 2, 0],
            "rzye": [100.0, 120.0, 400.0, 1000.0, 90.0],
        }
    )


def test_asof_keeps_each_exchange_and_date_and_truncates_before_latest():
    assert MARKET_KEYS.keys() == MARKET_CONTEXT.keys()
    original = observations()
    for table in (original, original.reverse()):
        for i, expect in enumerate(
            [[], [90, 400], [90, 400, 120], [100, 400, 120], [100, 400, 120]]
        ):
            view = visible_history("margin", table, DAYS[i], DAYS)
            assert view["rzye"].to_list() == expect
            assert view.columns == table.columns
            by_index = visible_history(
                "index_dailybasic",
                table.rename({"exchange_id": "ts_code"}),
                DAYS[i],
                DAYS,
            )
            assert by_index["rzye"].to_list() == expect
    assert original.equals(observations())
    for bad in ("20240504", "20240511", None, 20240506, ["20240507"]):
        with pytest.raises(ValueError, match="交易日"):
            visible_history("margin", original, bad, DAYS)


@pytest.mark.parametrize(
    ("name", "source"),
    [("stk_account", "20240429"), ("margin_mkt_m", "20240405")],
)
def test_delay_can_land_on_the_previous_trading_day(name, source):
    f = observations().tail(1).drop("exchange_id")
    f = f.with_columns(pl.lit(source).alias("source_date"))
    assert visible_history(name, f, DAYS[0], DAYS).is_empty()
    assert visible_history(name, f, DAYS[1], DAYS).equals(f)
    f = f.with_columns(pl.lit(DAYS[0]).alias("available_on"))
    with pytest.raises(ValueError, match="时点"):
        visible_history(name, f, DAYS[1], DAYS)


def test_reject_malformed_visible_versions_only():
    f = observations()
    dup = pl.concat([f, f.head(1)])
    assert visible_history("margin", dup, DAYS[2], DAYS).height == 3
    with pytest.raises(ValueError, match="重复"):
        visible_history("margin", dup, DAYS[3], DAYS)
    for column, value in (
        ("first_seen", DAYS[3]),
        ("first_seen", None),
        ("snapshot", -1),
        ("snapshot", None),
        ("exchange_id", None),
        ("source_date", DAYS[3]),
        ("source_date", None),
    ):
        row = f.head(1).with_columns(
            pl.lit(value, dtype=f.schema[column]).alias(column)
        )
        with pytest.raises(ValueError, match="不合法"):
            visible_history("margin", row, DAYS[3], DAYS)
    for other in ("companies", "flow_exceptions", "rt_min", "fund_terms", "unknown"):
        with pytest.raises(ValueError, match="不可回填"):
            visible_history(other, f, DAYS[3], DAYS)
