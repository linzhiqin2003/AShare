"""分时交易网格和日线互证。完全合成行情，任何时点缺失都不能令后续区间移位。"""

import asyncio
from datetime import date, timedelta
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from ashare.data.equity_fields import GROUPS
from ashare.data.equity_heavy import wide_batches
from ashare.data.equity_minute_terms import CLOCK, GRIDS
from ashare.data.equity_minutes import intraday
from ashare.data.equity_read import Window
from ashare.data.equity_sync import _minute_year, validate
from ashare.data.research_archive import ResearchArchive
from ashare.data.sources import FetchResult
from test.data.test_equity_sync import record, write
from test.data.test_equity_sync import stocks as stocks
from test.data.test_pit import DAYS, SEEN, S


def bars(day=DAYS[0], last=49, code=S, grid="minute_5"):
    return [
        record(
            grid,
            ts_code=code,
            trade_time=f"{date.fromisoformat(day).isoformat()} {tick[:2]}:{tick[2:]}:00",
            open=float(i + 9),
            close=float(i + 10),
            high=float(i + 11),
            low=float(i + 8),
            vol=100.0,
            amount=100.0 * (i + 10),
        )
        for i, tick in enumerate(GRIDS[grid].clock[:last])
    ]


def test_clock_grid_and_units():
    assert len(CLOCK) == 55
    assert CLOCK[0] == "0930" and CLOCK[24:26] == ("1130", "1305")
    assert CLOCK[48] == "1500" and CLOCK[-1] == "1530"
    assert len(GROUPS["minute_5"].items) == 480
    assert sum(s.op == "bar" for s in GROUPS["minute_5"].items.values()) == 55 * 6
    frame = pl.DataFrame(bars())
    key = "2026_" + S
    validate("minute_5", key, frame)
    with pytest.raises(ValueError, match="重复"):
        validate("minute_5", key, pl.concat([frame, frame.head(1)]))
    with pytest.raises(ValueError, match="网格"):
        validate(
            "minute_5",
            key,
            frame.head(1).with_columns(trade_time=pl.lit("2026-01-02 09:31:00")),
        )
    with pytest.raises(ValueError, match="日期"):
        validate("minute_5", "2025_" + S, frame)


def test_minute_frequency_and_maximum_batch_size():
    calls = []
    days = [
        (date(2025, 1, 2) + timedelta(days=d)).strftime("%Y%m%d") for d in range(59)
    ]
    rows = pl.DataFrame(bars("20250102", last=1)).with_columns(
        trade_time=pl.lit("2025-01-02 09:31:00")
    )
    validate("minute_1", "2025_" + S, rows)
    with pytest.raises(ValueError, match="网格"):
        validate("minute_5", "2025_" + S, rows)
    with pytest.raises(ValueError, match="网格"):
        validate(
            "minute_1",
            "2025_" + S,
            rows.with_columns(trade_time=pl.lit("2025-01-02 09:31:01")),
        )
    with pytest.raises(ValueError, match="重复"):
        validate("minute_1", "2025_" + S, pl.concat([rows, rows]))

    async def fetch(api, params, *, fields):
        assert api == "stk_mins" and params["freq"] == "1min"
        calls.append((params["start_date"][:10], params["end_date"][:10]))
        return FetchResult(
            rows.with_columns(trade_time=pl.lit(calls[-1][0] + " 09:31:00")), SEEN, 1
        )

    client = SimpleNamespace(fetch=fetch)
    options = dict(ts_code=S, freq="1min")
    response = asyncio.run(_minute_year(client, options, days, name="minute_1"))
    assert response.calls == 3 and response.table.height == 3
    assert calls == [
        ("2025-01-02", "2025-01-30"),
        ("2025-01-31", "2025-02-28"),
        ("2025-03-01", "2025-03-01"),
    ]
    with pytest.raises(ValueError, match="频率"):
        asyncio.run(_minute_year(client, options, days, name="minute_5"))


def test_bounded_minute_fetch_splits_and_rejects_wrong_day():
    calls = []
    dates = [
        (date(2021, 1, 1) + timedelta(days=i)).strftime("%Y%m%d") for i in range(150)
    ]

    async def fetch(api, params, *, fields):
        assert api == "stk_mins" and params["freq"] == "5min"
        calls.append(params)
        d = params["start_date"][:10].replace("-", "")
        if len(calls) == 1:
            return FetchResult(
                pl.DataFrame({"trade_time": ["invalid"] * 8000}), SEEN, 1
            )
        return FetchResult(pl.DataFrame(bars(d)), SEEN, 1)

    params = dict(ts_code=S, freq="5min")
    response = asyncio.run(_minute_year(SimpleNamespace(fetch=fetch), params, dates))
    assert response.calls == 4 and len(response.table) == 147
    assert calls[0]["start_date"] == "2021-01-01 09:00:00"
    assert calls[-1]["end_date"] == "2021-05-30 16:00:00"

    async def bad(*a, **kw):
        return FetchResult(pl.DataFrame(bars()), SEEN, 1)

    with pytest.raises(ValueError, match="超出请求块"):
        asyncio.run(_minute_year(SimpleNamespace(fetch=bad), params, dates))


def test_independent_rollup_uses_end_not_start_labels():
    from bench.data.check_intraday import _compare

    d = {}
    for m in range(121):
        tick = f"{(570 + m) // 60:02d}{(570 + m) % 60:02d}"
        row = dict(
            open=10 + m,
            high=12 + m,
            low=9 + m,
            close=11 + m,
            vol=10,
            amount=110 + 10 * m,
        )
        for key, v in row.items():
            d[f"m1_{key}_{tick}"] = [float(v)]
        if m % 5 == 0:
            if m:
                row.update(
                    open=6 + m, low=5 + m, vol=50, amount=5 * (110 + 10 * (m - 2))
                )
            for key, v in row.items():
                d[f"m5_{key}_{tick}"] = [float(v)]
    f = pl.DataFrame(d)
    r = _compare(f, "am")
    assert r["traded_match"] == r["comparable"] == 25
    changed = f.with_columns(
        pl.lit(1.0).alias("m5_low_0935"),
        pl.lit(None, dtype=pl.Float64).alias("m1_close_1106"),
        pl.lit(150.0).alias("m1_vol_1130"),
    )
    result = _compare(changed, "am")
    assert result["comparable"] == 24 and result["traded_match"] == 22
    assert result["price_diff"] == result["volume_diff"] == 1
    assert result["amount_diff"] == 0 and result["different_stockdays"] == 1
    # 09:31 零量时保留的上笔价格会改变简单聚合的开盘价和最高价。
    corrected = f.with_columns(
        pl.lit(0.0).alias("m1_vol_0931"),
        pl.lit(0.0).alias("m1_amount_0931"),
        pl.lit(100.0).alias("m1_open_0931"),
        pl.lit(100.0).alias("m1_high_0931"),
        pl.lit(12.0).alias("m5_open_0935"),
        pl.lit(11.0).alias("m5_low_0935"),
        pl.lit(40.0).alias("m5_vol_0935"),
        pl.lit(580.0).alias("m5_amount_0935"),
    )
    r = _compare(corrected, "am")
    assert r["traded"] == r["active_comparable"] == 25
    assert r["price_diff"] == r["price_diff_resolved"] == 1
    assert r["active_price_diff"] == r["volume_diff"] == r["amount_diff"] == 0
    # 五分钟源沿用首分钟价格时，跳过零量分钟反而引入偏差。
    original = corrected.with_columns(
        pl.lit(100.0).alias("m5_open_0935"),
        pl.lit(100.0).alias("m5_high_0935"),
        pl.lit(10.0).alias("m5_low_0935"),
    )
    both = corrected.with_columns(pl.lit(15.0).alias("m5_open_0935"))
    no_active = corrected.with_columns(
        *(pl.lit(0.0).alias(f"m1_vol_093{i}") for i in range(2, 6))
    )
    r = _compare(original, "am")
    assert r["price_diff"] == r["price_diff_resolved"] == 0
    assert r["active_price_diff"] == r["price_diff_introduced"] == 1
    r = _compare(pl.concat([original, corrected, both, no_active]), "am")
    assert r["traded"] == 100 and r["active_comparable"] == 99
    assert r["price_diff"] == 3 and r["active_price_diff"] == 2
    for case in ("introduced", "resolved", "both", "no_active"):
        assert r[f"price_diff_{case}"] == 1
    rows = []
    multi = pl.concat([original, corrected, both, no_active, f]).with_columns(
        pl.lit("600000.SH").alias("ts_code"),
        pl.Series("trade_date", [f"2024010{i}" for i in range(1, 6)]),
    )
    assert _compare(multi, "am", on_difference=rows.append)["price_diff"] == 3
    assert len(rows) == 1
    diff = rows[0]
    assert diff["end_time"].to_list() == ["0935"] * 4
    assert diff["ts_code"].to_list() == ["600000.SH"] * 4
    assert diff["trade_date"].to_list() == multi["trade_date"].to_list()[:4]
    assert diff["price_diff"].to_list() == [False, True, True, True]
    assert diff["active_comparable"].to_list() == [True, True, True, False]
    assert diff["active_price_diff"].to_list() == [True, False, True, False]
    assert diff["volume_diff"].to_list() == [False, False, False, True]
    assert diff["amount_diff"].sum() == 0


def test_one_minute_clock_returns_and_exact_cutoffs(stocks):
    main, store = stocks
    grid = GRIDS["minute_1"]
    assert len(grid.clock) == 271
    assert grid.clock[:2] == ("0930", "0931")
    assert grid.clock[120:122] == ("1130", "1301")
    assert grid.clock[240:242] == ("1500", "1501")
    assert grid.clock[-1] == "1530"
    full = bars(last=271, grid=grid.name)
    broken = bars(DAYS[1], last=241, grid=grid.name)
    del broken[238]
    write(store, grid.name, "2026_" + S, full[::-1] + broken)
    archive = ResearchArchive(main)
    w = Window(
        np.array(DAYS), np.array(DAYS), np.array([S]), np.ones((4, 1), dtype=bool)
    )
    groups = [g for g in GROUPS.values() if g.sources[0] == grid.name]
    assert [len(g.items) for g in groups] == [155, 726, 720, 180]
    specs = [spec for group in groups for spec in group.items.values()]
    snap = archive.versions(grid.name)["2026_" + S][0]
    checks = {
        "vol": np.full((4, 1), 24200.0),
        "amount": np.full((4, 1), 100.0 * sum(range(10, 252))),
        "close": np.full((4, 1), 251.0),
    }
    f = intraday([(snap, None, None)], w, specs, checks)
    assert f.shape == (2, 1783)
    first, partial = f.to_dicts()
    assert first["m1_count"] == 240 and first["m1_vol_time"] == pytest.approx(120.5)
    assert first["m1_close_0931"] == 11 and first["m1_close_1301"] == 131
    assert first["m1_close_1500"] == 250 and first["m1_close_1530"] == 280
    assert first["m1_1000_amount"] == 100 * sum(range(11, 41))
    assert first["m1_am_vol"] == first["m1_pm_vol"] == 12000
    assert first["m1_session_vol"] == 24000 and first["m1_post_vol"] == 3000
    assert first["m1_valid"] == first["m1_valid_1505"] == first["m1_valid_1530"] == 0
    assert first["m1_volume_ok_1501"] == first["m1_valid_1501"] == 1
    assert first["m1_close_gap_1501"] == first["m1_vol_gap_1501"] == 0
    assert first["m1_first15"] == pytest.approx(25 / 10 - 1)
    assert first["m1_first15_vol"] == first["m1_tail15_vol"] == pytest.approx(15 / 240)
    assert first["m1_tail15"] == pytest.approx(250 / 235 - 1)
    assert first["m1_tail5"] == pytest.approx(250 / 245 - 1)
    assert first["m1_rv"] == pytest.approx(
        np.linalg.norm(np.diff(np.log(np.arange(10, 251))))
    )
    assert first["m1_lunch_gap"] == 0 and first["m1_up_count"] == 240
    assert partial["m1_count"] == 239 and partial["m1_valid"] == 0
    assert partial["m1_close_1459"] == 249 and np.isnan(partial["m1_close_1458"])
    assert all(
        np.isnan(partial[k])
        for k in ("m1_tail5", "m1_tail15", "m1_rv", "m1_valid_1501")
    )
    for g in groups:
        part = intraday([(snap, None, None)], w, list(g.items.values()), checks)
        assert part.equals(f.select("trade_date", "ts_code", *g.items))
    with pytest.raises(ValueError, match="混合不同频率"):
        intraday(
            [(snap, None, None)], w, specs + [GROUPS["minute_5"].items["m5_rv"]], checks
        )


def test_daily_path_gaps_afterhours_and_dual_source(stocks):
    main, store = stocks
    partial = bars(DAYS[1])
    del partial[3]
    flat = [
        x | dict(open=10.0, high=10.0, low=10.0, close=10.0, vol=0.0, amount=0.0)
        for x in bars(DAYS[2])
    ]
    reverse = list(reversed(bars(last=55))) + partial + flat
    write(store, "minute_5", "2026_" + S, reverse, at="2026-01-09T08:00:00Z")
    archive = ResearchArchive(main)
    w = Window(
        np.array(DAYS), np.array(DAYS), np.array([S]), np.ones((4, 1), dtype=bool)
    )
    group = GROUPS["minute_5"]
    specs = list(group.items.values())
    snap = archive.versions("minute_5")["2026_" + S][0]
    checks = {
        "vol": np.array([[4900.0]] * 4),
        "amount": np.array([[166600.0]] * 4),
        "close": np.array([[58.0]] * 4),
    }
    f = intraday([(snap, None, None)], w, specs, checks)
    assert f.shape == (3, 482)
    first = f.row(0, named=True)
    assert first["m5_valid"] == 1 and first["m5_count"] == 48
    assert first["m5_vol_gap"] == first["m5_amount_gap"] == first["m5_close_gap"] == 0
    assert first["m5_post_count"] == 6 and first["m5_post_vol"] == 600
    assert first["m5_open_0930"] == 9 and first["m5_high_0930"] == 11
    assert first["m5_close_1505"] == 59 and first["m5_close_1530"] == 64
    assert first["m5_volume_ok_1505"] == 0 and first["m5_valid_1530"] == 0
    assert first["m5_post_bad_price"] == first["m5_post_bad_flow"] == 0
    assert first["m5_post_price"] == 61.5 and first["m5_session_vol"] == 4800
    assert first["m5_auction_share"] == pytest.approx(1 / 49)
    assert first["m5_1000_amount"] == 8100
    assert first["m5_pm_vol_share"] == 0.5 and first["m5_am_vol_share"] == 0.5
    assert first["m5_lunch_gap"] == 0 and first["m5_tail15"] == pytest.approx(
        58 / 55 - 1
    )
    path = np.diff(np.log(np.arange(10.0, 59.0)))
    assert first["m5_rv"] == pytest.approx(np.sqrt(np.sum(path**2)))
    assert first["m5_efficiency"] == pytest.approx(1.0)
    assert first["m5_vol_hhi"] == pytest.approx(1 / 48)
    assert first["m5_vol_time"] == pytest.approx(24.5)
    assert np.isnan(first["m5_ret_vol_corr"])
    second = f.row(1, named=True)
    assert second["m5_count"] == 47 and not second["m5_valid"]
    assert second["m5_close_0950"] == 14.0
    for k in (
        "m5_close_0945",
        "m5_1000_amount",
        "m5_rv",
        "m5_session_vol",
        "m5_first15",
        "m5_post_vol",
        "m5_volume_ok_1505",
        "m5_valid_1505",
        "m5_valid_1530",
        "m5_close_1510",
    ):
        assert np.isnan(second[k])
    assert second["m5_pm_vol"] == 2400
    third = f.row(2, named=True)
    assert third["m5_zero_vol"] == 48 and third["m5_session_vol"] == 0
    assert np.isnan(third["m5_rv"]) and not third["m5_valid"]
    batch = list(wide_batches(archive, w, group, [group.items["m5_close_0950"]]))
    assert len(batch) == 1 and batch[0]["m5_close_0950"].to_list() == [14.0, 14.0, 10.0]
    observed = Window(w.calendar, w.dates, w.symbols, w.listed, policy="observed")
    restricted = list(
        wide_batches(archive, observed, group, [group.items["m5_close_0950"]])
    )
    assert not any(b.height for b in restricted)
    visible = intraday([(snap, DAYS[1], DAYS[2])], w, specs, checks)
    assert visible["trade_date"].to_list() == [DAYS[1]]


def test_late_labels_do_not_overwrite_regular_close(stocks):
    main, store = stocks
    complete = bars(last=55)
    broken = [x for i, x in enumerate(bars(DAYS[1], last=55)) if i != 51]
    write(store, "minute_5", "2026_" + S, complete + broken)
    archive = ResearchArchive(main)
    snap = archive.versions("minute_5")["2026_" + S][0]
    w = Window(
        np.array(DAYS), np.array(DAYS), np.array([S]), np.ones((4, 1), dtype=bool)
    )
    checks = {
        "vol": np.full((4, 1), 5000.0),
        "amount": np.full((4, 1), 172500.0),
        "close": np.full((4, 1), 59.0),
    }
    group = GROUPS["minute_5"]
    f = intraday([(snap, None, None)], w, list(group.items.values()), checks)
    assert f["m5_close_1500"].to_list() == [58.0, 58.0]
    assert f["m5_valid"].to_list() == [0, 0]
    for k in ("m5_valid_1505", "m5_volume_ok_1505"):
        assert f[k].to_list() == [1, 1]
    assert f["m5_close_gap_1505"].to_list() == [0, 0]
    assert f["m5_valid_1530"].to_list() == [0, 0]
    assert np.isnan(f["m5_vol_gap_1530"][1])
    one = intraday([(snap, None, None)], w, [group.items["m5_valid_1505"]], checks)
    assert one["m5_valid_1505"].to_list() == [1, 1]
