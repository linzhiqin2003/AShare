"""宽表与个股事件的完整性、修订和企业类型边界。"""

from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

import ashare.data as ad
from ashare.data.equity_sources import FEEDS, MARKET_CONTEXT, REALTIME, source_keys
from ashare.data.equity_sync import _fund_codes, collect, plan, validate
from ashare.data.panel import build
from ashare.data.research_sync import research_root
from ashare.data.sources import FetchResult
from ashare.data.store import Store
from test.data.test_pit import DAYS, SEEN, S


def record(name, /, **values):
    return {col: values.get(col) for col in FEEDS[name].columns.split(",")}


def write(raw, name, part, rows, at=SEEN):
    return raw.write(name, part, {}, FetchResult(pl.DataFrame(rows), at, 1))


@pytest.fixture
def stocks(make_store, tables):
    main = make_store(tables)
    build(main)
    return main, Store(research_root(main.data_root))


def test_feed_contract_and_native_ranges():
    for s in FEEDS.values():
        cols = s.columns.split(",")
        assert len(cols) == len(set(cols))
        if "report_type" in s.params:
            assert "report_type" in cols
        if s.partition == "catalog":
            assert s.api == "factor_list" and s.date == "factor_name"
            assert cols == ["factor_name", "asset_type", "factor_type", "factor_desc"]
        elif s.api == "hm_list":
            assert s.partition == "lookup" and s.date == "name"
            assert cols == ["name", "desc", "orgs"] and source_keys(s.api, s) == "name"
        elif s.api in REALTIME:
            assert s.partition == "lookup" and s.date in cols and "ts_code" in cols
            assert source_keys(s.api, s) == "ts_code," + s.date
        elif s.api in MARKET_CONTEXT or s.api == "bse_mapping":
            assert s.date in cols
            assert set(source_keys(s.api, s).split(",")) <= set(cols)
            if s.api == "bse_mapping":
                assert cols == ["o_code", "n_code", "list_date"]
            else:
                assert cols[1:] == MARKET_CONTEXT[s.api][2].split()
        else:
            assert s.date in cols and "ts_code" in cols
        assert s.limit > 0

    def tasks(key):
        return list(plan(key, "20260222", "20260415", ["20260221", "20260223"], [S]))

    assert tasks("margin_detail") == [("20260223", {"trade_date": "20260223"})]
    assert tasks("business_p") == [("20260331", {"period": "20260331"})]
    assert tasks("disclosure_date") == [("20260331", {"end_date": "20260331"})]
    assert tasks("stk_holdernumber")[0] == (
        "202602",
        {"start_date": "20260201", "end_date": "20260228"},
    )
    assert tasks("broker_recommend")[-1] == ("202604", {"month": "202604"})
    assert tasks("fina_audit") == [(S, {"ts_code": S})]
    assert not tasks("slb_sec_detail")
    with pytest.raises(ValueError, match="证券代码"):
        list(plan("fina_audit", "20250101", "20251231", [], ["../../test"]))


def test_fund_history_includes_codes_no_longer_in_delisted_master(stocks):
    _, raw = stocks
    for name in ("fund_e_l", "fund_e_d", "fund_o_l", "fund_o_d"):
        write(raw, name, "all", [record(name, ts_code="000001.OF")])
    old = "0000011.OF"
    assert _fund_codes(raw) == ["000001.OF"]
    write(
        raw,
        "fund_portfolio",
        "20100630",
        [record("fund_portfolio", ts_code=old, symbol=S, end_date="20100630")],
    )
    funds = _fund_codes(raw)
    assert funds == ["000001.OF", old]
    assert list(plan("fund_holdings", DAYS[0], DAYS[-1], DAYS, funds))[-1] == (
        old,
        {"ts_code": old},
    )


def test_inventory_is_read_only_and_distinguishes_missing_prerequisites(stocks):
    from ashare.data.field_sources import inspect_sources

    main, raw = stocks
    write(
        raw,
        "fund_portfolio",
        "20251231",
        [record("fund_portfolio", ts_code="510001.SH", end_date="20251231", symbol=S)],
    )
    data = ad.open(main.data_root, stock_fields="raw")
    result = inspect_sources(data, ["fund_portfolio", "fund_holdings"], hashes=True)
    assert result["source_tables"] == 2 and result["verified_files"]
    assert set(result["blocked"]) == {"fund_portfolio", "fund_holdings"}
    detail, quarter = result["items"]
    assert detail["原因类别"] == "FileNotFoundError" and "预计分区" not in detail
    assert quarter["已有分区"] == 1 and quarter["未核实缺分区"] > 0
    assert not (main.data_root / "cn/stock_fields/current.json").exists()
    with pytest.raises(ValueError, match="未登记"):
        inspect_sources(data, ["not_a_feed"])


def test_pre_2008_basket_uses_historical_fund_shares(stocks):
    from ashare.data.equity_sync import _basket_members

    _, raw = stocks
    with pytest.raises(FileNotFoundError, match="pcf_share"):
        _basket_members(raw, "basket_sh", "20070101", "20071231")
    for day, code in (
        ("20070601", "510001.SH"),
        ("20070604", "159901.SZ"),
        ("20080604", "510002.SH"),
    ):
        write(
            raw,
            "pcf_share",
            day,
            [record("pcf_share", ts_code=code, trade_date=day, fd_share=1)],
        )
    assert _basket_members(raw, "basket_sh", "20070101", "20071231") == {
        "2007": ["510001.SH"]
    }


def test_real_time_notes_distinguish_stale_quotes_and_vwap():
    from ashare.data.field_context import _quote_notes

    f = pl.DataFrame(
        {
            "quote_at": ["2026-01-05 15:00:00"] + ["20260106 15:00:00"] * 4,
            "first_seen": ["20260106"] * 5,
            "amount": [900.0, 1001.0, 1002.0, 998.0, None],
            "vol": [0.0, 100.0, 100.0, 100.0, 100.0],
            "high": [10.0] * 5,
            "low": [10.0] * 5,
        }
    )
    assert _quote_notes(f) == [
        "报价早于采集日 1/5",
        "成交均价超出高低价区间一分钱以上 2/3",
    ]
    assert _quote_notes(f.slice(1, 1)) == []
    assert _quote_notes(f.head(0)) == ["无可比成交均价"]


def test_real_time_snapshots_do_not_leak_into_history(stocks):
    import asyncio

    from ashare.data.equity_sync import _realtime

    main, raw = stocks
    times = ("2026-01-05 15:00:00", "2026-01-06 09:35:00", "2026-01-06 09:40:00")
    rows = [
        record(
            "rt_min_daily",
            ts_code=S,
            freq="5MIN",
            time=t,
            open=10,
            high=11,
            low=9,
            close=i + 9,
            vol=100,
            amount=1000,
        )
        for i, t in enumerate(times)
    ]

    async def fetch(api, params, *, fields):
        assert api == "rt_min_daily" and params == {"ts_code": S, "freq": "5MIN"}
        return FetchResult(pl.DataFrame(rows[::-1]), "2026-01-06T02:00:00Z", 1)

    result = asyncio.run(
        _realtime(SimpleNamespace(fetch=fetch), "rt_min_daily", [S], None)
    )
    raw.write("rt_min_daily", "all", {}, result)
    write(raw, "rt_min", "all", [rows[-1]], "2026-01-06T02:00:00Z")
    write(
        raw,
        "rt_k",
        "all",
        [
            record(
                "rt_k",
                ts_code=S,
                trade_time=times[-1],
                pre_close=10,
                bid_price1=9,
                ask_price1=11,
                bid_volume1=300,
                ask_volume1=100,
                amount=4500,
                num=15,
            )
        ],
        "2026-01-06T02:00:00Z",
    )
    ds = ad.open(main.data_root)
    f = ds.context_table("rt_min_daily")
    assert f.select(
        "first_seen", "first_at", "quote_at", "bars", "close", "vol", "amount", "vwap"
    ).row(0) == ("20260106", times[1], times[2], 2, 11.0, 200, 2000, 10.0)
    assert ds.context_table("rt_k").select("spread", "imbalance", "mean_trade").row(
        0
    ) == (0.2, 0.5, 300.0)
    assert ds.context_table("rt_min")["vwap"].item() == 10
    assert {"rt_min", "rt_k", "rt_min_daily"}.isdisjoint(
        ds.fields(include_research=True)
    )
    with pytest.raises(ValueError, match="重复"):
        validate("rt_min_daily", "all", pl.DataFrame([*rows, *rows]))

    async def missing(api, params, *, fields):
        return FetchResult(pl.DataFrame([rows[0] | {"ts_code": "999999.SZ"}]), SEEN, 1)

    with pytest.raises(ValueError, match="请求以外证券"):
        asyncio.run(
            _realtime(SimpleNamespace(fetch=missing), "rt_min_daily", [S], None)
        )


def test_reject_bad_keys_and_preserve_good_snapshot(stocks):
    _, raw = stocks
    r = record("margin_detail", ts_code=S, trade_date=DAYS[0], rzye=20)
    live = write(raw, "margin_detail", DAYS[0], [r])
    with pytest.raises(ValueError, match="重复"):
        write(raw, "margin_detail", DAYS[0], [r, r])
    with pytest.raises(ValueError, match="日期"):
        write(raw, "margin_detail", DAYS[0], [r | {"trade_date": DAYS[1]}])
    with pytest.raises(ValueError, match="缺列"):
        write(raw, "margin_detail", DAYS[0], [{"ts_code": S, "trade_date": DAYS[0]}])
    with pytest.raises(ValueError, match="保留"):
        write(raw, "margin_detail", DAYS[0], [])
    assert raw.get("margin_detail/" + DAYS[0]) == live
    with pytest.raises(ValueError, match="日期"):
        validate(
            "stk_holdernumber",
            "202603",
            pl.DataFrame([record("stk_holdernumber", ts_code=S, ann_date="20260332")]),
        )


def test_resume_and_do_not_erase_revisions(stocks):
    import asyncio

    _, raw = stocks
    requests = []

    async def fetch(api, params, *, fields, page_size):
        requests.append((api, params, fields, page_size))
        return FetchResult(
            pl.DataFrame(
                [
                    record(
                        "margin_detail",
                        ts_code=S,
                        trade_date=params["trade_date"],
                        rzye=len(requests),
                    )
                ]
            ),
            SEEN,
            1,
        )

    def run(force=False):
        return asyncio.run(
            collect(
                SimpleNamespace(fetch=fetch),
                raw,
                ["margin_detail"],
                start=DAYS[0],
                end=DAYS[1],
                dates=DAYS,
                symbols=[S],
                force=force,
                workers=2,
            )
        )

    assert run() == {"margin_detail": 2}
    assert run() == {} and len(requests) == 2
    assert run(True) == {"margin_detail": 2}
    assert len(raw.get("margin_detail/" + DAYS[1])["revisions"]) == 1


def filing(store, period, when, company, x, *, kind="1", extra=None, at=SEEN):
    source = "income_wide" + {"1": "", "4": "_restated", "5": "_original"}[kind]
    r = record(
        source,
        ts_code=S,
        ann_date=when,
        f_ann_date=when,
        end_date=period,
        report_type=kind,
        comp_type=company,
        int_income=x,
    )
    write(store, source, period, [r, *[r | v for v in (extra or [])]], at)


def test_banks_and_insurers_never_splice_different_accounts(stocks):
    s, raw = stocks
    filing(raw, "20250630", "20250812", "2", 50.0)
    filing(raw, "20250930", "20251020", "2", 90.0)
    filing(raw, "20251231", "20260105", "3", 135.0)
    d = ad.open(s.data_root)
    custom = {
        "pay_" + mode: ad.PITField(
            "income", "int_income", mode, company_type="all", wide=True
        )
        for mode in ("ytd", "quarter", "ttm")
    }
    p = d.pit(custom, symbols=[S])
    np.testing.assert_array_equal(p["pay_ytd"][:, 0], [90, 90, 135, 135])
    np.testing.assert_array_equal(p["pay_quarter"][:, 0], [40, 40, np.nan, np.nan])
    np.testing.assert_array_equal(p["pay_ttm"][:, 0], [np.nan, np.nan, 135, 135])
    assert d.pit_events(custom["pay_ytd"])["company_type"].to_list() == ["2", "2", "3"]
    assert "int_income" in d.pit_columns("income", wide=True)["column"]
    assert not d.pit_columns("income").height


def test_wide_snapshot_never_replaces_prior_history(stocks):
    s, raw = stocks
    f = ad.PITField("income", "int_income", wide=True, company_type="all")
    filing(raw, "20250930", "20251020", "2", 90.0)
    frozen = ad.open(s.data_root)
    filing(raw, "20250930", "20251020", "2", 95.0, at="2026-01-05T01:02:03Z")
    latest = ad.open(s.data_root)
    np.testing.assert_array_equal(
        frozen.pit({"x": f}, symbols=[S])["x"][:, 0], [90] * 4
    )
    np.testing.assert_array_equal(
        latest.pit({"x": f}, symbols=[S])["x"][:, 0], [90, 90, 95, 95]
    )
    assert frozen.research_version != latest.research_version
    filing(raw, "20251231", "20260106", "2", 130.0, extra=[{"comp_type": "3"}])
    p = ad.open(s.data_root).pit({"x": f}, symbols=[S])
    assert np.isnan(p["x"][-1, 0])


def test_chip_service_refusal_is_not_an_empty_table(stocks):
    import asyncio

    from ashare.data.equity_sync import confirmed_chip_gap
    from ashare.data.field_sources import inventory
    from ashare.data.field_stats import Sample
    from ashare.data.sources.base import SourceError

    main, raw = stocks
    seen = []
    evidence = "absent"

    async def fetch(api, params, **kwargs):
        seen.append(dict(params))
        if "trade_date" in params:
            if evidence == "network":
                raise SourceError(api, "network")
            if evidence == "empty":
                return FetchResult(pl.DataFrame(), SEEN, 1)
        if evidence == "success":
            return FetchResult(
                pl.DataFrame(
                    [
                        record(
                            "cyq_chips",
                            trade_date=DAYS[1],
                            ts_code=S,
                            price=8,
                            percent=20,
                        )
                    ]
                ),
                SEEN,
                1,
            )
        raise SourceError(api, "api_error", 50101, "指定数据不存在，请确认参数！")

    def sync():
        return asyncio.run(
            collect(
                SimpleNamespace(fetch=fetch),
                raw,
                ["cyq_chips"],
                start=DAYS[0],
                end=DAYS[-1],
                dates=DAYS,
                symbols=[S],
                force=True,
            )
        )

    key = "cyq_chips/2026_" + S
    assert sync() == {"cyq_chips_unavailable": 1}
    entry = raw.get(key)
    assert (
        len(seen) == 3
        and seen[1]["trade_date"] in DAYS
        and set(seen[-1]) == {"ts_code", "limit"}
    )
    assert not raw.complete(key) and "file" not in entry
    assert confirmed_chip_gap(entry, DAYS)
    assert not confirmed_chip_gap(entry | {"checked_at": "not a date"}, DAYS)
    assert not confirmed_chip_gap(entry | {"file": "exists"}, DAYS)
    assert not confirmed_chip_gap(
        entry | {"absence": entry["absence"] | {"all_dates": 40001}}, DAYS
    )
    data = ad.open(main.data_root)
    info = inventory(data, Sample(data), "cyq_chips")
    assert info["复核无数据"] == 1 and info["缺分区"] == 1 + info["未核实缺分区"]
    assert info["空分区"] == 0 and info["已有分区"] == 0 and info["同步异常"] == 0
    for failure in ("empty", "network"):
        evidence = failure
        with pytest.raises(RuntimeError, match="失败"):
            sync()
        assert raw.get(key)["status"] == "failed"
        assert not confirmed_chip_gap(raw.get(key), DAYS)
    evidence = "success"
    assert sync() == {"cyq_chips": 1}
    live = raw.get(key)
    assert raw.complete(key) and live["rows"] == 1
    evidence = "absent"
    with pytest.raises(RuntimeError, match="失败"):
        sync()
    assert (
        raw.complete(key)
        and raw.get(key)["file"] == live["file"]
        and raw.get(key)["refresh_error"]
    )
    assert not confirmed_chip_gap(raw.get(key), DAYS)


@pytest.mark.parametrize("name", ["tdx_member", "dc_member"])
def test_board_member_offset_boundary_and_recheck(stocks, monkeypatch, name):
    import asyncio
    from dataclasses import replace

    from ashare.data import equity_members

    _, raw = stocks
    monkeypatch.setattr(equity_members, "MAX_OFFSET", 3)
    monkeypatch.setitem(FEEDS, name, replace(FEEDS[name], limit=2))
    dates = ["20251020", "20251021", "20251022", "20251023"]
    codes = ["000001.SZ", "000002.SZ", "600001.SH"]
    rows = {
        day: [
            dict(trade_date=day, ts_code=f"B{i}", con_code=codes[i % 3])
            for i in range(n)
        ]
        for day, n in zip(dates, [6, 3, 7, 4], strict=True)
    }
    by_symbol = []
    page_args = []
    failure = None

    async def fetch(api, params, *, fields, page_size=None):
        assert fields == "trade_date,ts_code,con_code"
        if "trade_date" in params:
            day = params["trade_date"]
            offset, size = params["offset"], params["limit"]
            assert offset <= 3
            page_args.append((day, offset, size))
            return FetchResult(pl.DataFrame(rows[day][offset : offset + size]), SEEN, 1)
        code = params["con_code"]
        assert page_size == 2
        assert params["start_date"] == dates[0] and params["end_date"] == dates[2]
        by_symbol.append(code)
        result = [r for day in dates[:3] for r in rows[day] if r["con_code"] == code]
        if code == codes[0] and failure == "missing":
            result = result[1:]
        if code == codes[0] and failure == "unrelated":
            result.append(rows[dates[3]][0])
        return FetchResult(pl.DataFrame(result), SEEN, 2, 1)

    def run(force=False):
        return asyncio.run(
            collect(
                SimpleNamespace(fetch=fetch),
                raw,
                [name],
                start=dates[0],
                end=dates[-1],
                dates=dates,
                symbols=codes[:2],
                workers=2,
                force=force,
            )
        )

    assert run() == {name: 4}
    assert sorted(by_symbol) == codes
    records = [raw.get(name + "/" + day) for day in dates]
    assert [r["rows"] for r in records] == [6, 3, 7, 4]
    assert [r["params"].get("by_con_code", False) for r in records] == [
        True,
        False,
        True,
        False,
    ]
    assert sum(r["calls"] for r in records) == 4 * 3 + 3 * 2
    for d in dates:
        assert [p[1:] for p in page_args if p[0] == d] == [(0, 2), (2, 1), (3, 2)]
    assert run() == {}
    assert len(page_args) == 12
    for mode, expected in [("missing", "缺少日分页"), ("unrelated", "越界")]:
        failure = mode
        with pytest.raises(RuntimeError, match=expected):
            run(force=True)
        for i in (0, 2):
            entry = raw.get(name + "/" + dates[i])
            assert entry["status"] == "complete" and entry["file"] == records[i]["file"]
            assert entry["refresh_error"]


def test_member_recheck_batches_are_bounded():
    from ashare.data.equity_members import member_batches

    days = ["20260101", "20240101", "20241231", "20250101"]
    assert list(member_batches(days)) == [
        ["20240101", "20241231"],
        ["20250101", "20260101"],
    ]
