"""新研究源独立于行情日更，合成响应覆盖翻页参数、补抓、版本和异常保护。"""

import asyncio

import polars as pl
import pytest

from ashare.data.catalog import DAILY_DATASETS, FLOW_COLUMNS, RESEARCH_DATASETS
from ashare.data.research_sync import quarter_end, research_root, sync_research
from ashare.data.sources import FetchResult
from ashare.data.store import Store

DAY = "20260430"
SEEN = "2026-04-30T12:00:00Z"


def flow(day=DAY, symbol="000001.SZ", **values):
    return pl.DataFrame(
        [
            {
                "ts_code": symbol,
                "trade_date": day,
                **dict.fromkeys(FLOW_COLUMNS, 1.0),
                "net_mf_amount": -3.0,
                **values,
            }
        ]
    )


def filing(period, kind="1", value=1.0):
    return pl.DataFrame(
        [
            dict(
                ts_code="000001.SZ",
                ann_date=DAY,
                f_ann_date=DAY,
                end_date=period,
                comp_type="1",
                report_type=kind,
                revenue=value,
            )
        ]
    )


class Source:
    def __init__(self):
        self.calls = []

    async def fetch(self, api, params, *, fields, page_size):
        self.calls.append((api, params, fields, page_size))
        if api == "moneyflow":
            t = flow(params["trade_date"])
        elif api == "forecast_vip":
            t = pl.DataFrame()
        else:
            t = filing(params["period"], params.get("report_type", "1"))
        return FetchResult(t, SEEN, 1)


def test_calendar_quarter_and_refresh(tmp_path):
    assert not set(DAILY_DATASETS) & RESEARCH_DATASETS
    assert quarter_end("20260330") == "20251231"
    assert quarter_end("20260331") == "20260331"
    assert quarter_end("20261231", 1) == "20270331"
    store = Store(research_root(tmp_path))
    src = Source()
    opts = dict(
        dates=["20260427", "20260428", DAY],
        start="20260427",
        end=DAY,
        names=["moneyflow"],
    )
    results = asyncio.run(sync_research(src, store, **opts))
    assert len(results) == 3 and all(
        c[0] == "moneyflow" and c[3] == 6000 for c in src.calls
    )
    assert all(
        set(c[2].split(",")) == {"ts_code", "trade_date", *FLOW_COLUMNS}
        for c in src.calls
    )
    assert {c[1]["trade_date"] for c in src.calls} == set(opts["dates"])
    assert not (tmp_path / "cn").exists() and not store.entries("trade_cal")
    assert not asyncio.run(sync_research(src, store, **opts, refresh=False))
    assert len(asyncio.run(sync_research(src, store, **opts))) == 3
    src.calls.clear()
    opts = dict(dates=[DAY], end=DAY, names=["income", "forecast"], quarters=3)
    asyncio.run(sync_research(src, store, **opts))
    assert {c[1]["period"] for c in src.calls if c[0] == "forecast_vip"} == {
        "20250930",
        "20251231",
        "20260331",
        "20260630",
        "20260930",
        "20261231",
        "20270331",
    }
    assert {
        (c[1]["period"], c[1].get("report_type", "1"))
        for c in src.calls
        if c[0] == "income_vip"
    } == {(d, k) for d in ("20250930", "20251231", "20260331") for k in "145"}
    assert store.complete("income_original/20251231")
    assert store.complete("income_restated/20251231")
    assert store.complete("income/20251231")
    assert store.complete("forecast/20270331")
    src.calls.clear()
    asyncio.run(sync_research(src, store, **opts))
    assert len(src.calls) == 16


@pytest.mark.parametrize(
    "error",
    [
        "empty",
        "wrong_day",
        "duplicate",
        "missing",
        "negative",
        "invalid",
        "symbol",
        "zero_schema",
    ],
)
def test_flow_preserves_last_good(tmp_path, error):
    s = Store(tmp_path)
    src = flow()
    original = s.write("moneyflow", DAY, {}, FetchResult(src, SEEN, 1))
    bad = {
        "empty": src.head(0),
        "wrong_day": flow("20260429"),
        "duplicate": pl.concat([src, src]),
        "missing": src.drop("buy_sm_amount"),
        "negative": flow(buy_md_amount=-1.0),
        "invalid": flow(sell_lg_vol=float("inf")),
        "symbol": flow(symbol=""),
        "zero_schema": src.with_columns(*[pl.lit(None).alias(k) for k in FLOW_COLUMNS]),
    }[error]
    with pytest.raises(ValueError):
        s.write("moneyflow", DAY, {}, FetchResult(bad, SEEN, 1))
    assert s.get("moneyflow/" + DAY) == original
    assert s.complete("moneyflow/" + DAY)


def test_interleaved_versions_and_guard(tmp_path):
    s = Store(tmp_path)
    key = "income/20251231"

    def put(value, ts):
        return s.write(
            "income",
            "20251231",
            {},
            FetchResult(filing("20251231", value=value), ts, 1),
        )

    a = put(100.0, SEEN)
    same = put(100.0, "2026-05-03T00:00:00Z")
    assert same["first_seen_at"] == a["first_seen_at"] == SEEN
    assert same["revisions"] == []
    b = put(90.0, "2026-05-04T00:00:00Z")
    c = put(100.0, "2026-05-05T00:00:00Z")
    assert c["file"] == a["file"] != b["file"]
    assert c["first_seen_at"] != a["first_seen_at"]
    assert [e["first_seen_at"] for e in c["revisions"]] == [SEEN, b["first_seen_at"]]
    assert all((s.root / r["file"]).is_file() for r in c["revisions"])
    for bad in [pl.DataFrame(), filing("20251231", "5"), filing("20250930", "1")]:
        with pytest.raises(ValueError):
            s.write("income", "20251231", {}, FetchResult(bad, SEEN, 1))
    assert s.get(key) == c


def test_revisit_damaged_revision_cannot_bless_old_bytes(tmp_path):
    store = Store(research_root(tmp_path))
    first = store.write("moneyflow", DAY, {}, FetchResult(flow(), SEEN, 1))
    path = store.root / first["file"]
    path.write_bytes(b"broken")
    with pytest.raises(ValueError, match="历史文件"):
        store.write("moneyflow", DAY, {}, FetchResult(flow(), SEEN, 1))
    assert not store.complete("moneyflow/" + DAY)
    assert store.get("moneyflow/" + DAY) == first
    next_revision = store.write(
        "moneyflow",
        DAY,
        {},
        FetchResult(flow(net_mf_amount=5.0), "2026-05-04T00:00:00Z", 1),
    )
    with pytest.raises(ValueError, match="历史文件"):
        store.write(
            "moneyflow", DAY, {}, FetchResult(flow(), "2026-05-06T00:00:00Z", 1)
        )
    assert store.get("moneyflow/" + DAY) == next_revision
    assert path.read_bytes() == b"broken"


def test_calendar_accepts_array_and_bounded_default_lookback(tmp_path):
    import numpy as np

    store = Store(research_root(tmp_path))
    src = Source()
    dates = np.array(["20260427", "20260429", DAY])
    opts = dict(dates=dates, end=DAY, names=["moneyflow"])
    assert len(asyncio.run(sync_research(src, store, **opts))) == 3
    with pytest.raises(ValueError, match="起点"):
        asyncio.run(sync_research(src, store, start="20250101", **opts))
    with pytest.raises(ValueError, match="超出"):
        asyncio.run(sync_research(src, store, dates=[], names=["moneyflow"], end=DAY))
