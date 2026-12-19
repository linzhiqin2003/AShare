"""区分母公司与合并口径，分离供应商原报单季和累计差分。"""

from collections import Counter

import numpy as np
import polars as pl
import pytest

import ashare.data as ad
from ashare.data.equity_sources import FEEDS
from ashare.data.panel import build
from ashare.data.pit_fields import WIDE_FIELDS
from ashare.data.research_sync import research_root
from ashare.data.sources import FetchResult
from ashare.data.store import Store
from test.data.test_pit import SEEN, S, column


@pytest.fixture
def market(make_store, tables):
    stocks = make_store(tables)
    build(stocks)
    return stocks, Store(research_root(stocks.data_root))


def record(store, name, period, ann, value, *, company="1", actual=None, extra=None):
    spec = FEEDS[name]
    row = {col: None for col in spec.columns.split(",")}
    row.update(
        ts_code=S,
        ann_date=ann,
        f_ann_date=actual or ann,
        end_date=period,
        report_type=spec.params["report_type"],
        comp_type=company,
        revenue=value,
    )
    data = pl.DataFrame([row] + [{**row, **r} for r in (extra or [])])
    store.write(name, period, spec.params, FetchResult(data, SEEN, 1))


def test_statement_families_have_distinct_visibility_and_value(market):
    stocks, raw = market
    record(raw, "income_wide", "20250930", "20251030", 90.0)
    record(raw, "income_wide", "20251231", "20260102", 150.0)
    record(raw, "income_wide_parent", "20250930", "20251101", 50.0, company="2")
    record(
        raw,
        "income_wide_parent",
        "20251231",
        "20260102",
        81.0,
        company="2",
        actual="20260105",
    )
    record(
        raw, "income_wide_parent_restated", "20250930", "20260106", 51.0, company="2"
    )
    record(raw, "income_wide_quarter", "20251231", "20260106", 59.0)
    record(raw, "income_wide_parent_quarter", "20251231", "20260103", 29.0, company="2")
    record(raw, "income_wide_type11", "20251231", "20260102", 130.0)
    ds = ad.open(stocks.data_root)
    expect = {
        "inc_revenue_ytd": [90, 150, 150, 150],
        "inc_revenue_q": [np.nan, 60, 60, 60],
        "parent_inc_revenue_ytd": [50, 50, 81, 81],
        "parent_inc_revenue_q": [np.nan, np.nan, 31, 30],
        "inc_revenue_reported_q": [np.nan, np.nan, np.nan, 59],
        "parent_inc_revenue_reported_q": [np.nan, 29, 29, 29],
    }
    panel = ds.pit(list(expect), symbols=[S])
    for name, values in expect.items():
        np.testing.assert_array_equal(column(panel, name), values)
    cols = ds.pit_columns("income", wide=True, family="parent")
    row = cols.filter(pl.col("column") == "revenue").row(0, named=True)
    assert row["periods"] == 2
    assert row["registered"] == sorted(
        ["parent_inc_revenue_" + s for s in ("q", "ttm", "ytd")]
    )
    audit = ds.pit(
        {"before": ad.PITField("income", "revenue", wide=True, family="type11")},
        symbols=[S],
    )
    np.testing.assert_array_equal(column(audit, "before"), [np.nan, 130, 130, 130])


def test_company_type_changes_and_conflicts_never_create_flows(market):
    stocks, raw = market
    record(raw, "income_wide", "20250930", "20251030", 60.0, company="2")
    record(raw, "income_wide", "20251231", "20260102", 100.0, company="3")
    record(
        raw,
        "income_wide_restated",
        "20251231",
        "20260105",
        101.0,
        company="3",
        extra=[{"comp_type": "1"}],
    )
    ds = ad.open(stocks.data_root)
    panel = ds.pit(
        ["inc_revenue_q", "inc_revenue_ytd", "inc_transfer_housing_imprest"],
        symbols=[S],
    )
    assert np.isnan(column(panel, "inc_revenue_q")).all()
    assert np.isnan(column(panel, "inc_transfer_housing_imprest")).all()
    np.testing.assert_array_equal(
        column(panel, "inc_revenue_ytd"), [60, 100, np.nan, np.nan]
    )


def test_registered_coverage_and_no_double_differencing():
    assert Counter(s.family for s in WIDE_FIELDS.values()) == dict(
        consolidated=708, parent=613, quarter=175, parent_quarter=175
    )
    for family in ("quarter", "parent_quarter", "type11", "type12"):
        with pytest.raises(ValueError, match="只支持"):
            ad.PITField("income", "revenue", "ttm", wide=True, family=family)
    for table, wide, group in (
        ("income", False, "parent"),
        ("income", True, "unknown"),
        ("balancesheet", True, "quarter"),
        ("forecast", True, "parent"),
    ):
        with pytest.raises(ValueError, match="分组"):
            ad.PITField(table, "revenue", wide=wide, family=group)
