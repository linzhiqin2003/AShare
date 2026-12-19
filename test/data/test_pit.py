"""用合成股票日历检验 PIT 暖机、修订、版本、发布日期及跨表口径。"""

import numpy as np
import polars as pl
import pytest

import ashare.data as ad
from ashare.data.panel import build
from ashare.data.pit import PITMatrix, pit_events
from ashare.data.pit_fields import ALL_SPECS
from ashare.data.research_archive import ResearchArchive
from ashare.data.research_sync import research_root
from ashare.data.sources import FetchResult
from ashare.data.store import Store

S = "000001.SZ"
OTHER = "000003.SZ"
DAYS = ["20260102", "20260105", "20260106", "20260107"]
SEEN = "2026-01-01T06:00:00Z"


@pytest.fixture
def market(make_store, tables):
    stocks = make_store(tables)
    build(stocks)
    return stocks, Store(research_root(stocks.data_root))


def report(
    store,
    table,
    period,
    day,
    *,
    symbol=S,
    observed=SEEN,
    actual=None,
    company="1",
    kind="1",
    extra=None,
    **cols,
):
    source = table
    data = dict(ts_code=symbol, ann_date=day, end_date=period, update_flag="0", **cols)
    if table in ("income", "cashflow", "balancesheet"):
        data.update(f_ann_date=actual or day, comp_type=company, report_type=kind)
        source += {"1": "", "4": "_restated", "5": "_original"}[kind]
    rows = [data, *[{**data, **r} for r in (extra or [])]]
    return store.write(source, period, {}, FetchResult(pl.DataFrame(rows), observed, 1))


def column(panel, name):
    x = panel[name]
    assert x.dtype == np.float64 and x.flags.c_contiguous and not x.flags.writeable
    return x[:, 0]


def test_bse_reassigned_symbol_conflicts_are_per_item_and_per_disclosure(market):
    from ashare.data.field_disclosures import _counts
    from ashare.data.pit import _observation_rows

    stocks, _ = market
    old, new = "830799.BJ", "920799.BJ"
    report(
        stocks,
        "income",
        "20250930",
        "20251029",
        symbol=old,
        revenue=100.0,
        n_income_attr_p=None,
        extra=[
            {"ts_code": new, "revenue": 105.0, "n_income_attr_p": 17.0},
            {
                "ts_code": old,
                "ann_date": DAYS[1],
                "f_ann_date": DAYS[1],
                "revenue": 115.0,
                "n_income_attr_p": 18.0,
            },
        ],
    )
    archive = ResearchArchive(stocks, [new])
    archive.bse_aliases = {old: new}

    class Listed:
        dates = np.array(DAYS)
        symbols = np.array([new])
        shape = (4, 1)

        def __getitem__(self, name):
            assert name == "is_listed"
            return np.ones(self.shape, dtype=bool)

    revenue = "fin_revenue_ytd"
    profit = "fin_parent_profit_ytd"
    values = PITMatrix(
        archive, Listed(), [revenue, profit], "disclosed", 270, {}, full_width=False
    )
    np.testing.assert_array_equal(values[revenue][:, 0], [np.nan, np.nan, 115, 115])
    np.testing.assert_array_equal(values[profit][:, 0], [17, 17, 18, 18])
    rows = pit_events(
        archive, ALL_SPECS[revenue], Listed.dates, Listed.symbols, "disclosed"
    )
    assert rows["conflict"].to_list() == [True, False]
    assert rows["available_on"].to_list() == [DAYS[0], DAYS[2]]
    stream = ALL_SPECS[revenue].stream
    cols = ["revenue", "n_income_attr_p"]
    raw = _observation_rows(
        archive, stream, cols, "disclosed", DAYS[-1], Listed.symbols
    )
    assert _counts(raw, stream, cols) == {
        "revenue": (2, 1, 1),
        "n_income_attr_p": (2, 0, 0),
    }


def test_pit_no_lookahead_late_versions_and_window(market):
    stocks, raw = market
    for period, ann, value in [
        ("20240630", "20240827", 40.0),
        ("20240930", "20241028", 72.0),
        ("20241231", "20250430", 100.0),
        ("20250630", "20250830", 54.0),
        ("20250930", "20251030", 90.0),
    ]:
        report(stocks, "income", period, ann, revenue=value)
    frozen = ad.open(stocks.data_root)
    fields = [
        "fin_revenue_ttm",
        "fin_revenue_ytd",
        "fin_revenue_q",
        "fin_revenue_yoy",
        "fin_revenue_q_yoy",
    ]
    initial = frozen.pit(fields, symbols=[S])
    np.testing.assert_array_equal(column(initial, fields[0]), [118.0] * 4)
    report(
        raw, "income", "20240930", "20260102", kind="4", actual="20260103", revenue=80.0
    )
    report(
        raw,
        "income",
        "20241231",
        "20260105",
        kind="4",
        actual="20260103",
        revenue=122.0,
    )
    report(raw, "income", "20251231", "20260106", revenue=140.0)
    fresh = ad.open(stocks.data_root)
    p = fresh.panel(fields, symbols=[S])
    assert fresh.version == frozen.version
    assert initial.version != p.version == fresh.research_version
    np.testing.assert_array_equal(
        column(frozen.pit(fields, symbols=[S]), fields[0]), [118] * 4
    )
    np.testing.assert_array_equal(column(p, fields[0]), [118, 110, 132, 140])
    np.testing.assert_array_equal(column(p, fields[1]), [90, 90, 90, 140])
    np.testing.assert_array_equal(column(p, fields[2]), [36, 36, 36, 50])
    np.testing.assert_allclose(
        column(p, fields[3]), [0.25, 0.125, 0.125, 140 / 122 - 1]
    )
    np.testing.assert_allclose(
        column(p, fields[4]), [36 / 32 - 1, 36 / 40 - 1, 36 / 40 - 1, 50 / 42 - 1]
    )
    tail = fresh.panel(fields, start=DAYS[2], symbols=[OTHER, S])
    for k in fields:
        np.testing.assert_array_equal(tail[k][:, 1], p[k][2:, 0])
        assert np.isnan(tail[k][:, 0]).all()
    with pytest.raises(KeyError):
        _ = tail["is_listed"]
    assert p.corporate_actions() is not None
    assert fresh.pit_events(fields[0], symbols=[S]).filter(pl.col("kind") == "4")[
        "available_on"
    ].sort().to_list() == ["20260105", "20260106"]


def test_strict_observed_and_revision_reversal(market):
    stocks, raw = market

    def change(value, seen):
        report(
            raw,
            "balancesheet",
            "20250930",
            "20251030",
            observed=seen,
            total_assets=value,
        )

    change(100.0, "2026-01-02T16:01:00Z")  # 北京时间 3 日，5 日可见。
    change(90.0, "2026-01-05T08:00:00Z")
    change(100.0, "2026-01-06T08:00:00Z")
    d = ad.open(stocks.data_root)
    a = d.pit("fin_assets", symbols=[S])
    b = d.pit("fin_assets", symbols=[S], policy="observed")
    assert a.version != b.version
    np.testing.assert_array_equal(column(a, "fin_assets"), [100, 100, 90, 100])
    np.testing.assert_array_equal(column(b, "fin_assets"), [np.nan, 100, 90, 100])
    e = d.pit_events("fin_assets", policy="observed", symbols=[S])
    assert e["available_on"].to_list() == DAYS[1:]
    assert e["value"].to_list() == [100, 90, 100]
    assert e["revision"].to_list() == [0, 1, 2]


def test_original_and_adjusted_known_at(market):
    stocks, raw = market
    report(raw, "income", "20251231", "20260102", kind="5", revenue=20.0)
    report(stocks, "income", "20251231", "20260105", revenue=30.0)
    report(raw, "income", "20251231", "20260106", kind="4", revenue=40.0)
    p = ad.open(stocks.data_root).panel("fin_revenue_ttm", symbols=[S])
    np.testing.assert_array_equal(column(p, "fin_revenue_ttm"), [np.nan, 20, 30, 40])


def test_sameday_conflicts_are_local_and_filing_type_changes(market):
    stocks, raw = market
    report(
        raw,
        "balancesheet",
        "20250930",
        "20251031",
        total_assets=110.0,
        money_cap=8.0,
        extra=[
            dict(total_assets=150.0, update_flag="1"),
            dict(total_assets=110.0, money_cap=None),
        ],
    )
    report(
        raw,
        "balancesheet",
        "20251231",
        "20260105",
        total_assets=300.0,
        money_cap=20.0,
        company="3",
    )
    p = ad.open(stocks.data_root).pit(["fin_assets", "fin_cash"], symbols=[S])
    assert np.isnan(p["fin_assets"]).all()
    np.testing.assert_array_equal(column(p, "fin_cash"), [8, 8, np.nan, np.nan])


def test_independent_time_series_cannot_mix_quarters(market):
    stocks, raw = market
    report(
        raw,
        "income",
        "20251231",
        "20260102",
        n_income=15.0,
        revenue=80.0,
        oper_cost=60.0,
    )
    report(raw, "cashflow", "20251231", "20260105", n_cashflow_act=5.0)
    report(raw, "balancesheet", "20250930", "20251031", total_assets=50.0)
    report(raw, "balancesheet", "20251231", "20260106", total_assets=100.0)
    names = [
        "fin_assets",
        "fin_gross_margin_ttm",
        "fin_accruals_assets",
        "fin_cf_sales_ttm",
    ]
    d = ad.open(stocks.data_root)
    p = d.panel(names, symbols=[S])
    np.testing.assert_array_equal(column(p, names[0]), [50, 50, 50, 100])
    np.testing.assert_array_equal(column(p, names[1]), [np.nan, 0.25, 0.25, 0.25])
    np.testing.assert_array_equal(column(p, names[2]), [np.nan, np.nan, np.nan, 0.1])
    np.testing.assert_array_equal(column(p, names[3]), [np.nan, np.nan, 5 / 80, 5 / 80])
    for k in names:
        np.testing.assert_array_equal(d.pit(k, symbols=[S])[k], p[k])


def test_sparse_gaps_lag_and_expiry(market):
    stocks, raw = market
    report(raw, "income", "20250331", "20250412", revenue=91.0)
    report(raw, "income", "20250930", "20251001", revenue=112.0)
    d = ad.open(stocks.data_root)
    spec = {
        "prior": ad.PITField("income", "revenue", lag=1),
        "older": ad.PITField("income", "revenue", lag=2, scale=2),
    }
    p = d.pit(spec, symbols=[S])
    assert np.isnan(p["prior"]).all()
    np.testing.assert_array_equal(column(p, "older"), [182.0] * 4)
    f = d.panel(
        ["fin_revenue_q", "fin_revenue_ttm", "fin_revenue_ytd"],
        symbols=[S],
        max_age_days=97,
    )
    assert np.isnan(f["fin_revenue_ttm"]).all() and np.isnan(f["fin_revenue_q"]).all()
    np.testing.assert_array_equal(
        column(f, "fin_revenue_ytd"), [112, 112, np.nan, np.nan]
    )
    assert (
        p.version
        != d.pit(
            dict(spec, older=ad.PITField("income", "revenue", lag=2)), symbols=[S]
        ).version
    )
    assert f.version != d.pit("fin_revenue_ytd", symbols=[S]).version


def test_forecast_before_end_does_not_advance_actuals_or_express(market):
    stocks, raw = market
    report(
        raw, "forecast", "20260331", "20260102", net_profit_min=-20.0, p_change_max=5.0
    )
    report(raw, "express", "20251231", "20260103", n_income=35.0, diluted_roe=2.0)
    report(raw, "fina_indicator", "20251231", "20260105", eps=2.0, roe=6.5)
    p = ad.open(stocks.data_root).pit(
        [
            "forecast_profit_low",
            "forecast_growth_high",
            "express_profit",
            "express_roe",
            "fi_eps",
            "fi_roe",
        ],
        symbols=[S],
    )
    for k, v in [
        ("forecast_profit_low", -200000.0),
        ("forecast_growth_high", 0.05),
        ("express_profit", 35.0),
        ("express_roe", 0.02),
    ]:
        np.testing.assert_array_equal(column(p, k), [np.nan, v, v, v])
    np.testing.assert_array_equal(column(p, "fi_eps"), [np.nan, np.nan, 2, 2])
    np.testing.assert_array_equal(column(p, "fi_roe"), [np.nan, np.nan, 0.065, 0.065])
    with pytest.raises(FileNotFoundError, match="income"):
        ad.open(stocks.data_root).pit("fin_revenue_ttm")


def test_custom_contract_and_empty(market):
    stocks, raw = market
    report(raw, "cashflow", "20251231", "20260102", n_cashflow_act=1.0)
    d = ad.open(stocks.data_root)
    for source, col, mode in [
        ("balancesheet", "total_assets", "ttm"),
        ("income", "diluted_eps", "quarter"),
        ("cashflow", "c_cash_equ_end_period", "ttm"),
        ("unknown", "a", "value"),
        ("income", "ann_date", "value"),
    ]:
        with pytest.raises(ValueError):
            ad.PITField(source, col, mode)
    with pytest.raises(ValueError):
        d.pit({"close": ad.PITField("income", "revenue")})
    with pytest.raises(KeyError, match="not_a_field"):
        d.pit({"my_field": ad.PITField("cashflow", "not_a_field")})
    with pytest.raises(ValueError):
        d.pit("fin_assets", policy="today")
    with pytest.raises(ValueError):
        d.pit("fin_assets", max_age_days=-1)
    assert d.pit("fin_operating_cf_ttm", start="20260103", end="20260104")[
        "fin_operating_cf_ttm"
    ].shape == (0, 3)
    assert d.pit("fin_operating_cf_ttm", symbols=[])["fin_operating_cf_ttm"].shape == (
        4,
        0,
    )


def test_audit_conflicts_and_bad_disclosure_dates(market):
    stocks, raw = market
    report(raw, "income", "20250930", "20251027", actual="20251341", revenue=90.0)
    report(
        raw,
        "income",
        "20251231",
        "20260102",
        actual="20260105",
        revenue=21.0,
        n_income=4.0,
        extra=[dict(n_income=5.0)],
    )
    d = ad.open(stocks.data_root)
    p = d.pit(["fin_revenue_ytd", "fin_profit_ytd"], symbols=[S])
    np.testing.assert_array_equal(
        column(p, "fin_revenue_ytd"), [np.nan, np.nan, 21.0, 21.0]
    )
    assert np.isnan(p["fin_profit_ytd"]).all()
    e = d.pit_events("fin_profit_ytd", symbols=[S])
    assert e.height == 1
    assert e.select(
        "ann_date", "f_ann_date", "available_on", "company_type", "conflict", "value"
    ).row(0) == ("20260102", "20260105", "20260106", "1", True, None)
    assert not d.pit_events("fin_revenue_ytd", symbols=[S])["conflict"].any()


def test_separate_company_types_and_lag_when_inapplicable(market):
    stocks, raw = market
    report(raw, "balancesheet", "20250630", "20250810", total_assets=5.0)
    report(raw, "balancesheet", "20250930", "20251031", total_assets=10.0)
    report(raw, "balancesheet", "20251231", "20260102", company="3", total_assets=14.0)
    d = ad.open(stocks.data_root)
    fields = {
        "lagged": ad.PITField("balancesheet", "total_assets", lag=1),
        "insurer": ad.PITField("balancesheet", "total_assets", company_type="3"),
        "common": ad.PITField("balancesheet", "total_assets"),
    }
    p = d.pit(fields, symbols=[S])
    np.testing.assert_array_equal(column(p, "lagged"), [5.0, np.nan, np.nan, np.nan])
    np.testing.assert_array_equal(column(p, "insurer"), [np.nan, 14.0, 14.0, 14.0])
    np.testing.assert_array_equal(column(p, "common"), [10.0, np.nan, np.nan, np.nan])
    assert d.pit_events(fields["insurer"])["applicable"].to_list() == [
        False,
        False,
        True,
    ]
    with pytest.raises(ValueError, match="企业类型"):
        ad.PITField("forecast", "net_profit_min", company_type="1")


def test_research_failure_is_local_and_never_falls_back(market):
    stocks, _ = market
    report(stocks, "balancesheet", "20250930", "20251031", total_assets=5.0)
    bad = stocks.data_root / "research" / "LOCATION.json"
    bad.write_text("not-json")
    d = ad.open(stocks.data_root)
    assert d.panel("close")["close"].shape == (4, 3)
    with pytest.raises(RuntimeError, match="研究数据快照"):
        d.pit("fin_assets")
    bad.unlink()
    with pytest.raises(RuntimeError, match="研究数据快照"):
        _ = d.research_version
    assert ad.open(stocks.data_root).pit("fin_assets")["fin_assets"][0, 0] == 5.0


def test_column_discovery_and_field_lineage(market):
    stocks, raw = market
    report(
        raw,
        "income",
        "20250930",
        "20251031",
        revenue=15.0,
        special_custom=4.0,
        tiny="no",
    )
    report(raw, "income", "20251231", "20260102", revenue=16.0, special_custom=7.0)
    d = ad.open(stocks.data_root)
    schema = d.pit_columns("income").to_dicts()
    assert [r["column"] for r in schema] == ["revenue", "special_custom"]
    assert schema[0]["periods"] == 2 and "fin_revenue_ttm" in schema[0]["registered"]
    assert schema[1]["registered"] == []
    name = "fin_revenue_ytd"
    assert d.field(name)["table"] == "income" and d.field(name)["mode"] == "ytd"
    assert d.field("mf_buy_small_volume")["scale"] == 100
    assert d.field("mf_net_main_amount")["dependencies"] == (
        "mf_net_large_amount",
        "mf_net_xlarge_amount",
    )
    assert set(d.field("fin_accruals_assets")["dependencies"]) == {
        "fin_profit_ttm",
        "fin_operating_cf_ttm",
        "fin_assets",
    }
    assert all(d.field(k)["unit"] == ad.field_unit(k) for k in ad.research_fields())
    assert d.pit_columns("express").height == 0
    with pytest.raises(ValueError, match="未知财务表"):
        d.pit_columns("other")
    p = d.pit(
        {"custom_q": ad.PITField("income", "special_custom", "quarter")}, symbols=[S]
    )
    np.testing.assert_array_equal(column(p, "custom_q"), [np.nan, 3, 3, 3])


def test_new_column_absent_from_earlier_window_remains_nan(market):
    stocks, raw = market
    report(raw, "income", "20250930", "20251031", revenue=150.0)
    report(
        raw,
        "income",
        "20251231",
        "20260105",
        revenue=230.0,
        later_account=23.0,
        observed="2026-01-05T02:00:00Z",
    )
    d = ad.open(stocks.data_root)
    custom = {"extra_value": ad.PITField("income", "later_account")}
    p = d.pit(custom, symbols=[S], policy="observed")
    np.testing.assert_array_equal(column(p, "extra_value"), [np.nan, np.nan, 23, 23])
    short = d.panel(
        ["extra_value", "fin_revenue_ytd"],
        symbols=[S],
        end="20260105",
        policy="observed",
        custom=custom,
        include_actions=False,
    )
    assert short.corporate_actions() is None
    np.testing.assert_array_equal(short["extra_value"], p["extra_value"][:2])
    np.testing.assert_array_equal(column(short, "fin_revenue_ytd"), [150, 150])
    with pytest.raises(KeyError, match="typo"):
        d.pit({"missing": ad.PITField("income", "typo")}, symbols=[S])


def test_verify_all_selected_fields_and_missing_restated_partitions(market):
    from ashare.data.pit_fields import PIT_FIELDS
    from ashare.data.research_verify import verify_research

    stocks, raw = market
    for i, (period, ann) in enumerate(
        [("20241231", "20250301"), ("20251231", "20260102")]
    ):
        items = {
            f.column: 100.0 + i
            for f in PIT_FIELDS.values()
            if f.source == "balancesheet"
        }
        report(raw, "balancesheet", period, ann, **items)
    result = verify_research(
        ad.open(stocks.data_root), names=["balancesheet"], all_fields=True
    )
    stats = result["financial"]
    assert "balancesheet_original" in result["warnings"]
    assert "fin_current_ratio" in stats and "fin_accruals_assets" not in stats
    assert stats["fin_assets_yoy"]["all_valid"] == 3
    assert stats["fin_assets_yoy"]["yearly_top_coverage"] == {
        "2026": stats["fin_assets_yoy"]["top_coverage"]
    }
    assert result["errors"] == [] and result["status"] == "review"


def test_quarter_lags_ttm_growth_and_weekend_revisions_against_asof(market):
    """逐个截面从公告重选，以另一种算法核对 TTM、滞后、周末多条更正、预热裁剪。"""
    from datetime import date, timedelta

    stocks, raw = market
    rng = np.random.default_rng(8131)
    records = []
    for year in range(2021, 2026):
        cumulative = 0
        for q, suffix in enumerate(("0331", "0630", "0930", "1231"), 1):
            period = str(year) + suffix
            day = (date.fromisoformat(period) + timedelta(days=20)).strftime("%Y%m%d")
            cumulative += int(rng.integers(20, 70))
            report(stocks, "income", period, day, revenue=float(cumulative))
            records.append((day, (year, q), cumulative))
    for day, kind, v in [
        ("20260103", "5", 99),
        ("20260104", "4", 89),
        ("20260106", "1", 90),
    ]:
        period = "20240930"
        report(
            raw,
            "income",
            period,
            day,
            kind=kind,
            revenue=float(v),
            observed="2026-01-05T07:00:00Z",
        )
        records.append((day, (2024, 3), v))
    custom = {
        "prior_ttm": ad.PITField("income", "revenue", "ttm", lag=3),
        "annual_growth": ad.PITField("income", "revenue", "ttm_yoy"),
        "lagged_growth": ad.PITField("income", "revenue", "ttm_yoy", lag=6),
    }
    d = ad.open(stocks.data_root)
    p = d.pit(custom, symbols=[S])
    for i, t in enumerate(DAYS):
        known = {key: value for when, key, value in sorted(records) if when < t}
        assert max(known) == (2025, 3)

        def trailing(year, quarter, known=known):
            # 最近四个自然季分别从对应的累计数还原。
            total = 0
            for _ in range(4):
                value = known[year, quarter]
                if quarter > 1:
                    value -= known[year, quarter - 1]
                total += value
                if quarter == 1:
                    year, quarter = year - 1, 4
                else:
                    quarter -= 1
            return total

        expect = dict(
            prior_ttm=trailing(2024, 4),
            annual_growth=trailing(2025, 3) / trailing(2024, 3) - 1,
            lagged_growth=trailing(2024, 1) / trailing(2023, 1) - 1,
        )
        one = d.pit(custom, start=t, end=t, symbols=[S])
        for k, ref in expect.items():
            assert p[k][i, 0] == one[k][0, 0] == ref
