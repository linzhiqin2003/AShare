"""资金流单位、缺口、掩码、修订和表达式接入。"""

import numpy as np
import polars as pl
import pytest

import ashare.data as ad
from ashare.data.catalog import FLOW_COLUMNS
from ashare.data.panel import build
from ashare.data.research_sync import research_root
from ashare.data.sources import FetchResult
from ashare.data.store import Store
from ashare.factor import Evaluator
from ashare.platform.language import completions, parse

S = "000001.SZ"
B = "000002.SZ"
C = "000003.SZ"
DAY = "20260102"


def flow(symbol=S, day=DAY, **kw):
    row = {
        "ts_code": symbol,
        "trade_date": day,
        **{k: 1.0 if k.endswith("_vol") else 0.0005 for k in FLOW_COLUMNS},
    }
    row.update(
        net_mf_amount=-0.0002,
        net_mf_vol=-3.0,
        buy_lg_amount=0.0007,
        buy_sm_amount=0.0003,
    )
    return {**row, **kw}


@pytest.fixture
def market(make_store, tables):
    primary = make_store(tables)
    build(primary)
    return primary, Store(research_root(primary.data_root))


def write(store, day, rows, seen="2026-01-02T12:00:00Z"):
    return store.write("moneyflow", day, {}, FetchResult(pl.DataFrame(rows), seen, 1))


def test_moneyflow_fields_units_and_missing(market):
    stocks, raw = market
    write(raw, DAY, [flow(), flow(B), flow(C, buy_sm_amount=0.02, net_mf_amount=None)])
    write(
        raw,
        "20260106",
        [flow(S, "20260106"), flow(B, "20260106", buy_md_amount=None)],
        "2026-01-06T12:00:00Z",
    )
    d = ad.open(stocks.data_root)
    fields = [k for k in d.fields(include_research=True) if k.startswith("mf_")]
    assert len(fields) == 24
    p = d.panel([*fields, "amount"], symbols=[C, B, S])
    assert p.shape == (4, 3)
    assert p.version == d.research_version != d.version == d.panel(["close"]).version
    for name in fields:
        assert not p[name].flags.writeable
        assert p[name].flags.c_contiguous
        assert ad.field_unit(name) == d.field(name)["unit"]
        assert np.isnan(p[name][1]).all() and np.isnan(p[name][3]).all()
        assert np.isnan(p[name][0, 1])  # 尚未上市
        assert np.isnan(p[name][2, 2])  # 无行情
    assert p["mf_buy_large_volume"][0, 2] == 100
    assert p["mf_net_volume"][0, 2] == -300
    assert p["mf_buy_large_amount"][0, 2] == 7.0
    assert p["mf_net_amount"][0, 2] == -2.0
    assert p["mf_net_large_amount"][0, 2] == 2.0
    assert p["mf_net_main_amount"][0, 2] == 2.0
    assert p["mf_net_small_amount"][0, 2] == pytest.approx(-2.0)
    assert np.isnan(p["mf_net_amount"][0, 0])
    np.testing.assert_array_equal(p["mf_reconciled"][0], [0, np.nan, 1])
    assert np.isnan(p["mf_reconciled"][2, 1])
    long = d.table("moneyflow", start="2026-01-02", end=DAY, symbols=[S]).collect()
    assert long.height == 1 and long["mf_net_amount"][0] == -2
    assert long["mf_net_volume"][0] == -300 and long["date"][0] == DAY
    assert d.table("moneyflow", start="20260105", end="20260105").collect().is_empty()
    assert d.panel(fields, start="20260103", end="20260104")[fields[0]].shape == (0, 3)


def test_revisions_pin_observations_and_never_backfill_late_flow(market):
    stocks, raw = market
    first = ad.open(stocks.data_root)
    write(raw, DAY, [flow()])
    old = ad.open(stocks.data_root)
    write(raw, DAY, [flow(net_mf_amount=0.006)], "2026-01-02T14:00:00Z")
    write(raw, DAY, [flow(net_mf_amount=0.009)], "2026-01-02T16:01:00Z")
    write(raw, "20260105", [flow(S, "20260105")], "2026-01-06T01:00:00Z")
    d = ad.open(stocks.data_root)
    k = "mf_net_amount"
    with pytest.raises(FileNotFoundError, match="sync-research"):
        first.panel(k)
    assert old.research_version != d.research_version
    assert old.panel(k)[k][0, 0] == -2
    np.testing.assert_array_equal(d.panel(k)[k][:, 0], [60, -2, np.nan, np.nan])
    strict = d.panel(k, policy="observed")
    np.testing.assert_array_equal(strict[k][:, 0], [60, np.nan, np.nan, np.nan])
    assert d.table("moneyflow", policy="observed").collect()[k].to_list() == [60.0]
    assert strict.version != d.research_version


def test_dsl_and_canonical_direct_store(market):
    stocks, _ = market
    write(stocks, DAY, [flow(), flow(C, net_mf_amount=0.0004)])
    d = ad.open(stocks.data_root)
    exp = parse("rank(mf_net_amount / amount)")[0].expression
    p = d.panel(exp.fields)
    x = Evaluator().evaluate(exp, p)
    np.testing.assert_array_equal(x[0], [0.5, np.nan, 1.0])
    assert parse("rank(fin_operating_cf_ttm / total_market_cap)")[
        0
    ].expression.fields == {"fin_operating_cf_ttm", "total_market_cap"}
    options = {r["label"]: r for r in completions() if r["kind"] == "field"}
    assert "万" not in options["mf_buy_medium_amount"]["detail"]
    assert "元" in options["mf_buy_medium_amount"]["detail"]
    assert "披露" in options["fin_revenue_ttm"]["detail"]
    with pytest.raises(ValueError):
        d.table("moneyflow", policy="invalid")


def test_verify_subset_cutoff_corruption_and_unobserved(market):
    from ashare.data.research_verify import verify_research

    primary, store = market
    e = write(store, DAY, [flow(), flow(C, net_mf_amount=None, buy_sm_amount=2.0)])
    store.mark(
        "moneyflow/20260105",
        dict(dataset="moneyflow", partition="20260105", status="pending"),
    )
    ds = ad.open(primary.data_root)

    def verify(end=DAY, policy="disclosed"):
        return verify_research(
            ds, start=DAY, end=end, names=["moneyflow"], policy=policy
        )

    result = verify()
    assert result["status"] == "review"
    assert result["errors"] == [] and result["missing_days"] == []
    assert result["moneyflow"]["total"]["amount_off"] == 1
    assert result["moneyflow"]["total"]["net_present"] == 1
    result = verify("20260105")
    assert result["status"] == "fail" and result["missing_days"] == ["20260105"]
    (store.root / e["file"]).write_bytes(b"broken")
    result = verify()
    assert result["status"] == "fail" and result["files"]["moneyflow"]["corrupt"] == [
        DAY
    ]


def test_verify_does_not_count_retrospective_records_as_observed(market):
    from ashare.data.research_verify import verify_research

    primary, store = market
    write(store, DAY, [flow()], "2026-01-07T12:00:00Z")
    report = verify_research(
        ad.open(primary.data_root),
        start=DAY,
        end=DAY,
        names=["moneyflow"],
        policy="observed",
    )
    assert report["status"] == "review" and report["moneyflow"]["total"]["matched"] == 0
    assert "moneyflow_not_observed" in report["warnings"]


def test_bj_is_auditable_but_never_used_and_dsl_mask_drops_mismatch(tmp_path):
    from ashare.data.reader import Panel
    from ashare.platform.runner import PanelCache
    from bench.platform.synthetic import panel, write_panel

    source = panel(n=3)
    syms = np.array(["000001.SZ", "600001.SH", "920001.BJ"])
    root = tmp_path / "stocks"
    write_panel(root, Panel(source.dates, syms, source._arrays, source.version))
    dest = Store(research_root(root))
    day = "20241010"
    i = source.dates.tolist().index(day)

    def normalized(symbol, j):
        amount = source["amount"][i, j] / 40_000
        return flow(
            symbol,
            day,
            **{
                k: amount
                for k in FLOW_COLUMNS
                if k.endswith("amount") and not k.startswith("net_")
            },
        )

    write(
        dest,
        day,
        [normalized(S, 0), flow(syms[1], day), normalized(syms[2], 2)],
        "2024-10-10T12:00:00Z",
    )
    dest.write(
        "balancesheet",
        "20240630",
        {},
        FetchResult(
            pl.DataFrame(
                [
                    dict(
                        ts_code=s,
                        ann_date="20240831",
                        end_date="20240630",
                        comp_type="1",
                        report_type="1",
                        total_assets=10.0,
                    )
                    for s in syms
                ]
            ),
            "2024-10-10T12:00:00Z",
            1,
        ),
    )
    cache = PanelCache(root)
    initial = cache.version
    expr = parse("keep_where(mf_reconciled, mf_net_amount / fin_assets)")[0].expression
    cache.ensure(iter(expr.fields))
    assert set(expr.fields) == set(cache.arrays)
    assert cache.version == cache.data.research_version != initial
    assert cache.data.table("moneyflow").collect().height == 3
    audit = cache.data.context_table("flow_exceptions")
    assert audit["ts_code"].to_list() == ["920001.BJ"]
    assert audit["observed_on"].item() == day
    assert audit.select("is_bse", "has_quote", "dual_amount_ok", "sum_amount_ok").row(
        0
    ) == (1.0, 1.0, 1.0, 0.0)
    assert audit["buy_ratio_amount"].item() == pytest.approx(1.0)
    assert audit["audit_net_volume"].item() == -300
    assert "audit_net_volume" not in cache.data.fields(include_research=True)
    assert cache.data.panel("close").version == initial
    assert cache.data.panel("mf_net_amount").version == cache.version
    np.testing.assert_array_equal(cache["mf_reconciled"][i], [1, 0, np.nan])
    np.testing.assert_array_equal(cache["mf_net_amount"][i], [-2, -2, np.nan])
    result = Evaluator().evaluate(expr, cache)
    assert np.isfinite(result).sum() == 1 and result[i, 0] == -0.2
    cache.ensure(["amount"])
    assert cache.version == cache.data.research_version


def test_verify_detects_exchange_gap_even_on_confirmed_nonempty_day(tmp_path):
    from ashare.data.reader import Panel
    from ashare.data.research_verify import verify_research
    from bench.platform.synthetic import panel, write_panel

    root = tmp_path / "market"
    source = panel(n=3)
    symbols = np.array(["000001.SZ", "600001.SH", "920001.BJ"])
    write_panel(root, Panel(source.dates, symbols, source._arrays, source.version))
    store = Store(research_root(root))
    day = "20241010"
    write(store, day, [flow(symbols[1], day), flow(symbols[2], day)])
    store.confirm("moneyflow/" + day, "仅确认源返回两行")
    result = verify_research(ad.open(root), start=day, end=day, names=["moneyflow"])
    assert result["status"] == "review"
    assert "moneyflow_exchange_gaps" in result["warnings"]
    assert result["files"]["moneyflow"]["confirmed"] == {day: "仅确认源返回两行"}
    assert result["missing_days"] == []
    detail = result["moneyflow"]
    assert detail["market_day_gaps"] == {"SZ": {day: 1}}
    assert detail["total"]["matched"] == 2
    assert detail["panel_markets"]["matched"] == 1
    assert detail["panel_markets"]["quoted"] == 2
    assert detail["yearly"]["2024"]["amount_ratio"]["buy"]["p50"] > 0


def test_exceptions_exclude_prelisting_and_keep_no_quote_rows(market):
    stocks, raw = market
    write(raw, DAY, [flow(), flow(B)])
    write(
        raw,
        "20260106",
        [flow(S, "20260106", net_mf_amount=0.0004), flow(C, "20260106")],
        "2026-01-08T09:00:00Z",
    )
    ds = ad.open(stocks.data_root)
    f = ds.context_table("flow_exceptions")
    quoted = ds.panel(
        ["is_listed", "has_quote"], start="20260106", end="20260106", symbols=[S, C]
    )
    np.testing.assert_array_equal(quoted["is_listed"], [[True, True]])
    np.testing.assert_array_equal(quoted["has_quote"], [[False, True]])
    assert f.shape == (1, 31)
    assert f.select("source_date", "ts_code", "observed_on").row(0) == (
        "20260106",
        S,
        "20260108",
    )
    assert f.select("is_bse", "has_quote", "audit_net_amount").row(0) == (0.0, 0.0, 4.0)
    for key in f.columns:
        if key.endswith("_ok") or "_ratio_" in key:
            assert f[key].item() is None
    assert np.isnan(
        ds.panel("mf_net_amount", start="20260106", end="20260106", symbols=[S])[
            "mf_net_amount"
        ][0, 0]
    )


def test_exceptions_distinguish_combined_trades_and_missing_leg():
    from ashare.data.field_context import _flow_comparisons
    from ashare.data.moneyflow import FLOW_RAW

    base = {
        "source_date": DAY,
        "ts_code": "920001.BJ",
        "observed_on": DAY,
        "is_bse": True,
        "has_quote": True,
        "amount": 800.0,
        "volume": 400.0,
        **{key: 100.0 if key.endswith("amount") else 50.0 for key in FLOW_RAW},
    }
    f = _flow_comparisons(
        pl.DataFrame(
            [base, {**base, "mf_buy_small_amount": None}, {**base, "volume": 0.0}]
        )
    )
    assert f.select(
        "dual_amount_ok", "sum_amount_ok", "dual_volume_ok", "sum_volume_ok"
    ).row(0) == (0.0, 1.0, 0.0, 1.0)
    assert f["buy_ratio_amount"].to_list() == [0.5, None, 0.5]
    assert f["sell_ratio_amount"].to_list() == [0.5, 0.5, 0.5]
    assert f["dual_amount_ok"].to_list() == [0.0, None, 0.0]
    assert f["sum_amount_ok"].to_list() == [1.0, None, 1.0]
    assert f["sum_volume_ok"].to_list() == [1.0, 1.0, None]
    assert f["dual_volume_ok"].to_list() == [0.0, 0.0, None]


def test_all_fields_csv_counts_differ_from_source_row_count(market):
    import json
    from pathlib import Path
    from types import SimpleNamespace

    from ashare.data.research_verify import run

    primary, store = market
    write(store, DAY, [flow(), flow(C, net_mf_amount=None, buy_sm_amount=2.0)])
    result = run(
        SimpleNamespace(
            root=primary.data_root,
            datasets=["moneyflow"],
            all_fields=True,
            start=DAY,
            end=DAY,
            policy="disclosed",
        )
    )
    full = json.loads(Path(result["report"]).read_text())
    csv = pl.read_csv(result["catalog"])
    assert csv.height == 24
    assert set(csv["字段"]) == set(full["flow_fields"])
    assert full["flow_fields"]["mf_net_amount"]["all_valid"] == 1
    assert full["flow_fields"]["mf_net_main_amount"]["all_valid"] == 2
    assert full["flow_fields"]["mf_reconciled"]["all_valid"] == 2
    assert "2026对账后" in csv.columns and set(csv["时点策略"]) == {"disclosed"}
    assert (
        full["flow_fields"]["mf_net_main_amount"]["top_checked"]
        == full["moneyflow"]["panel_markets"]["top_reconciled_coverage"]
    )
    assert not list(Path(result["report"]).parent.glob("*.tmp"))


def test_switch_date_takes_preferred_code_only_and_never_adds_rows(tmp_path):
    """新旧代码同日共存的两条响应可能仅净流入不同，不能依来行顺序覆盖。"""
    from ashare.data.reader import Panel
    from bench.platform.synthetic import panel, write_panel

    root = tmp_path / "stocks"
    source = panel(n=1, full=True)
    before, after = "000043.SZ", "001914.SZ"
    write_panel(
        root, Panel(source.dates, np.array([after]), source._arrays, source.version)
    )
    store = Store(research_root(root))
    first, switch = "20191213", "20191216"
    for day in (first, switch):
        both = [
            flow(before, day, net_mf_amount=1.0, net_mf_vol=2),
            flow(after, day, net_mf_amount=3.0, net_mf_vol=4),
        ]
        write(store, day, both if day == first else both[::-1])
    write(store, "20191212", [flow(after, "20191212", net_mf_amount=5.0, net_mf_vol=6)])
    d = ad.open(root)
    names = ["mf_net_amount", "mf_net_volume"]
    p = d.panel(names, start="20191212", end=switch)
    np.testing.assert_array_equal(p[names[0]][:, 0], [50000, 10000, 30000])
    np.testing.assert_array_equal(p[names[1]][:, 0], [600, 200, 400])
    f = d.table("moneyflow", symbols=[after]).sort("date").collect()
    assert f.height == 3
    for k in names:
        np.testing.assert_array_equal(f[k].to_numpy(), p[k][:, 0])
