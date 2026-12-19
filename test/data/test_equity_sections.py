"""验证真实易错口径和换码边界。输入均为临时合成数据。"""

import asyncio
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

import ashare.data as ad
from ashare.data.equity_fields import GROUPS
from ashare.data.equity_heavy import _factor_columns
from ashare.data.equity_read import Window, aliases, data_block
from ashare.data.equity_sync import _bounded_year, _index_month, plan, validate
from ashare.data.research_archive import ResearchArchive
from ashare.data.sources import FetchResult
from test.data.test_equity_sync import record, write
from test.data.test_equity_sync import stocks as stocks
from test.data.test_pit import DAYS, OTHER, SEEN, S
from test.data.test_wide_pit import record as statement


def test_close_limit_flags_keep_invalid_codes_unknown():
    from ashare.data.equity_ops import daily_values

    codes = ["0", "1", "2", "3", "4", "5", "6", "2.5", "-1", "7", "", None]
    frame = pl.DataFrame(
        {
            "ts_code": S,
            "trade_date": [str(k) for k in range(len(codes))],
            "limit_status": codes,
        }
    )
    out = daily_values(frame, list(GROUPS["basic_extra"].items.values()))
    for field, hit in {
        "close_up_limit": {2, 3},
        "close_down_limit": {5, 6},
        "close_one_price_up": {3},
        "close_one_price_down": {6},
    }.items():
        assert out[field].to_list() == [float(i in hit) for i in range(7)] + [None] * 5
    assert out["close_limit_status"].to_list()[7:] == [2.5, -1.0, 7.0, None, None]


@pytest.mark.parametrize("interleave", [False, True])
def test_factor_matrix_keeps_sparse_columns_and_revision_keys(interleave):
    from polars.testing import assert_frame_equal

    names = {"A": "x", "B": "y", "C": "z", "D": "absent"}
    f = pl.DataFrame(
        {
            "ts_code": [S, S, S, S, OTHER, OTHER],
            "trade_date": [DAYS[0]] * 6,
            "_from": [None, None, DAYS[1], DAYS[1], None, None],
            "_until": [DAYS[1], DAYS[1], None, None, None, None],
            "factor_name": ["A", "C", "A", "B", "B", "C"],
            "factor_value": [-2.0, None, 4.0, 0.0, 1e30, -1.0],
        }
    )
    if interleave:
        f = f[[0, 2, 4, 1, 5, 3]]
    expected = f.pivot(
        on="factor_name",
        index=["trade_date", "ts_code", "_from", "_until"],
        values="factor_value",
        on_columns=list(names),
    ).rename(names)
    assert_frame_equal(_factor_columns(f, names), expected, check_exact=True)
    with pytest.raises(ValueError, match="重复"):
        _factor_columns(pl.concat([f, f.head(1)]), names)


def test_bse_different_cutovers_no_double_count_and_single_sided_fallback(stocks):
    stocks_main, raw = stocks
    replacements = {"830799.BJ": "920799.BJ", "831999.BJ": "920999.BJ"}
    write(
        raw,
        "bse_mapping",
        "all",
        [
            record("bse_mapping", o_code=k, n_code=v, list_date="20220301")
            for k, v in replacements.items()
        ],
    )
    both = ResearchArchive(stocks_main, [*replacements, *replacements.values()])
    assert both.bse_aliases == {}
    archive = ResearchArchive(stocks_main, list(replacements.values()))
    assert archive.bse_aliases == replacements
    dates = ["20250430", "20250506", "20250930", "20251009", "20251010"]
    pairs = [*replacements, *replacements.values()]
    rows = [(t, d, i) for i, t in enumerate(pairs) for d in dates[:-1]]
    filtered = aliases(
        pl.DataFrame(rows, schema=["ts_code", "trade_date", "i"], orient="row"),
        bse=replacements,
    ).sort("ts_code", "trade_date")
    assert filtered["i"].to_list() == [0, 2, 2, 2, 1, 1, 1, 3]
    for d in dates[:-1]:
        write(
            raw,
            "margin_detail",
            d,
            [
                record("margin_detail", trade_date=d, ts_code=k, rzye=10 + i)
                for i, k in enumerate(pairs)
                if not (i == 3 and d == dates[-2])
            ],
        )
    archive = ResearchArchive(stocks_main, list(replacements.values()))
    window = Window(
        np.array(dates),
        np.array(dates),
        np.array(list(replacements.values())),
        np.ones((5, 2), bool),
    )
    x = data_block(
        archive, window, GROUPS["margin_detail"], ["margin_financing_balance"]
    )
    assert x["trade_date"].to_list() == [d for d in dates[1:] for _ in range(2)]
    assert x["margin_financing_balance"].to_list() == [
        10.0,
        11.0,
        12.0,
        11.0,
        12.0,
        11.0,
        12.0,
        11.0,
    ]


def test_early_versions_not_retrospectively_merged(stocks):
    base, raw = stocks
    statement(raw, "income_wide", "20241231", "20250301", 111.0)
    statement(raw, "income_wide_restated", "20241231", DAYS[1], 121.0)
    statement(raw, "income_wide", "20240930", "20241015", 30.0, company="1")
    statement(raw, "income_wide_restated", "20240930", DAYS[2], 37.0, company="2")
    ds = ad.open(base.data_root)
    x = ds.panel(["restate_inc_revenue", "revdelta_inc_revenue"], symbols=[S])
    np.testing.assert_array_equal(
        x["restate_inc_revenue"][:, 0], [np.nan, np.nan, 121.0, 37.0]
    )
    np.testing.assert_array_equal(
        x["revdelta_inc_revenue"][:, 0], [np.nan, np.nan, 10.0, np.nan]
    )
    assert (
        ds.panel(["revdelta_inc_revenue"], start=DAYS[2], end=DAYS[2], symbols=[S])[
            "revdelta_inc_revenue"
        ].item()
        == 10.0
    )


def test_late_filing_and_multiple_event_windows_never_leak(stocks):
    base, raw = stocks
    write(
        raw,
        "stk_alert",
        "202601",
        [
            record(
                "stk_alert",
                ts_code=S,
                start_date=DAYS[0],
                end_date=DAYS[2],
                type="严重异常波动上涨",
            ),
            record(
                "stk_alert",
                ts_code=OTHER,
                start_date=DAYS[1],
                end_date="20250203",
                type="提示",
            ),
        ],
    )
    write(
        raw,
        "stk_shock",
        "202601",
        [
            record(
                "stk_shock",
                ts_code=S,
                trade_date=DAYS[1],
                period="2025-12-31-2026-01-02",
                reason="异动",
            )
        ],
    )
    fields = ["alert_up", "alert_duration", "stk_shock_period_days"]
    ds = ad.open(base.data_root)
    x = ds.panel(fields, symbols=[S, OTHER])
    np.testing.assert_array_equal(x["alert_up"][:, 0], [np.nan, 1.0, np.nan, np.nan])
    np.testing.assert_array_equal(
        x["alert_duration"][:, 0], [np.nan, np.nan, np.nan, 4.0]
    )
    assert np.isnan(x["alert_duration"][:, 1]).all()
    np.testing.assert_array_equal(
        x["stk_shock_period_days"][:, 0], [np.nan, np.nan, 2.0, np.nan]
    )


def test_symbol_event_alias_and_both_versions_stay_together_across_batches():
    from ashare.data.equity_events import _event_batches

    old, new = "833819.BJ", "920819.BJ"
    w = SimpleNamespace(codes={old: new})
    records = [
        (SimpleNamespace(partition=code), None, None)
        for code in (old, S, OTHER, new, old)
    ]
    for dataset in (
        "dividend_full",
        "stk_rewards",
        "fina_audit",
        "st",
        "unlock_stock",
        "pledge_stat",
    ):
        for order in [records, records[::-1]]:
            batches = list(_event_batches(iter(order), w, dataset, 1))
            assert len(batches) == 3
            assert [r[0].partition for r in batches[0]] == [old, new, old]
    assert len(list(_event_batches(iter(records), w, "research_report", 1))) == 5


def test_dividend_announcement_and_later_share_basis_do_not_mix(stocks):
    base, raw = stocks
    announcement = dict(ts_code=S, end_date="20251231", ann_date=DAYS[0])
    actual = record(
        "dividend_full",
        **announcement,
        imp_ann_date=DAYS[1],
        div_proc="实施",
        base_date=DAYS[2],
        base_share=15,
        cash_div_tax=0.25,
        stk_div=0.5,
        stk_bo_rate=0.5,
        record_date=DAYS[3],
    )
    write(
        raw,
        "dividend_full",
        S,
        [
            record(
                "dividend_full", **announcement, div_proc="预披露", cash_div_tax=0.16
            ),
            record("dividend_full", **announcement, div_proc="预案", cash_div_tax=0.17),
            record(
                "dividend_full",
                **announcement,
                div_proc="股东大会通过",
                cash_div_tax=0.90,
            ),
            record(
                "dividend_full", **announcement, div_proc="停止实施", cash_div_tax=1.2
            ),
            actual,
            actual.copy(),
            dict(actual, cash_div=0.23, ann_date=DAYS[1]),
        ],
    )
    fields = [
        "div_preview_cash_before",
        "div_draft_cash_before",
        "div_notice_cash_before",
        "div_notice_cash_after",
        "div_notice_rows",
        "div_notice_conflicts",
        "div_notice_periods",
        "div_notice_split_ok",
        "div_notice_approval_days",
        "div_notice_base",
        "div_basis_days",
        "div_basis_deferred",
        "div_notice_record_days",
    ]
    d = ad.open(base.data_root)
    x = d.panel(fields, symbols=[S])
    for name, index, val in zip(
        fields,
        [1, 1, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 2],
        [0.16, 0.17, 0.25, 0.23, 3, 0, 1, 1, 0, 150000, 1, 1, 2],
        strict=True,
    ):
        expected = np.full(len(DAYS), np.nan)
        expected[index] = val
        np.testing.assert_array_equal(x[name][:, 0], expected, err_msg=name)
    for name in fields:
        subset = d.panel([name], symbols=[S], start=DAYS[2])
        np.testing.assert_array_equal(subset[name], x[name][2:])


def test_dividend_conflicts_and_missing_control_dates(stocks):
    base, raw = stocks
    a = record(
        "dividend_full",
        ts_code=S,
        div_proc="特别分红实施",
        end_date="20251231",
        ann_date="20251230",
        imp_ann_date=DAYS[0],
        cash_div_tax=0.3,
        stk_div=0.2,
        stk_co_rate=0.1,
        base_date="20260230",
        base_share=8,
    )
    write(
        raw,
        "dividend_full",
        S,
        [
            a,
            dict(a, cash_div_tax=0.4),
            dict(a, end_date="20250930", stk_div=0.4, cash_div_tax=0.7),
            dict(a, imp_ann_date=None, ann_date=DAYS[2], base_date=DAYS[1]),
            dict(a, imp_ann_date=DAYS[2], ann_date="20251310", base_date=DAYS[1]),
        ],
    )
    names = [
        "div_notice_" + k
        for k in (
            "base",
            "cash_before",
            "special",
            "periods",
            "conflicts",
            "rows",
            "shares",
            "split_ok",
        )
    ]
    data = ad.open(base.data_root).panel(names, symbols=[S])
    for name, val in zip(names, [np.nan, np.nan, 1, 2, 1, 3, 0.6, 0], strict=True):
        np.testing.assert_allclose(
            data[name][:, 0], [np.nan, val, np.nan, np.nan], err_msg=name
        )


def test_sector_cash_offsets_are_stable_on_reordered_members(monkeypatch):
    from ashare.data import equity_groups as eg

    g = GROUPS["tdx_themes"]
    names = [
        "tdx_sector_concept_net_amount",
        "tdx_sector_bm_net",
        "tdx_sector_bm_buy_net",
    ]
    specs = [g.items[name] for name in names]
    w = Window(np.array(DAYS), np.array(DAYS[:1]), np.array([S]), np.ones((1, 1), bool))
    f = pl.DataFrame(
        {
            "ts_code": [S] * 6,
            "trade_date": [DAYS[0]] * 6,
            "_group": ["C", "E", "A", "D", "B", "F"],
        }
    )
    raw = f.drop("ts_code").with_columns(
        pl.Series("bm_net", [1e6, -1e6, 0.7231, 0.0012, -0.7198, None]),
        pl.Series("bm_buy_net", [3e6, -3e6, 0.7231, 0.0012, -0.7198, None]),
        pl.lit("概念").alias("idx_type"),
    )

    def table(archive, w, key, cols):
        return raw.select(*eg.GROUP_KEY, *cols)

    monkeypatch.setattr(eg, "_board", table)
    results = []
    for seed in range(7):
        shuffled = f.sample(fraction=1, shuffle=True, seed=seed)
        monkeypatch.setattr(eg, "_members", lambda *args, current=shuffled: current)
        output = eg._sector(None, w, g, specs)
        results.append(output.select(names).row(0))
    assert len(set(results)) == 1
    assert results[0] == pytest.approx([9.0, 9.0, 9.0], abs=2e-6)


def test_board_read_does_not_confuse_columns_with_same_source_name(stocks):
    base, raw = stocks
    for src, fields in (
        ("dc_member", dict(con_code=S)),
        ("dc_daily", dict(pct_change=6.0, turnover_rate=7.0, close=1000.0)),
        (
            "dc_index",
            dict(
                level="东财三级行业",
                idx_type="行业板块",
                pct_change=8.0,
                turnover_rate=9.0,
            ),
        ),
    ):
        write(
            raw,
            src,
            DAYS[0],
            [record(src, ts_code="BK001.DC", trade_date=DAYS[0], **fields)],
        )
    archive = ad.open(base.data_root)._research
    w = Window(np.array(DAYS), np.array(DAYS), np.array([S]), np.ones((4, 1), bool))
    cols = [
        "dc_sector_l3_return",
        "dc_sector_l3_turnover",
        "dc_sector_pct_change",
        "dc_sector_turnover_rate",
        "dc_sector_industry_return",
        "dc_sector_l2_count",
    ]
    results = data_block(archive, w, GROUPS["dc_themes"], cols)
    np.testing.assert_allclose(
        results.select(cols).row(0), [0.08, 0.09, 0.06, 0.07, 0.06, 0.0]
    )
    for name in cols:
        x = data_block(archive, w, GROUPS["dc_themes"], [name])
        assert results[name].equals(x[name])


def test_fund_snapshot_replaces_whole_filing_and_does_not_use_weekend_revision(stocks):
    main, raw = stocks
    period = "20251231"
    key = "fund_portfolio"

    def holding(fund, announced, size, ticker=S):
        return record(
            key,
            ts_code=fund,
            ann_date=announced,
            symbol=ticker,
            end_date=period,
            mkv=size,
            amount=size / 10,
            stk_mkv_ratio=5.0,
            stk_float_ratio=0.4,
        )

    rows = [
        holding("510001.SH", "20260125", 100),
        holding("510002.SH", "20260131", 300),
        holding("510001.SH", "20260328", 500, OTHER),
        holding("510002.SH", "20260331", 200),
        holding("510002.SH", "20260401", 900),
        holding("510003.SH", "20260330", 40),
        holding("510003.SH", "20260330", 60),
    ]
    write(raw, key, period, rows, "2026-01-26T01:00:00Z")
    write(
        raw,
        key,
        period,
        [holding("510001.SH", "20260125", 800), *rows[1:]],
        "2026-02-01T03:00:00Z",
    )
    dates = np.array(["20260130", "20260202", "20260331", "20260401", "20260402"])
    w = Window(dates, dates[1:], np.array([S]), np.ones((4, 1), bool))
    archive = ad.open(main.data_root)._research
    g = GROUPS["fund_period"]
    result = data_block(archive, w, g, list(g.items))
    assert result["trade_date"].to_list() == ["20260202", "20260401"]
    assert result["fund_month1_value"].to_list() == [400, None]
    assert result["fund_month1_hhi"][0] == 0.625
    assert result["fund_month1_top_share"][0] == 0.75
    assert result["fund_month1_float_ratio"][0] == 0.008
    assert result["fund_month3_value"].to_list() == [None, 200]
    assert result["fund_month3_conflicts"][1] == 1
    assert result["fund_month3_funds"][1] == 2
    result = data_block(archive, w, g, ["fund_month3_value"])
    assert result["fund_month3_value"].to_list() == [200]


def test_cash_component_reductions_do_not_depend_on_hash_or_chunk_order():
    from ashare.data.equity_groups import _accumulate_basket

    g = GROUPS["basket_sh"]
    group_names = ["basket_sh_pre_cash_component", "basket_sh_qty", "basket_sh_qty_max"]
    specs = [g.items[name] for name in group_names]
    w = Window(np.array(DAYS), np.array(DAYS), np.array([S]), np.ones((4, 1), bool))
    raw = pl.DataFrame(
        {
            "ts_code": [S] * 6,
            "trade_date": [DAYS[0]] * 5 + [DAYS[1]],
            "_fund": ["01", "02", "03", "04", "05", "06"],
            "pre_cash_component": [0.23, 500000.51, -500000.52, None, 0.42, None],
            "qty": [None, 0, 9, 30, 9, None],
        }
    )
    anchor = {}
    _accumulate_basket(raw, w, g, specs, None, anchor)
    assert anchor[group_names[0]][0, 0] == pytest.approx(0.64, abs=1e-10)
    assert anchor[group_names[0] + "_n"][:, 0].tolist() == [4, 0, 0, 0]
    assert anchor[group_names[1]][0, 0] == 48
    assert anchor[group_names[2]][0, 0] == 30
    assert np.isnan(anchor[group_names[2]][1, 0])
    for i in range(1, 6):
        totals = {}
        for batch in (raw.head(i).reverse(), raw.slice(i).reverse()):
            _accumulate_basket(batch, w, g, specs, None, totals)
        assert totals.keys() == anchor.keys()
        for name in totals:
            np.testing.assert_array_equal(totals[name], anchor[name])


def test_analyst_dispersion_identical_across_source_row_orders():
    from ashare.data.equity_events import _expectations

    spec = GROUPS["report_rc"].items["analyst_fy0_net_std"]
    f = pl.DataFrame(
        {
            "ts_code": [S] * 6,
            "trade_date": [DAYS[1]] * 6,
            "quarter": ["2026Q4"] * 6,
            "report_date": [DAYS[0]] * 6,
            "org_name": ["d", "a", "e", "b", "c", "a"],
            "np": [350004.52, 350003.26, 350003.67, 350004.71, 350004.19, 350004.01],
        }
    )
    expected = _expectations(f, [spec])[spec.name].item()
    assert expected > 0
    for seed in range(8):
        shuffled = f.sample(fraction=1, shuffle=True, seed=seed)
        assert _expectations(shuffled, [spec])[spec.name].item() == expected


def test_etf_basket_uses_distinct_funds_and_ignores_future_flags(stocks):
    base, raw = stocks
    funds = ["510001.SH", "510002.SH"]
    for i, fund in enumerate(funds):
        row = record(
            "basket_sh",
            trade_date=DAYS[0],
            ts_code=fund,
            con_code=S,
            qty=100 * (i + 1),
            cpr=10.0,
            sub_flag="必须现金替代" if i else "允许",
        )
        write(raw, "basket_sh", "2026_" + fund, [row, row])
    flags = [
        record(
            "pcf_flags_sh",
            ts_code=fund,
            trade_date=DAYS[0],
            ann_date=DAYS[i],
            creation_redemption="仅允许申购" if not i else "仅允许赎回",
            publish_iopv="是",
        )
        for i, fund in enumerate(funds)
    ]
    write(raw, "pcf_flags_sh", DAYS[0], flags)
    write(
        raw,
        "etf_bs_sh_detail",
        DAYS[1],
        [
            record(
                "etf_bs_sh_detail",
                ts_code=funds[0],
                trade_date=DAYS[1],
                ann_date=DAYS[1],
                nav=30.0,
            )
        ],
    )
    cols = list(GROUPS["basket_sh"].items)
    w = Window(np.array(DAYS), np.array(DAYS), np.array([S]), np.ones((4, 1), bool))
    x = data_block(ad.open(base.data_root)._research, w, GROUPS["basket_sh"], cols)
    assert x.height == 1 and x["basket_sh_funds"].item() == 2.0
    assert x["basket_sh_can_create"].item() == 1.0
    assert x["basket_sh_can_redeem"].item() == 0.0
    assert x["basket_sh_qty"].item() == 150.0
    assert x["basket_sh_cash"].item() == 0.5
    assert x["basket_sh_cpr"].item() == 0.1
    assert x["basket_sh_nav"].item() is None


def test_bond_units_confirmed_per_issue_and_coupon_start(stocks):
    base, raw = stocks
    bonds = ["113001.SH", "113002.SH", "113003.SH"]
    # 三笔同日发行。第一笔和第二笔分别以亿元及元返回，第三笔无法交叉确认。
    # 采用不相同的两笔金额，能区分等权均值、仅留一笔和直接加总。
    assert GROUPS["issuer_cb_issue"].items["cb_issued_issue_size"].op == "mean"
    write(
        raw,
        "issuer_cb_map",
        "all",
        [
            record(
                "issuer_cb_map",
                ts_code=b,
                stk_code=S,
                issue_size=nominal,
                list_date=DAYS[1],
            )
            for b, nominal in zip(bonds, [1e9, 3e9, 1e9], strict=True)
        ],
    )
    for b, amount in zip(bonds, [10.0, 3e9, 7.2], strict=True):
        write(
            raw,
            "issuer_cb_issue",
            b,
            [
                record(
                    "issuer_cb_issue",
                    ts_code=b,
                    ann_date=DAYS[0],
                    res_ann_date=DAYS[0],
                    issue_size=amount,
                    issue_type="优先配售和网上定价",
                )
            ],
        )
        write(
            raw,
            "issuer_cb_rate",
            b,
            [
                record(
                    "issuer_cb_rate",
                    ts_code=b,
                    rate_start_date=DAYS[0],
                    rate_end_date="20270101",
                    rate_freq=1,
                    coupon_rate=1.0,
                )
            ],
        )
    ds = ad.open(base.data_root)
    x = ds.panel(
        ["cb_issued_issue_size", "cb_issued_priority", "cb_coupon_annual"], symbols=[S]
    )
    np.testing.assert_array_equal(
        x["cb_issued_priority"][:, 0], [np.nan, 1.0, np.nan, np.nan]
    )
    assert x["cb_issued_issue_size"][1, 0] == 2e9
    assert np.isfinite(x["cb_issued_issue_size"]).sum() == 1
    np.testing.assert_array_equal(
        x["cb_coupon_annual"][:, 0], [np.nan, np.nan, 0.01, np.nan]
    )


def test_native_plans_validate_keys_and_aggregate_day_requests():
    assert (
        list(
            plan(
                "basket_sh",
                "20260101",
                "20260103",
                [],
                [],
                listed={"2026": ["510001J.SH"]},
            )
        )[0][0]
        == "2026_510001J.SH"
    )
    assert list(plan("ths_member", "20250101", "20260103", [], ["885000.TI"])) == [
        ("885000.TI", {"ts_code": "885000.TI"})
    ]
    with pytest.raises(ValueError, match="板块"):
        list(plan("ths_member", "20250101", "20260103", [], ["../board"]))
    calls = []

    async def fetch(name, params, **kwargs):
        calls.append(params)
        if name == "index_dailybasic":
            return FetchResult(
                pl.DataFrame(
                    [
                        record(
                            name,
                            ts_code="000300.SH",
                            trade_date=params["trade_date"],
                            pe=16.0,
                        )
                    ]
                ),
                SEEN,
                1,
            )
        return FetchResult(
            pl.DataFrame(
                [
                    record(
                        name,
                        ts_code=S,
                        trade_date=params["start_date"],
                        factor_name="name",
                        factor_value=2.0,
                    )
                ]
            ),
            SEEN,
            1,
        )

    client = SimpleNamespace(fetch=fetch)
    monthly = asyncio.run(_index_month(client, "202601", DAYS + ["20260203"]))
    assert monthly.calls == 4
    validate("index_dailybasic", "202601", monthly.table)
    with pytest.raises(ValueError, match="键重复"):
        validate(
            "index_dailybasic", "202601", pl.concat([monthly.table, monthly.table])
        )
    calls.clear()
    dates = np.char.replace(
        np.arange("2026-01-01", "2026-02-10", dtype="datetime64[D]").astype(str),
        "-",
        "",
    ).tolist()
    annual = asyncio.run(_bounded_year(client, "factor_value", {"ts_code": S}, dates))
    assert annual.calls == 3
    assert [(x["start_date"], x["end_date"]) for x in calls] == [
        (dates[0], dates[18]),
        (dates[19], dates[37]),
        (dates[38], dates[39]),
    ]
    validate("factor_value", "2026_" + S, annual.table)


def test_etf_share_alignment_units_splits_and_no_future(stocks):
    """份额万份、成交量手、金额千元。缺日、分拆与强制现金替代不作实物敞口变化。"""
    main, raw = stocks
    funds = ["510001.SH", "510002.SH", "510003.SH"]
    for i, fund in enumerate(funds):
        r = record(
            "basket_sh",
            trade_date=DAYS[1],
            ts_code=fund,
            con_code=S,
            qty=200.0,
            sub_flag="必须" if i == 2 else "允许",
        )
        write(raw, "basket_sh", "2026_" + fund, [r, r])
    write(
        raw,
        "etf_bs_sh_detail",
        DAYS[1],
        [
            record(
                "etf_bs_sh_detail",
                ts_code=fund,
                trade_date=DAYS[1],
                ann_date=DAYS[1] if i != 1 else DAYS[2],
                creation_redemption_unit=10000,
            )
            for i, fund in enumerate(funds)
        ],
    )
    for j, d in enumerate(DAYS[:3]):
        write(
            raw,
            "pcf_size",
            d,
            [
                record(
                    "pcf_size",
                    trade_date=d,
                    ts_code=fund,
                    total_share=float([[3, 4, 5], [4, 8, 3], [2, 2, 2]][j][i]),
                    total_size=4.0,
                    close=1.1,
                    nav=1.0,
                )
                for i, fund in enumerate(funds)
            ],
            at="2026-01-08T06:00:00Z",
        )
        write(
            raw,
            "pcf_adjust",
            d,
            [
                record(
                    "pcf_adjust",
                    trade_date=d,
                    ts_code=fund,
                    adj_factor=2.0 if j > 0 and i == 1 else 1.0,
                )
                for i, fund in enumerate(funds)
            ],
        )
    write(
        raw,
        "pcf_quote",
        DAYS[1],
        [
            record(
                "pcf_quote",
                trade_date=DAYS[1],
                ts_code=funds[0],
                vol=9,
                amount=1.0,
                close=1.2,
                pct_chg=1.5,
            )
        ],
    )
    write(
        raw,
        "pcf_share",
        DAYS[1],
        [record("pcf_share", trade_date=DAYS[1], ts_code=funds[0], fd_share=4.0)],
    )
    write(
        raw,
        "pcf_auction",
        DAYS[1],
        [
            record(
                "pcf_auction",
                trade_date=DAYS[1],
                ts_code=funds[0],
                vol=300.0,
                price=1.0,
            )
        ],
    )
    write(
        raw,
        "pcf_limit",
        DAYS[1],
        [record("pcf_limit", trade_date=DAYS[1], ts_code=funds[0], up_limit=1.3)],
    )
    archive = ad.open(main.data_root)._research
    w = Window(np.array(DAYS), np.array(DAYS), np.array([S]), np.ones((4, 1), bool))
    g = GROUPS["etf_market_sh"]
    f = data_block(archive, w, g, list(g.items))
    assert f["trade_date"].to_list() == [DAYS[2]]
    for key, x in dict(
        funds=3,
        shares=150000,
        reported=40000,
        share_gap=0,
        delta=-10000,
        pairs=2,
        flow=200,
        exposure=800,
        net_amount=-10000,
        rising=0.5,
        adj_changed=1 / 3,
        volume=900,
        amount=1000,
        auction_volume=300,
        up_limit=1.3,
        ret=0.015,
        premium=0.1,
    ).items():
        col = "etf_sh_" + ("matched" if key == "pairs" else key)
        assert f[col].item() == pytest.approx(x)
        cut = Window(w.calendar, w.dates[2:3], w.symbols, w.listed[2:3])
        assert data_block(archive, cut, g, [col])[col].item() == pytest.approx(x)
    pair = ["etf_sh_adj_changed", "etf_sh_premium"]
    assert data_block(archive, w, g, pair).equals(
        f.select("trade_date", "ts_code", *pair)
    )
    gap = Window(
        np.array([DAYS[0], "20260103", *DAYS[1:]]), w.dates, w.symbols, w.listed
    )
    assert data_block(archive, gap, g, ["etf_sh_delta"]).is_empty()
    past = Window(w.calendar, w.dates, w.symbols, w.listed, policy="observed")
    assert data_block(archive, past, g, ["etf_sh_premium"]).is_empty()


def test_etf_missing_size_no_implicit_zeros(stocks):
    base, raw = stocks
    fund = "510001.SH"
    write(
        raw,
        "basket_sh",
        "2026_" + fund,
        [
            record(
                "basket_sh",
                trade_date=DAYS[1],
                ts_code=fund,
                con_code=S,
                qty=50,
                sub_flag="允许",
            )
        ],
    )
    write(
        raw,
        "pcf_size",
        DAYS[3],
        [record("pcf_size", trade_date=DAYS[3], ts_code=fund, total_share=14)],
    )
    w = Window(np.array(DAYS), np.array(DAYS[:3]), np.array([S]), np.ones((3, 1), bool))
    names = ["etf_sh_shares", "etf_sh_premium", "etf_sh_funds", "etf_sh_aum_max"]
    f = data_block(ad.open(base.data_root)._research, w, GROUPS["etf_market_sh"], names)
    assert f.is_empty()


def test_text_notices_use_actual_event_clock(stocks):
    base, raw = stocks
    for key in (
        "guidance_text",
        "flash_text",
        "analyst_text",
        "research_text",
        "pledge_parties",
        "trading_parties",
        "offering_use",
        "visit_parties",
        "hot_text",
        "limit_text",
        "pool_text",
    ):
        assert GROUPS[key].process == "event" and GROUPS[key].lag == 1
    write(
        raw,
        "flash_text",
        "20251231",
        [
            record(
                "flash_text",
                ts_code=S,
                ann_date=DAYS[0],
                end_date="20251231",
                perf_summary="确认减值损失",
            )
        ],
    )
    write(
        raw,
        "guidance_text",
        "20260331",
        [
            record(
                "guidance_text",
                ts_code=S,
                ann_date=DAYS[1],
                first_ann_date=DAYS[0],
                end_date="20260331",
                change_reason="订单增长",
            )
        ],
    )
    row = record(
        "analyst_text",
        ts_code=S,
        report_date=DAYS[0],
        create_time="2026-01-06 13:05:00",
        author_name="甲,乙",
        report_title="首次覆盖",
        org_name="机构",
    )
    write(raw, "analyst_text", "202601", [row, row])
    w = Window(np.array(DAYS), np.array(DAYS), np.array([S]), np.ones((4, 1), bool))
    archive = ad.open(base.data_root)._research
    for key, field, expected in (
        ("flash_text", "flash_impairment", DAYS[1]),
        ("guidance_text", "guidance_reason_order", DAYS[2]),
        ("analyst_text", "analyst_titles", DAYS[3]),
    ):
        g = GROUPS[key]
        f = data_block(archive, w, g, list(g.items))
        assert f["trade_date"].to_list() == [expected]
        assert f[field].item() == 1.0
        if key == "analyst_text":
            assert f["analyst_authors"].item() == 2.0


def test_basket_weekend_requery_and_no_wrong_day_fallback():
    calls = []
    dates = ["20250808", "20250811"]

    async def fetch(name, params, **kwargs):
        a, b = params["start_date"], params["end_date"]
        calls.append((a, b))
        returned = [a] if a == b else [a, "20250809", "20250810", b]
        return FetchResult(pl.DataFrame({"trade_date": returned}), SEEN, 1)

    r = asyncio.run(
        _bounded_year(
            SimpleNamespace(fetch=fetch), "basket_sh", {"ts_code": "515590.SH"}, dates
        )
    )
    assert r.table["trade_date"].to_list() == dates
    assert r.calls == 3 and calls == [
        (dates[0], dates[1]),
        (dates[0], dates[0]),
        (dates[1], dates[1]),
    ]
    with pytest.raises(ValueError, match="日期超出"):
        asyncio.run(
            _bounded_year(
                SimpleNamespace(fetch=fetch),
                "basket_sh",
                {"ts_code": "515590.SH"},
                ["20250814", "20250815"],
            )
        )
    with pytest.raises(ValueError, match="日期超出"):
        asyncio.run(
            _bounded_year(
                SimpleNamespace(fetch=fetch), "factor_value", {"ts_code": S}, dates
            )
        )


def test_kpl_reason_and_flow_leader_only_on_next_day(stocks):
    main, raw = stocks
    for i, d in enumerate(DAYS[:3]):
        write(
            raw,
            "bak_profile",
            d,
            [
                record("bak_profile", trade_date=d, ts_code=S, name="甲"),
                record(
                    "bak_profile",
                    trade_date=d,
                    ts_code=OTHER,
                    name="乙" if i != 2 else "甲",
                ),
            ],
        )
        a = record(
            "dc_flow_lead",
            trade_date=d,
            ts_code="A.DC",
            buy_sm_amount_stock="甲",
            content_type="行业",
            net_amount=1e8,
            net_amount_rate=3,
            rank=1,
        )
        b = a | {
            "ts_code": "B.DC",
            "buy_sm_amount_stock": "乙",
            "content_type": "概念",
            "net_amount_rate": 99,
        }
        write(raw, "dc_flow_lead", d, [a] if not i else [a, b])
    a = record(
        "kpl_reasons", trade_date=DAYS[0], ts_code="A.KP", con_code=S, desc="订单"
    )
    write(raw, "kpl_reasons", DAYS[0], [a, a, a | {"ts_code": "B.KP", "desc": None}])
    write(raw, "kpl_reasons", DAYS[1], [a | {"trade_date": DAYS[1], "desc": None}])
    d = ad.open(main.data_root)
    q = d.panel(
        [*GROUPS["kpl_reasons"].items, *GROUPS["dc_flow_lead"].items], symbols=[S]
    )
    for k, v in {
        "kpl_reason_count": [np.nan, 1, 0, np.nan],
        "kpl_reason_share": [np.nan, 0.5, 0, np.nan],
        "kpl_reason_order": [np.nan, 1, np.nan, np.nan],
        "kpl_reason_policy": [np.nan, 0, np.nan, np.nan],
        "kpl_reason_longest": [np.nan, 2, np.nan, np.nan],
        "kpl_reason_length": [np.nan, 2, np.nan, np.nan],
        "dc_lead_boards": [np.nan, 1, 1, np.nan],
        "dc_lead_ratio_mean": [np.nan, 0.03, 0.03, np.nan],
        "dc_lead_concept": [np.nan, np.nan, 0, np.nan],
        "dc_lead_area": [np.nan, np.nan, np.nan, np.nan],
    }.items():
        np.testing.assert_allclose(q[k][:, 0], v, err_msg=k)
    np.testing.assert_array_equal(
        d.panel(["dc_lead_concept"], symbols=[S])["dc_lead_concept"],
        q["dc_lead_concept"],
    )


def test_ownership_not_a_historical_field(stocks):
    main, raw = stocks

    def data(symbol, owner, hs):
        return record(
            "stock_ownership",
            ts_code=symbol,
            act_ent_type=owner,
            is_hs=hs,
            list_status="L",
        )

    write(
        raw,
        "stock_ownership",
        "all",
        [data(S, "中央国企", "S"), data(OTHER, "无", "N")],
    )
    ds = ad.open(main.data_root)
    tab = ds.context_table("ownership")
    assert tab.filter(pl.col("ts_code") == S)["connect"].item() == 1.0
    assert tab.filter(pl.col("ts_code") == S)["state_owned"].item() == 1.0
    assert tab.filter(pl.col("ts_code") == OTHER)["state_owned"].item() is None
    assert "state_owned" not in ad.research_fields()
    assert "first_seen" in tab.columns and "trade_date" not in tab.columns
    with pytest.raises(ValueError, match="与请求不符"):
        validate(
            "stock_ownership",
            "all",
            pl.DataFrame([data(S, "自然人", "H") | {"list_status": "D"}]),
        )


def test_pcf_announced_in_january_uses_december_when_visible(stocks):
    from ashare.data.field_stage import Batch

    main, raw = stocks
    fund = "510001.SH"
    source = "etf_bs_sh_detail"
    base = record(
        "basket_sh",
        trade_date=DAYS[0],
        ts_code=fund,
        con_code=S,
        qty=200,
        sub_flag="允许",
    )
    write(raw, "basket_sh", "2026_" + fund, [base, base | {"trade_date": DAYS[1]}])

    def add_meta(date, announcement, nav):
        write(
            raw,
            source,
            date,
            [
                record(
                    source,
                    ts_code=fund,
                    trade_date=date,
                    ann_date=announcement,
                    nav=nav,
                    creation_redemption_unit=10000,
                )
            ],
        )

    add_meta("20251231", DAYS[0], 1.23)
    add_meta(DAYS[0], DAYS[1], 4.5)
    add_meta("20251101", DAYS[0], 77)
    write(
        raw,
        "pcf_flags_sh",
        "20251231",
        [
            record(
                "pcf_flags_sh",
                ts_code=fund,
                trade_date="20251231",
                ann_date=DAYS[0],
                creation_redemption="不允许申购/赎回",
            )
        ],
    )
    write(
        raw,
        "pcf_size",
        DAYS[0],
        [record("pcf_size", ts_code=fund, trade_date=DAYS[0], total_share=4)],
    )
    ds = ad.open(main.data_root)
    x = ds.panel(
        [
            "basket_sh_nav",
            "basket_sh_can_create",
            "basket_sh_can_redeem",
            "basket_sh_nav_delay",
            "etf_sh_exposure",
        ],
        symbols=[S],
    )
    np.testing.assert_array_equal(x["basket_sh_nav"][:, 0], [1.23, 4.5, np.nan, np.nan])
    np.testing.assert_array_equal(
        x["basket_sh_nav_delay"][:, 0], [2, 3, np.nan, np.nan]
    )
    assert x["basket_sh_can_create"][0, 0] == 0 and x["basket_sh_can_redeem"][0, 0] == 0
    assert x["etf_sh_exposure"][1, 0] == 800
    assert (
        ds.panel(["etf_sh_exposure"], start=DAYS[1], end=DAYS[1], symbols=[S])[
            "etf_sh_exposure"
        ].item()
        == 800
    )
    batch = Batch("basket_sh_2026", (), (source,), ("2026",), "basket_sh", "2026")
    assert batch.relevant(source, "20251231")
    assert not batch.relevant("basket_sh", "2025_" + fund)


@pytest.mark.parametrize(
    "reason,expected",
    [
        ("连续三个交易日内涨跌幅偏离值累计达20%", (None, None, 0, 3, 0.2)),
        (
            "最近3个有成交的交易日以内收盘价涨跌幅偏离值累计达到±40%",
            (None, None, 0, 3, 0.4),
        ),
        ("连续2个交易日内涨跌幅偏离值累计达-50.74%", (0, 1, 1, 2, 0.5074)),
        ("连续10个交易日内涨跌幅偏离值累计达＋20％", (1, 0, 1, 10, 0.2)),
        ("连续3个交易日内涨幅偏离值累计达30%", (1, 0, 1, 3, 0.3)),
        ("连续10个交易日内4次出现同负向异常波动", (0, 1, 1, 10, None)),
        ("3次出现同正向异常波动", (1, 0, 1, None, None)),
        ("向上或向下", (None, None, 0, None, None)),
        ("换手率与前五个交易日均值之比", (None, None, 0, None, None)),
        (None, (None, None, None, None, None)),
    ],
)
def test_shock_direction_requires_explicit_sign(reason, expected):
    from ashare.data.equity_events import _event_calc
    from ashare.data.equity_ops import scaled

    group = GROUPS["stk_shock"]
    src = pl.DataFrame({"reason": [reason]}, schema={"reason": pl.String})
    fields = [
        group.items["stk_shock_" + k]
        for k in ("up", "down", "directed", "lookback_days", "deviation_ref")
    ]
    got = src.select(scaled(_event_calc(spec), spec) for spec in fields).row(0)
    for actual, wanted in zip(got, expected, strict=True):
        if wanted is None:
            assert actual is None
        else:
            assert actual == pytest.approx(wanted)


def test_st_conversions_are_distinct_from_lifting_a_warning():
    from ashare.data.equity_events import _event_calc

    tests = [
        "ST",
        "*ST",
        "撤销ST",
        "从ST变为*ST",
        "撤消*ST并实行ST",
        "撤销*ST并实行ST",
        "撤销叠加*ST",
        "未识别",
        None,
    ]
    df = pl.DataFrame({"i": list(range(len(tests))), "st_type": tests})
    items = GROUPS["st"].items
    specs = [s for s in items.values() if s.op.startswith("transition_")]
    assert len(specs) == 14
    got = (
        df.group_by("i")
        .agg(_event_calc(s).alias(s.name) for s in specs)
        .sort("i")
        .drop("i")
    )
    assert got["st_notice_to_special"].to_list() == [
        False,
        False,
        False,
        False,
        True,
        True,
        False,
        None,
        None,
    ]
    assert got["st_notice_remove_special"].to_list() == [
        False,
        False,
        True,
        False,
        False,
        False,
        False,
        None,
        None,
    ]
    for i, row in enumerate(got.rows()):
        if i >= 7:
            assert all(x is None for x in row)
        else:
            assert sum(row) == 1
    assert got["st_notice_unstack_star"][6]


def test_lhb_mixed_windows_and_seat_concentration():
    from ashare.data.equity_ops import daily_values, seats

    day = pl.DataFrame(
        {
            "trade_date": DAYS[0],
            "ts_code": S,
            "reason": [
                "有价格涨跌幅限制的日换手率达到要求",
                "连续3个交易日内跌幅偏离值累计达到20%",
                None,
            ],
            "net_amount": [10, -30, 1000],
        }
    )
    g = GROUPS["top_list"]
    spec = [
        g.items["lhb_" + k]
        for k in (
            "reason_up",
            "reason_down",
            "reason_turnover",
            "cumulative_net",
            "other_net",
        )
    ]
    assert daily_values(day, spec).select(s.name for s in spec).row(0) == (
        0,
        1,
        1,
        -30,
        10,
    )
    # 同一席位的买榜和卖榜完全重复，集中度只能计一次。
    seat = pl.DataFrame(
        {
            "trade_date": DAYS[0],
            "ts_code": S,
            "reason": ["连续3日", "连续3日", "连续3日", "日换手率"],
            "side": ["0", "1", "0", "1"],
            "exalter": ["机构专用", "机构专用", "深股通专用", "其他"],
            "buy": [60, 60, 40, 100],
            "sell": [25, 25, 75, 0],
            "net_buy": [35, 35, -35, 100],
            "buy_rate": [1, 1, 2, 3],
            "sell_rate": [1, 1, 3, 0],
        }
    )
    got = seats(seat, list(GROUPS["top_inst"].items.values())).row(0, named=True)
    assert got["seat_buy_hhi"] == pytest.approx((0.52 + 1) / 2)
    assert got["seat_buy_top_share"] == pytest.approx(0.8)
    assert got["seat_sell_hhi"] == pytest.approx(0.625)
    assert got["seat_cumulative_share"] == 0.5
    assert got["seat_connect_buy"] == 40
    assert got["seat_residual_net"] == 100
    assert got["seat_positive"] == 1
    assert got["seat_negative"] == 0.5


def test_segment_summary_parent_and_adjustment_not_double_counted(stocks):
    base, raw = stocks
    period = "20251231"
    statement(raw, "income_wide", period, DAYS[0], 100.0, actual=DAYS[1])
    k = "business_d"

    def row(item, sales, profit=None, cost=None, currency="CNY"):
        return record(
            k,
            ts_code=S,
            end_date=period,
            bz_code="D",
            curr_type=currency,
            bz_item=item,
            bz_sales=sales,
            bz_profit=profit,
            bz_cost=cost,
        )

    rows = [
        row("地区", 100, 18, 82),
        row("境内", 50, 20, 30),
        row("境内", 50, 20, 30),
        row("境内：东部", 38, 17),
        row("境内: 西部：一组", 12, 3),
        row("外销", 40, -2, 42, "人民币"),
        row("外销：欧洲", 31),
        row("其他：新区域", 15),
        row("减：内部抵销数", -3),
        row("合计特别调整", -2),
        row("国外", 55, 8, 47, "USD"),
    ]
    write(raw, k, period, rows)
    names = list(GROUPS[k].items)
    ds = ad.open(base.data_root)
    panel = ds.panel(names, symbols=[S])

    def check(name, number):
        np.testing.assert_allclose(
            panel["segment_d_" + name][:, 0],
            [np.nan, np.nan, number, np.nan],
            rtol=1e-14,
        )

    for name, value in {
        "items": 3,
        "nested_items": 3,
        "adjustment_items": 2,
        "header_sales": 100,
        "detail_sales": 105,
        "adjustment_sales": -5,
        "sales": 100,
        "largest_sales": 50,
        "sales_gap": 0,
        "reconciled": 1,
        "largest_ratio": 50 / 105,
        "second_ratio": 40 / 105,
        "top3_ratio": 1,
        "hhi": (50**2 + 40**2 + 15**2) / 105**2,
        "profit_hhi": 1,
        "loss_items": 1,
        "loss_amount": -2,
        "loss_exposure": 40 / 90,
        "margin": 18 / 90,
        "margin_coverage": 90 / 105,
        "domestic_sales": 50,
        "domestic_profit": 20,
        "domestic_cost": 30,
        "overseas_sales": 40,
        "overseas_ratio": 40 / 105,
        "overseas_margin": -2 / 40,
    }.items():
        check(name, value)
    assert np.isnan(panel["segment_d_adjustment_profit"]).all()
    assert (
        ds.panel(["segment_d_sales"], start=DAYS[2], end=DAYS[2], symbols=[S])[
            "segment_d_sales"
        ].item()
        == 100
    )


@pytest.mark.parametrize("sales,expected", [(95, 1), (105, 1), (106, 0), (None, None)])
def test_segment_missing_values_and_checks_do_not_impute_headers(
    stocks, sales, expected
):
    base, raw = stocks
    date = "20251231"
    statement(raw, "income_wide", date, DAYS[0], 100.0)
    k = "business_d"
    write(
        raw,
        k,
        date,
        [
            record(
                k,
                ts_code=S,
                end_date=date,
                curr_type="CNY",
                bz_code="D",
                bz_item=item,
                bz_sales=x,
            )
            for item, x in [("地区", 100), ("其他地区", sales)]
        ],
    )
    panel = ad.open(base.data_root).panel(list(GROUPS[k].items), symbols=[S])
    for name in (
        "loss_items",
        "loss_amount",
        "loss_exposure",
        "second_ratio",
        "overseas_sales",
        "overseas_ratio",
        "margin",
        "adjustment_sales",
    ):
        assert np.isnan(panel["segment_d_" + name]).all(), name
    assert panel["segment_d_items"][1, 0] == 1
    assert panel["segment_d_header_sales"][1, 0] == 100
    if expected is None:
        assert np.isnan(panel["segment_d_reconciled"]).all()
        assert np.isnan(panel["segment_d_sales"]).all()
    else:
        assert panel["segment_d_reconciled"][1, 0] == expected
        assert panel["segment_d_sales"][1, 0] == sales
        assert panel["segment_d_margin_coverage"][1, 0] == 0


def test_segment_channel_requires_explicit_label_and_category(stocks):
    base, raw = stocks
    date = "20251231"
    statement(raw, "income_wide", date, DAYS[0], 100.0)
    k = "business_s"
    rows = [
        record(
            k,
            ts_code=S,
            end_date=date,
            curr_type="CNY",
            bz_code="S",
            bz_item=item,
            bz_sales=x,
        )
        for item, x in [("直销模式", 60), ("经销商", 25), ("其他销售", 15)]
    ]
    write(raw, k, date, rows)
    panel = ad.open(base.data_root).panel(list(GROUPS[k].items), symbols=[S])
    assert panel["segment_s_direct_ratio"][1, 0] == 0.60
    assert panel["segment_s_dealer_ratio"][1, 0] == 0.25
    assert panel["segment_s_reconciled"][1, 0] == 1
    with pytest.raises(ValueError, match="business_d/20251231.*与请求不符"):
        write(raw, "business_d", date, rows)


def test_counts_and_turn_are_distinct_and_signs_checked():
    from ashare.data.equity_ops import daily_values

    frame = pl.DataFrame(
        {
            "trade_date": ["20260102"] * 8,
            "ts_code": list("ABCDEFGH"),
            "up_count": [8.0, 9.0, 10.0, 0.0, 9.0, 0.0, -1.0, 1.5],
            "down_count": [0.0, 0.0, 0.0, 9.0, 1.0, 11.0, 0.0, 0.0],
            "nine_up_turn": [None, "+9", "+9", None, None, None, None, None],
            "nine_down_turn": [None, None, None, "-9", None, None, None, None],
        }
    )
    f = daily_values(frame, list(GROUPS["stk_nineturn"].items.values()))
    assert f["nine_direction"].to_list() == [
        8.0,
        9.0,
        10.0,
        -9.0,
        None,
        -11.0,
        None,
        None,
    ]
    assert f["nine_first_turn"].to_list() == [
        0.0,
        1.0,
        0.0,
        -1.0,
        None,
        0.0,
        None,
        None,
    ]
    assert f["nine_regime"].to_list() == [0.0, 1.0, 1.0, -1.0, None, -1.0, None, None]
    assert f["nine_signed_trigger"].to_list() == [
        None,
        9.0,
        9.0,
        -9.0,
        None,
        None,
        None,
        None,
    ]
    assert f["nine_matched"].to_list() == [1.0, 1.0, 1.0, 1.0, None, 0.0, None, None]
    assert f["nine_up_signal"].to_list() == [
        None,
        9.0,
        9.0,
        None,
        None,
        None,
        None,
        None,
    ]


def test_board_tags_are_not_trading_status_and_total_cap_is_yuan():
    from ashare.data.equity_ops import daily_values

    k = "ths_streak"
    cols = [
        "span",
        "height",
        "streak",
        "broken_run",
        "one_price",
        "rotating",
        "main",
        "total_cap",
        "sealed_matched",
    ]
    names = [k + "_" + c for c in cols]
    f = pl.DataFrame(
        {
            "trade_date": ["20260102"] * 6,
            "ts_code": list("ABCDEF"),
            "tag": ["首板", "2天2板", "5天3板", "2天4板", "3连板", None],
            "status": ["换手板", "一字板", "T字板", None, None, None],
            "market_type": ["HS", "GEM", "STAR", "OTHER", None, None],
            "price": [10.0] * 6,
            "limit_order": [12, 20, 2, 1, 1, 0],
            "limit_amount": [120, 199, 23, 20, 10, 0],
            "sum_float": [2500000000.0] * 6,
        }
    )
    got = daily_values(f, [GROUPS[k].items[n] for n in names]).sort("ts_code")
    assert got[names[0]].to_list() == [1, 2, 5, None, 3, None]
    assert got[names[1]].to_list() == [1, 2, 3, None, 3, None]
    assert got[names[2]].to_list() == [1, 2, None, None, 3, None]
    assert got[names[3]].to_list() == [0, 0, 1, None, 0, None]
    assert got[names[4]].to_list() == [0, 1, 0, None, None, None]
    assert got[names[5]].to_list() == [1, 0, 0, None, None, None]
    assert got[names[6]].to_list() == [1, 0, 0, None, None, None]
    assert got[names[7]].to_list() == [2500000000.0] * 6
    assert got[names[8]].to_list() == [1, 1, 0, 0, 1, None]


def test_board_topics_use_real_category_and_keep_missing(stocks):
    from ashare.data.equity_events import _concept_array

    assert _concept_array("['芯片', '机器人']") == ("机器人、芯片", True)
    assert _concept_array(r"[\'芯片\', \'机器人\']") == ("机器人、芯片", True)
    assert _concept_array("['芯片', 1]") == (None, False)
    assert _concept_array("not-a-list") == (None, False)
    base, raw = stocks
    for k, tag in [("pool_break_text", "炸板"), ("pool_down_text", "跌停")]:
        rows = [
            record(k, ts_code=S, trade_date=d, tag=tag, theme=theme)
            for d, theme in [
                (DAYS[0], "机器人、芯片、机器人"),
                (DAYS[1], "无"),
                (DAYS[2], "光伏"),
            ]
        ]
        with pytest.raises(ValueError, match="与请求不符"):
            validate(k, "202601", pl.DataFrame([{**rows[0], "tag": "涨停"}]))
        write(raw, k, "202601", rows)
    k = "limit_text"
    write(
        raw,
        k,
        "202601",
        [
            record(
                k, ts_code=S, trade_date=DAYS[1], lu_desc="芯片+AI+芯片", tag="3天2板"
            )
        ],
    )
    k = "hot_history_text"
    for d, items in [
        (
            DAYS[0],
            [
                ("09:35:00", '["芯片", "人工智能"]'),
                ("10:35:00", '"[""芯片"", ""机器人""]"'),
                ("2026-01-06 10:35:00", '["光伏"]'),
            ],
        ),
        (DAYS[1], [("09:35:00", "[bad]")]),
        (DAYS[2], [("09:35:00", None)]),
    ]:
        write(
            raw,
            k,
            d,
            [
                record(k, ts_code=S, trade_date=d, rank_time=t, concept=v)
                for t, v in items
            ],
        )
    ds = ad.open(base.data_root)
    names = [
        "kpl_break_theme_count",
        "kpl_down_theme_chip",
        "kpl_down_theme_earnings",
        "ths_limit_theme_count",
        "ths_limit_theme_ai",
        "hot_history_concept_valid",
        "hot_history_concept_energy",
        "hot_history_concept_count",
        "hot_history_concept_robot",
    ]
    p = ds.panel(names, symbols=[S])
    for name, values in zip(
        names,
        [
            [np.nan, 2, np.nan, 1],
            [np.nan, 1, np.nan, 0],
            [np.nan, 0, np.nan, 0],
            [np.nan, np.nan, 2, np.nan],
            [np.nan, np.nan, 1, np.nan],
            [np.nan, 1, 0, np.nan],
            [np.nan, 0, np.nan, np.nan],
            [np.nan, 3, np.nan, np.nan],
            [np.nan, 1, np.nan, np.nan],
        ],
        strict=True,
    ):
        np.testing.assert_array_equal(p[name][:, 0], values, err_msg=name)
    assert (
        ds.panel([names[-1]], start=DAYS[1], end=DAYS[1], symbols=[S])[names[-1]].item()
        == 1
    )


def test_sector_classes_units_and_homonyms_are_projection_invariant(stocks):
    main, raw = stocks
    day = DAYS[0]
    for prefix in ["tdx", "dc"]:

        def save(kind, values, prefix=prefix):
            key = prefix + "_" + kind
            write(
                raw,
                key,
                day,
                [
                    record(key, ts_code="B" + str(i), trade_date=day, **kw)
                    for i, kw in enumerate(values)
                ],
            )

        save("member", [{"con_code": S}] * 4)
        save(
            "index",
            [
                dict(
                    idx_type="行业板块",
                    total_share=1.0,
                    float_share=2.0,
                    float_mv=3.0,
                    up_num=1,
                    down_num=3,
                ),
                dict(
                    idx_type="概念板块",
                    total_share=2.0,
                    float_share=3.0,
                    float_mv=4.0,
                    up_num=4,
                    down_num=6,
                ),
                dict(
                    idx_type="概念板块",
                    total_share=3.0,
                    float_share=4.0,
                    float_mv=5.0,
                    up_num=3,
                    down_num=1,
                ),
            ],
        )
        save(
            "daily",
            [
                dict(
                    category="概念板块",
                    total_share=5.0,
                    float_share=2.0,
                    float_mv=None,
                    pct_change=4,
                    vol=10,
                    close=100,
                    up_num=2,
                    down_num=2,
                    bm_net=50,
                    bm_buy_net=40,
                ),
                dict(
                    category="概念板块",
                    total_share=6.0,
                    float_share=3.0,
                    float_mv=None,
                    pct_change=-2,
                    vol=30,
                    close=99,
                    up_num=3,
                    down_num=2,
                    bm_net=-20,
                    bm_buy_net=5,
                ),
                dict(
                    category="概念板块",
                    total_share=7.0,
                    float_share=4.0,
                    float_mv=None,
                    pct_change=3,
                    vol=20,
                    close=101,
                    up_num=4,
                    down_num=1,
                    bm_net=10,
                    bm_buy_net=6,
                ),
                dict(category="概念板块", pct_change=0),
            ],
        )
    write(
        raw,
        "moneyflow_ind_dc",
        day,
        [record("moneyflow_ind_dc", ts_code="B0", trade_date=day, net_amount=120000)],
    )
    archive = ad.open(main.data_root)._research
    w = Window(np.array(DAYS), np.array(DAYS), np.array([S]), np.ones((4, 1), bool))
    for prefix in ["tdx", "dc"]:
        g = GROUPS[prefix + "_themes"]
        stem = prefix + "_sector_"
        out = data_block(archive, w, g, list(g.items))
        expected = dict(
            price_coverage=0.75,
            classification_coverage=0.75,
            classified=3,
            vol=2000,
            concept_return=0.005,
            concept_strongest=0.03,
            concept_weakest=-0.02,
            concept_return_count=2,
            concept_positive=0.5,
            concept_breadth=0.7 if prefix == "tdx" else 0.575,
            area_positive=np.nan,
            area_return_count=0,
        )
        if prefix == "tdx":
            expected.update(
                total_share=6e8,
                ref_total_share=2e8,
                ref_float_mv=4e8,
                float_mv=np.nan,
                total_share_pairs=3,
                total_share_matched=0,
                float_mv_pairs=0,
                float_mv_matched=np.nan,
                float_share_matched=1,
                concept_net_amount=-50000,
                bm_buy_net=170000,
                flow_count=3,
            )
        else:
            expected.update(
                class_pairs=3,
                class_only_daily=1,
                class_matched=0,
                flow_count=1,
                industry_net_amount=120000,
                concept_net_amount=np.nan,
            )
        for suffix, v in expected.items():
            name = stem + suffix
            if np.isnan(v):
                assert out[name][0] is None, name
            else:
                np.testing.assert_allclose(out[name][0], v, err_msg=name)
            one = data_block(archive, w, g, [name])
            # 单列全空时稀疏投影不应保存空行，恢复同一股票日后逐格比对。
            assert one.height == int(not np.isnan(v)), name
            aligned = out.select("ts_code", "trade_date").join(
                one, on=["ts_code", "trade_date"], how="left", validate="1:1"
            )
            assert aligned[name].equals(out[name]), name
