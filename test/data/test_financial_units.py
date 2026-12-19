"""财报复核不能用另一版报表的补充科目解释原始披露。"""

import asyncio
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from bench.data.check_financial_units import compare, cost_check


def test_quantity_check_does_not_count_zero_zero_or_missing_as_evidence():
    actual = np.array([0.0, 2.0, 3.0, np.nan, -20.0, -8.0])
    target = np.array([0.0, 0.0, np.nan, 5.0, -20.0, -4.0])
    result = compare(actual, target, np.ones(6, dtype=bool))
    assert result == dict(
        comparable=2, median_ratio=1.5, within_5pct=0.5, within_1permil=0.5
    )
    with pytest.raises(ValueError, match="缺少非零"):
        compare(actual, target, np.arange(6) < 4)


def test_cost_check_only_uses_identical_announcements_and_unambiguous_amounts(tmp_path):
    columns = dict(
        total_cogs=133.0,
        oper_cost=100.0,
        sell_exp=5.0,
        admin_exp=10.0,
        rd_exp=3.0,
        fin_exp=2.0,
        biz_tax_surchg=5.0,
    )
    companies = ["same", "changed", "conflict", "other_day", "wrong_actual"]
    dates = np.repeat(
        [int(f"{year}1231") for year in range(2016, 2025)], len(companies)
    )
    size = len(dates)
    income = SimpleNamespace(
        **{k: np.full(size, v) for k, v in columns.items()},
        ann_date=(dates // 10000 * 10000 + 10331).astype("U8"),
        f_ann_date=(dates // 10000 * 10000 + 10330).astype("U8"),
        assets_impair_loss=np.where(dates < 20190101, 8.0, 3.0),
    )
    t = SimpleNamespace(
        codes=np.tile(companies, 9),
        periods=dates,
        i=income,
        sample=np.ones(size, dtype=bool),
    )

    versions = {}

    class Stub:
        async def fetch(self, api, params, *, fields, page_size, timeout):
            assert api == "income_vip" and params["report_type"] == "1"
            assert {"credit_impa_loss", "total_opcost"} <= set(fields.split(","))
            period = params["period"]
            row = dict(
                **columns,
                end_date=period,
                report_type="1",
                comp_type="1",
                ann_date=str(int(period[:4]) + 1) + "0331",
                f_ann_date=str(int(period[:4]) + 1) + "0330",
                total_opcost=125.0,
                credit_impa_loss=5.0,
                assets_impair_loss=3.0,
            )
            original = {**row, "ts_code": "same"}
            responses = [
                original,
                original,
                {**row, "ts_code": "changed", "oper_cost": 101.0},
                {
                    **row,
                    "ts_code": "wrong_actual",
                    "f_ann_date": str(int(period[:4]) + 1) + "0324",
                },
                {
                    **row,
                    "ts_code": "other_day",
                    "ann_date": str(int(period[:4]) + 1) + "0401",
                },
                {**row, "ts_code": "conflict"},
                {**row, "ts_code": "conflict", "total_opcost": 114.0},
            ]
            table = pl.DataFrame(responses)
            path = tmp_path / (period + ".parquet")
            table.write_parquet(path)
            versions[period] = [
                SimpleNamespace(path=path, rows=len(table)),
                SimpleNamespace(path=tmp_path / "later-revision.parquet", rows=1),
            ]
            return SimpleNamespace(table=table, calls=1)

    result = asyncio.run(cost_check(t, Stub()))
    assert result["calls"] == result["periods"] == 24
    assert result["overall"]["comparable"] == 21
    assert result["overall"]["within_1permil"] == 1
    assert result["gap_vs_impairment"]["median_ratio"] == 1
    for year in range(2019, 2025):
        row = result["years"][str(year)]
        assert row["local"] == 5 and row["matched"] == row["comparable"] == 1
        assert row["median_ratio"] == 1
        assert row["gap_vs_negative_impairment"]["median_ratio"] == -1
        assert result["quarters"][f"{year}1231"]["comparable"] == 1
    np.testing.assert_array_equal(income.biz_tax_surchg, np.full(size, 5.0))
    local = SimpleNamespace(
        versions=lambda key: versions if key == "income_wide" else {}
    )
    assert asyncio.run(cost_check(t, archive=local)) == dict(
        result, source="income_wide", calls=0
    )
    with pytest.raises(ValueError, match="只接受一种"):
        asyncio.run(cost_check(t, Stub(), archive=local))
    del versions["20220331"]
    with pytest.raises(ValueError, match="缺少利润表宽表首版 20220331"):
        asyncio.run(cost_check(t, archive=local))
