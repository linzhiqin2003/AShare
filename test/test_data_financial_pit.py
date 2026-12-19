"""财务时点的因果、历史版本合并、分区发布和会计恒等式。只用合成数据。"""

import asyncio
from datetime import UTC, datetime

import polars as pl
import pytest

from ashare.data.pit import ITEMS, FinancialDB, build, release, supplement
from ashare.data.sources.base import FetchResult

NOW = "2024-09-01T16:01:00+00:00"


def event(n, p, d, x, **kw):
    row = dict(
        ts_code="ABC",
        end_date=p,
        ann_date=d,
        f_ann_date=d,
        comp_type="1",
        report_type="1",
        update_flag="1",
        _fetched_at=NOW,
    )
    row.update(dict.fromkeys(ITEMS[n], float(x)))
    if n == "balancesheet":
        row.update(total_assets=1000.0, total_liab=250.0)
    if n == "cashflow":
        row["n_cashflow_act"] = float(2 * x)
    return row | kw


def inputs():
    return {
        n: pl.DataFrame(
            [
                event(n, p, d, x)
                for p, d, x in [
                    ("20220630", "20220830", 10),
                    ("20221231", "20230330", 20),
                    ("20230630", "20230828", 15),
                    ("20231231", "20240331", 40),
                    ("20240331", "20240430", 12),
                    ("20240630", "20240825", 30),
                ]
            ]
        )
        for n in ITEMS
    }


def add(frames, n, *rows):
    frames[n] = pl.concat([frames[n], pl.DataFrame(rows)], how="vertical_relaxed")


def open_db(path, frames):
    build(path, frames=frames)
    return FinancialDB(path, clock="disclosed", verify=True)


def test_identity_and_queries(tmp_path):
    db = open_db(tmp_path, inputs())
    a = db.asof("20240825", "ABC").row(0, named=True)
    assert a["period"] == "20240630"
    assert a["n_income_q"] == 18 and a["n_income_ttm"] == 55
    assert a["profit_assets"] == 0.055 and a["cashflow_assets"] == 0.11
    assert a["accruals_assets"] == -0.055 and a["revenue_ttm_yoy"] == 1.2
    assert a["n_income_yoy"] == 1 and a["liabilities_assets"] == 0.25
    assert db.asof("20240429", "ABC")["n_income_ttm"].item() == 40
    assert db.asof("20240430", "ABC")["n_income_q"].item() == 12
    assert db.asof("20240825", "ABC", period="20231231")["n_income_ttm"].item() == 40
    assert db.asof("20240825", "ABC", period="20230630")["n_income_ttm"].item() is None
    assert db.asof("20230101", "unknown")["period"].item() is None
    assert db.asof("20100101").is_empty()
    assert db.trace("unknown", "20240825") == {}
    mixed = db.lookup(
        pl.DataFrame(
            {
                "symbol": ["ABC", "B", "ABC", "ABC"],
                "asof": ["20240825", "20241010", "20240430", "20240825"],
            }
        )
    )
    assert mixed["n_income_q"].to_list() == [18, None, 12, 18]
    with pytest.raises(ValueError):
        db.asof("20240230")
    with pytest.raises(ValueError):
        db.asof("20241130", period="20241031")
    with pytest.raises(ValueError):
        FinancialDB(tmp_path, clock="bad")


def test_old_restatement_affects_only_newer_decisions(tmp_path):
    f = inputs()
    add(f, "income", event("income", "20230630", "20240826", 19, f_ann_date="20240827"))
    d = open_db(tmp_path, f)
    assert d.asof("20240826", "ABC")["n_income_ttm"].item() == 55
    a = d.asof("20240827", "ABC").row(0, named=True)
    assert a["n_income_ttm"] == 51 and a["period"] == "20240630"
    before = d.trace("ABC", "20240826")["income"]
    assert before.filter(pl.col("period") == "20230630")["n_income"].to_list() == [15]
    after = d.trace("ABC", "20240827")["income"]
    assert after.filter(pl.col("period") == "20230630", pl.col("selected"))[
        "n_income"
    ].to_list() == [19]


def test_repeated_batch_and_utc_midnight(tmp_path):
    f = inputs()
    d = open_db(tmp_path, f)
    assert d.version == build(tmp_path, frames=f)
    db = FinancialDB(tmp_path)
    assert db.asof("20240901", "ABC")["period"].item() is None
    assert db.asof("20240902", "ABC")["n_income_ttm"].item() == 55
    add(
        f,
        "income",
        event(
            "income",
            "20240630",
            "20240825",
            31,
            _fetched_at="2024-09-07T01:00:00Z",
            revenue=30.0,
        ),
    )
    build(tmp_path, frames=f)
    new = FinancialDB(tmp_path)
    assert new.asof("20240906", "ABC")["n_income_ttm"].item() == 55
    row = new.asof("20240907", "ABC").row(0, named=True)
    assert row["income_conflict"] and row["n_income_ttm"] is None
    assert row["revenue_ttm"] == 55
    assert db.asof("20240907", "ABC")["n_income_ttm"].item() == 55
    assert new.trace("ABC", "20240906")["income"].height == 6
    assert FinancialDB(tmp_path, version=d.version, verify=True).version == d.version


def test_late_old_filing_and_versions(tmp_path):
    f = inputs()
    add(
        f,
        "income",
        event(
            "income",
            "20240630",
            "20240822",
            29,
            report_type="5",
            _fetched_at="2024-09-08T03:00:00Z",
        ),
    )
    for n in ("cashflow", "balancesheet"):
        add(f, n, event(n, "20240630", "20240822", 29, report_type="5"))
    d = open_db(tmp_path, f)
    assert d.asof("20240823", "ABC")["n_income_ytd"].item() == 29
    assert d.asof("20240825", "ABC")["n_income_ytd"].item() == 30
    assert FinancialDB(tmp_path).asof("20240909", "ABC")["n_income_ytd"].item() == 30
    assert (
        FinancialDB(tmp_path, kinds=["1"], clock="disclosed")
        .asof("20240823", "ABC")["period"]
        .item()
        == "20240331"
    )


def test_missing_dates_banks_and_nonpositive_denominator(tmp_path):
    f = inputs()
    add(f, "income", event("income", "20240930", "20241026", 1))
    add(f, "cashflow", event("cashflow", "20240930", "20241027", 1))
    add(
        f,
        "balancesheet",
        event("balancesheet", "20240930", "20241028", 1, total_assets=0.0),
        event("balancesheet", "20240930", "20241029", 1, comp_type="2"),
        event("balancesheet", "20241231", "20241022", 2),
    )
    d = open_db(tmp_path, f)
    assert d.manifest["statistics"]["balancesheet"]["invalid"] == 1
    assert d.asof("20241027", "ABC")["total_assets"].item() is None
    assert d.asof("20241028", "ABC")["profit_assets"].item() is None
    assert d.asof("20241029", "ABC")["n_income_ytd"].item() is None


def test_integrity_and_failed_publish(tmp_path):
    d = open_db(tmp_path, inputs())
    invalid = inputs()
    invalid["cashflow"] = invalid["cashflow"].drop("ts_code")
    with pytest.raises(ValueError, match="缺少字段"):
        build(tmp_path, frames=invalid)
    assert release(tmp_path)[0] == d.path
    with (d.path / "income.parquet").open("ab") as out:
        out.write(b"!")
    with pytest.raises(ValueError, match="档案校验失败"):
        release(tmp_path, verify=True)
    with pytest.raises(ValueError, match="版本号"):
        release(tmp_path, "../")


def test_fetch_checkpoint_and_tamper(tmp_path):
    class Source:
        calls = 0

        async def fetch(self, api, params, **kw):
            self.calls += 1
            n = api.removesuffix("_vip")
            f = pl.DataFrame(
                [event(n, params["period"], "20240821", 15, report_type="5")]
            )
            return FetchResult(f.drop("_fetched_at"), datetime.now(UTC).isoformat(), 1)

    s = Source()
    folder = tmp_path / "batch"
    for _ in range(2):
        asyncio.run(supplement(folder, ["20240630"], source=s))
    assert s.calls == 3
    build(tmp_path / "db", frames=inputs(), batches=[folder])
    assert (
        FinancialDB(tmp_path / "db", clock="disclosed")
        .asof("20240821", "ABC")["n_income_ytd"]
        .item()
        == 15
    )
    (folder / "income-5-20240630.parquet").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="损坏"):
        asyncio.run(supplement(folder, ["20240630"], source=s))
