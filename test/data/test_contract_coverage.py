"""合约的上市窗口、交易日覆盖和已知例外匹配。"""

import polars as pl

from ashare.data.futures_verify import Register, check_contract_coverage


def test_calendar_is_not_scanned_once_per_contract():
    scans = []

    class Calendar(list):
        def __iter__(self):
            scans.append(len(self))
            return super().__iter__()

    days = Calendar(f"{i:08d}" for i in range(1024))
    contracts = pl.DataFrame(
        {
            "ts_code": [f"AG{i:04d}.SHF" for i in range(80)],
            "exchange": ["SHFE"] * 80,
            "list_date": days[10:90],
            "delist_date": days[11:91],
        }
    )
    daily = pl.DataFrame(schema={"ts_code": pl.String, "trade_date": pl.String})
    report = check_contract_coverage(
        contracts, daily, {"SHFE": days}, days[-1], Register({})
    )
    assert report["checked"] == report["failed"] == 80
    assert report["details"]["gaps"]["categories"] == {"整段没有日线": 80}
    assert len(report["details"]["gaps"]["unexplained"]) == 50
    assert sum(scans) <= len(days)


def test_all_gap_classes_boundaries_order_duplicates_unknown_and_exceptions():
    names = [f"AU{i:04d}.SHF" for i in range(9)]
    a, b, c, d, e, f, g, h, unknown = names
    contracts = pl.DataFrame(
        {
            "ts_code": [d, a, b, c, e, f, g, h, d],
            "exchange": ["SHFE"] * 7 + ["absent", "SHFE"],
            "list_date": ["02"] * 5 + ["08", None, "01", "02"],
            "delist_date": [None, "05", "05", "05", "06", "06", "05", "05", "05"],
        }
    )
    rows = (
        [(a, "03"), (a, "04"), (a, "05"), (a, "05")]
        + [(b, "02"), (b, "03")]
        + [(c, "02"), (c, "05"), (c, "01"), (c, "06"), (c, "06")]
        + [(e, "02"), (e, "03"), (e, "04"), (e, "05")]
        + [(unknown, "03"), ("AU.SHF", "01")]
    )
    daily = pl.DataFrame(rows, schema=["ts_code", "trade_date"], orient="row")
    calendar = {"SHFE": ["06", "01", "03", "05", "04", "03", "02"]}

    def check(register):
        return check_contract_coverage(contracts, daily, calendar, "05", register)

    report = check(Register({}))
    assert (report["verdict"], report["checked"], report["failed"]) == ("fail", 7, 7)
    details = report["details"]
    assert details["outside_listing"]["unexplained"] == [
        {"symbol": c, "count": 2, "first": "01"}
    ]
    assert details["without_contract"]["unexplained"] == [{"symbol": unknown}]
    gaps = details["gaps"]["unexplained"]
    assert [
        (r["symbol"], r["missing"], r["first_missing"], r["kind"]) for r in gaps
    ] == [
        (d, 4, "02", "整段没有日线"),
        (a, 1, "02", "上市后最初几天没有日线"),
        (b, 2, "04", "最后交易日前若干天没有日线"),
        (c, 2, "03", "中间缺日"),
        (d, 4, "02", "整段没有日线"),
    ]
    entries = [
        dict(check="coverage_gap", symbol=r["symbol"], missing=r["missing"])
        for r in gaps[:-1]
    ] + [
        dict(check="outside_listing", symbol=c, count=2),
        dict(check="code_without_contract", symbol=unknown),
        dict(check="coverage_gap", symbol=b, missing=1),
    ]
    register = Register({"entries": entries})
    explained = check(register)
    assert (explained["verdict"], explained["failed"], explained["explained"]) == (
        "explained",
        0,
        7,
    )
    assert register.used == set(range(6))
