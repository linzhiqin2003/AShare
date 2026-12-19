"""使用合成行情检验财报、资金流在统一 CLI 中的发现与版本管理。"""

import json

import numpy as np
import polars as pl
import pytest

import ashare.data as ad
from ashare.data.research_sync import research_root
from ashare.data.sources import FetchResult
from ashare.data.store import Store
from test.fixtures.synthetic_datadir import copy_datadir


def test_static_catalog_and_warnings_never_open_a_store(cli, monkeypatch):
    monkeypatch.setattr(ad, "open", lambda: pytest.fail("字段目录不应扫描清单"))
    plain = cli("data", "fields")[1]["data"]["items"]
    with_extra = cli("data", "fields", "--include-research")[1]["data"]["items"]
    assert {i["name"] for i in with_extra} - {i["name"] for i in plain} == set(
        ad.research_fields()
    )
    item = cli("data", "field", "fin_revenue_q")[1]["data"]
    assert item["available"] is None and item["mode"] == "quarter"
    assert item["table"] == "income" and item["company_type"] == "1"
    hits = cli("data", "search", "大单")[1]["data"]["fields"]
    assert "mf_net_main_amount" in {i["name"] for i in hits}
    raw = cli("alpha", "check", "mf_net_main_amount / amount")[1]["data"]
    assert any("mf_reconciled" in w for w in raw["warnings"])
    masked = cli(
        "alpha", "check", "rank(keep_where(mf_reconciled, mf_net_main_amount / amount))"
    )[1]["data"]
    assert len(masked["warnings"]) == 1 and "disclosed" in masked["warnings"][0]
    assert cli("alpha", "check", "rank(turnover)")[1]["data"]["warnings"] == []


def test_field_filters_require_a_matching_release(cli):
    names = cli("data", "fields", "--names-only")[1]["data"]["items"]
    assert names == list(ad.field_specs())
    assert cli("data", "fields", "--min-recent", "-0.01")[0] == 1
    assert cli("data", "fields", "--min-train", "1.1")[0] == 1
    assert (
        cli("data", "fields", "--require-flag", "全空", "--exclude-flag", "全空")[0]
        == 1
    )
    assert cli("data", "fields", "--min-recent-cs-days", "253")[0] == 1
    assert cli("data", "fields", "--summary", "--names-only")[0] == 1
    for args in (
        ("--summary",),
        ("--varying-only",),
        ("--unique-values",),
        ("--tier", "高覆盖候选"),
        ("--group", "minute_5"),
        ("--require-flag", "全空"),
        ("--exclude-flag", "全空"),
        ("--min-train", "0.6"),
    ):
        assert cli("data", "fields", *args)[0] == 2


@pytest.fixture
def financial(cli_env, synthetic, monkeypatch):
    stock = copy_datadir(synthetic, cli_env / "stocks")
    monkeypatch.setenv("ASHARE_DATA_DIR", str(stock.root))
    store = Store(research_root(stock.root))

    def publish(sign, seen):
        for y in (2023, 2024):
            n = len(stock.symbols)
            rows = pl.DataFrame(
                {
                    "ts_code": stock.symbols,
                    "ann_date": [f"{y + 1}0301"] * n,
                    "end_date": [f"{y}1231"] * n,
                    "report_type": ["1"] * n,
                    "comp_type": ["1"] * n,
                    "total_assets": n + sign * np.arange(n, dtype=float),
                    "money_cap": np.zeros(n),
                }
            )
            store.write("balancesheet", f"{y}1231", {}, FetchResult(rows, seen, 1))

    publish(1, "2025-04-01T09:00:00Z")
    return publish


def test_profiles_report_raw_coverage_without_treating_zero_as_missing(financial):
    from bench.data.profile_pit import profile

    d = ad.open()
    table = profile(d, ["balancesheet"], "20240101", "20251231")
    columns = {r["源列"]: r for r in table.to_dicts()}
    assert set(columns) == {"total_assets", "money_cap"}
    assert columns["money_cap"]["有值中零值率"] == 1
    assert columns["total_assets"]["有值中零值率"] == 0
    assert "fin_assets" in columns["total_assets"]["预设字段"]
    for item in columns.values():
        assert 0 < item["最低年度覆盖率"] <= item["覆盖率"] < 1
        assert item["最低年度覆盖率"] == min(item["2024"], item["2025"])
        assert item["研究库默认版本"] == d.research_version


def test_mixed_variant_versions_and_entry_identity(cli, financial):
    from ashare.cli.core import store

    d = ad.open()
    code, output, errors = cli(
        "alpha", "run", "rank([turnover, fin_assets])", "--universe", "ALL"
    )
    assert code == 0, errors
    rows = output["data"]["items"]
    with store() as database, database.connect() as db:
        versions = [
            db.execute(
                "SELECT data_version FROM runs WHERE id=?", (r["run"],)
            ).fetchone()[0]
            for r in rows
        ]
    assert versions == [d.version, d.research_version]

    def execute():
        code, out, errors = cli(
            "backtest",
            "entry",
            rows[1]["entry"],
            "--settings",
            '{"top_n":3,"lots":"none"}',
        )
        assert code == 0, errors
        return out["data"]["id"]

    before = execute()
    financial(-1, "2025-05-01T09:00:00Z")
    assert ad.open().version == d.version
    assert execute() != before


def test_search_reopens_the_same_input_set(cli, cli_env, financial):
    from ashare.factor.mining.llm.__main__ import _space, parser

    code, out, errors = cli(
        "mine",
        "run",
        "--strategy",
        "enumerate",
        "--count",
        "1",
        "--screen-t",
        "999",
        "--research-field",
        "fin_assets",
        "--research-field",
        "fin_cash",
        "--research-field",
        "fin_cash",
    )
    assert code == 0, errors
    key = out["data"]["summary"]["search_id"]
    saved = json.loads(
        (cli_env / "mining" / "cli-searches" / f"{key}.json").read_text()
    )
    assert saved["loader"] == {"research_fields": ["fin_assets", "fin_cash"]}
    assert saved["context"]["source_version"] == ad.open().research_version
    assert cli("mine", "unlock", key, "--once")[0] == 0
    assert cli("mine", "unlock", key, "--once")[0] == 3
    assert cli("mine", "run", "--research-field", "unknown")[0] == 1
    args = parser().parse_args(["--research-field", "fin_assets"])
    assert "fin_assets" in _space(args).fields
    args.synthetic = True
    with pytest.raises(ValueError, match="合成行情"):
        _space(args)
