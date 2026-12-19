"""扩展科目的逐项核对和团队下载版往返。原始库、面板和对象存储均为临时合成数据。"""

import json
import shutil
from collections import Counter

import numpy as np
import polars as pl
import pytest

import ashare.data as ad
from ashare.data import oss_sync
from ashare.data.catalog import FINANCIAL, STATEMENTS
from ashare.data.equity_fields import GROUPS
from ashare.data.export_fields import export
from ashare.data.financial_terms import TERMS
from ashare.data.moneyflow import FLOW_HELP
from ashare.data.panel import build
from ashare.data.pit_fields import PIT_FIELDS, PIT_HELP
from ashare.data.research_sync import research_root
from ashare.data.stock_fields import _intervals, read_pointer, validate_release
from ashare.data.store import Store
from ashare.factor import Evaluator, call, field
from ashare.factor.mining import Space
from ashare.factor.mining.space import Invalid, canonical
from ashare.platform.language import FIELD_NODES, parse
from bench.data.check_stock_fields import compare
from test.data.test_moneyflow import flow, write
from test.data.test_oss_sync import FakeOssRunner
from test.data.test_pit import DAYS, OTHER, S, report


def test_unit_source_and_collision_contract():
    assert len(PIT_HELP) == 221 and len(FLOW_HELP) == 24
    assert len(ad.field_specs()) == 48
    labels = ad.base_field_labels()
    assert labels.keys() == ad.field_specs().keys() and all(labels.values())
    labels.clear()
    assert ad.base_field_labels()["open"] == "开盘价"
    assert len(set(ad.field_specs()) | set(ad.research_fields(edition=1))) == 293
    names = set(ad.field_specs()) | set(ad.research_fields())
    assert len(GROUPS["minute_5"].items) == 480
    assert len(GROUPS["minute_1"].items) == 155
    assert (
        sum(len(GROUPS["minute_1_" + t].items) for t in ("am", "pm", "post")) == 271 * 6
    )
    assert len(GROUPS["fund_period"].items) == 22
    assert len(names) == 8987
    assert names - FIELD_NODES.keys() == {"can_buy_open", "can_sell_open"}
    adjusted = {"open", "high", "low", "close", "volume", "vwap"}
    for name in names & FIELD_NODES.keys():
        expected = {name, "adj_factor"} if name in adjusted else {name}
        assert parse(name)[0].expression.fields == expected
    assert len(TERMS) == len(set((f.source, f.column) for f in TERMS.values())) == 115
    assert Counter(t.source for t in TERMS.values()) == dict(
        balancesheet=11, cashflow=10, income=9, fina_indicator=85
    )
    assert Counter(t.source_unit for t in TERMS.values()) == {
        "元": 41,
        "股": 1,
        "元/股": 13,
        "%": 47,
        "倍": 8,
        "次": 4,
        "天": 1,
    }
    assert {t.column for t in TERMS.values() if t.source_unit == "%"} == set(
        "cogs_of_sales expense_of_sales profit_to_gr saleexp_to_gr adminexp_of_gr finaexp_of_gr gc_of_gr op_of_gr ebit_of_gr roe_waa roe_dt npta roic roe_yearly roa2_yearly debt_to_assets ca_to_assets nca_to_assets tbassets_to_totalassets int_to_talcap eqt_to_talcapital currentdebt_to_debt longdeb_to_debt roa_yearly roa_dp profit_to_op q_saleexp_to_gr q_gc_to_gr q_roe q_dt_roe q_npta q_ocf_to_sales basic_eps_yoy dt_eps_yoy cfps_yoy op_yoy ebt_yoy netprofit_yoy dt_netprofit_yoy ocf_yoy roe_yoy bps_yoy tr_yoy or_yoy q_sales_yoy q_op_qoq equity_yoy".split()
    )
    for name, t in TERMS.items():
        row = ad.research_field(name)
        assert row["source_unit"] == t.source_unit
        assert row["scale"] == (0.01 if t.source_unit == "%" else 1)
        assert row["unit"] == ("比例" if t.source_unit == "%" else t.source_unit)
        assert row["period_basis"] == t.basis and t.label in row["description"]
        assert row["reference"].startswith("https://tushare.pro/document/2?")
        assert parse(name)[0].expression.fields == {name}
    assert PIT_FIELDS["fi_gross_margin"].column == "grossprofit_margin"
    assert PIT_FIELDS["fi_gross_profit"].column == "gross_margin"
    assert PIT_FIELDS["fi_bps_yoy"].mode == "value"
    assert TERMS["fi_bps_yoy"].basis == "较上年末"
    assert "ocfps" in TERMS["fi_cfps_yoy"].label
    assert "营业总收入" in TERMS["fi_profit_to_op"].label
    assert "研发" in TERMS["fi_adminexp_of_gr"].label
    assert "total_opcost" in TERMS["fin_total_cost_ytd"].label
    assert "直接披露" in TERMS["fin_taxes_surcharges_ytd"].label
    for name in ("fi_gc_of_gr", "fi_q_gc_to_gr", "fi_op_income"):
        assert "total_cogs" in TERMS[name].label
    for name, source_unit, unit in (
        ("fin_assets_yoy", "元", "比例"),
        ("fi_gross_margin", "%", "比例"),
        ("fi_quick_ratio", "倍", "倍"),
        ("forecast_profit_low", "万元", "元"),
        ("express_revenue", "元", "元"),
        ("mf_buy_small_volume", "手", "股"),
        ("mf_net_amount", "万元", "元"),
    ):
        row = ad.research_field(name)
        assert (row["source_unit"], row["unit"]) == (source_unit, unit)
        assert row["reference"].startswith("https://tushare.pro/document/2?")
    assert len([x for x in TERMS.values() if x.mode == "ytd"]) == 15
    for item in TERMS.values():
        if item.source in ("income", "cashflow") and item.mode != "ytd":
            with pytest.raises(ValueError, match="可加总"):
                ad.PITField(item.source, item.column, "ttm")


def test_extra_mining_dimensions():
    space = Space.default().with_research(*TERMS)
    days = field("fi_turn_days")
    rate = field("fi_assets_turn")
    assert space.valid(field("fi_gross_profit") / field("amount"))
    assert space.valid(field("fi_dt_eps") / field("close"))
    assert not space.fields["fi_turn_days"].dimensionless
    assert space.fields["fi_assets_turn"].dimensionless
    with pytest.raises(Invalid, match="量纲不同"):
        space.unit(canonical(rate + days))
    with pytest.raises(Invalid, match="无量纲"):
        space.unit(canonical(days * rate))
    assert space.unit(days / call("ts_mean", days, window=5)).dimensionless
    typed = Space.default(require_dimensionless=False).with_research(*TERMS)
    assert str(typed.unit(canonical(days * rate))) == "天"
    assert not typed.valid(canonical(days + field("fi_roe_yearly")))


@pytest.fixture
def sample(make_store, tables):
    stocks = make_store(tables)
    build(stocks)
    raw = Store(research_root(stocks.data_root))
    for source in FINANCIAL:
        cols = sorted({v.column for v in PIT_FIELDS.values() if v.source == source})
        for index, (period, day) in enumerate(
            [
                ("20240930", "20241029"),
                ("20241231", "20250315"),
                ("20250930", "20251031"),
                ("20251231", "20260105"),
            ]
        ):
            values = {k: (j + 1) * 8.0 + index for j, k in enumerate(cols)}
            if source == "fina_indicator":
                values.update(
                    gross_margin=-124.5,
                    grossprofit_margin=37.5,
                    ocf_to_debt=-0.25,
                    turn_days=127.1,
                    assets_turn=0.5,
                    or_yoy=-6.25,
                )
            report(raw, source, period, day, **values)
            if source in STATEMENTS and index == 0:
                for kind in ["4", "5"]:
                    report(raw, source, period, day, kind=kind, **values)
    for day in DAYS:
        write(raw, day, [flow(S, day), flow(OTHER, day, buy_md_amount=None)])
    return ad.open(stocks.data_root), stocks.data_root


def test_every_term_on_disclosure_boundary(sample):
    ds, _ = sample
    p = ds.pit(TERMS.keys(), symbols=[S, OTHER])
    for name, t in TERMS.items():
        raw = ds.pit_events(ad.PITField(t.source, t.column), symbols=[S])
        latest = raw.filter(pl.col("period_end") == "20251231")
        old = raw.filter(pl.col("period_end") == "20250930")
        expected = np.array([old["value"][0]] * 2 + [latest["value"][0]] * 2) * t.scale
        np.testing.assert_array_equal(p[name][:, 0], expected)
        assert np.isnan(p[name][:, 1]).all()
    for name, value in {
        "fi_gross_profit": -124.5,
        "fi_ocf_to_debt": -0.25,
        "fi_turn_days": 127.1,
        "fi_assets_turn": 0.5,
        "fi_or_yoy": -0.0625,
    }.items():
        np.testing.assert_array_equal(p[name][:, 0], np.full(len(DAYS), value))
    assert ds.pit(["fi_gross_margin"], symbols=[S])["fi_gross_margin"][0, 0] == 0.375


def test_intervals_keep_zeros_gaps_and_sign():
    x = np.array([[1.0, np.nan], [1.0, 0], [np.nan, 0], [1.0, -1]])
    data = _intervals(np.array(DAYS), np.array([S, OTHER]), x)
    assert data.rows() == [
        (S, DAYS[0], DAYS[1], 1.0),
        (S, DAYS[3], DAYS[3], 1.0),
        (OTHER, DAYS[1], DAYS[2], 0.0),
        (OTHER, DAYS[3], DAYS[3], -1.0),
    ]
    assert (
        _intervals(np.array(DAYS), np.array([S]), np.full((4, 1), np.nan)).height == 0
    )


@pytest.fixture
def release(sample, tmp_path):
    ds, root = sample
    staging = tmp_path / "staging"
    summary = export(ds, staging)
    folder = staging / "cn/stock_fields"
    assert read_pointer(folder) == summary["version"]
    assert summary["fields"] == 293
    return ds, root, staging, folder / summary["version"]


def push(release, tmp_path):
    _, root, staging, folder = release
    remote = tmp_path / "bucket"
    run = FakeOssRunner(remote)
    oss_sync.push("oss://test-bucket", scope="cn-panel", root=root, runner=run)
    r = oss_sync.push("oss://test-bucket", scope="cn-fields", root=staging, runner=run)
    assert r == [dict(target="cn-fields", status="pushed", version=folder.name)]
    assert run.ops[-1][2] == "oss://test-bucket/cn/stock_fields/current.json"
    return remote, run


def test_real_format_offline_round_trip(release, tmp_path):
    ds, root, staging, folder = release
    public = validate_release(folder, folder.name)
    assert public["research_version"] == ds.research_version
    fields = pl.read_csv(folder / "fields.csv")
    assert set(fields["字段"]) == set(ad.field_specs()) | set(
        ad.research_fields(edition=1)
    )
    assert min(fields["非空格数"]) > 0
    assert set(fields.filter(pl.col("本批核对") == "是")["字段"]) == set(TERMS)
    assert (
        set(fields.filter(pl.col("用途") == "研究输入")["字段"])
        == set(fields["字段"]) & FIELD_NODES.keys()
    )
    # 基础行情的状态字段用空串表示没有单独的源列。多列派生字段列有依赖。
    status = fields.filter(pl.col("源列或依赖") == "")
    assert set(status["字段"]) == {
        k for k, spec in ad.field_specs().items() if not spec.raw
    }
    assert (
        status.height
        == status["源单位"].null_count()
        == status["源值乘数"].null_count()
        == 25
    )
    derived = fields.filter(pl.col("源表") == "派生")
    assert (
        derived.height
        == derived["源单位"].null_count()
        == derived["源值乘数"].null_count()
        == 16
    )
    assert all(derived["源列或依赖"])
    direct = fields.filter((pl.col("源表") != "派生") & (pl.col("源列或依赖") != ""))
    assert direct.height == 252
    assert set(direct["字段"]) == {
        k for k, spec in ad.field_specs().items() if spec.raw
    } | {k for k in ad.research_fields(edition=1) if "column" in ad.research_field(k)}
    assert direct["源单位"].null_count() == direct["源值乘数"].null_count() == 0
    assert all(direct["源单位"])
    assert direct.filter(pl.col("字段") == "amount")["源单位"][0] == "千元"
    assert direct.filter(pl.col("字段") == "total_shares")["源单位"][0] == "万股"
    (staging / "research").mkdir()
    (staging / "research/private.txt").write_text("private")
    remote, run = push(release, tmp_path)
    assert not (remote / "research").exists()
    dst = tmp_path / "download"
    pulled = oss_sync.pull(
        "oss://test-bucket", scope="cn-panel,cn-fields", root=dst, runner=run
    )
    assert all(k["status"] == "pulled" for k in pulled)
    loaded = ad.open(dst)
    assert set(loaded.fields(include_research=True)) == set(fields["字段"])
    with pytest.raises(ValueError, match="不含"):
        loaded.panel(["bs_goodwill"])
    assert loaded.research_version == folder.name
    assert loaded.version == ds.version
    assert loaded.panel(["close"]).version == ds.version
    result = compare(ds, loaded)
    assert result["errors"] == []
    assert sum(
        result["groups"][k]["cells"] for k in ("base", "financial", "flows")
    ) == 293 * np.prod(loaded.panel(["close"]).shape)
    for start, end, syms in [
        (DAYS[0], DAYS[-1], None),
        (DAYS[1], DAYS[2], [OTHER, S]),
        (DAYS[1], DAYS[1], []),
    ]:
        names = [*ad.research_fields(edition=1), "close"]
        orig = ds.panel(names, start, end, syms)
        p = loaded.panel(names, start, end, syms)
        for name in names:
            np.testing.assert_array_equal(p[name], orig[name], err_msg=name)
            assert not p[name].flags.writeable
        assert p.version == loaded.research_version
        if syms is None:
            expr = parse("rank(fi_profit_dedt) * rank(mf_net_main_amount)")[
                0
            ].expression
            np.testing.assert_array_equal(
                Evaluator().evaluate(expr, p), Evaluator().evaluate(expr, orig)
            )
    with pytest.raises(ValueError, match="下载版"):
        loaded.pit(["fi_profit_dedt"], policy="observed")
    with pytest.raises(ValueError, match="下载版"):
        loaded.pit(["fi_profit_dedt"], max_age_days=None)
    with pytest.raises(ValueError, match="下载版"):
        loaded.pit({"custom_cost": ad.PITField("income", "total_cogs")})
    with pytest.raises(ValueError, match="下载版"):
        loaded.pit_events("fi_profit_dedt")
    with pytest.raises(ValueError, match="下载版"):
        loaded.pit_columns("income")
    with pytest.raises(ValueError, match="下载版"):
        loaded.table("moneyflow")
    with pytest.raises(ValueError, match="源档案"):
        export(loaded, staging)
    # 新指针不应更改已有句柄。基础行情也不能因下载版损坏而失效。
    (dst / "cn/stock_fields/current.json").write_text('{"version":"broken"}')
    assert loaded.panel(["fi_profit_dedt"]).version == folder.name
    wrong = ad.open(dst)
    assert wrong.panel(["close"]).version == ds.version
    with pytest.raises(ValueError, match="无法打开"):
        wrong.panel(["fi_profit_dedt"])
    with pytest.raises(ValueError, match="stock_fields"):
        ad.open(dst, stock_fields="wrong")


def test_refuse_private_unlisted_files_and_links(release, tmp_path):
    _, _, staging, folder = release
    run = FakeOssRunner(tmp_path / "bucket")
    extra = folder / "account.json"
    extra.write_text("private")
    with pytest.raises(oss_sync.OssSyncError, match="白名单"):
        oss_sync.push("oss://test-bucket", scope="cn-fields", root=staging, runner=run)
    assert not run.ops
    extra.unlink()
    path = folder / "README.md"
    moved = tmp_path / "external"
    shutil.move(path, moved)
    path.symlink_to(moved)
    with pytest.raises(oss_sync.OssSyncError, match="软链接"):
        oss_sync.push("oss://test-bucket", scope="cn-fields", root=staging, runner=run)
    assert not run.ops


def test_reject_corrupt_download_without_pointer_switch(release, tmp_path):
    remote, run = push(release, tmp_path)
    folder = release[-1]
    rel = "cn/stock_fields"
    (remote / rel / folder.name / "financial/fi_roic.parquet").write_bytes(b"broken")
    dst = tmp_path / "download"
    (dst / rel).mkdir(parents=True)
    old = dst / rel / "current.json"
    old.write_text('{"version":"old"}')
    with pytest.raises(oss_sync.OssSyncError, match="校验失败"):
        oss_sync.pull("oss://test-bucket", scope="cn-fields", root=dst, runner=run)
    assert old.read_text() == '{"version":"old"}'
    assert not (dst / rel / folder.name).exists()
    (remote / rel / "current.json").write_text(json.dumps({"version": "../other"}))
    with pytest.raises(oss_sync.OssSyncError, match="SHA-256"):
        oss_sync.pull("oss://test-bucket", scope="cn-fields", root=dst, runner=run)


def test_reject_another_base_panel(release, tmp_path):
    _, _, staging, folder = release
    remote, run = push(release, tmp_path)
    (remote / "cn/panel/current.json").write_text('{"version":"different"}')
    with pytest.raises(oss_sync.OssSyncError, match="基础面板"):
        oss_sync.push("oss://test-bucket", scope="cn-fields", root=staging, runner=run)
    local = tmp_path / "download"
    (local / "cn/panel").mkdir(parents=True)
    (local / "cn/panel/current.json").write_text('{"version":"wrong"}')
    with pytest.raises(oss_sync.OssSyncError, match="基础面板"):
        oss_sync.pull("oss://test-bucket", scope="cn-fields", root=local, runner=run)
    assert not (local / "cn/stock_fields/current.json").exists()
