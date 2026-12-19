"""全登记簿的合成端到端验证，含低覆盖、全空、更新、更正、辅助表和上传白名单。"""

from datetime import UTC, datetime
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

import ashare.data as ad
from ashare.data import field_sources, oss_sync
from ashare.data.equity_fields import EQUITY_FIELDS, GROUPS
from ashare.data.field_lineage import lineage
from ashare.data.field_price_stage import prepare_prices
from ashare.data.field_quality import quality
from ashare.data.field_release import publish
from ashare.data.field_scope import scope
from ashare.data.field_stage import batches, prepare, stage
from ashare.data.field_stats import Intervals, Sample, Summary
from ashare.data.research_archive import Revision
from ashare.data.research_sync import research_root
from ashare.data.stock_fields import EXTENDED, _digest, read_pointer, validate_release
from ashare.data.store import Store
from test.data.test_equity_sync import record, write
from test.data.test_oss_sync import FakeOssRunner
from test.data.test_pit import DAYS, S
from test.data.test_stock_fields import sample as sample
from test.data.test_wide_pit import record as statement


@pytest.fixture
def tables(tables):
    """基础回测夹具只含核心列。为扩展组合成同一证券日对应的附加列。"""
    from ashare.data.catalog import DATASETS
    from ashare.data.equity_sources import LOCAL_DOCS

    values = dict(
        name="ST示例",
        type_name="风险警示",
        l2_code="801014.SI",
        change=0.1,
        pct_chg=1.2,
    )
    for name in LOCAL_DOCS.keys() & tables.keys():
        cols = set(DATASETS[name].columns.split(",")) - set(tables[name].columns)
        tables[name] = tables[name].with_columns(
            pl.lit(values.get(col)).alias(col) for col in cols
        )
    return tables


def test_source_coverage_is_explicit():
    from ashare.data.catalog import FIELDS
    from ashare.data.moneyflow import FLOW_HELP
    from ashare.data.pit_fields import ALL_PIT

    counts, csv = lineage()
    assert counts["apis"] == 142
    assert counts["columns"] == 2323
    assert counts["market_series"] == 99
    assert counts["stock_inputs"] == 1709
    assert counts["financial_numeric"] == 520
    assert sum(counts["destinations"].values()) == counts["columns"]
    assert "元或亿元" not in csv
    t = pl.read_csv(csv.encode("utf-8"))
    assert len(t.unique(["接口", "原列"])) == len(t)
    assert t["说明"].null_count() == 0
    used = {
        (r["接口"], r["原列"]): set(r["关联字段"].split())
        for r in t.iter_rows(named=True)
        if r["关联字段"]
    }
    assert "lead_theme_matched" in used["daily", "close"]
    assert used["moneyflow_cnt_ths", "lead_stock"] == set(
        GROUPS["ths_lead_theme"].items
    )
    assert used["pledge_detail", "is_release"] == set(GROUPS["pledge_release"].items)
    assert "bak_area_count" in used["bak_basic", "area"]
    assert "bak_area_count" not in used["bak_basic", "industry"]
    assert set(
        t.filter(pl.col("关联个股字段数") > 0)["关联字段"].str.split(" ").explode()
    ) == set(EQUITY_FIELDS) | set(ALL_PIT) | set(FLOW_HELP) | set(FIELDS)
    linked = t.filter(
        pl.col("关联字段").str.split(" ").list.contains("mf_net_main_amount")
    )
    assert set(linked["原列"]) == {
        "buy_lg_amount",
        "buy_elg_amount",
        "sell_lg_amount",
        "sell_elg_amount",
    }
    checks = t.filter(pl.col("关联字段").str.split(" ").list.contains("mf_reconciled"))
    assert len(checks) == 9 and set(checks["接口"]) == {"daily", "moneyflow"}
    assert (
        t.filter((pl.col("接口") == "stock_company") & (pl.col("原列") == "employees"))[
            "去向"
        ].item()
        == "仅现况核对"
    )


@pytest.mark.parametrize("stats", [True, False, ["a", "only_null"]])
def test_original_presence_uses_latest_and_handles_missing_stats(tmp_path, stats):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from ashare.data.field_presence import coverage

    def version(name, a):
        path = tmp_path / (name + ".parquet")
        pq.write_table(pa.table(a), path, row_group_size=3, write_statistics=stats)
        return SimpleNamespace(path=path, rows=len(a["a"]))

    prior = version("old", {"a": [2.0], "prior_only": ["x"]})
    first = version(
        "now", {"a": [0.0, None, float("nan"), 1.5], "only_null": [None] * 4}
    )
    second = version("next", {"a": [None] * 7, "b": [None] * 6 + [""]})
    empty = version("empty", {"a": []})
    parts = {"a": [prior, first], "b": [second], "c": [empty]}
    fields = {"a", "b", "only_null", "prior_only"}
    rows = {r["原列"]: r for r in coverage("q", "api", fields, parts)}
    assert set(rows) == fields
    assert all(r["最近快照行数"] == 11 and r["有行分区"] == 2 for r in rows.values())
    assert rows["a"]["含列行数"] == 11 and rows["a"]["非空行数"] == 3
    assert rows["a"]["非空分区"] == 1 and rows["a"]["原列标记"] == ""
    assert rows["b"]["非空行数"] == 1 and rows["b"]["非空率"] == round(1 / 11, 10)
    assert rows["b"]["含列行数"] == 7 and rows["b"]["含列分区"] == 1
    assert rows["b"]["原列标记"] == "部分分区缺列、非空不足一成"
    assert rows["only_null"]["原列标记"] == "部分分区缺列、已存列全空"
    assert rows["prior_only"]["原列标记"] == "有行分区均缺列"
    no_rows = next(coverage("q", "api", {"a"}, {"c": [empty]}))
    assert no_rows["原列标记"] == "整源无行" and no_rows["非空率"] is None
    from bench.data.check_source_columns import scan

    data = SimpleNamespace(_research=SimpleNamespace(versions=lambda _: parts))
    proof = scan(data, "q", fields, panel=False)
    for col in fields:
        for key in (
            "有行分区",
            "含列分区",
            "非空分区",
            "最近快照行数",
            "含列行数",
            "非空行数",
        ):
            assert rows[col][key] == proof[col][key]
    second.rows += 1
    with pytest.raises(ValueError, match="行数"):
        list(coverage("q", "api", fields, parts))


def test_gap_annotations_follow_exact_dependencies_only():
    from ashare.data.field_quality import _gap_notes

    meta = {"依赖归档": "cyq_chips / daily", "注意事项": "检查时点"}
    score = {"质量标记": "历史可能重写", "筛选层": "按样本使用"}
    _gap_notes(meta, score, {"cyq_chips": 2, "cyq_perf": 3})
    assert score["注意事项"] == meta["注意事项"]
    assert score["复核无数据来源"] == "cyq_chips=2"
    assert score["质量标记"] == "历史可能重写、来源含复核无数据分区"
    assert score["筛选层"] == "按样本使用"
    assert (
        meta["注意事项"].startswith("检查时点。") and "cyq_chips=2" in meta["注意事项"]
    )
    meta = {"依赖归档": "cyq_perf", "注意事项": ""}
    score = {"质量标记": "未触发阈值"}
    _gap_notes(meta, score, {"cyq_chips": 2})
    assert score == {"质量标记": "未触发阈值", "复核无数据来源": ""}
    assert not meta["注意事项"]


def test_column_presence_pins_the_original_panel_revision(tmp_path):
    from ashare.data.field_presence import _panel_files

    older = tmp_path / "before.parquet"
    pl.DataFrame({"a": [4]}).write_parquet(older)
    prior = dict(file=older.name, file_hash=_digest(older), content_hash="old", rows=1)
    now = dict(content_hash="current", revisions=[prior])
    store = SimpleNamespace(root=tmp_path, entries=lambda n: {n + "/a": now})
    match = _panel_files(store, {"s/a": "old", "other/b": "unknown"}, "s")
    assert match["a"][0].path == older
    from bench.data.check_source_columns import scan

    sample_data = SimpleNamespace(
        _meta={"inputs": {"s/a": "old"}}, _research=SimpleNamespace(primary=store)
    )
    assert scan(sample_data, "s", {"a"}, panel=True)["a"]["非空行数"] == 1
    assert _panel_files(store, {"s/a": "old", "s/b": "unavailable"}, "s") == {}
    older.write_bytes(b"bad")
    with pytest.raises(ValueError, match="面板输入文件摘要"):
        _panel_files(store, {"s/a": "old"}, "s")


def test_scope_classifies_every_stock_page_and_rejects_drift():
    _, csv = lineage()
    pages = pl.read_csv(scope(csv, []).encode())
    assert pages["文档编号"].n_unique() == 145
    stock = pages.filter(pl.col("目录") == "股票")
    assert (
        stock.height == 105 and stock.filter(pl.col("状态") == "已登记").height == 102
    )
    assert set(stock.filter(pl.col("状态") == "SDK 组合")["文档编号"]) == {109, 146}
    assert (
        stock.filter(pl.col("状态") == "接口不可用")["接口"].item() == "stk_account_old"
    )
    assert pages["核对列数"].sum() == 2436
    assert pages["已登记列数"].sum() == 2323
    assert pages["未请求列数"].sum() == 117
    assert pages["关联个股输入列数"].sum() == 1709
    with pytest.raises(ValueError, match="接口列或参考页"):
        scope(csv.replace("doc_id=25", "doc_id=90"), [])


def test_summary_breadth_and_zero_are_not_missing():
    days = np.array(["20200102", "20200103", "20200106"])
    s = Summary()
    for pos, n in enumerate((9, 25, 110)):
        v = np.zeros(n + 1)
        v[-1] = np.nan
        s.add(v, days, np.full(n + 1, pos), np.ones(n + 1, bool), np.ones(n + 1, bool))
    s = Summary(**s.record())
    assert (s.count, s.zeros, s.days, s.ge20, s.ge100, s.widest) == (
        144,
        144,
        3,
        2,
        1,
        110,
    )
    grid = SimpleNamespace(
        domains={"2020": dict(count=330, top=330, recent=330)},
        windows={"2020": SimpleNamespace(dates=days)},
        w=SimpleNamespace(end=days[-1], symbols=np.arange(110)),
    )
    meta = {
        "字段": "close",
        "单位": "元",
        "注意事项": "",
        "类别": "基础行情",
        "分组": "base",
    }
    result, annual = quality(meta, grid, {"2020": s})
    assert result["有值"] == 1 and result["非恒定"] == 0
    assert result["筛选层"] == "全空或常数"
    assert result["零值占比"] == 1 and "仅零" in result["质量标记"]
    assert annual[0]["至少100只日数"] == 1
    s.count = 331
    with pytest.raises(ValueError, match="分母"):
        quality(meta, grid, {"2020": s})


def test_sparse_intervals_match_independent_daily_mask():
    rng = np.random.default_rng(804)
    dates = np.arange("2023-12-01", "2024-03-01", dtype="datetime64[D]")
    dates = dates[np.is_busday(dates)]
    ordinal = dates.astype(int) + 719163
    tags = np.char.replace(dates.astype(str), "-", "")
    size = 130
    index = rng.integers(0, 11, size=(len(dates), size), dtype=np.int32)
    index[1::2] = index[::2][: len(index[1::2])]
    anchors = (ordinal[0] + np.arange(11) * 5).reshape(-1, 1)
    top = rng.integers(0, 2, size=index.shape).astype(bool)
    matrix = SimpleNamespace(
        index=index, anchors=anchors, days=ordinal, max_age_days=18
    )
    mid = np.searchsorted(tags, "20240101")
    limits = {"2023": (0, mid), "2024": (mid, len(dates))}
    symbols = np.array([f"{n:06}.SZ" for n in range(size)])
    grid = SimpleNamespace(
        w=SimpleNamespace(dates=tags, symbols=symbols),
        top=top,
        recent_start=mid + 7,
        limits=limits,
    )
    spans = Intervals(matrix, grid, 0)
    for values in (
        np.array([np.nan, 1, 1, 2, 0, 2, -2, np.nan, 9e22, 4.5, 0]),
        np.full(11, np.nan),
    ):
        counts = {year: {"x": Summary()} for year in limits}
        f = spans.materialize("x", values, counts)
        age = ordinal[:, None] - anchors[index, 0]
        expected = np.where(
            (age >= 0) & (age <= 18) & (index > 0), values[index], np.nan
        )
        actual = np.full_like(expected, np.nan)
        for code, a, b, value in f.iter_rows():
            rows = (tags >= a) & (tags <= b)
            col = int(code[:6])
            assert np.isnan(actual[rows, col]).all()
            actual[rows, col] = value
        np.testing.assert_array_equal(expected, actual)
        for year, (a, b) in limits.items():
            v = expected[a:b]
            finite = np.isfinite(v)
            s = counts[year]["x"]
            assert s.count == finite.sum()
            assert s.top == (finite & top[a:b]).sum()
            assert s.recent == finite[max(mid + 7 - a, 0) :].sum()
            assert s.zeros == (v == 0).sum()
            assert s.extreme == (abs(v) > 1e20).sum()
            assert s.ge20 == (finite.sum(axis=1) >= 20).sum()
            different = np.array([np.unique(x[np.isfinite(x)]).size > 1 for x in v])
            assert s.varying_days == different.sum()
            assert s.varying20 == (different & (finite.sum(axis=1) >= 20)).sum()
            assert s.varying100 == (different & (finite.sum(axis=1) >= 100)).sum()
            assert (
                s.recent20
                == (
                    different
                    & (finite.sum(axis=1) >= 20)
                    & (np.arange(a, b) >= mid + 7)
                ).sum()
            )
            assert s.days == finite.any(axis=1).sum()


def test_partial_inputs_never_change_pointer(sample, tmp_path):
    data, _ = sample
    target = tmp_path / "stage"
    with pytest.raises((FileNotFoundError, ValueError), match="缺|未完成"):
        publish(data, target)
    assert not (target / "cn/stock_fields/current.json").exists()
    with pytest.raises(ValueError, match="未登记"):
        prepare(data, target, ["not_a_source"])


def test_full_sample_aliases_require_placement_not_only_equal_ranges(monkeypatch):
    from ashare.data import field_equivalence as equality
    from ashare.data.field_stats import Summary

    years = ["2025", "2026"]
    names = ("aa", "bb", "cc", "dd", "ee", "can_buy_open")
    stats = {k: dict.fromkeys(years, Summary(count=2, low=0, high=1)) for k in names}
    stats["constant"] = dict.fromkeys(years, Summary(count=2, low=1, high=1))
    stats["missing"] = dict.fromkeys(years, Summary())

    def values(data, folder, year, window, candidates):
        for name in reversed(candidates):
            v = [0, np.nan, 1]
            if year == "2026" and name == "cc":
                v = [1, np.nan, 0]
            if name in ("dd", "ee"):
                v = [np.nan, 0, 1]
            yield name, np.asarray(v, dtype=np.float64)

    monkeypatch.setattr(equality, "_values", values)
    report = equality.equivalents(
        None, SimpleNamespace(windows=dict.fromkeys(years)), None, stats
    )
    assert report == {"aa": "aa", "bb": "aa", "dd": "dd", "ee": "dd"}


def test_reject_corrupt_stage(sample, tmp_path):
    ds, _ = sample
    sample_axis = Sample(ds)
    batch = next(b for b in batches(sample_axis) if b.key == "moneyflow")
    folder, meta, cached = stage(ds, sample_axis, tmp_path, batch)
    assert (
        not cached
        and sum(v["mf_net_amount"]["count"] for v in meta["stats"].values()) > 0
    )
    assert stage(ds, sample_axis, tmp_path, batch)[2]
    (folder / "stage.sha256").write_text("0" * 64)
    with pytest.raises(ValueError, match="摘要"):
        stage(ds, sample_axis, tmp_path, batch)


def _archive_fixture(sample, tmp_path, monkeypatch):
    """四个合成交易日，每张未出现的源表用一个已成功拉取的空分区表示。"""
    _, root = sample
    raw = Store(research_root(root))
    from test.data.test_equity_minutes import bars

    write(raw, "minute_5", "2026_" + S, bars(), at="2026-01-09T08:00:00Z")
    write(
        raw,
        "minute_1",
        "2026_" + S,
        bars(grid="minute_1", last=271),
        at="2026-01-09T08:00:00Z",
    )
    statement(raw, "income_wide", "20251231", DAYS[0], 20.0)
    statement(raw, "income_wide_type11", "20251231", DAYS[0], 18.0)
    write(
        raw,
        "stk_high_shock",
        "202601",
        [
            record(
                "stk_high_shock",
                ts_code=S,
                trade_date=DAYS[0],
                period=DAYS[0] + DAYS[2],
                reason="涨",
            )
        ],
    )
    write(
        raw,
        "margin",
        "202601",
        [record("margin", trade_date=DAYS[1], exchange_id="SSE", rzye=100.0)],
    )
    write(
        raw,
        "margin_mkt_d",
        "202601",
        [
            record(
                "margin_mkt_d",
                trade_date=DAYS[1],
                trade_amt_ratio=8.2,
                maintenance_ratio=280.0,
            )
        ],
    )
    write(
        raw,
        "company_szse",
        "all",
        [
            record(
                "company_szse",
                ts_code=S,
                exchange="SZSE",
                setup_date="20050101",
                reg_capital=5.0,
                employees=22,
            )
        ],
    )
    write(
        raw,
        "factor_list",
        "all",
        [
            record("factor_list", factor_name=s.vendor, asset_type="STK")
            for s in GROUPS["factor_value"].items.values()
        ],
    )
    first = next(iter(GROUPS["factor_value"].items.values()))
    write(
        raw,
        "hm_list",
        "all",
        [
            record(
                "hm_list",
                name="甲",
                desc="私有说明",
                orgs='["甲机构","甲机构","另一家"]',
            ),
            record("hm_list", name="乙", orgs="[]"),
            record("hm_list", name="丙", orgs="解析失败"),
        ],
    )
    write(
        raw,
        "hm_detail",
        "202601",
        [
            record("hm_detail", ts_code=S, trade_date=DAYS[1], hm_name=label)
            for label in ("甲", "甲", "乙", "丙", "未匹配")
        ],
    )
    write(
        raw,
        "tech_forward",
        DAYS[0],
        [
            record(
                "tech_forward",
                ts_code=S,
                trade_date=DAYS[0],
                open_qfq=4.0,
                amount=3.0,
                total_mv=100.0,
            )
        ],
    )
    write(
        raw,
        "check_week_adjusted",
        DAYS[1],
        [
            record(
                "check_week_adjusted",
                ts_code=S,
                trade_date=DAYS[1],
                end_date=DAYS[3],
                freq="week",
                low_qfq=5.0,
                pct_chg=2.0,
                vol=20,
            )
        ],
    )
    write(
        raw,
        "manager_education",
        "202601",
        [
            record("manager_education", ts_code=S, ann_date=DAYS[0], edu=level)
            for level in ["博士", "本科", None, "未知"]
        ],
    )
    write(
        raw,
        "profile_szse",
        "all",
        [
            record(
                "profile_szse",
                ts_code=S,
                exchange="SZSE",
                province="某省",
                city="某市",
                introduction="样例介绍   ",
            )
        ],
    )
    write(
        raw,
        "bond_snapshot",
        "all",
        [
            record(
                "bond_snapshot",
                ts_code="123001.SZ",
                stk_code=S,
                remain_size=100000,
                conv_price=8.0,
                conv_stop_date="20501231",
                delist_date="20211231",
            )
        ],
    )
    write(
        raw,
        "factor_value",
        "2026_" + S,
        [
            record(
                "factor_value",
                ts_code=S,
                trade_date=DAYS[0],
                factor_name=first.vendor,
                factor_value=0.5,
            )
        ],
    )
    for name, values in [
        (
            "issuer_cb_map",
            [
                dict(
                    ts_code="123001.SZ",
                    stk_code=S,
                    value_date="20200101",
                    maturity_date="20301231",
                    conv_start_date="20200701",
                    conv_end_date="20301129",
                )
            ],
        ),
        (
            "bond_guarantee",
            [
                dict(
                    ts_code="123001.SZ",
                    stk_code=S,
                    guarantor="担保样例",
                    rating_comp="评级机构",
                    maturity_put_price=102,
                    maturity_call_price=102,
                )
            ],
        ),
        ("bond_underwriter", [dict(ts_code="123001.SZ", lead_underwriter="承销商")]),
        (
            "fund_info_e_l",
            [
                dict(
                    ts_code=code,
                    market="E",
                    status="L",
                    m_fee=0.48,
                    found_date="20190510",
                    management="甲机构",
                    issue_amount=1.2,
                    benchmark="样例基准",
                )
                for code in ("510001.SH", "510002.SH")
            ],
        ),
    ]:
        write(raw, name, "all", [record(name, **v) for v in values])
    write(
        raw,
        "tech_classic",
        DAYS[0],
        [
            record(
                "tech_classic", ts_code=S, trade_date=DAYS[0], open_qfq=8, close_hfq=19
            )
        ],
    )
    ds = ad.open(root, stock_fields="raw")
    versions = ds._research.versions
    blank = tmp_path / "empty.parquet"
    pl.DataFrame(schema={"ts_code": pl.String}).write_parquet(blank)
    digest = _digest(blank)
    v = Revision("202601", blank, digest, datetime(2026, 1, 1, tzinfo=UTC), 0, digest)
    planned = {k: set(versions(k)) or {"202601"} for k in field_sources.USABLE}
    monkeypatch.setattr(
        ds._research, "versions", lambda k: versions(k) or {"202601": (v,)}
    )
    monkeypatch.setattr(field_sources, "_expected", lambda d, s, k, actual: planned[k])
    return ds, root, first.name


@pytest.mark.parametrize(
    "n,conflicts,dual,review",
    [(0, 0, 0, False), (99, 6, 0, False), (100, 5, 3, False), (100, 6, 2, True)],
)
def test_disclosure_quality_boundaries(n, conflicts, dual, review):
    from ashare.data.field_quality import _disclosure_checks

    score = dict(
        字段="fi_turn_days",
        质量标记="未触发阈值",
        筛选层="高覆盖候选",
        非恒定=1,
        训练期TOP1800覆盖率=0.9,
        近252日覆盖率=0.95,
    )
    stats = dict(
        原科目有值组=n,
        原科目同批冲突组=conflicts,
        其中北交所双码冲突组=dual,
        原科目同批冲突率=conflicts / n if n else None,
    )
    _disclosure_checks(score, stats)
    flags = score["质量标记"].split("、")
    assert ("原科目同批冲突" in flags) == bool(conflicts)
    assert ("北交所双码冲突" in flags) == bool(dual)
    assert ("原科目同批冲突集中" in flags) == review
    assert score["筛选层"] == ("需复核" if review else "高覆盖候选")
    assert all(score[k] == v for k, v in stats.items())


def test_financial_alert_duration_and_overlapping_conditions(tmp_path):
    from ashare.data.field_distribution import _one

    path = tmp_path / "intervals.parquet"
    pl.DataFrame(
        dict(
            ts_code=[S, S],
            first_date=[DAYS[0], DAYS[3]],
            last_date=[DAYS[2], DAYS[3]],
            value=[-60000.0, 20.0],
        )
    ).write_parquet(path)
    field = {
        "字段": "fi_turn_days",
        "原115项": "是",
        "单位": "天",
        "含义": "周转天数",
        "筛选层": "需复核",
        "质量标记": "非预期负值、量级偏大",
        "非空格数": "4",
    }
    stats = _one(path, field, DAYS, {})
    assert stats["P01"] == stats["P50"] == -60000 and stats["P99"] == 20
    assert (
        stats["量级偏大股票日"]
        == stats["非预期负值股票日"]
        == stats["触发任一复核线股票日"]
        == 3
    )
    assert stats["触发占非空比"] == 0.75 and stats["触发证券数"] == 1
    with pytest.raises(ValueError, match="有值股票日"):
        _one(path, field | {"非空格数": "3"}, DAYS, {})


def test_price_cache_checks_its_own_files(sample, tmp_path, monkeypatch):
    from bench.data.check_price_audit import verify

    ds, _, _ = _archive_fixture(sample, tmp_path, monkeypatch)
    target = tmp_path / "prices"
    entry = prepare_prices(ds, target)["prepared"]["audit_prices"]
    assert not entry["cached"] and entry["fields"] == 170
    assert prepare_prices(ds, target)["prepared"]["audit_prices"]["cached"]
    assert not (target / "cn/stock_fields/current.json").exists()
    path = target / "research/stock_fields_stage/audit_prices" / entry["signature"]
    checks = verify(ds, path)
    assert sum(v["fields"] for v in checks.values()) == 170
    assert checks["check_week_adjusted"]["after"] == 1
    index = path / "price_audit.csv"
    raw = pl.read_csv(index, infer_schema_length=None)
    raw.with_columns((pl.col("非空") + 1).alias("非空")).write_csv(index)
    with pytest.raises(ValueError, match="统计或标记不符"):
        verify(ds, path)
    (path / "price_audit.csv").write_text("invalid")
    with pytest.raises(ValueError, match="缓存摘要"):
        prepare_prices(ds, target)


def test_market_diagnostic_pairs_only_same_year_and_exchange():
    from ashare.data.field_populations import diagnostic

    base = [[10000, 2500, 0, 0, 0, 0], [0, 0, 7500, 10000, 100000, 0]]
    counts = [[8000, 1250, 0, 0, 0, 0], [0, 0, 6000, 5000, 0, 0]]
    stats = diagnostic(counts, base)
    assert stats["沪市覆盖率"] == 9250 / 12500
    assert stats["北交所覆盖率"] == 0.0
    assert stats["同年同市场比较权重"] == 10000
    assert stats["末日仍在市组可比覆盖率"] == 0.8
    assert stats["末日不在市组可比覆盖率"] == 0.5
    assert stats["末日不在市组覆盖差"] == -0.3
    assert stats["末日状态事后诊断"] == "末日不在市组低至少20个百分点"
    unmatched = diagnostic([[1, 0, 0, 0, 0, 0]], [[1, 0, 0, 0, 0, 0]])
    assert unmatched["北交所覆盖率"] is None
    assert unmatched["末日不在市组覆盖差"] is None
    assert unmatched["末日状态事后诊断"] == "可比权重不足一万"
    with pytest.raises(ValueError, match="超出"):
        diagnostic([[1, 2, 0, 0, 0, 0]], [[1, 1, 0, 0, 0, 0]])


def test_market_population_spans_calendar_year_without_unlisted_padding(tmp_path):
    from ashare.data.field_populations import Populations, _daily, _fiscal

    w = SimpleNamespace(
        dates=np.array(["20251230", "20251231", "20260102", "20260105"]),
        symbols=np.array(["600001.SH", "830000.BJ", "000001.SZ"]),
        listed=np.array([[1, 0, 1], [1, 0, 1], [1, 1, 1], [1, 1, 0]], dtype=bool),
    )
    periods = {"2025": (0, 2), "2026": (2, 4)}
    windows = {
        y: SimpleNamespace(listed=w.listed[a:b]) for y, (a, b) in periods.items()
    }
    sample = SimpleNamespace(w=w, windows=windows, limits=periods)
    pop = Populations(sample)
    assert pop.base.tolist() == [[2, 0, 0, 2, 0, 0], [2, 0, 0, 1, 2, 0]]
    path = tmp_path / "fiscal.parquet"
    pl.DataFrame(
        dict(
            ts_code=w.symbols,
            first_date=["20251231", "20260105", "20251230"],
            last_date=["20260105", "20260105", "20260102"],
            value=[0.0, 1.0, -1.0],
        )
    ).write_parquet(path)
    counts = _fiscal(path, sample, pop.index)
    assert counts.tolist() == [[1, 0, 0, 2, 0, 0], [2, 0, 0, 1, 1, 0]]
    pop.counts["x"] = counts
    rows = [
        {"年份": "2025", "在市格数": 4, "有值格数": 3},
        {"年份": "2026", "在市格数": 5, "有值格数": 4},
    ]
    score = {"字段": "x"}
    pop.append(score, rows)
    assert (score["沪市覆盖率"], score["深市覆盖率"], score["北交所覆盖率"]) == (
        0.75,
        1.0,
        0.5,
    )
    assert rows[1]["深市末日不在市组有值"] == 1
    rows[0]["有值格数"] = 2
    with pytest.raises(ValueError, match="分市场有值数"):
        pop.append(score, rows)
    daily = tmp_path / "daily.parquet"
    pl.DataFrame(
        dict(ts_code=w.symbols, p=[None, 1.0, 0.0], q=[1.0, None, None])
    ).write_parquet(daily)
    observed = _daily(daily, ["p", "q"], w.symbols, pop.index)
    assert observed.tolist() == [[0, 0, 0, 1, 1, 0], [1, 0, 0, 0, 0, 0]]


def test_real_v2_files_verify_and_roundtrip(sample, tmp_path, monkeypatch):
    ds, root, provider = _archive_fixture(sample, tmp_path, monkeypatch)
    target = tmp_path / "out"
    report = publish(ds, target)
    assert report["format"] == EXTENDED
    assert report["quality"]["registered"] == report["fields"] == 8987
    assert report["quality"]["tiers"]["全空或常数"] > 5600
    assert report["quality"]["nonempty"] > 60
    public = target / "cn/stock_fields"
    key = read_pointer(public)
    release = public / key
    assert key == report["version"]
    assert validate_release(release, key)["shape"] == [4, 3]
    assert len(pl.read_csv(release / "quality.csv")) == 8987
    from bench.data.check_intraday import GROUPS as MINUTE_GROUPS
    from bench.data.check_intraday import verify as verify_intraday

    paths = {k: release / "equity" / k / "2026.parquet" for k in MINUTE_GROUPS}
    flags = pl.read_parquet(release / "audit/frequency/2026.parquet")
    intraday = verify_intraday(paths, flags=flags)
    changed = flags.with_columns(pl.col("volume_diff") ^ pl.lit(1, dtype=pl.UInt64))
    with pytest.raises(ValueError, match="区间与重算不同"):
        verify_intraday(paths, flags=changed)
    outside = flags.with_columns(pl.col("traded") | pl.lit(1 << 55, dtype=pl.UInt64))
    with pytest.raises(ValueError, match="额外区间标记"):
        verify_intraday(paths, flags=outside)
    with pytest.raises(ValueError, match="证券日"):
        verify_intraday(paths, flags=flags.clear())
    assert intraday["shared"] == 1
    assert intraday["only_one"] == intraday["only_five"] == 0
    assert intraday["minute_1"]["SZ"]["complete"] == 1
    assert intraday["frequency_check"]["SZ"]["am"]["comparable"] == 25
    assert intraday["frequency_check"]["SZ"]["pm"]["comparable"] == 24
    assert intraday["frequency_check"]["SZ"]["post"]["comparable"] == 0
    risks = pl.read_csv(release / "frequency_days.csv")
    assert risks["共有股票日"].to_list() == [1]
    assert risks["可比区间"].to_list() == [49]
    assert len(pl.read_csv(release / "report_audit.csv")) == 650
    for r in pl.read_csv(
        release / "report_audit.csv", infer_schema_length=None
    ).iter_rows(named=True):
        n, v = r["归档记录"], r["非空记录"]
        assert r["行覆盖率"] == (round(v / n, 10) if n else None)
        flags = set(r["质量标记"].split("、"))
        assert "仅核查" in flags
        assert ("整表无记录" in flags) == (not n)
        assert ("低覆盖" in flags) == (0 < 2 * v < n)
        assert ("全空" in flags) == (n > 0 and not v)
    # 前两表只提供行情和技术指标，周月线专有列在前一百行为空。须按完整目录识别类型。
    prices = pl.read_csv(release / "price_audit.csv", infer_schema_length=None)
    assert len(prices) == 170
    assert (
        prices.filter(
            (pl.col("核查表") == "tech_forward") & pl.col("原列").str.contains("qfq")
        ).height
        == 78
    )
    assert (
        prices.filter(
            (pl.col("核查表") == "check_week_adjusted") & (pl.col("原列") == "low_qfq")
        )["截止日晚于标签行数"].item()
        == 1
    )
    assert len(pl.read_csv(release / "columns.csv")) == 2323
    by_source = pl.read_csv(release / "source_columns.csv")
    assert len(by_source) == 7362
    assert by_source.select("分区源", "原列").n_unique() == 7362
    assert by_source["分区源"].n_unique() == 253
    latest = by_source.filter(pl.col("核对版本") == "分区最新")
    assert latest.height == 7322 and latest["分区源"].n_unique() == 247
    assert by_source.filter(pl.col("核对版本") == "面板输入").height == 40
    assert by_source.filter(pl.col("原列标记") == "整源无行").height > 0
    assert len(pl.read_csv(release / "scope.csv")) == 145
    distribution = pl.read_csv(
        release / "financial_checks.csv", infer_schema_length=None
    )
    assert distribution.height == 1892
    assert distribution.filter(pl.col("原115项") == "是").height == 115
    assert distribution["原科目有值组"].null_count() == 10
    assert (
        distribution.filter(pl.col("原科目有值组") == 0)["原科目同批冲突率"].count()
        == 0
    )
    assert (
        distribution.filter(pl.col("字段") == "fin_revenue_ytd")["原科目有值组"].item()
        == distribution.filter(pl.col("字段") == "fin_revenue_ttm")[
            "原科目有值组"
        ].item()
    )
    assert distribution.filter(pl.col("非空股票日") == 0)["P50"].count() == 0
    assert (
        prices.filter(
            (pl.col("核查表") == "tech_classic") & (pl.col("原列") == "close_hfq")
        )["最小值"].item()
        == 19
    )
    assert len(pl.read_csv(release / "annual.csv")) == 8987
    contexts = pl.read_csv(release / "context.csv", infer_schema_length=None)
    assert len(contexts) == 227
    assert len(contexts.filter(pl.col("类别") == "市场序列")) == 99
    for r in contexts.iter_rows(named=True):
        n, v = r["记录数"], r["非空"]
        assert r["表内覆盖率"] == (round(v / n, 10) if n else None)
        flags = set(r["质量标记"].split("、"))
        assert ("低覆盖" in flags) == (0 < 2 * v < n)
        assert ("整表无记录" in flags) == (not n)
        assert ("全空" in flags) == (n > 0 and not v)
        if r["类别"] == "市场序列":
            view = pl.read_parquet(
                release / r["文件"], columns=[r["列"], "available_on"]
            )
            used = len(view.drop_nulls())
            assert r["非空且有可用日"] == used
            assert r["非空且有可用日覆盖率"] == (round(used / n, 10) if n else None)
            assert ("含尚无可用日的观测" in flags) == (used < v)
        else:
            assert r["非空且有可用日"] is None and r["非空且有可用日覆盖率"] is None
    assert len(contexts.filter(pl.col("附表") != "flow_exceptions")) == 199
    exception_rows = contexts.filter(pl.col("附表") == "flow_exceptions")
    assert len(exception_rows) == 28
    assert set(exception_rows["类别"]) == {"资金流排除记录"}
    assert (
        exception_rows.filter(pl.col("列") == "audit_net_volume")["乘数"].item() == 100
    )
    assert (
        exception_rows.filter(pl.col("列") == "audit_net_amount")["乘数"].item()
        == 10000
    )
    fields = pl.read_csv(release / "fields.csv")
    ratios = fields.filter(pl.col("分组") == "pit_ratios")
    assert ratios.height == 10
    assert ratios["口径参考"].str.starts_with("https://").all()
    assert ratios["依赖归档"].str.len_chars().min() > 0
    runner = FakeOssRunner(tmp_path / "bucket")
    oss_sync.push("oss://test-bucket", scope="cn-panel", root=root, runner=runner)
    oss_sync.push("oss://test-bucket", scope="cn-fields", root=target, runner=runner)
    cloned = tmp_path / "download"
    oss_sync.pull(
        "oss://test-bucket", scope="cn-panel,cn-fields", root=cloned, runner=runner
    )
    reader = ad.open(cloned)
    assert reader.research_version == key
    freq = ad.minute_checks(reader, 2026)
    assert freq["comparable"].to_list() == [49]
    assert ad.minute_checks(reader, 2026, end_time="1500")["comparable"].item()
    assert not ad.minute_checks(reader, "2026", end_time="1510")["comparable"].item()
    with pytest.raises(ValueError, match="未登记"):
        ad.minute_checks(reader, 2025)
    with pytest.raises(ValueError, match="published"):
        ad.minute_checks(ds, 2026)
    from bench.data.check_extended_fields import verify

    verified = verify(reader, reader._published.folder, key)
    assert verified["quality"] == report["quality"]
    assert verified["annual_rows"] == 8987
    assert verified["objects"] == report["objects"]
    assert verified["size_bytes"] == report["bytes"]
    from bench.data.check_factor_scales import verify as verify_scales

    scales = verify_scales(reader._published)
    assert scales["fields"] == 301
    assert scales["version"] == key
    assert scales["any_year"] == {
        "呈百分秩特征": 0,
        "截面档位少": 0,
        "截面仅零一两档": 0,
    }
    assert reader.field_quality("tq_yoy_total_asset")["百分秩吻合日数"] == 0
    assert reader.field_quality("close")["百分秩吻合日数"] is None
    from bench.data.check_projection import compare

    projection = compare(ds, reader._published, step=1)
    assert projection["totals"]["fields"] == 8987
    assert (
        projection["totals"]["missing_diff"] == projection["totals"]["value_diff"] == 0
    )
    assert projection["errors"] == {}
    assert projection["totals"]["finite"] == verified["finite"]
    from bench.data.check_daily_flags import verify as verify_daily

    daily = verify_daily(ds, reader._published, with_source=True)
    assert reader.context_table("flow_exceptions").equals(
        ds.context_table("flow_exceptions")
    )
    counts = daily["source_flow"]["total"]
    assert counts["checked_values"] == 18 * (counts["standard"] + counts["excluded"])
    assert (
        counts["rows"]
        == counts["standard"] + counts["excluded"] + counts["outside"] + counts["blank"]
    )
    assert daily["close"]["total"]["unknown"] == 0
    assert daily["flow"]["total"]["comparable"] >= daily["flow"]["total"]["matched"]
    assert reader.field_quality("stk_high_shock_period_days")["有值日数"] == 1
    assert reader.field_quality("m5_close_1500")["有值日数"] == 1
    assert reader.panel(["m5_close_1500"], symbols=[S])["m5_close_1500"][0, 0] == 58
    assert reader.field_quality("cb_ta_macd_bfq")["筛选层"] == "全空或常数"
    assert reader.context_table("margin")["available_on"].to_list() == [DAYS[2]]
    for access in (ds, reader):
        assert ad.market_history(access, "margin", as_of=DAYS[1]).is_empty()
        assert ad.market_history(access, "margin", as_of=DAYS[2]).equals(
            access.context_table("margin")
        )
        for name in ("companies", "flow_exceptions"):
            with pytest.raises(ValueError, match="不可回填"):
                ad.market_history(access, name, as_of=DAYS[2])
    market = reader.context_table("margin_mkt_d")
    assert market["trade_amt_ratio"].item() == pytest.approx(0.082)
    assert market["maintenance_ratio"].item() == pytest.approx(2.8)
    assert reader.context_table("companies")["reg_capital"].item() == 50000.0
    funds = reader.context_table("fund_terms")
    assert funds["manager_count"].to_list() == [2.0, 2.0]
    assert funds["issue_amount"].to_list() == [1.2e8, 1.2e8]
    assert funds["m_fee"].to_list() == [0.0048, 0.0048]
    fee = pl.read_csv(release / "context.csv", infer_schema_length=None).filter(
        (pl.col("附表") == "fund_terms") & (pl.col("列") == "m_fee")
    )
    assert fee.select("源单位", "单位", "乘数").row(0) == ("%", "比例", 0.01)
    assert funds["benchmark_chars"].to_list() == [4.0, 4.0]
    assert "management" not in funds and "benchmark" not in funds
    details = reader.context_table("bond_details")
    assert details["maturity_gap"].item() == 0
    assert details["underwriter_count"].item() == 1
    assert "lead_underwriter" not in details and "guarantor" not in details
    assert reader.audit_reports("income", 11, ["revenue"])["revenue"].item() == 18.0
    for d in (reader, ds):
        seats = d.context_table("seat_directory")
        assert seats.height == 1 and seats.select(
            "active", "matched", "matched_share", "mean_seats", "max_seats"
        ).row(0) == (4.0, 3.0, 0.75, 1.0, 2.0)
        assert (
            "私有说明" not in seats.write_json() and "甲机构" not in seats.write_json()
        )
        assert d.context_table("company_profiles")["introduction_chars"].item() == 4
        assert d.context_table("bond_status")["conv_stop_date"].item() is None
        assert d.context_table("bond_status")["delist_date"].item() == "20211231"
        assert d.context_table("bond_status")["maturity_date"].item() == "20301231"
        p = d.audit_prices("tech_forward", 2026, ["open_qfq", "amount", "total_mv"])
        assert p.select("open_qfq", "amount", "total_mv").row(0) == (
            4.0,
            3000.0,
            1000000.0,
        )
        x = d.audit_prices("check_week_adjusted", "2026", ["low_qfq", "pct_chg", "vol"])
        assert x.select(
            "trade_date", "calculation_end", "low_qfq", "pct_chg", "vol"
        ).row(0) == (DAYS[1], DAYS[3], 5.0, 0.02, 2000.0)
        assert "open_qfq" not in d.fields(include_research=True)
        with pytest.raises(ValueError, match="核查表"):
            d.audit_prices("tech_forward", "../raw")
        with pytest.raises(ValueError, match="核查列"):
            d.audit_prices("tech_forward", 2026, ["open_qfq", "open_qfq"])
        edu = d.panel(["manager_edu_graduate", "manager_edu_coverage"], symbols=[S])
        np.testing.assert_allclose(
            edu["manager_edu_graduate"][:, 0], [np.nan, 0.5, np.nan, np.nan]
        )
        np.testing.assert_allclose(
            edu["manager_edu_coverage"][:, 0], [np.nan, 0.5, np.nan, np.nan]
        )
    names = [
        "mf_net_amount",
        "m5_vol_0930",
        "m5_1000_vwap",
        "m5_volume_ok",
        "m5_rv",
        "fi_roic",
        "stk_high_shock_count",
        "stk_high_shock_period_days",
        provider,
        "cb_ta_macd_bfq",
    ]
    p = reader.panel(names, symbols=[S])
    baseline = ds.panel(names, symbols=[S])
    for name in names:
        np.testing.assert_array_equal(p[name], baseline[name])
    np.testing.assert_array_equal(p[provider][:, 0], [np.nan, 0.5, np.nan, np.nan])
    np.testing.assert_array_equal(
        p["stk_high_shock_period_days"][:, 0], [np.nan, np.nan, np.nan, 4.0]
    )
    from ashare.cli.data import field
    from ashare.cli.data import fields as list_fields

    monkeypatch.setenv("ASHARE_DATA_DIR", str(cloned))
    info = field(SimpleNamespace(name="stk_high_shock_period_days"))
    assert info["nonempty"] and info["quality"]["有值日数"] == 1
    assert not field(SimpleNamespace(name="cb_ta_macd_bfq"))["nonempty"]
    summary = list_fields(SimpleNamespace(summary=True))
    assert summary["count"] == 8987 and summary["tiers"] == report["quality"]["tiers"]
    assert summary["version"] == key
    assert summary["nonempty"] == report["quality"]["nonempty"]
    distinct = list_fields(SimpleNamespace(unique_values=True, names_only=True))[
        "items"
    ]
    assert distinct == sorted(set(distinct))
    assert (
        len(distinct)
        == summary["distinct_varying_expression"]
        == report["distinct_varying_expression"]
    )
    assert (
        summary["varying_expression"] - len(distinct)
        == report["duplicate_members"] - report["duplicate_groups"]
    )
    assert report["duplicate_groups"] > 0
    assert "can_buy_open" not in distinct and "can_sell_open" not in distinct
    assert summary["recent_cross_section"] == summary["cross_section"] == 0
    assert sum(summary["groups"].values()) == 8987
    assert summary["groups"]["minute_5"] == 480
    assert (
        sum(v for k, v in summary["groups"].items() if k.startswith("minute_1")) == 1781
    )
    assert summary["groups"]["fund_period"] == 22
    assert summary["flags"]["全空"] + summary["nonempty"] == 8987
    missing = list_fields(
        SimpleNamespace(
            group=["fund_period", "cyq_chips"], require_flag=["全空"], names_only=True
        )
    )
    assert set(missing["items"]) == set(GROUPS["fund_period"].items) | set(
        GROUPS["cyq_chips"].items
    )
    prices_only = list_fields(
        SimpleNamespace(
            group=["minute_5"],
            require_flag=["分时切片", "宜核对分钟量额"],
            exclude_flag=["全空"],
            names_only=True,
        )
    )["items"]
    assert "m5_close_1500" in prices_only and "m5_rv" not in prices_only
    caution = list_fields(
        SimpleNamespace(require_flag=["切片价格需配成交量"], names_only=True)
    )["items"]
    assert len(caution) == 4 * (271 + 55)
    assert {"m1_high_0931", "m5_open_1500"}.issubset(caution)
    assert all("_vol_" not in k and "_amount_" not in k for k in caution)
    assert "m1_vol_0931" in reader.field_quality("m1_high_0931")["注意事项"]
    remaining = list_fields(SimpleNamespace(exclude_flag=["全空"], summary=True))
    assert remaining["count"] == summary["nonempty"]
    assert list_fields(SimpleNamespace(min_train=0.01, summary=True))["count"] == 0
    from ashare.cli.data import CLIError

    with pytest.raises(CLIError, match="不存在字段组"):
        list_fields(SimpleNamespace(group=["not_registered"]))
    with pytest.raises(CLIError, match="未出现质量标记"):
        list_fields(SimpleNamespace(exclude_flag=["没有的标记"]))
    varying = list_fields(SimpleNamespace(varying_only=True, names_only=True))["items"]
    assert len(varying) == summary["varying_expression"] > 0
    assert {"can_buy_open", "can_sell_open", "cb_ta_macd_bfq"}.isdisjoint(varying)
    excluded = list_fields(SimpleNamespace(tier="全空或常数", names_only=True))["items"]
    assert "cb_ta_macd_bfq" in excluded and not set(excluded).intersection(varying)
    assert (
        list_fields(SimpleNamespace(min_recent_cs_days=60, names_only=True))["items"]
        == []
    )
    dense = list_fields(SimpleNamespace(min_recent=0.8, names_only=True))["items"]
    assert "close" in dense and "stk_high_shock_period_days" not in dense
    with pytest.raises(KeyError):
        reader.context_table("../raw")
    (release / "equity/private").mkdir()
    with pytest.raises(ValueError, match="白名单"):
        validate_release(release, key)


def test_group_check_rate_uses_eligible_observations_and_keeps_missing():
    from ashare.data.field_quality import _group_checks

    row = {
        "字段": "mf_buy_medium_amount",
        "分组": "moneyflow",
        "质量标记": "未触发阈值",
        "非恒定": 1,
        "训练期TOP1800覆盖率": 1.0,
        "近252日覆盖率": 1.0,
        "筛选层": "高覆盖候选",
    }
    ones = [("2019", 0, 0), ("2020", 99, 6), ("2021", 100, 5), ("2022", 200, 11)]
    items = [{"年份": y} for y, _, _ in ones]
    samples = {y: SimpleNamespace(count=n, zeros=z, low=0, high=1) for y, n, z in ones}
    _group_checks(row, items, {"mf_reconciled": samples})
    assert row["组核对异常年份"] == "2022"
    assert row["组可核对格数"] == 399
    assert row["组通过格数"] == 377
    assert row["组通过率"] == round(377 / 399, 10)
    assert items[0]["组通过率"] is None
    assert items[1]["组核对标记"] == "不足百例"
    assert items[2]["组核对标记"] == ""
    assert items[3]["组核对标记"] == row["质量标记"] == "组核对偏差集中"
    assert row["筛选层"] == "需复核"
    samples["2021"].high = 3
    with pytest.raises(ValueError, match="组核对标记"):
        _group_checks(row, items, {"mf_reconciled": samples})


def test_independent_checker_rejects_duplicate_and_off_axis_records(sample, tmp_path):
    from bench.data.check_extended_fields import Grid

    _, root = sample
    grid = Grid(ad.open(root, stock_fields="raw"))
    dest = tmp_path / "test.parquet"
    pl.DataFrame(
        {"trade_date": [DAYS[0]] * 2, "ts_code": [S] * 2, "x": [1.0, 2.0]}
    ).write_parquet(dest)
    with pytest.raises(ValueError, match="重复证券日"):
        grid.daily(dest, "2026", ["x"], batch_size=1)
    pl.DataFrame(
        dict(
            ts_code=[S] * 2,
            first_date=[DAYS[0], DAYS[1]],
            last_date=[DAYS[1], DAYS[2]],
            value=[1.0, 2.0],
        )
    ).write_parquet(dest)
    with pytest.raises(ValueError, match="重叠区间"):
        grid.fiscal(dest)
    pl.DataFrame(
        dict(ts_code=[S], first_date=[DAYS[0]], last_date=["20260104"], value=[1.0])
    ).write_parquet(dest)
    with pytest.raises(ValueError, match="不在面板轴"):
        grid.fiscal(dest)


def test_replaced_chip_probe_must_have_pre_switch_evidence(tmp_path):
    from ashare.data.equity_sync import plan

    old, new = "300114.SZ", "302132.SZ"
    labels = {"2025": [old, new]}

    def required(name):
        return {k for k, _ in plan(name, "20250101", "20251231", [], [], listed=labels)}

    expected = required("cyq_chips")
    assert expected == {"2025_" + new}
    assert required("factor_value") == {"2025_" + new, "2025_" + old}
    missing = {
        "status": "failed",
        "partition": "2025_" + old,
        "refresh_error": {"category": "api_error", "detail": "指定数据不存在"},
    }

    def evidence(version):
        return field_sources._old_chip_probe(missing, expected, version)

    assert not evidence({})
    dest = tmp_path / "alias.parquet"
    versions = {"2025_" + new: (SimpleNamespace(path=dest, rows=1),)}
    pl.DataFrame({"ts_code": [new], "trade_date": ["20250217"]}).write_parquet(dest)
    assert not evidence(versions)
    pl.DataFrame({"ts_code": [new], "trade_date": ["20250214"]}).write_parquet(dest)
    assert evidence(versions)
    assert not field_sources._old_chip_probe(
        missing, required("factor_value"), versions
    )
    assert not field_sources._old_chip_probe(
        missing | {"refresh_error": {"category": "network"}}, expected, versions
    )


@pytest.mark.parametrize(
    "name,unit,bad,tag",
    [
        ("express_is_audit", "标记", 2, "标记越界"),
        ("margin_short_repay", "股", -10, "非预期负值"),
        ("premarket_limit_up", "元/股", 999999.999, "疑似占位价格"),
        ("fi_assets_turn", "次", 999999, "量级偏大"),
        ("chip_winner", "比例", 1.5, "占比越界"),
    ],
)
def test_unit_anomalies_survive_with_year_mark(name, unit, bad, tag):
    days = np.array(["20200102", "20200103"])
    grid = SimpleNamespace(
        domains={"2020": dict(count=2, top=2, recent=2)},
        windows={"2020": SimpleNamespace(dates=days)},
        w=SimpleNamespace(end=days[-1], symbols=np.arange(1)),
    )
    s = Summary(
        count=2,
        top=2,
        recent=2,
        days=2,
        widest=1,
        low=min(bad, 1.0),
        high=max(bad, 1.0),
        first=days[0],
        last=days[1],
    )
    meta = {"字段": name, "单位": unit, "注意事项": "", "类别": "测试", "分组": "test"}
    r, annual = quality(meta, grid, {"2020": s})
    assert r["非空格数"] == 2
    assert r["数值异常年份"] == "2020"
    assert tag in r["质量标记"] and tag in annual[0]["数值标记"]
    assert r["筛选层"] == "需复核"


def test_cross_section_combines_batches_without_equating_time_variation():
    days = np.array(["20230103", "20230104", "20230105"])
    s = Summary()
    recent = np.array([False, True, True])
    for x in [3.0, np.nextafter(3.0, 4.0)]:
        pos = np.repeat(np.arange(3), 11)
        v = np.repeat([0.0, 1.0, x], 11)
        s.add(v, days, pos, np.ones(len(v), bool), recent[pos])
    result = s.record()
    assert result["count"] == 66 and result["ge20"] == 3
    assert result["varying20"] == result["recent20"] == 1
    assert result["varying100"] == 0
    grid = SimpleNamespace(
        domains={"2023": dict(count=66, top=66, recent=44)},
        windows={"2023": SimpleNamespace(dates=days)},
        w=SimpleNamespace(end=days[-1], symbols=np.arange(22)),
    )
    flat = Summary()
    pos = np.repeat(np.arange(3), 22)
    flat.add(pos.astype(float), days, pos, np.ones(66, bool), recent[pos])
    meta = {
        "字段": "close",
        "单位": "元/股",
        "注意事项": "",
        "类别": "基础行情",
        "分组": "base",
    }
    row, _ = quality(meta, grid, {"2023": Summary(**flat.record())})
    assert (
        row["非恒定"]
        and "无可区分截面" in row["质量标记"]
        and row["筛选层"] != "高覆盖候选"
    )
