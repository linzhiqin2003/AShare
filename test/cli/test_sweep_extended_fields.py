"""验证 alpha sweep（CPU / --gpu / --gpu-full）无缝消费 cn-fields 扩展字段与局部缺组提示。"""

from __future__ import annotations

import math
from pathlib import Path

import polars as pl
import pytest

import ashare.data as ad
from ashare.data import oss_sync
from ashare.data.catalog import FINANCIAL, STATEMENTS
from ashare.data.export_fields import export
from ashare.data.pit_fields import PIT_FIELDS
from ashare.data.research_sync import research_root
from ashare.data.sources import FetchResult
from ashare.data.store import Store
from ashare.factor.mining.gpu import available
from test.data.test_moneyflow import flow
from test.data.test_oss_sync import FakeOssRunner
from test.data.test_stock_fields_subset_and_compat import _extend_base_panel
from test.fixtures.synthetic_datadir import copy_datadir

OK, WHY = available()
needs_gpu = pytest.mark.skipif(not OK, reason=f"GPU 不可用：{WHY}")


def _build_published_from_synthetic(synthetic, tmp_path: Path):
    """基于合成全周期数据根构造带财报 + 资金流的 cn-fields 虚拟 OSS 发布包。"""
    src = copy_datadir(synthetic, tmp_path / "source")
    ds_src = ad.open(src.root)
    base_panel = ds_src.panel(["amount"], include_actions=False)
    dates = [str(d) for d in base_panel.dates]
    symbols = [str(s) for s in base_panel.symbols]
    amount = base_panel["amount"]
    rstore = Store(research_root(src.root))

    # 写入覆盖样本期内全部年份四个季度的六张财务表（含 4/5 类），确保单季/TTM/YoY 全非空
    years = sorted({d[:4] for d in dates})
    all_years = sorted({int(years[0]) - 2, int(years[0]) - 1, *(int(y) for y in years)})
    quarters = [
        ("0331", "0425", 1.0),
        ("0630", "0825", 2.1),
        ("0930", "1025", 3.3),
        ("1231", "0315", 4.6),
    ]
    n = len(symbols)
    for source in FINANCIAL:
        src_cols = sorted({f.column for f in PIT_FIELDS.values() if f.source == source})
        wrote_extra = False
        for y in all_years:
            for q_end, ann_md, mult in quarters:
                period = f"{y}{q_end}"
                ann_y = y + 1 if q_end == "1231" else y
                ann = f"{ann_y}{ann_md}"
                cols: dict[str, list] = {
                    "ts_code": symbols,
                    "ann_date": [ann] * n,
                    "end_date": [period] * n,
                    "update_flag": ["0"] * n,
                }
                if source in STATEMENTS:
                    cols.update(
                        f_ann_date=[ann] * n,
                        comp_type=["1"] * n,
                        report_type=["1"] * n,
                    )
                for c_idx, col_name in enumerate(src_cols):
                    cols[col_name] = [
                        float(((c_idx + 1) * 10.0 + i + 1) * mult) for i in range(n)
                    ]
                if source == "fina_indicator":
                    cols["profit_dedt"] = [1e8 * (i + 1) * mult for i in range(n)]
                    cols["roic"] = [5.0 + i * 1.5 for i in range(n)]
                rstore.write(
                    source,
                    period,
                    {},
                    FetchResult(pl.DataFrame(cols), f"{ann_y}-01-01T08:00:00Z", 1),
                )
                if source in STATEMENTS and not wrote_extra:
                    for kind, suffix in (("4", "_restated"), ("5", "_original")):
                        kcols = dict(cols, report_type=[kind] * n)
                        rstore.write(
                            source + suffix,
                            period,
                            {},
                            FetchResult(
                                pl.DataFrame(kcols), f"{ann_y}-01-01T08:00:00Z", 1
                            ),
                        )
                    wrote_extra = True

    # 写入覆盖全部交易日（与日成交额严格对账）的资金流
    for row_idx, day in enumerate(dates):
        mf_rows = []
        for s_idx, sym in enumerate(symbols):
            amt_yuan = float(amount[row_idx, s_idx])
            if not math.isfinite(amt_yuan) or amt_yuan <= 0:
                continue
            amt_wan = amt_yuan / 10000.0
            bias = ((s_idx % 7) - 3) * 0.04
            buy_lg = amt_wan * (0.25 + bias)
            sell_lg = amt_wan * (0.25 - bias)
            buy_sm = amt_wan - buy_lg
            sell_sm = amt_wan - sell_lg
            mf_rows.append(
                flow(
                    sym,
                    day,
                    buy_sm_amount=buy_sm,
                    sell_sm_amount=sell_sm,
                    buy_lg_amount=buy_lg,
                    sell_lg_amount=sell_lg,
                    net_mf_amount=buy_lg - sell_lg,
                )
            )
        if mf_rows:
            rstore.write(
                "moneyflow",
                day,
                {},
                FetchResult(pl.DataFrame(mf_rows), f"{day}T10:00:00Z", 1),
            )

    ds_ready = ad.open(src.root)
    staging = tmp_path / "staging"
    summary = export(ds_ready, staging)
    bucket = tmp_path / "bucket"
    runner = FakeOssRunner(bucket)
    oss_sync.push("oss://test-bucket", scope="cn-panel", root=src.root, runner=runner)
    oss_sync.push("oss://test-bucket", scope="cn-fields", root=staging, runner=runner)

    client_root = tmp_path / "client"
    oss_sync.pull(
        "oss://test-bucket", scope="cn-panel", root=client_root, runner=runner
    )
    return client_root, runner, summary["version"], dates[-1]


def test_alpha_sweep_extended_fields_cpu_subset_hint_and_compat(
    cli, synthetic, tmp_path, monkeypatch
):
    client_root, runner, _, last_day = _build_published_from_synthetic(
        synthetic, tmp_path
    )
    platform_root = tmp_path / "platform"
    monkeypatch.setenv("ASHARE_DATA_DIR", str(client_root))
    monkeypatch.setenv("ASHARE_PLATFORM_DIR", str(platform_root))

    # 1. 仅拉取 meta 子集，跑含财报字段的 alpha sweep 应返回退出码 2 且提示拉取 financial
    oss_sync.pull(
        "oss://test-bucket",
        scope="cn-fields",
        root=client_root,
        runner=runner,
        fields_groups="meta",
    )
    code, _, errors = cli(
        "alpha",
        "sweep",
        "--expr",
        "rank(fi_profit_dedt)",
        "--universe",
        "ALL",
        "--neutralize",
        "none",
        "--decay",
        "0",
        "--no-sub-universes",
        "--threads",
        "2",
        "--workers",
        "1",
    )
    assert code == 2
    err = errors[-1]
    assert err["error"] == "data_unavailable"
    assert "financial" in err["message"]
    assert "--fields-groups financial" in err["hint"]

    # 2. 模拟底板日更推进两天后叠加拉取 core（财报 + 资金流），跑 CPU sweep 应成功产出
    next_year = str(int(last_day[:4]) + 1)
    _extend_base_panel(
        client_root / "cn/panel",
        [f"{next_year}0102", f"{next_year}0103"],
        "688888.SH",
    )
    oss_sync.pull(
        "oss://test-bucket",
        scope="cn-fields",
        root=client_root,
        runner=runner,
        fields_groups="core",
    )
    code, out, _ = cli(
        "alpha",
        "sweep",
        "--expr",
        "rank(fi_profit_dedt)",
        "--expr",
        "rank(keep_where(mf_reconciled, mf_net_main_amount / amount))",
        "--universe",
        "ALL",
        "--neutralize",
        "none,industry",
        "--decay",
        "0",
        "--no-sub-universes",
        "--threads",
        "2",
        "--workers",
        "1",
    )
    assert code == 0, cli.failures
    data = out["data"]
    assert data["total_sims"] == 4
    assert data["passed_count"] >= 2
    assert len(data["survivors"]) >= 2


@needs_gpu
def test_alpha_sweep_extended_fields_gpu_and_gpu_full_match_cpu(
    cli, synthetic, tmp_path, monkeypatch
):
    client_root, runner, _, _ = _build_published_from_synthetic(synthetic, tmp_path)
    platform_root = tmp_path / "platform"
    monkeypatch.setenv("ASHARE_DATA_DIR", str(client_root))
    monkeypatch.setenv("ASHARE_PLATFORM_DIR", str(platform_root))
    oss_sync.pull(
        "oss://test-bucket",
        scope="cn-fields",
        root=client_root,
        runner=runner,
        fields_groups="core",
    )
    common = [
        "--expr",
        "rank(fi_profit_dedt)",
        "--expr",
        "rank(keep_where(mf_reconciled, mf_net_main_amount / amount))",
        "--universe",
        "ALL",
        "--neutralize",
        "none,industry",
        "--decay",
        "0,4",
        "--no-sub-universes",
        "--threads",
        "2",
        "--workers",
        "1",
    ]
    code_cpu, out_cpu, _ = cli("alpha", "sweep", *common)
    assert code_cpu == 0, cli.failures

    code_gpu, out_gpu, errs_gpu = cli(
        "alpha", "sweep", "--gpu", "--gpu-top", "8", *common
    )
    assert code_gpu == 0, (errs_gpu, cli.failures)
    assert out_gpu["data"]["gpu"]["gpu_screened"] == 8
    assert out_gpu["data"]["gpu"]["fallback_count"] == 0

    code_full, out_full, errs_full = cli(
        "alpha", "sweep", "--gpu-full", "--cpu-verify", "all", *common
    )
    assert code_full == 0, (errs_full, cli.failures)
    ginfo = out_full["data"]["gpu"]
    assert ginfo["gpu_backtested"] == 8
    ver = ginfo["verification"]
    assert ver["cpu_only_passed"] == 0 and ver["gpu_only_passed"] == 0
    assert ver["max_abs_sharpe"] is None or ver["max_abs_sharpe"] < 1e-3
    assert [
        (r["expr"], r["neutralize"], r["decay"]) for r in out_full["data"]["survivors"]
    ] == [
        (r["expr"], r["neutralize"], r["decay"]) for r in out_cpu["data"]["survivors"]
    ]
    for a, b in zip(
        out_full["data"]["survivors"], out_cpu["data"]["survivors"], strict=True
    ):
        assert math.isclose(a["is"]["sharpe"], b["is"]["sharpe"], abs_tol=1e-9)
