"""按组/按年按需拉取 cn-fields 及与 cn-panel 日更向前演化兼容的回归测试。"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

import ashare.data as ad
from ashare.data import oss_sync
from ashare.data.stock_fields import (
    EXTENDED,
    MINUTE_GROUPS,
    SUBSET_FILE,
    Published,
    _files,
    parse_fields_years,
    resolve_subset_keys,
)
from test.data.test_stock_fields import DAYS, OTHER, S, push, release, sample  # noqa: F401


def _fake_v2_meta(years=("2022", "2023", "2024")):
    all_keys = _files(list(years), EXTENDED)
    dummy = {"size": 12, "sha256": "0" * 64}
    return {
        "format": EXTENDED,
        "policy": "disclosed",
        "max_age_days": 270,
        "years": list(years),
        "panel_version": "a" * 64,
        "files": {k: dummy for k in sorted(all_keys)},
    }


def test_parse_fields_years_and_v2_presets():
    avail = ["2020", "2021", "2022", "2023", "2024"]
    assert parse_fields_years(None, avail) == avail
    assert parse_fields_years("2021:2023", avail) == ["2021", "2022", "2023"]
    assert parse_fields_years("2020,2023:2024", avail) == ["2020", "2023", "2024"]
    with pytest.raises(ValueError, match="年份"):
        parse_fields_years("2018", avail)
    with pytest.raises(ValueError, match="倒置"):
        parse_fields_years("2024:2022", avail)

    meta = _fake_v2_meta(("2022", "2023", "2024"))
    meta_keys, meta_info = resolve_subset_keys(meta, groups="meta")
    assert not meta_info["complete"]
    assert "fields.csv" in meta_keys and "quality.csv" in meta_keys
    assert not any(k.endswith(".parquet") for k in meta_keys)

    core_keys, core_info = resolve_subset_keys(meta, groups="core", years="2023:2024")
    assert "financial/fi_roic.parquet" in core_keys
    assert "moneyflow/2023.parquet" in core_keys
    assert "moneyflow/2024.parquet" in core_keys
    assert "moneyflow/2022.parquet" not in core_keys
    assert not any(k.startswith("equity/") for k in core_keys)
    assert core_info["years"] == ["2023", "2024"]

    nm_keys, nm_info = resolve_subset_keys(meta, groups="non-minute", years="2024")
    assert not nm_info["complete"]
    assert "equity/cyq_perf/2024.parquet" in nm_keys
    assert "equity/cyq_perf/2023.parquet" not in nm_keys
    assert not any(
        k.startswith("equity/") and k.split("/")[1] in MINUTE_GROUPS for k in nm_keys
    )

    min_keys, _ = resolve_subset_keys(meta, groups="minute", years="2024")
    assert "equity/minute_5/2024.parquet" in min_keys
    assert "audit/frequency/2024.parquet" in min_keys
    assert "equity/cyq_perf/2024.parquet" not in min_keys

    single_keys, _ = resolve_subset_keys(
        meta, groups="cyq_perf,financial:fi_roic", years="2024"
    )
    assert "equity/cyq_perf/2024.parquet" in single_keys
    assert "financial/fi_roic.parquet" in single_keys
    assert "financial/fin_assets.parquet" not in single_keys

    all_keys, all_info = resolve_subset_keys(meta, groups="all")
    assert all_info["complete"] and all_keys == set(meta["files"])

    with pytest.raises(ValueError, match="未知字段分组"):
        resolve_subset_keys(meta, groups="nonexistent_group")


def test_subset_pull_meta_overlay_and_upgrade_to_complete(release, tmp_path):  # noqa: F811
    ds, _, _, folder = release
    remote, run = push(release, tmp_path)
    dst = tmp_path / "download"

    # 先同步基础面板 + 仅元数据子集
    oss_sync.pull("oss://test-bucket", scope="cn-panel", root=dst, runner=run)
    res_meta = oss_sync.pull(
        "oss://test-bucket",
        scope="cn-fields",
        root=dst,
        runner=run,
        fields_groups="meta",
    )
    assert res_meta[0]["status"] == "pulled"
    assert res_meta[0]["subset"] is True
    assert (dst / "cn/stock_fields" / folder.name / SUBSET_FILE).is_file()

    loaded = ad.open(dst)
    info = loaded.fields_status()
    assert info["available"] is True
    assert info["is_subset"] is True
    assert info["exact_panel_match"] is True
    assert info["groups"] == ["meta"]

    # 未拉取财报时给出精确命令提示
    with pytest.raises(FileNotFoundError, match="--fields-groups financial"):
        _ = loaded.panel(["fi_profit_dedt"])["fi_profit_dedt"]

    # 叠加拉取单列财报
    res_one = oss_sync.pull(
        "oss://test-bucket",
        scope="cn-fields",
        root=dst,
        runner=run,
        fields_groups="financial:fi_profit_dedt",
    )
    assert res_one[0]["files_pulled"] == 1
    assert res_one[0]["subset"] is True
    loaded2 = ad.open(dst)
    orig = ds.panel(["fi_profit_dedt"])["fi_profit_dedt"]
    got = loaded2.panel(["fi_profit_dedt"])["fi_profit_dedt"]
    np.testing.assert_array_equal(got, orig)

    # 未拉取资金流时精确提示 moneyflow
    with pytest.raises(FileNotFoundError, match="--fields-groups moneyflow"):
        _ = loaded2.panel(["mf_net_main_amount"])["mf_net_main_amount"]

    # 查看 oss status 应报告局部安装状态
    st = oss_sync.status("oss://test-bucket", scope="cn-fields", root=dst, runner=run)
    assert st[0]["synced"] == "yes"
    assert st[0]["subset"] is True

    # 叠加拉取 core（全部财报 + 资金流），对 v1 即覆盖全集，自动升级为完整版
    res_core = oss_sync.pull(
        "oss://test-bucket",
        scope="cn-fields",
        root=dst,
        runner=run,
        fields_groups="core",
    )
    assert res_core[0]["subset"] is False
    assert not (dst / "cn/stock_fields" / folder.name / SUBSET_FILE).exists()
    loaded3 = ad.open(dst)
    assert loaded3.fields_status()["is_subset"] is False
    np.testing.assert_array_equal(
        loaded3.panel(["mf_net_main_amount"])["mf_net_main_amount"],
        ds.panel(["mf_net_main_amount"])["mf_net_main_amount"],
    )


def _extend_base_panel(panel_root: Path, extra_dates: list[str], extra_symbol: str):
    """在本地 cn/panel 生成一个向前推进的新版本底板（模拟夜间日更 + 新股上市）。"""
    old_ver = json.loads((panel_root / "current.json").read_text())["version"]
    old_dir = panel_root / old_ver
    meta = json.loads((old_dir / "metadata.json").read_text())
    new_dates = [*meta["dates"], *extra_dates]
    new_symbols = sorted([*meta["symbols"], extra_symbol])
    new_meta = dict(meta)
    new_meta["dates"] = new_dates
    new_meta["symbols"] = new_symbols
    new_meta["shape"] = [len(new_dates), len(new_symbols)]
    new_ver = hashlib.sha256(
        json.dumps([old_ver, extra_dates, extra_symbol]).encode()
    ).hexdigest()
    new_meta["version"] = new_ver
    new_dir = panel_root / new_ver
    new_dir.mkdir(parents=True)
    # 搬运非 npy 文件（calendar/securities）
    for f in old_dir.iterdir():
        if f.suffix != ".npy" and f.name != "metadata.json":
            shutil.copy2(f, new_dir / f.name)
    old_syms = meta["symbols"]
    sym_map = [new_symbols.index(s) for s in old_syms]
    n_old_t = len(meta["dates"])
    for field_name in meta["fields"]:
        arr = np.load(old_dir / f"{field_name}.npy")
        fill = (
            False
            if arr.dtype == np.bool_
            else (0 if arr.dtype.kind in "iu" else np.nan)
        )
        out = np.full((len(new_dates), len(new_symbols)), fill, dtype=arr.dtype)
        for j, new_j in enumerate(sym_map):
            out[:n_old_t, new_j] = arr[:, j]
            if field_name in ("is_listed", "has_quote"):
                out[n_old_t:, new_j] = True
            elif field_name in (
                "close",
                "open",
                "high",
                "low",
                "vwap",
                "previous_close",
                "amount",
            ):
                out[n_old_t:, new_j] = arr[-1, j]
        # 新股在新增交易日上市
        new_sym_idx = new_symbols.index(extra_symbol)
        if field_name in ("is_listed", "has_quote"):
            out[n_old_t:, new_sym_idx] = True
        elif field_name in (
            "close",
            "open",
            "high",
            "low",
            "vwap",
            "previous_close",
            "amount",
        ):
            out[n_old_t:, new_sym_idx] = 10.0
        np.save(new_dir / f"{field_name}.npy", out)
    (new_dir / "metadata.json").write_text(
        json.dumps(new_meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (panel_root / "current.json").write_text(
        json.dumps({"version": new_ver}), encoding="utf-8"
    )
    return new_ver, new_meta


def test_panel_forward_evolution_compat_and_anti_tamper(release, tmp_path):  # noqa: F811
    ds, _, _, folder = release
    remote, run = push(release, tmp_path)
    dst = tmp_path / "download"
    oss_sync.pull("oss://test-bucket", scope="cn-panel", root=dst, runner=run)

    # 模拟底板日更推进两天（含跨进下一年）+ 新上市 1 只股票，然后才拉取 cn-fields
    next_year = str(int(DAYS[-1][:4]) + 1)
    extra_dates = [f"{next_year}0102", f"{next_year}0103"]
    new_ver, new_meta = _extend_base_panel(dst / "cn/panel", extra_dates, "688999.SH")

    pulled = oss_sync.pull(
        "oss://test-bucket",
        scope="cn-fields",
        root=dst,
        runner=run,
        fields_groups="core",
    )
    assert pulled[0]["status"] == "pulled"
    assert pulled[0]["exact_panel_match"] is False
    assert pulled[0]["behind_days"] == 2

    loaded = ad.open(dst)
    st = loaded.fields_status()
    assert st["available"] is True
    assert st["exact_panel_match"] is False
    assert st["coverage_end"] == DAYS[-1]
    assert st["behind_days"] == 2
    # 组合版本必须不同于原版号，防缓存串账
    assert loaded.research_version != folder.name
    assert loaded.research_version != new_ver

    # 读取含跨年新日与新股的扩展字段：历史区与原版逐位一致，超出覆盖末日及新股严格 NaN
    p = loaded.panel(["fi_profit_dedt", "mf_net_main_amount"], include_actions=False)
    orig_fin = ds.panel(["fi_profit_dedt"])["fi_profit_dedt"]
    orig_mf = ds.panel(["mf_net_main_amount"])["mf_net_main_amount"]
    sym_list = list(p.symbols)
    orig_syms = list(ds.panel(["close"]).symbols)
    new_idx = sym_list.index("688999.SH")
    for j, sym in enumerate(orig_syms):
        col = sym_list.index(sym)
        np.testing.assert_array_equal(
            p["fi_profit_dedt"][: len(DAYS), col], orig_fin[:, j]
        )
        np.testing.assert_array_equal(
            p["mf_net_main_amount"][: len(DAYS), col], orig_mf[:, j]
        )
    assert np.isnan(p["fi_profit_dedt"][len(DAYS) :, :]).all()
    assert np.isnan(p["mf_net_main_amount"][len(DAYS) :, :]).all()
    assert np.isnan(p["fi_profit_dedt"][:, new_idx]).all()
    assert np.isnan(p["mf_net_main_amount"][:, new_idx]).all()

    # 严格模式仍拒绝不完全匹配的底板
    strict = Published(dst / "cn/stock_fields", new_meta, strict_panel=True)
    assert strict.error is not None

    # 反篡改：若底板历史日期被改写或少了历史证券，必须拒绝打开
    bad_dates = dict(new_meta, dates=["19990101", *new_meta["dates"][1:]])
    assert Published(dst / "cn/stock_fields", bad_dates).error is not None
    bad_syms = dict(new_meta, symbols=[s for s in new_meta["symbols"] if s != S])
    assert Published(dst / "cn/stock_fields", bad_syms).error is not None
    shorter = dict(new_meta, dates=DAYS[:-1])
    assert Published(dst / "cn/stock_fields", shorter).error is not None
