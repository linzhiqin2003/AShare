"""扩展字段按需版本化 mmap 缓存：逐位一致、跨会话命中、防篡改与磁盘预算淘汰。"""

from __future__ import annotations

import numpy as np
import pytest

import ashare.data as ad
from ashare.data import clear_field_cache, oss_sync
from ashare.data.field_cache import CACHE_DIR_NAME
from test.data.test_stock_fields import S, push, release, sample  # noqa: F401


def test_published_mmap_cache_hits_parity_and_invalidation(
    tmp_path,
    release,  # noqa: F811
    monkeypatch,
):
    _, run = push(release, tmp_path)

    dst = tmp_path / "client"
    oss_sync.pull("oss://test-bucket", scope="cn-panel,cn-fields", root=dst, runner=run)

    # 1. 首次读取（关闭缓存）得到基准真值
    monkeypatch.setenv("ASHARE_FIELD_CACHE_MB", "0")
    ds_ref = ad.open(dst, stock_fields="published")
    p_ref = ds_ref.panel(
        ["fi_profit_dedt", "mf_net_main_amount", "mf_reconciled"],
        include_actions=False,
    )
    ref_fin = p_ref["fi_profit_dedt"].copy()
    ref_mf = p_ref["mf_net_main_amount"].copy()
    ref_rec = p_ref["mf_reconciled"].copy()

    # 2. 开启缓存：首读冷启动写入 .mmap_cache，次读（新 open 实例）直接命中 mmap
    monkeypatch.setenv("ASHARE_FIELD_CACHE_MB", "64")
    ds1 = ad.open(dst, stock_fields="published")
    p1 = ds1.panel(
        ["fi_profit_dedt", "mf_net_main_amount", "mf_reconciled"],
        include_actions=False,
    )
    a1_fin = p1["fi_profit_dedt"]
    a1_mf = p1["mf_net_main_amount"]
    assert np.array_equal(a1_fin, ref_fin, equal_nan=True)
    assert np.array_equal(a1_mf, ref_mf, equal_nan=True)
    assert np.array_equal(p1["mf_reconciled"], ref_rec, equal_nan=True)

    cache_dir = dst / "cn" / "stock_fields" / CACHE_DIR_NAME
    cached_files = list(cache_dir.rglob("*.npy"))
    assert len(cached_files) >= 3

    # 模拟新进程重新打开：全量读与子窗口切片均命中 mmap 缓存
    ds2 = ad.open(dst, stock_fields="published")
    p2 = ds2.panel(
        ["fi_profit_dedt", "mf_net_main_amount"],
        start=str(p_ref.dates[2]),
        end=str(p_ref.dates[-2]),
        include_actions=False,
    )
    assert np.array_equal(p2["fi_profit_dedt"], ref_fin[2:-1], equal_nan=True)
    assert np.array_equal(p2["mf_net_main_amount"], ref_mf[2:-1], equal_nan=True)
    st = ds2.fields_status()["mmap_cache"]
    assert st["hits"] >= 2
    assert st["misses"] == 0

    # 3. 即使已热缓存，底层 Parquet 被篡改仍必须被校验拦截
    version = ds2._published.version
    tampered = (
        dst / "cn" / "stock_fields" / version / "financial" / "fi_profit_dedt.parquet"
    )
    original_bytes = tampered.read_bytes()
    tampered.write_bytes(original_bytes + b"x")
    try:
        ds3 = ad.open(dst, stock_fields="published")
        p3 = ds3.panel(["fi_profit_dedt"], include_actions=False)
        with pytest.raises(ValueError, match="校验失败"):
            _ = p3["fi_profit_dedt"]
    finally:
        tampered.write_bytes(original_bytes)

    # 4. 清理缓存接口工作正常
    freed = clear_field_cache(dst / "cn" / "stock_fields")
    assert freed > 0
    assert not cache_dir.exists()
