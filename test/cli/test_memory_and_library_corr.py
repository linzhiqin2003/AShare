"""跨库正交去重（--max-library-corr）与探索记忆台账（ashare memory）端到端测试。"""

import pytest

from ashare.factor.mining.gpu import available as gpu_available


def test_sweep_max_library_corr_and_memory_ledger_cpu(cli):
    # 1. 入库一个换手波动率因子
    c0, o0, e0 = cli(
        "alpha",
        "run",
        "-ts_std(turnover, 20)",
        "--universe",
        "ALL",
        "--neutralize",
        "industry",
        "--weights-portfolio",
    )
    assert c0 == 0, (o0, e0)
    entry_id = o0["data"]["items"][0]["entry"]

    # 2. 跨库正交扫描：同一表达式应被库内相关拦截，正交表达式保留
    c1, o1, e1 = cli(
        "alpha",
        "sweep",
        "--expr",
        "-ts_std(turnover, 20)",
        "--expr",
        "rank(close / ts_delay(close, 5))",
        "--universe",
        "ALL",
        "--neutralize",
        "industry",
        "--decay",
        "0",
        "--max-turnover",
        "2.0",
        "--max-library-corr",
        "0.70",
        "--hypothesis",
        "验证短周期动量与换手波动率正交",
        "--family",
        "momentum_vs_vol",
        "--workers",
        "1",
        "--threads",
        "2",
    )
    assert c1 == 0, (o1, e1)
    assert o1["data"]["library_rejected"] >= 1
    survivors = o1["data"]["survivors"]
    assert all("-ts_std(turnover, 20)" not in s["expr"] for s in survivors)
    for row in survivors:
        assert "max_library_corr" in row
        assert row["max_library_corr"] is None or row["max_library_corr"] <= 0.70
        if row["nearest_library"] is not None:
            assert row["nearest_library"]["id"] == entry_id

    # 3. 探索记忆自动登记并计算 Bonferroni t 阈值
    cm, om, em = cli("memory", "status")
    assert cm == 0, (om, em)
    assert om["data"]["total_sessions"] == 1
    assert om["data"]["total_sims"] == 2
    assert om["data"]["unique_expressions"] == 2
    assert om["data"]["bonferroni_t_threshold"] > 2.0
    assert any(g["group"] == "base" for g in om["data"]["by_group"])
    assert any(f["family"] == "momentum_vs_vol" for f in om["data"]["by_family"])

    # 4. 查询探索日志并登记假设笔记
    cl, ol, el = cli("memory", "log", "--family", "momentum_vs_vol", "--limit", "10")
    assert cl == 0, (ol, el)
    assert ol["data"]["total"] == 1
    assert ol["data"]["items"][0]["hypothesis"] == "验证短周期动量与换手波动率正交"

    cn, on, en = cli(
        "memory",
        "note",
        "换手波动率在全池有效",
        "--family",
        "vol",
        "--status",
        "validated",
        "--notes",
        "样本内与验证期均稳健",
        "--entry",
        entry_id,
    )
    assert cn == 0, (on, en)
    assert on["data"]["id"].startswith("hyp-")
    assert on["data"]["entries"] == [entry_id]

    cm2, om2, em2 = cli("memory", "status")
    assert cm2 == 0, (om2, em2)
    assert len(om2["data"]["recent_hypotheses"]) == 1
    assert om2["data"]["recent_hypotheses"][0]["title"] == "换手波动率在全池有效"


def test_sweep_max_library_corr_gpu_full(cli):
    ok, reason = gpu_available()
    if not ok:
        pytest.skip(f"GPU 不可用：{reason}")
    c0, o0, e0 = cli(
        "alpha",
        "run",
        "-ts_std(turnover, 20)",
        "--universe",
        "ALL",
        "--neutralize",
        "industry",
        "--weights-portfolio",
    )
    assert c0 == 0, (o0, e0)

    c1, o1, e1 = cli(
        "alpha",
        "sweep",
        "--expr",
        "-ts_std(turnover, 20)",
        "--expr",
        "rank(close / ts_delay(close, 5))",
        "--universe",
        "ALL",
        "--neutralize",
        "industry",
        "--decay",
        "0",
        "--max-turnover",
        "2.0",
        "--max-library-corr",
        "0.70",
        "--gpu-full",
    )
    assert c1 == 0, (o1, e1)
    assert o1["data"]["library_rejected"] >= 1
    assert all(
        "-ts_std(turnover, 20)" not in s["expr"] for s in o1["data"]["survivors"]
    )
