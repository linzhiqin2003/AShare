"""重复报价核查的成组、特殊值与跨停牌边界。"""

from collections import Counter

import numpy as np
import pytest

from ashare.data import fund_verify as m

FIELDS = ("open", "high", "low", "close", "volume", "amount")


def run(tmp_path, has, fields):
    np.save(tmp_path / "has_quote.npy", has)
    for k, data in fields.items():
        np.save(tmp_path / f"{k}.npy", data)
    return m.check_duplicate_quotes(
        tmp_path,
        dict(
            dates=[str(i) for i in range(len(has))],
            symbols=[f"{j:06d}.SH" for j in range(has.shape[1])],
        ),
        "基金",
    )


def test_load_volume_once_even_without_matching_amounts(tmp_path, monkeypatch):
    loads = Counter()
    orig = m._load

    def counted(path, name):
        loads[name] += 1
        return orig(path, name)

    monkeypatch.setattr(m, "_load", counted)
    shape = (32, 80)
    fields = {k: np.ones(shape) for k in FIELDS}
    fields["amount"] = np.arange(np.prod(shape), dtype=float).reshape(shape)
    assert run(tmp_path, np.ones(shape, dtype=bool), fields)["verdict"] == "pass"
    assert loads == Counter(("has_quote", *FIELDS))


@pytest.mark.parametrize("width", [5, 128])
def test_groups_are_exact_stable_and_allow_a_trading_gap(tmp_path, width):
    shape = (6, width)
    has = np.ones(shape, bool)
    has[2:4, 1:4] = False
    fields = {k: np.ones(shape) for k in FIELDS}
    amount = np.arange(np.prod(shape), dtype=float).reshape(shape)
    amount[:, 1:4] = [0.0, -0.0, +0.0]
    # 第 0 日第 0 列也是零，与这 3 列另外产生 3 个单日巧合。
    fields["amount"] = amount
    fields["close"][5, 2] = np.nextafter(1.0, 2.0)
    result = run(tmp_path, has, fields)
    assert result["failed"] == 3
    assert result["details"]["single_day_matches"] == 13
    assert result["details"]["pairs_with_matches"] == 6
    assert [row["same_days"] for row in result["details"]["examples"]] == [3, 4, 3]
    assert all(row["common_days"] == 4 for row in result["details"]["examples"])


@pytest.mark.parametrize("key", FIELDS)
def test_nan_is_not_a_match(tmp_path, key):
    fields = {k: np.ones((3, 2)) for k in FIELDS}
    fields[key][:] = np.nan
    r = run(tmp_path, np.ones((3, 2), bool), fields)
    assert r["verdict"] == "pass"
    assert r["details"]["single_day_matches"] == 0


def test_same_promotion_as_stacking_all_six_values(tmp_path):
    fields = {k: np.ones((2, 2)) for k in FIELDS}
    fields["amount"] = np.array([[2**53, 2**53 + 1]] * 2, dtype=np.int64)
    result = run(tmp_path, np.ones((2, 2), bool), fields)
    assert result["failed"] == 1
    assert result["details"]["examples"][0]["same_days"] == 2
