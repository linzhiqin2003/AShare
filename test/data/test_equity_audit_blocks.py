"""独立核验需按日延续状态、逐格计数，并保持前 20 例的行列顺序。"""

import json
from datetime import date, timedelta
from types import SimpleNamespace

import numpy as np
import pytest

from ashare.data import verify_panel


def _panel(tmp_path, arrays):
    t, n = arrays["close"].shape
    ds = [(date(2024, 1, 1) + timedelta(days=i)).strftime("%Y%m%d") for i in range(t)]
    names = [f"S{j:04d}" for j in range(n)]
    folder = tmp_path / "panel" / "example"
    folder.mkdir(parents=True)
    (folder.parent / "current.json").write_text('{"version": "example"}')
    (folder / "metadata.json").write_text(
        json.dumps(dict(dates=ds, symbols=names, fields=list(arrays)))
    )
    for name, v in arrays.items():
        np.save(folder / name, v)
    return SimpleNamespace(root=tmp_path), ds, names


def _data(t=266, n=1024, dtype="f8"):
    one = np.ones((t, n), dtype=dtype)
    return dict(
        close=10 * one,
        is_listed=np.ones_like(one, bool),
        adj_factor=one.copy(),
        cash_dividend=np.zeros_like(one),
        split=one.copy(),
        action_source=np.zeros_like(one, np.uint8),
        open=10 * one,
        high=11 * one,
        low=9 * one,
        upper_limit=11 * one,
        lower_limit=9 * one,
        is_suspended=np.zeros_like(one, bool),
        has_quote=np.ones_like(one, bool),
        can_buy_open=np.ones_like(one, bool),
        can_sell_open=np.ones_like(one, bool),
    )


@pytest.mark.parametrize("dtype", ["f4", "f8"])
@pytest.mark.parametrize("start", [0, 3])
def test_cash_and_dilution_span_long_halt(tmp_path, dtype, start):
    data = _data(dtype=dtype)
    data["close"][1:260, 0] = np.nan
    data["close"][260:, 0] = 5.0
    # 首个除息日恰在单块边界，前收只能从窗口前（或首行）取得。
    change = start + 128
    data["cash_dividend"][change, 0] = 5
    data["action_source"][change, 0] = 1
    data["adj_factor"][change:, 0] = 2
    # 纯送转，公告比例 1，摊薄 k 为 0.9。
    at = start + 256
    data["split"][at, 1] = 2
    data["action_source"][at, 1] = 5
    data["adj_factor"][at:, 1] = 1.9
    store, dates, _ = _panel(tmp_path, data)
    report = verify_panel.audit_panel(store, dates[start:])
    assert report == {
        "status": "complete",
        "checked": 2,
        "failed": 0,
        "examples": [],
        "reconciliation": {
            "checked": 2,
            "failed": 0,
            "diluted_checked": 1,
            "diluted_failed": 0,
            "examples": [],
        },
    }


def test_audit_examples_count_every_error_in_date_column_order(tmp_path):
    data = _data()
    damaged = [(128, 1022), (128, 1023), (129, 1)] + [(260, i) for i in range(200)]
    for i, j in damaged:
        data["adj_factor"][i:, j] *= 1.25
        data["can_sell_open"][i, j] = False
        data["can_buy_open"][i, j] = False
    data["is_suspended"][175, 100] = True
    data["can_buy_open"][175, 100] = data["can_sell_open"][175, 100] = False
    store, dates, names = _panel(tmp_path, data)
    days = dates[1:-1]
    expected = [dict(symbol=names[j], date=dates[i]) for i, j in damaged[:20]]
    report = verify_panel.audit_panel(store, days)
    assert report["checked"] == report["failed"] == len(damaged)
    assert report["examples"] == expected
    check = report["reconciliation"]
    assert check["checked"] == check["failed"] == len(damaged)
    assert check["examples"] == [
        dict(**row, ratio=1.25, theta=1.0, source=0) for row in expected
    ]
    assert verify_panel.audit_open_masks(store, days) == dict(
        status="complete",
        checked=len(days) * len(names),
        failed=len(damaged),
        examples=expected,
    )


def test_audit_blocks_bound_scratch_while_covering_all_rows(tmp_path, monkeypatch):
    store, dates, _ = _panel(tmp_path, _data())
    seen = []
    check = verify_panel.audit_actions

    def capture(previous, *args, **kwargs):
        seen.append(previous.shape)
        return check(previous, *args, **kwargs)

    monkeypatch.setattr(verify_panel, "audit_actions", capture)
    assert verify_panel.audit_panel(store, dates)["failed"] == 0
    assert sum(t for t, _ in seen) == len(dates)
    assert all(t * n <= 131072 and n == 1024 for t, n in seen)


def test_mismatched_shapes_still_reach_tradability(tmp_path):
    data = _data()
    data["low"] = data["low"][:-1]
    store, dates, _ = _panel(tmp_path, data)
    with pytest.raises(ValueError, match="all inputs must have the same shape"):
        verify_panel.audit_open_masks(store, dates)


def test_seed_only_tracks_unresolved_stocks_across_windows():
    close = np.full((1633, 9), np.nan)
    close[[0, 1, 10, 600, 1000, 1623, 1631], :7] = np.arange(7)[:, None] + 1.0
    close[1623:, 1] = np.nan
    close[10:, 2] = np.inf
    close[1:, 3] = -np.inf
    close[1000:, 4] = np.nan
    close[1632, :] = 10_000
    close.flags.writeable = False
    listed = np.ones(9, bool)
    listed[5] = False
    listed.flags.writeable = False
    actual = verify_panel._seed(close, 1632, listed)
    expected = np.array([7, 5, 2, 1, 4, np.nan, 7, np.nan, np.nan])
    assert actual.tobytes() == expected.tobytes()
    assert np.isnan(verify_panel._seed(close, 0, listed)).all()
