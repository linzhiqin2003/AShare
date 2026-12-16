"""容量前缀的初始值、除权顺序、只读输入和工作空间。"""

import numpy as np
import pytest

from ashare.analysis.capacity import MarketArrays, _liquidation


def _panel(shape=(257, 1025)):
    split = np.ones(shape)
    cash = np.zeros(shape)
    amount = np.random.default_rng(141).uniform(1e4, 1e6, shape)
    split[::11, ::3] = 1.2
    split[::13, 1::5] = np.nan
    cash[::11, ::5] = 0.02
    cash[::16, 2::7] = np.nan
    amount[::7, 1::4] = np.nan
    amount[:, 0] = 0
    panel = dict(
        close=np.full(shape, 10.0),
        open=np.full(shape, 9.5),
        volume=amount / 10,
        split=split,
        cash_dividend=cash,
        amount=amount,
    )
    for a in panel.values():
        a.flags.writeable = False
    return panel


@pytest.mark.parametrize("shape", [(128, 1024), (128, 1025), (257, 1025), (1, 131073)])
def test_action_prefix_matches_full_arrays(shape):
    panel = _panel(shape)
    split, div = panel["split"], panel["cash_dividend"]
    stock = np.cumprod(np.where(np.isfinite(split), split, 1.0), axis=0)
    before = np.vstack([np.ones((1, shape[1])), stock[:-1]])
    cash = np.cumsum(before * np.nan_to_num(div), axis=0)
    m = MarketArrays.from_panel(panel)
    for got, expected in [(m.split_cum, stock), (m.div_cum, cash)]:
        assert got.dtype == expected.dtype and got.strides == expected.strides
        assert got.tobytes() == expected.tobytes()
        assert got.flags.owndata and got.flags.writeable
        assert not np.shares_memory(got, split) and not np.shares_memory(got, div)


def test_large_prefixes_do_not_stack_full_history(monkeypatch):
    panel = _panel()
    days = np.array([0, 1, 20, 127, 256])
    rows = np.zeros((len(days), 1025))
    rows[:, :4] = [0.15, 0.45, 0.25, 0.15]
    sizes = np.array([1e6, 1e7, 1e9])
    # 只持有这四列，和小面板同一组持仓的每个指标应完全一致。
    expected = _liquidation(
        days, rows[:, :4], {"amount": panel["amount"][:, :4]}, sizes, 0.1, 20
    )
    stacked = []
    original = np.vstack

    def track(parts, *args, **kwargs):
        stacked.append(sum(a.size for a in parts))
        return original(parts, *args, **kwargs)

    monkeypatch.setattr(np, "vstack", track)
    MarketArrays.from_panel(panel)
    actual = _liquidation(days, rows, panel, sizes, 0.1, 20)
    assert actual.columns == expected.columns
    assert actual.values.tobytes() == expected.values.tobytes()
    assert all(count < panel["amount"].size for count in stacked)
