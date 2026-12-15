"""以独立逐日公式核对跨块停牌、公司行为、无事件和现金口径。"""

import numpy as np
import pytest

from ashare.analysis import cash_returns, reference_close, reference_prices


def _reference(price, dividend, factor):
    # 派现在外部调用 reference_prices 时按原 dtype 清理，再参与 float64 运算。
    t, n = price.shape
    out = np.full((t, n), np.nan)
    last = np.full(n, np.nan)
    for i in range(t):
        last = np.maximum(last - dividend[i], 0.0) / factor[i]
        use = np.isfinite(price[i])
        last[use] = price[i, use]
        out[i] = last
    r = np.full((t, n), np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        r[1:] = (out[1:] * factor[1:] + dividend[1:]) / out[:-1] - 1.0
    r[1:][~(out[:-1] > 0)] = np.nan
    return out, r


@pytest.mark.parametrize("shape", [(0, 3), (5, 0), (1, 4), (258, 11), (519, 57)])
@pytest.mark.parametrize("actions", ["both", "split", "cash_dividend", "none"])
@pytest.mark.parametrize("order", ["C", "F"])
def test_cash_price_and_return_bytes(shape, actions, order):
    rng = np.random.default_rng(134)
    close = rng.uniform(-1, 50, shape).astype("f4", order=order)
    close[rng.random(shape) < 0.17] = np.nan
    close[:, :1] = np.inf
    close[1:2, 1:2] = -0.0
    close[251:329, ::2] = np.nan
    close[503:512] = np.nan
    close[512:513] = np.nan
    dividend = rng.choice([0.0, 0.0, 0.5, -0.04, np.nan], shape)
    factor = rng.choice([0.0, -2.0, 1.0, 0.9, 2.0, np.inf, np.nan], shape)
    dividend[256:257] = 1.0
    factor[256:257] = 2.0
    p = {"close": close}
    if actions in ("both", "cash_dividend"):
        p["cash_dividend"] = dividend.copy(order=order)
    else:
        dividend.fill(0)
    if actions in ("both", "split"):
        p["split"] = factor.copy(order=order)
    else:
        factor.fill(1.0)
    for a in p.values():
        a.flags.writeable = False
    adjusted = np.where(np.isfinite(factor) & (factor > 0), factor, 1.0)
    prices, returns = _reference(close, np.nan_to_num(dividend), adjusted)
    for actual, expected in [(reference_close(p), prices), (cash_returns(p), returns)]:
        assert actual.shape == expected.shape and actual.dtype == expected.dtype
        assert actual.strides == expected.strides and actual.flags.owndata
        assert actual.tobytes() == expected.tobytes()


def test_direct_dividend_retains_its_dtype():
    close = np.array([[2.0], [np.nan], [np.nan]])
    div = np.array([[0.0], [-np.inf], [0.0]], dtype=np.float32)
    actual = reference_prices(close, cash_dividend=div)
    expected = np.array([[2.0], [np.finfo(np.float32).max], [np.finfo(np.float32).max]])
    assert actual.tobytes() == expected.tobytes()


def test_actions_when_suspended_across_block_and_resumption():
    # 每块 256 行，持仓跨两个块边界。
    close = np.full((519, 1024), np.nan)
    close[0, 0] = 10.0
    close[-1, 0] = 6.0
    div = np.zeros_like(close)
    split = np.ones_like(close)
    div[256, 0] = 0.5
    split[256, 0] = 2.0
    panel = {"close": close, "cash_dividend": div, "split": split}
    r = cash_returns(panel)
    assert np.isnan(r[0, 0])
    assert np.all(r[1:-1, 0] == 0.0)
    assert r[-1, 0] == 6.0 / 4.75 - 1


@pytest.mark.parametrize("present", [True, False])
def test_cash_reads_each_field_once(present):
    class CountedPanel(dict):
        def __init__(self):
            super().__init__(close=np.array([[10.0], [np.nan], [12.0]]))
            if present:
                self.update(cash_dividend=np.zeros((3, 1)), split=np.ones((3, 1)))
            self.seen = []

        def __getitem__(self, key):
            self.seen.append(key)
            return super().__getitem__(key)

    panel = CountedPanel()
    actual = cash_returns(panel)
    assert actual[2, 0] == 12.0 / 10.0 - 1
    assert sorted(panel.seen) == ["cash_dividend", "close", "split"]


def test_panel_normalizes_dividends_after_double_conversion():
    close = np.array([[5.0, 5.0, 5.0], [np.nan, np.nan, np.nan]])
    div = np.array([[0.0, -0.0, 0.0], [-np.inf, np.inf, np.nan]], dtype="f4")
    div.flags.writeable = False
    panel = {"close": close, "cash_dividend": div}
    normalized = np.nan_to_num(div.astype("f8"))
    prices, returns = _reference(close, normalized, np.ones_like(close))
    assert reference_close(panel).tobytes() == prices.tobytes()
    assert cash_returns(panel).tobytes() == returns.tobytes()
    assert np.isneginf(div[1, 0]) and np.isposinf(div[1, 1]) and np.isnan(div[1, 2])
