"""按旧公式独立构造资金费前缀，核对价格标签的逐位输出。"""

import numpy as np
import pytest

from ashare.factor.prediction import forward_returns


def _reference(prices, valid, fees, h, offset, log):
    out = np.full(prices.shape, np.nan)
    count = len(prices) - h - offset
    if count <= 0:
        return out
    a, b = slice(offset, offset + count), slice(offset + h, offset + h + count)
    ok = np.isfinite(prices[a]) & np.isfinite(prices[b])
    ok &= (prices[a] > 0) & (prices[b] > 0) & valid[a] & valid[b]
    ratio = prices[b][ok] / prices[a][ok]
    ret = np.full(ok.shape, np.nan)
    ret[ok] = np.log(ratio) if log else ratio - 1.0
    if fees is not None:
        bad = ~np.isfinite(fees)

        def prefix(x):
            return np.concatenate((np.zeros_like(x[:1]), np.cumsum(x, axis=0)))

        amount = prefix(np.where(bad, 0.0, fees))
        missing = prefix(bad.astype("i8"))
        start, stop = slice(1, 1 + count), slice(1 + h, 1 + h + count)
        cost = amount[stop] - amount[start]
        ok &= (missing[stop] - missing[start]) == 0
        if log:
            adj = np.exp(ret) - cost
            ok &= adj > 0.0
            ret = np.where(ok, np.log(np.where(ok, adj, 1.0)), np.nan)
        else:
            ret = np.where(ok, ret - cost, np.nan)
    out[:count] = ret
    return out


@pytest.mark.parametrize("execution", ["open", "close"])
@pytest.mark.parametrize("log", [True, False])
@pytest.mark.parametrize("shape", [(131,), (132, 1), (136, 11), (137, 0)])
def test_label_bytes_and_inputs(shape, execution, log):
    rng = np.random.default_rng(133)
    p = rng.uniform(0.1, 4, shape)
    p[::19] = np.nan
    p[1::23] = -0.0
    p[3::31] = np.inf
    v = rng.random(shape) > 0.07
    f = rng.normal(0, 0.02, shape)
    f[0] = 1e14
    f[17] = 4.0
    invalid = f.copy()
    invalid[3::23] = np.inf
    invalid[9::27] = np.nan
    for prices in (p, p[::-1], np.asfortranarray(p)):
        for fees in (None, f, invalid, np.asfortranarray(invalid)):
            if fees is not None:
                fees.flags.writeable = False
            prices.flags.writeable = False
            result = forward_returns(
                prices,
                horizon=7,
                execution=execution,
                log_return=log,
                valid=v,
                funding_rate=fees,
            )
            expected = _reference(prices, v, fees, 7, int(execution == "open"), log)
            assert result.shape == expected.shape
            assert result.dtype == expected.dtype and result.strides == expected.strides
            assert result.flags.owndata and result.flags.writeable
            assert result.tobytes() == expected.tobytes()


def test_fee_boundaries_do_not_include_signal_or_expiry_plus_one():
    prices = np.ones(12)
    fees = np.zeros(12)
    fees[0] = np.nan
    fees[2] = 0.25
    fees[4] = np.inf
    fees[5] = 2.0
    actual = forward_returns(prices, horizon=3, funding_rate=fees, log_return=True)
    assert actual[0] == np.log(0.75)
    # t=5 只扣 6..8，不能再扣 t=5 当行的费用。
    assert np.isnan(actual[1:5]).all()
    assert (actual[5:8].view(np.uint64) == 0).all()
    assert np.isnan(actual[8:]).all()
