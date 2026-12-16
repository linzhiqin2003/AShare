"""P-068 regression tests for shared ledgers and task-bound prices."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import panelbt
import pytest


def inputs():
    rng = np.random.default_rng(68)
    shape = (320, 317)
    price = rng.uniform(10, 20, shape).astype(np.float32)
    price[rng.random(shape) < 0.1] = np.nan
    signal = rng.normal(size=shape)[21:]
    signal[::17] = np.nan
    pools = [rng.random(signal.shape) < p for p in (0.6, 0.3)]
    arrays = (
        signal,
        price,
        price.astype(float),
        np.ones(shape),
        rng.normal(size=signal.shape),
        pools,
    )
    opts = dict(
        signal_start=21,
        execution_start=22,
        can_buy=rng.random(signal.shape) > 0.1,
        can_sell=rng.random(signal.shape) > 0.1,
    )
    return arrays, opts


def identical(a, b):
    assert a.keys() == b.keys()
    for key, v in a.items():
        if isinstance(v, dict):
            identical(v, b[key])
        elif isinstance(v, np.ndarray):
            other = b[key]
            assert (v.dtype, v.shape, v.tobytes()) == (
                other.dtype,
                other.shape,
                other.tobytes(),
            ), key
        else:
            assert v == b[key]


def test_batch_overrides_inherit_decay_and_independent_results():
    args, opts = inputs()
    variants = [
        dict(rebalance=n, weighted=True, record_holdings=h, decay=d)
        for n in (1, 5)
        for d in (0, 1, 2, 6, 12)
        for h in (True, False)
    ]
    variants.extend([dict(weighted=True), {}, dict(weighted=True, decay=3)])
    out = panelbt.run_group_weights_batch(*args, **opts, decay=3, variants=variants)
    for v, result in zip(variants, out, strict=True):
        expected = panelbt.run_group_weights(*args, **opts, **{"decay": 3, **v})
        for a, b in zip(expected, result, strict=True):
            identical(a, b)
    for key in ("pnl", "turnover", "exposure"):
        assert not np.shares_memory(out[-3][0][key], out[-1][0][key])
    assert not np.shares_memory(
        out[0][0]["holdings"]["weights"], out[2][0]["holdings"]["weights"]
    )


@pytest.mark.parametrize("fast", [False, True])
def test_cached_prices_are_scoped_readonly_and_concurrent(fast):
    args, opts = inputs()
    x, price, close, adj, cap, pools = args
    opts.update(weighted=True, weights_only=fast, decay=6)
    expected = panelbt.run_group_weights(*args, **opts)
    cache = panelbt.GroupExposureCache(cap, pools, close, adj, 21)
    with cache.with_prices(price, 22, weights_only=fast) as bound:
        for arr in (price, close, adj, cap, *pools):
            with pytest.raises(ValueError, match="read-only"):
                arr.flat[0] = 0

        def call():
            return panelbt.run_group_weights(*args, **opts, exposure_cache=bound)

        with ThreadPoolExecutor(4) as pool:
            for result in pool.map(lambda _: call(), range(6)):
                for a, b in zip(expected, result, strict=True):
                    identical(a, b)
        for changed in (dict(execution_start=23), dict(weights_only=not fast)):
            with pytest.raises(ValueError, match="price"):
                panelbt.run_group_weights(
                    *args, **{**opts, **changed}, exposure_cache=bound
                )
        with pytest.raises(ValueError, match="price"):
            panelbt.run_group_weights(
                x, price.copy(), *args[2:], **opts, exposure_cache=bound
            )
    assert all(a.flags.writeable for a in (price, close, adj, cap, *pools))
    with pytest.raises(ValueError, match="expired"):
        call()


@pytest.mark.parametrize(
    "variant",
    [
        {"decay": -1},
        {"decay": 1.2},
        {"decay": True},
        {"decay": None},
        {"record_holdings": True},
    ],
)
def test_bad_variant(variant):
    args, opts = inputs()
    with pytest.raises(ValueError, match="decay|record_holdings"):
        panelbt.run_group_weights_batch(
            *args, **opts, weights_only=True, variants=[variant]
        )


def test_cache_guard_restores_flags_on_exception_and_detects_reenabled_input():
    args, opts = inputs()
    _, price, close, adj, cap, pools = args
    cap.flags.writeable = False
    cache = panelbt.GroupExposureCache(cap, pools, close, adj, 21)
    with (
        pytest.raises(ValueError, match="read-only"),
        cache.with_prices(price, 22) as bound,
    ):
        price.flags.writeable = True
        panelbt.run_group_weights(*args, **opts, exposure_cache=bound)
    assert price.flags.writeable and not cap.flags.writeable
    assert all(a.flags.writeable for a in (close, adj, *pools))


def test_fast_skips_grouping_errors_and_preserves_book_shapes():
    args, opts = inputs()
    args[0][1] = 1.0
    args[0][-1] = 1.0
    full = panelbt.run_group_weights(*args, **opts, weighted=True)
    fast = panelbt.run_group_weights(*args, **opts, weights_only=True)
    for reference, result in zip(full, fast, strict=True):
        assert reference["bad_rows"] == [22, 319]
        assert result["bad_rows"] == []
        assert result["exposure"].shape == (0, 299)
        for name in ("pnl", "turnover"):
            assert result[name].shape == (1, 299)
            assert result[name].tobytes() == reference[name][-1].tobytes()
    with pytest.raises(ValueError, match="record_holdings"):
        panelbt.run_group_weights(
            *args, **opts, weights_only=True, record_holdings=True
        )
    with pytest.raises(ValueError, match="weights_only"):
        panelbt.run_group_weights(*args, **opts, weights_only="false")


def test_price_cache_preserves_external_buffer_identity_and_flags():
    args, opts = inputs()
    expected = panelbt.run_group_weights(*args, **opts)
    signal, price, close, adj, cap, pools = args
    price = np.lib.stride_tricks.as_strided(price)
    cap = np.lib.stride_tricks.as_strided(cap)
    cache = panelbt.GroupExposureCache(cap, pools, close, adj, 21)
    with cache.with_prices(price, 22) as bound:
        assert not bound._price.flags.writeable
        assert not bound._arrays[0].flags.writeable
        assert np.shares_memory(price, bound._price)
        assert np.shares_memory(cap, bound._arrays[0])
        assert not close.flags.writeable
        result = panelbt.run_group_weights(
            signal, price, close, adj, cap, pools, **opts, exposure_cache=bound
        )
        for a, b in zip(expected, result, strict=True):
            identical(a, b)
    assert all(a.flags.writeable for a in (price, close, adj, cap, *pools))
