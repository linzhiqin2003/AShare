"""标签分块的边界、实际卖出日、完整浮点位及额外面板分配。"""

import tracemalloc

import numpy as np
import panelops
import pytest

from ashare.labels import Label, compute


class Panel(dict):
    def __init__(self, t, n, *, dtype=np.float64, step=1):
        super().__init__()
        self.dates, self.symbols = range(t), range(n)
        rng = np.random.default_rng(t + n)
        shape = t, n * abs(step)
        price = rng.uniform(0.1, 200, shape).astype(dtype)
        adjust = rng.uniform(0.8, 1.2, shape).astype(dtype)
        price[::7, ::5] = np.nan
        price[::11, ::3] = -1
        adjust[::3, ::6] = np.inf
        adjust[::5, ::13] = 0
        fields = {
            "open": price,
            "adj_factor": adjust,
            "can_buy_open": rng.random(shape) > 0.2,
            "can_sell_open": rng.random(shape) > 0.35,
            "industry": rng.integers(0, 5, shape, dtype=np.int32),
        }
        for key, array in fields.items():
            self[key] = array[:, ::step]
            self[key].flags.writeable = False
        self.universe = rng.random((t, n)) > 0.1


def reference(panel, spec):
    # 每个信号独立查找买入价和首个可卖日，绝不复用前一行的结果。
    adjusted = panel["open"].astype(np.float64) * panel["adj_factor"].astype(np.float64)
    adjusted[~np.isfinite(adjusted) | (adjusted <= 0)] = np.nan
    raw = np.full(adjusted.shape, np.nan)
    end = np.full(raw.shape, -1, np.int32)
    buyable = np.zeros(raw.shape, bool)
    for i in range(len(raw) - spec.span):
        b = i + spec.lag
        buyable[i] = panel["can_buy_open"][b]
        for j in np.flatnonzero(panel.universe[i]):
            for e in range(b + spec.horizon, i + spec.span + 1):
                if spec.sell_blocked != "price" and not panel["can_sell_open"][e, j]:
                    continue
                if np.isfinite(adjusted[e, j]):
                    raw[i, j] = adjusted[e, j] / adjusted[b, j] - 1
                    if np.isfinite(raw[i, j]):
                        end[i, j] = e
                    break
    target = raw
    if spec.relative == "market":
        target = panelops.cs_demean(raw, mask=panel.universe)
    elif spec.relative == "industry":
        target = panelops.cs_group_demean(
            raw,
            groups=np.ascontiguousarray(panel["industry"], dtype=np.int64),
            mask=panel.universe,
        )
    if spec.rank:
        target = panelops.cs_rank(target, normalize=True, mask=panel.universe) - 0.5
    if spec.zscore:
        target = panelops.cs_zscore(target, mask=panel.universe)
    return raw, target, buyable, end


@pytest.mark.parametrize("policy", ["price", "drop", "carry"])
@pytest.mark.parametrize(
    "days,lag,horizon,carry,step,kwargs",
    [
        (3, 2, 2, 1, 1, {}),
        (18, 2, 5, 10, -2, {}),
        (267, 2, 5, 3, 2, {"relative": "market", "zscore": True}),
        (398, 1, 1, 10, 1, {"relative": "industry", "rank": True}),
        (511, 131, 137, 80, -1, {}),
    ],
)
def test_every_output_bit(policy, days, lag, horizon, carry, step, kwargs):
    panel = Panel(days, 19, step=step, dtype=np.float32 if step < 0 else np.float64)
    spec = Label(
        lag=lag, horizon=horizon, sell_blocked=policy, max_carry=carry, **kwargs
    )
    expected = reference(panel, spec)
    result = compute(panel, spec, panel.universe)
    for actual, wanted in zip(
        (result.raw, result.target, result.buyable, result.end), expected, strict=True
    ):
        assert actual.shape == wanted.shape and actual.dtype == wanted.dtype
        assert actual.flags.c_contiguous and actual.tobytes() == wanted.tobytes()
    if not kwargs:
        assert result.target is result.raw
    ok = panel.universe & np.isfinite(expected[1]) & expected[2]
    np.testing.assert_array_equal(result.trainable(panel.universe), ok)


@pytest.mark.parametrize("policy", ["price", "drop", "carry"])
def test_no_extra_full_price_plane(policy):
    panel = Panel(1024, 256)
    tracemalloc.start()
    try:
        result = compute(panel, Label(sell_blocked=policy), panel.universe)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    live = sum(x.nbytes for x in (result.raw, result.end, result.buyable))
    assert peak < live + result.raw.nbytes // 2


@pytest.mark.parametrize(
    "policy,extra",
    [("price", 0), ("drop", 0), ("carry", 1), ("carry", 8), ("carry", 79)],
)
def test_native_and_numpy_window_edges_are_identical(monkeypatch, policy, extra):
    core = panelops.api._core
    native = core.forward_changes
    panel = Panel(117, 576)
    sell = panel["can_sell_open"].copy()
    sell[22:47, 4:12] = False
    sell[60:88] = False
    sell[:, -2] = False
    panel["can_sell_open"] = sell
    price = panel["open"].copy()
    price[20:32, 3] = np.nan
    price[5, 8], price[10, 8] = 1e-300, 1e300
    sell[10, 8] = True
    panel["open"] = price
    panel.universe[:, 8] = True
    spec = Label(lag=2, horizon=5, sell_blocked=policy, max_carry=max(extra, 1))
    with np.errstate(all="ignore"):
        monkeypatch.delattr(core, "forward_changes")
        expected = compute(panel, spec, panel.universe)
        assert np.isposinf(expected.raw[3, 8]) and expected.end[3, 8] == -1
        calls = []
        for threads in (1, 2, 7):

            def run(*args, count=threads):
                calls.append(count)
                assert len(args[2]) - len(args[0]) == extra
                return native(*args[:-1], count)

            monkeypatch.setattr(core, "forward_changes", run, raising=False)
            actual = compute(panel, spec, panel.universe)
            for name in ("raw", "target", "buyable", "end"):
                assert (
                    getattr(actual, name).tobytes() == getattr(expected, name).tobytes()
                )
        assert calls == [1, 2, 7]


def test_custom_numpy_floating_point_errors_are_preserved():
    panel = Panel(100, 40)
    price = panel["open"].copy()
    price[9, 3] = 1e300
    panel["open"] = price
    panel["adj_factor"] = np.full_like(price, 1e300)
    with np.errstate(over="raise"), pytest.raises(FloatingPointError):
        compute(panel, Label(), panel.universe)


@pytest.mark.parametrize(
    "kind, message",
    [
        ("unused", "invalid value encountered in multiply"),
        ("scale", "overflow encountered in multiply"),
        ("division", "overflow encountered in divide"),
        ("tiny", "underflow encountered in multiply"),
    ],
)
def test_numpy_warnings_are_preserved_even_outside_the_mask(kind, message):
    panel = Panel(80, 20)
    panel["open"] = np.ones((80, 20))
    panel["adj_factor"] = np.ones((80, 20))
    panel.universe[:, 3] = False
    if kind == "unused":
        panel["open"][0, 3] = 0.0
        panel["adj_factor"][0, 3] = np.inf
    elif kind == "scale":
        panel["open"][9, 3] = panel["adj_factor"][9, 3] = 1e300
    elif kind == "division":
        panel["open"][5, 3], panel["open"][10, 3] = 1e-300, 1e300
    else:
        panel["open"][9, 3] = panel["adj_factor"][9, 3] = 1e-300
    with np.errstate(all="warn"), pytest.warns(RuntimeWarning, match=message):
        compute(panel, Label(), panel.universe)


@pytest.mark.parametrize("relative", ["market", "industry", "none"])
@pytest.mark.parametrize("transform", ["rank", "zscore"])
def test_postprocessing_already_masked_rows_with_both_backends(
    monkeypatch, relative, transform
):
    panel = Panel(47, 37)
    panel.universe[::7] = False
    panel.universe[3, :-1] = False
    spec = Label(relative=relative, sell_blocked="carry", **{transform: True})
    for backend in ("numpy", "rust"):
        for name in ("cs_rank", "cs_zscore", "cs_group_demean", "cs_demean"):
            monkeypatch.setitem(panelops.api.BACKENDS, name, backend)
        expected = reference(panel, spec)
        result = compute(panel, spec, panel.universe)
        assert result.target.tobytes() == expected[1].tobytes()
        assert result.raw.tobytes() == expected[0].tobytes()
        assert not np.shares_memory(result.raw, result.target)
