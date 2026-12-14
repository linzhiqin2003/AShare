"""两钱包指纹和快照保持 TWALLET1 的原始字节，不为整张面板建立 Python 列表。"""

import base64
import hashlib
import json
import tracemalloc

import numpy as np
import pytest

from ashare.backtest.crypto_wallets import TwoWallet
from test.test_crypto_wallets import markets


def encode(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def original_fingerprint(sim):
    h = hashlib.sha256()
    config = {
        name: getattr(sim, name)
        for name in (
            "coins",
            "initial",
            "kind",
            "hedge",
            "trade_hour",
            "residual_limit",
            "allow_residual",
            "allow_tier_exceeded",
            "transfer_margin_factor",
        )
    }
    config.update(
        transfer=sim._strategy_initial,
        targets=sim._target_initial,
        symbols=[sim.spot_market.symbols, sim.usdm_market.symbols],
    )
    h.update(encode(config))
    for a in (sim.times, *sim._indices, *sim._units, sim._mult):
        h.update(f"{a.shape}{a.dtype}".encode())
        h.update(a.tobytes())
    if isinstance(sim.targets, np.ndarray):
        h.update(sim.targets.tobytes())
    for market in (sim.spot_market, sim.usdm_market):
        h.update(encode(market.events))
        h.update(np.asarray(market.signal_prices).tobytes())
        for name in ("execution_symbol", "lifecycle"):
            h.update(encode(np.asarray(market.arrays[name]).tolist()))
    return h.hexdigest()


def original_snapshot(sim):
    payload = encode(
        dict(
            version=1,
            fingerprint=original_fingerprint(sim),
            day=sim.day,
            spot=base64.b64encode(sim._s.snapshot()).decode(),
            usdm=base64.b64encode(sim._u.snapshot()).decode(),
            transfers=sim.transfers,
            ratio=sim._ratio.tolist(),
            exit_pending=sim._exit_pending.tolist(),
            equity=sim._equity[: sim.day].tolist(),
            residual=sim._residual[: sim.day].tolist(),
            residual_value=sim._residual_value[: sim.day].tolist(),
            rounding_value=sim._rounding_value[: sim.day].tolist(),
            underfill_value=sim._underfill_value[: sim.day].tolist(),
            transfer_state=None,
            target_state=None,
        )
    )
    return b"TWALLET1" + hashlib.sha256(payload).digest() + payload


def test_large_fingerprint_has_bounded_scratch_and_unchanged_bytes():
    size = 32769
    spot, future = markets([100] * size)
    for m in (spot, future):
        m.arrays["execution_symbol"] = m.arrays["execution_symbol"].astype(object)
        m.arrays["execution_symbol"][8192:8195] = '币种"\\🥇'
        m.arrays["lifecycle"][::53] = "ended"
        m.signal_prices = m.signal_prices[::-1]
    sim = TwoWallet(spot, future, np.zeros((size, 1, 2)))
    expected = original_fingerprint(sim)
    tracemalloc.start()
    try:
        actual = sim._digest()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert actual == sim._fingerprint == expected
    assert peak < 2 << 20


def test_broadcast_units_are_frozen_without_expanding_the_time_axis():
    spot, future = markets([100] * 128)
    units = np.array([[2.0]])
    spot.arrays["coin_units"] = units
    del future.arrays["coin_units"]
    sim = TwoWallet(spot, future)
    expected = original_fingerprint(sim)
    units[:] = 3
    assert sim._digest() == expected
    assert np.all(sim._units[0] == 2) and np.all(sim._units[1] == 1)
    assert all(a.strides[0] == 0 for a in sim._units)


def test_snapshot_compatibility_and_nonfinite_rejection():
    spot, future = markets([100] * 12)
    plan = np.zeros((12, 1, 2))
    sim = TwoWallet(spot, future, plan)
    for day in (0, 1, 9, 12):
        while sim.day < day:
            sim.step()
        expected = original_snapshot(sim)
        assert sim.snapshot() == expected
        restored = TwoWallet.restore(expected, spot, future, plan)
        assert restored.snapshot() == expected
    sim._residual_value[-1, 0] = np.nan
    with pytest.raises(ValueError):
        sim.snapshot()


def test_full_snapshot_across_blocks_matches_and_restores():
    from bench.wallet_serialization import pair

    spot, future = pair(134, 64)
    sim = TwoWallet(spot, future)
    for _ in range(131):
        sim.step()
    expected = original_snapshot(sim)
    assert sim.snapshot() == expected
    other = TwoWallet.restore(expected, spot, future)
    assert other.snapshot() == expected
    assert sim.run().equity.tobytes() == other.run().equity.tobytes()
    sim._residual[-1, 0] = np.inf
    with pytest.raises(ValueError):
        sim.snapshot()


def test_json_chunks_keep_escaping_and_signed_zero():
    from ashare.backtest.crypto_wallets import _json_rows

    values = np.tile(np.array([0.0, -0.0]), (4111, 1))
    values[1::2] = values[1::2, ::-1]
    text = np.tile(np.array(['Ω"\\', "🦀\n"]), (4111, 1))
    objects = text.astype(object)
    objects[::2300, 0] = None
    for a in (
        values,
        text,
        objects,
        text[:, ::-1],
        text[:0],
        values[:, :0],
        text.ravel(),
    ):
        assert b"".join(_json_rows(a)) == encode(a.tolist())


def test_chunked_digest_numeric_and_broadcast_views():
    from ashare.backtest.crypto_wallets import _hash_array

    x = np.arange(1025 * 67, dtype=np.int64).reshape(1025, 67)
    for a in (
        x,
        x[::-1, ::-1],
        x.T,
        x.astype("datetime64[m]"),
        x.astype("datetime64[D]")[:, ::3],
        np.broadcast_to(x[:1], x.shape),
        np.broadcast_to(x[-1:, ::-1], x.shape),
        x[:0],
        x[:, :0],
    ):
        h = hashlib.sha256()
        _hash_array(h, a)
        assert h.digest() == hashlib.sha256(a.tobytes()).digest()


@pytest.mark.parametrize("vary", [[0], [7], [1, 5], [0, 4, 5, 7], list(range(8))])
def test_columns_change_with_arbitrary_string_escaping(vary):
    from ashare.backtest.crypto_wallets import _json_rows

    names = ['币"\\', "☃", "%", "\t", "\n", "\ud800", "{}", "终"]
    x = np.tile(np.array(names, dtype=object), (4103, 1))
    for i in vary:
        x[:, i] = [f"{j}-{names[i]}" for j in range(len(x))]
    assert b"".join(_json_rows(x)) == encode(x.tolist())


def test_plain_ascii_rows_fall_back_for_every_escape_or_other_type():
    from ashare.backtest.crypto_wallets import _json_rows

    rng = np.random.default_rng(27)
    indices = rng.integers(0, 100, (301, 41))
    x = np.asarray([f"coin {i}" for i in range(100)], dtype=object)[indices]
    for value in [*map(chr, range(128)), '"] , ["', "", True, None, -0.0, 1, "é"]:
        x[211, 34] = value
        assert b"".join(_json_rows(x)) == encode(x.tolist())


def test_restored_targets_remain_isolated():
    spot, future = markets([100] * 111)
    targets = np.full((111, 1, 2), np.nan)
    sim = TwoWallet(spot, future, targets)
    restored = TwoWallet.restore(sim.snapshot(), spot, future, targets)
    assert not np.shares_memory(restored.targets, targets)
    targets[:] = 123
    assert restored.snapshot() == sim.snapshot()
