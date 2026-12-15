"""逐字节核对策略状态、原生模拟器和旧版 PBTSTRAT1 外层编码。"""

import json
import zlib

import numpy as np
import panelbt as bt
import pytest

from .test_step import assert_bitwise
from .test_strategy_api import CFG, ZERO, market

MAGIC = b"PBTSTRAT1"


def _old_pack(value):
    if isinstance(value, dict):
        return ["map", [[_old_pack(k), _old_pack(v)] for k, v in value.items()]]
    if isinstance(value, (tuple, list)):
        return [
            "tuple" if isinstance(value, tuple) else "list",
            [_old_pack(v) for v in value],
        ]
    if isinstance(value, (np.ndarray, np.generic)):
        return [
            "array",
            value.dtype.str,
            list(value.shape),
            value.tobytes().hex(),
            isinstance(value, np.generic),
        ]
    return value


def _old_snapshot(runner):
    data = json.dumps(
        [
            runner._metadata(),
            runner.ctx.unit_nav,
            runner.ctx.peak_nav,
            _old_pack(runner.strategy.state_dict()),
            runner._result is not None,
        ],
        separators=(",", ":"),
    ).encode()
    body = MAGIC + len(data).to_bytes(8, "little") + data + runner.simulator.snapshot()
    return body + zlib.crc32(body).to_bytes(4, "little")


class _State(bt.Strategy):
    def on_start(self, ctx):
        bits = np.array(
            [0x7FF8000000000042, 0x8000000000000000, 1, 2, 3, 4], dtype="u8"
        )
        f = bits.view("f8").reshape(2, 3)
        self.nested = {
            7: (np.int32(3), [np.bool_(True), np.float64(-0.0)]),
            "值": "含中文",
        }
        self.arrays = [
            f,
            f.T,
            f[::-1, ::2],
            f.astype(">f8"),
            np.array(-0.0),
            np.array([], dtype=np.int32).reshape(2, 0),
            np.array(["股票", "B"], dtype=">U2"),
            np.array([b"A\x00B"], dtype="S5"),
            np.array(["2026-01-02", "NaT"], dtype="datetime64[D]"),
            np.array([3, -2], dtype="timedelta64[ns]"),
            np.datetime64("2026-01-03"),
            np.timedelta64(7, "D"),
            np.array([True, False]),
            np.ma.array([1.0, 2.0], mask=[False, True], fill_value=77.0),
        ]
        self.counter = np.zeros((2, 3), dtype=">u4")
        self.days = []

    def on_bar(self, ctx):
        self.days.append(ctx.day)
        self.counter[ctx.day % 2] += 1
        ctx.order_target_percent(ctx.day % 3, 0.25)

    def on_end(self, ctx, result):
        self.days.append("end")


@pytest.mark.parametrize("factory", [bytes, bytearray])
def test_restore_at_every_boundary(factory):
    m = market()
    kwargs = dict(symbols=("甲", "乙", "丙"), dates=np.arange(6))

    def restore(data):
        return bt.StrategyRunner.restore(
            factory(data), m, _State(), ZERO, CFG, **kwargs
        )

    runner = bt.StrategyRunner(m, _State(), ZERO, CFG, **kwargs)
    boundaries = []
    for step in range(7):
        if step:
            runner.step()
        previous = _old_snapshot(runner)
        assert runner.snapshot() == previous
        resumed = restore(previous)
        assert resumed.snapshot() == previous
        if step:
            assert resumed.strategy.counter.flags.writeable
            assert resumed.strategy.arrays[0].flags.writeable
            assert not np.shares_memory(
                resumed.strategy.arrays[0], runner.strategy.arrays[0]
            )
            assert resumed.strategy.arrays[-1].tolist() == [1.0, 77.0]
        boundaries.append(resumed)
    expected = runner.run()
    final = _old_snapshot(runner)
    assert runner.snapshot() == final
    for other in [*boundaries, restore(final)]:
        assert_bitwise(other.run(), expected)
        assert other.snapshot() == final


def test_bad_snapshot_does_not_apply_strategy_state():
    m = market()
    runner = bt.StrategyRunner(m, _State(), ZERO, CFG)
    runner.step()
    data = runner.snapshot()
    start = len(MAGIC) + 8
    end = start + int.from_bytes(data[len(MAGIC) : start], "little")
    for idx in (0, len(MAGIC), start, end, -5, -1):
        blob = bytearray(data)
        blob[idx] ^= 1
        strategy = _State()
        with pytest.raises(ValueError, match="checksum"):
            bt.StrategyRunner.restore(blob, m, strategy, ZERO, CFG)
        assert not vars(strategy)
    for n in (0, 3, len(MAGIC), start, end, len(data) - 1):
        with pytest.raises(ValueError, match="checksum"):
            bt.StrategyRunner.restore(data[:n], m, _State(), ZERO, CFG)
    for length in (0, 1, 2**64 - 1):
        body = MAGIC + length.to_bytes(8, "little") + data[start:-4]
        wrong = body + zlib.crc32(body).to_bytes(4, "little")
        with pytest.raises(ValueError):
            bt.StrategyRunner.restore(wrong, m, _State(), ZERO, CFG)


@pytest.mark.parametrize("size", [511, 512, 513, 4096])
def test_large_arrays_keep_writable_private_buffers(size):
    m = market()
    runner = bt.StrategyRunner(m, bt.Strategy(), ZERO, CFG)
    numbers = np.arange(size, dtype="u8")
    numbers[:2] = [0x7FF8000000000042, 0x8000000000000000]
    values = numbers.view("f8")
    runner.strategy.arrays = [
        values,
        values[::-1],
        np.broadcast_to(values[:1], (size,)),
        np.array(values, dtype=">f8"),
        numbers.view("datetime64[ns]"),
        np.ma.array(values, mask=(numbers % 2 == 0), fill_value=-1.0),
        np.repeat(np.array(["漢字"], dtype=">U2"), size),
    ]
    data = bytearray(_old_snapshot(runner))
    assert data == runner.snapshot()
    other = bt.StrategyRunner.restore(data, m, bt.Strategy(), ZERO, CFG)
    data[:] = b"\x00" * len(data)
    assert other.snapshot() == runner.snapshot()
    for old, new in zip(runner.strategy.arrays, other.strategy.arrays, strict=True):
        assert new.dtype == old.dtype
        assert new.flags.writeable
        assert new.tobytes() == old.tobytes()
        assert not np.shares_memory(new, old)
    other.strategy.arrays[0][1] = 0.0
    assert np.signbit(runner.strategy.arrays[0][1])
    assert other.snapshot() != runner.snapshot()
