"""大面板写入 Python 存档后能恢复，日账与持仓长度保持原格式。"""

import zlib

import numpy as np
import panelbt as bt
import pytest


@pytest.mark.parametrize(
    ("days", "n", "record"),
    [
        (128, 993, True),
        (128, 994, True),
        (128, 995, True),
        (4370, 2, False),
        (4370, 2, "sparse"),
    ],
)
def test_large_snapshot_wire_and_resume(days, n, record):
    prices = np.full((days, n), 12.5)
    flags = prices > 0
    market = bt.Market(prices, prices, flags, flags)
    config = bt.Config(record_positions=record, record_trades=True)
    sim = bt.Simulator(market, config=config)
    sim.step((np.array([0], dtype=np.int64), np.array([0.25])))
    sim.step()
    blob = sim.snapshot()
    assert type(blob) is bytes
    assert blob[:8] == b"PBTSTEP3"
    assert zlib.crc32(memoryview(blob)[:-4]) == int.from_bytes(blob[-4:], "little")

    def length(offset):
        return int.from_bytes(blob[offset : offset + 8], "little")

    at = 16 + length(8) * 8
    assert length(at) == days * 30
    at += 8 + 8 * length(at)
    assert blob[at] == int(record is True)
    if record is True:
        assert length(at + 1) == days * n
        positions = np.frombuffer(blob, dtype="<f8", count=days * n, offset=at + 9)
        assert positions[0] > 0
        assert positions[n] == positions[0]
        assert not positions[2 * n :].any()

    recovered = bt.Simulator.restore(blob, market, config=config)
    assert recovered.snapshot() == blob
    for current in (recovered, sim):
        current.step((np.array([1], dtype=np.int64), np.array([0.5])))
    assert recovered.snapshot() == sim.snapshot()
    assert sim.snapshot() != blob
