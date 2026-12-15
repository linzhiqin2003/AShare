"""在运行中的模拟器上验收恢复原子性，包括解码末尾才暴露的错误。"""

import zlib
from dataclasses import replace

import panelbt as bt
import pytest

from .test_portfolio_rules import make_market
from .test_step import assert_bitwise, state_copy, states_equal


def _scenario(mode, positions):
    m = make_market([10, 11, 9, 13, 8, 10, 11, 12])
    cfg = bt.Config(
        initial_cash=1e5,
        min_qty=0,
        qty_step=0,
        record_positions=positions,
        record_trades=True,
    )
    if mode == "rules":
        m = replace(m, open=m.close, high=m.close, low=m.close)
        cfg = replace(cfg, rules=bt.Rules(fill_time="open", max_hold=3, stop_loss=0.17))
    elif mode == "portfolio":
        cfg = replace(
            cfg,
            portfolio_rules=bt.PortfolioRules(
                vol_target=0.4, vol_window=2, vol_rebalance_only=False
            ),
        )
    elif mode == "wallet":
        p = m.close
        m = replace(
            m,
            futures=bt.Futures(
                [True],
                [1.0],
                0.1,
                p,
                [8],
                maint_rate=0.05,
                liquidation=bt.Liquidation(p, p, p, 0, 1e7),
                exec_at_open=True,
            ),
        )
    return m, cfg


def _results(a, b):
    if isinstance(a.positions, bt.SparsePositions):
        assert isinstance(b.positions, bt.SparsePositions)
        assert a.positions.shape == b.positions.shape
        for field in ("indptr", "cols", "shares"):
            left, right = getattr(a.positions, field), getattr(b.positions, field)
            assert left.dtype == right.dtype
            assert left.tobytes() == right.tobytes()
        a = replace(a, positions=a.positions.todense())
        b = replace(b, positions=b.positions.todense())
    assert_bitwise(a, b)


def _seal(body):
    return body + zlib.crc32(body).to_bytes(4, "little")


@pytest.mark.parametrize("mode", ["cash", "rules", "wallet", "portfolio"])
@pytest.mark.parametrize("positions", [False, True, "sparse"])
def test_invalid_load_keeps_live_simulator_and_supports_retry(mode, positions):
    market, cfg = _scenario(mode, positions)
    live = bt.Simulator(market, config=cfg)
    for target in (0.5, 0.2, 0.4, 0.3):
        live.step([target])
    digest = live._get_digest()
    saved = live.snapshot()
    views = live._views
    before = state_copy(live)
    raw_vectors = tuple(view.tobytes() for view in views)

    other = bt.Simulator(market, config=cfg)
    for target in (0.7, 0.9):
        other.step([target])
    incoming = other.snapshot()
    assert incoming != saved
    body = incoming[:-4]
    # 最后两项重新计算正确校验和，分别在读最后一段和完成解码后才失败。
    for blob, key, reason in (
        (incoming[:-1], digest, "checksum"),
        (incoming, bytes([digest[0] ^ 1]) + digest[1:], "differ"),
        (_seal(body[:-1]), digest, "truncated"),
        (_seal(body + b"!"), digest, "trailing bytes"),
    ):
        with pytest.raises(ValueError, match=reason):
            live._core.load(blob, key)
        assert live.snapshot() == saved
        states_equal(before, state_copy(live))
        assert tuple(view.tobytes() for view in views) == raw_vectors

    # 先把原分支推进到结束，确认临时缓冲与不可见状态也未被失败恢复改动。
    control = bt.Simulator.restore(saved, market, config=cfg)
    for sim in (live, control):
        while sim.day < sim.n_days:
            sim.step([0.25])
    assert live.snapshot() == control.snapshot()
    _results(live.result(), control.result())

    # 再用同一对象接受健康修订，已有 NumPy 视图应看到新状态。
    live._core.load(incoming, digest)
    assert live.snapshot() == incoming
    assert tuple(view.tobytes() for view in views) == tuple(
        view.tobytes() for view in other._views
    )
    states_equal(state_copy(other), state_copy(live))
    for sim in (live, other):
        while sim.day < sim.n_days:
            sim.step([0.6])
    assert live.snapshot() == other.snapshot()
    _results(live.result(), other.result())
