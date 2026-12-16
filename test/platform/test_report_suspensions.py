"""回测页只读未成交所需的停牌和报价标志，按原来的整表口径校验报告。"""

import json
import tracemalloc
from types import SimpleNamespace

import numpy as np
import panelbt
import pytest

from ashare.platform.backtest import engine
from ashare.platform.backtest.settings import normalize
from ashare.report import build_tearsheet


def _example(kind):
    shape = (12, 512)
    quoted = np.ones(shape, dtype=bool)
    stopped = np.zeros_like(quoted)
    stopped[3, [0, 4]] = True
    quoted[3, [1, 5]] = False
    if kind == "strided":
        stopped = np.repeat(stopped, 2, axis=1)[:, ::2]
        quoted = np.asfortranarray(quoted)
    if kind == "numeric":
        stopped = stopped.astype(np.int16) * -2
        quoted = quoted.astype(np.float32)
    if kind == "broadcast":
        quoted = quoted[3:4]
    stopped.flags.writeable = quoted.flags.writeable = False
    prices = np.full(shape, 12.5)
    prices[3, 7] = np.nan
    allowed = np.ones(shape, dtype=bool)
    allowed[3, :8] = False
    panel = SimpleNamespace(
        dates=np.char.replace(
            np.busday_offset("2022-01-03", np.arange(shape[0])).astype(str), "-", ""
        ),
        symbols=np.array([f"S{i:05}" for i in range(shape[1])]),
        arrays=dict(
            open=prices,
            close=np.full(shape, 12.5),
            can_buy_open=allowed,
            can_sell_open=allowed,
            is_suspended=stopped,
            has_quote=quoted,
            is_listed=np.ones(shape, bool),
            delist=np.zeros(shape, bool),
            industry=np.ones(shape, np.int32),
            volume=np.full(shape, 1e6),
            split=np.ones(shape),
            cash_dividend=np.zeros(shape),
        ),
    )
    return panel, panelbt.Targets([1, 3], [0, 3, 7], [0, 1, 2, 4, 5, 6, 7], [0.2] * 7)


@pytest.mark.parametrize("kind", ["bool", "strided", "numeric", "broadcast"])
def test_report_flags_match_dense_mask(kind, monkeypatch):
    panel, targets = _example(kind)
    a, b = (panel.arrays[k] for k in ("is_suspended", "has_quote"))
    before = a.tobytes(), b.tobytes()
    dense = np.asarray(a, dtype=bool) | ~np.asarray(b, dtype=bool)

    def check(*args, suspended, **kwargs):
        expected = build_tearsheet(*args, suspended=dense, **kwargs)
        actual = build_tearsheet(*args, suspended=suspended, **kwargs)
        assert json.dumps(actual, allow_nan=False) == json.dumps(
            expected, allow_nan=False
        )
        if kind in ("bool", "strided"):
            assert not isinstance(suspended, np.ndarray)
            assert np.shares_memory(suspended.stopped, a)
            assert np.shares_memory(suspended.quoted, b)
        else:
            np.testing.assert_array_equal(suspended, dense, strict=True)
        return actual

    monkeypatch.setattr(engine, "build_tearsheet", check)
    _, _, _, report = engine.run_window(
        panel,
        None,
        normalize({"lots": "none"}),
        ("20220103", "20220201"),
        {"markets": {}, "industry_names": {}, "names": {}},
        targets=targets,
    )
    row = report["rebalances"][1]
    assert row["unfilled"] == 7
    assert row["unfilled_by_reason"] == {"limit_up": 1, "limit_down": 1, "suspended": 5}
    assert before == (a.tobytes(), b.tobytes())
    assert not a.flags.writeable and not b.flags.writeable


@pytest.mark.parametrize("columns", [255, 256])
def test_repeated_blocked_sells_count_toward_lookup_limit(columns):
    # 三只证券在第 1 日买入，此后两个调仓日均无法卖出。
    # 三个买入目标、两次各三笔待卖，恰好 9 次潜在查询。
    shape = (9, columns)
    fields = {
        "is_suspended": np.zeros(shape, bool),
        "has_quote": np.ones(shape, bool),
    }
    panel = SimpleNamespace(
        arrays=fields, dates=np.arange(9), symbols=np.arange(columns)
    )
    view = engine.WindowPanel(panel, 0, 9)
    positions = panelbt.SparsePositions(
        shape,
        [0, 0, 3, 6, 9, 12, 15, 18, 21, 24],
        np.tile(np.arange(3), 8),
        np.ones(24),
    )
    targets = panelbt.Targets([1, 3, 6], [0, 3, 3, 3], [0, 1, 2], [0.3] * 3)
    status = engine._report_suspensions(view, targets, positions)
    assert isinstance(status, np.ndarray) == (columns == 255)
    assert status.shape == shape
    assert not status[3, 0]


@pytest.mark.parametrize("left,right", [(bool, np.int8), (np.int8, np.float32)])
def test_numeric_quotes_do_not_keep_an_extra_boolean_panel(left, right):
    # 曾把转换后的报价表绑定到局部变量，取反期间会额外保留一张整表。
    shape = (512, 2048)
    panel = SimpleNamespace(
        dates=np.arange(shape[0]),
        symbols=np.arange(shape[1]),
        arrays={
            "is_suspended": np.zeros(shape, left),
            "has_quote": np.ones(shape, right),
        },
    )
    view = engine.WindowPanel(panel, 0, shape[0])
    targets = panelbt.Targets([], [0], [], [])

    def reference():
        return np.asarray(view["is_suspended"], dtype=bool) | ~np.asarray(
            view["has_quote"], dtype=bool
        )

    def measure(function):
        tracemalloc.start()
        try:
            result = function()
            return result, tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()

    expected, baseline = measure(reference)
    actual, peak = measure(lambda: engine._report_suspensions(view, targets, None))
    np.testing.assert_array_equal(actual, expected, strict=True)
    assert peak < baseline + expected.nbytes // 2


def test_many_empty_target_days_do_not_allocate_a_larger_index():
    # 仅看非零目标数会为窄面板上的大量空调仓日建立比掩码本身更大的索引。
    shape = (4096, 8)
    panel = SimpleNamespace(
        dates=np.arange(shape[0]),
        symbols=np.arange(shape[1]),
        arrays={
            "is_suspended": np.zeros(shape, bool),
            "has_quote": np.ones(shape, bool),
        },
    )
    view = engine.WindowPanel(panel, 0, shape[0])
    days = np.arange(1, shape[0])
    targets = panelbt.Targets(days, np.zeros(shape[0], dtype=int), [], [])
    positions = panelbt.SparsePositions(
        shape, np.zeros(shape[0] + 1, dtype=int), np.empty(0, dtype=int), []
    )
    tracemalloc.start()
    try:
        result = engine._report_suspensions(view, targets, positions)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert not result[-1, -1]
    assert peak < 3 * np.prod(shape)
