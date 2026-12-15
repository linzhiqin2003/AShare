"""跨停牌的事件核查保留原运算顺序，工作量按实际跨过的交易日计算。"""

import numpy as np
import polars as pl

from ashare.data import fund_verify as verify


def test_long_suspension_does_not_rescan_completed_pairs(monkeypatch, tmp_path):
    compared = []

    class Tracked(np.ndarray):
        def __ge__(self, other):
            compared.append(self.size)
            return self.view(np.ndarray) >= other

        def __gt__(self, other):
            compared.append(self.size)
            return self.view(np.ndarray) > other

    has = np.ones((113, 21), dtype=bool)
    has[1:-1, 0] = False
    cols, ps, ts = verify._quote_pairs(has)
    monkeypatch.setattr(verify, "_quote_pairs", lambda _: (cols, ps, ts.view(Tracked)))
    symbols = [f"fund{i}" for i in range(has.shape[1])]
    meta = dict(dates=np.arange(len(has)), symbols=symbols)
    pl.DataFrame(
        {"symbol": symbols, "fund_class": ["normal"] * len(symbols)}
    ).write_parquet(tmp_path / "securities.parquet")
    ones = np.ones(has.shape)
    inputs = {"cash_dividend": np.zeros(has.shape), "has_quote": has}
    monkeypatch.setattr(verify, "_load", lambda path, name: inputs.get(name, ones))
    result = verify.check_fund_events(tmp_path, meta, verify.Register({}))
    assert all(check["verdict"] == "pass" for check in result)
    assert result[0]["details"]["pairs_across_suspension"] == 1
    # 每对核查的交易日数之和，另计一次面板统计跨停牌的报价对。
    assert sum(compared) <= (ts - ps).sum() + len(ts)


def _reference(close, split, cash, cols, ps, span):
    """保留逐日扫描全体报价对的独立基准。"""
    mark = close[ps, cols].copy()
    shares = np.ones(len(cols))
    for step in range(1, int(span.max(initial=0)) + 1):
        keep = span >= step
        i, j = ps[keep] + step, cols[keep]
        c, s = cash[i, j], split[i, j]
        before = mark[keep]
        after = np.maximum(before - c, 0)
        shares[keep] *= np.where(c > 0, before / after, 1.0) * s
        mark[keep] = after / s
    return mark, shares


def test_prices_and_holdings_match_by_bits_for_all_intervals():
    rng = np.random.default_rng(790)
    for rows, count, density in (
        (2, 2, 0),
        (3, 4, 1),
        (257, 256, 1),
        (260, 288, 0.98),
        (67, 160, 0.18),
        (191, 8, 0.01),
    ):
        shape = (rows, count)
        has = rng.random(shape) < density
        if density and density != 1:
            has[:, 0] = False
            has[[0, -1], 0] = True
        cols, ps, ts = verify._quote_pairs(has)
        for dtype in (np.float32, np.float64):
            close = rng.uniform(1, 30, shape).astype(dtype)
            split = rng.choice([1, 1.3, 0.7, 2, 1, 1], shape).astype(dtype)
            cash = rng.choice([0, 0.1, 0.0, 0.03, 0, 1.11], shape).astype(dtype)
            close[0, 0] = -0.0
            split[-1, -1] = 0
            cash[-1, 1] = np.nan
            if rows >= 3:
                cash[1, 0] = close[0, 0]
                close[0, 1] = np.inf
            for a in (close, split, cash, cols, ps, ts):
                a.flags.writeable = False
            with np.errstate(all="ignore"):
                expected = _reference(close, split, cash, cols, ps, ts - ps)
                actual = verify._apply_quote_events(
                    close, split, cash, cols, ps, ts - ps
                )
            for a, b in zip(actual, expected, strict=True):
                assert a.shape == b.shape and a.dtype == b.dtype
                assert a.tobytes() == b.tobytes()
