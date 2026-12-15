"""FuturesBook isolates its stored inputs without retaining temporary panels."""

from collections import Counter

import numpy as np
import pytest
from panelbt import futures_book as m


def inputs(t=9, n=19):
    price = np.full((t, n), 100.0)
    return dict(
        settlement=price.copy(),
        close=price.copy(),
        open=price.copy(),
        high=price.copy(),
        low=price.copy(),
        volume=np.ones_like(price),
        expiry=np.full(n, t),
        multiplier=10.0,
        margin_rate=np.full((1, n), 0.1),
        fee_rate=np.full((t, 1), 0.0001),
        infer_locked=True,
    )


@pytest.mark.parametrize("infer", [False, True])
def test_owned_bars_and_fees_do_not_alias_or_mutate_inputs(monkeypatch, infer):
    kw = inputs()
    kw["infer_locked"] = infer
    kw["volume"][1, :3] = [np.nan, np.inf, -0.0]
    kw["high"] = np.asfortranarray(kw["high"])
    kw["open"] = kw["open"][:, ::-1]
    originals = {k: v.tobytes() for k, v in kw.items() if isinstance(v, np.ndarray)}
    fields = ("close", "open", "high", "low", "volume")
    calls = Counter()
    original = m._panel

    def checked(value, *args, **kwargs):
        for key in fields:
            if value is kw[key]:
                calls[key] += 1
        return original(value, *args, **kwargs)

    monkeypatch.setattr(m, "_panel", checked)
    book = m.FuturesBook(**kw)
    for key, before in originals.items():
        assert kw[key].tobytes() == before
        assert kw[key].flags.writeable
    for field in fields:
        array = getattr(book.market, field)
        assert not np.shares_memory(array, kw[field])
        expected = np.nan_to_num(kw[field]) if field == "volume" else kw[field]
        assert array.tobytes() == expected.tobytes()
    for field in ("settlement", "margin_rate", "fee_rate"):
        array = getattr(book.market.futures, field)
        assert not np.shares_memory(array, kw[field])
        expected = np.broadcast_to(kw[field], book.shape)
        assert array.tobytes() == expected.tobytes()
    assert calls == Counter(dict.fromkeys(fields, 1))


def test_locked_bars_skip_opening_row_and_respect_first_trade():
    kw = inputs()
    kw["tradable"] = np.ones((9, 19), bool)
    kw["tradable"][:2, 0] = False
    for key in ("open", "close", "high", "low"):
        kw[key][:, 0] = [101, 101, 101, 102, 99, 99, 100, 99, 102]
    kw["volume"][5, 0] = 0
    book = m.FuturesBook(**kw)
    assert np.flatnonzero(book.locked_up[:, 0]).tolist() == [3, 8]
    assert np.flatnonzero(book.locked_down[:, 0]).tolist() == [4, 7]
    assert not book.locked_up[:, 1:].any() and not book.locked_down[:, 1:].any()


def test_invalid_price_reports_first_cell_without_enumerating_every_match(monkeypatch):
    kw = inputs()
    kw["close"] = np.asfortranarray(kw["close"])
    kw["close"][3, 7:] = 0.0
    kw["close"][4:] = -1.0

    def forbidden(*args, **kwargs):
        raise AssertionError("unexpected coordinate table for a single error")

    monkeypatch.setattr(np, "argwhere", forbidden)
    with pytest.raises(ValueError, match=r"close: .*\(row 3, column 7\)"):
        m.FuturesBook(**kw, validate=False)


def test_missing_rate_does_not_enumerate_bad_cells(monkeypatch):
    kw = inputs()
    kw["margin_rate"] = np.ones((9, 19))
    kw["margin_rate"][2:, 5:] = np.nan
    kw["margin_rate"][4:, 0] = np.nan
    original = np.nonzero

    def columns_only(mask):
        assert not np.array_equal(mask, np.isnan(kw["margin_rate"]))
        return original(mask)

    monkeypatch.setattr(np, "nonzero", columns_only)
    with pytest.raises(
        ValueError, match=r"columns \[0, 5, 6, 7, 8, 9, 10, 11, 12, 13\]"
    ):
        m.FuturesBook(**kw)


def test_negative_infinite_volume_rejected_without_mutating_source():
    kw = inputs()
    kw["volume"][0, 0] = -np.inf
    before = kw["volume"].tobytes()
    with pytest.raises(ValueError, match="volume: expected finite nonnegative"):
        m.FuturesBook(**kw)
    assert kw["volume"].tobytes() == before
