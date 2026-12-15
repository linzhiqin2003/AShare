"""面板选列应保留原始位模式、请求顺序、存储方式和公司行为坐标。"""

import datetime as dt
import io
import json
from pathlib import Path

import numpy as np
import pytest

from ashare.data.fund_reader import FundData
from ashare.data.overseas_reader import OverseasData
from ashare.data.reader import Data, _project_columns


def bits(n, m, dtype):
    dt = np.dtype(dtype)
    raw = np.random.default_rng(126).integers(
        256, size=(n, m * dt.itemsize), dtype="u1"
    )
    if dtype == "f8" and m >= 5:
        raw.view("u8")[:, :5] = [
            0x8000000000000000,
            0x7FF800000000001A,
            0xFFF800000000002B,
            0x7FF0000000000000,
            0xFFF0000000000000,
        ]
    return raw.view(dt)


@pytest.mark.parametrize("dtype", ["?", "u1", "f8", ">f8", "f4", ">i8"])
@pytest.mark.parametrize("layout", ["C", "F", "reversed"])
def test_projection_preserves_bits_and_layout(dtype, layout):
    source = bits(1027, 547, dtype)
    if layout == "F":
        source = np.asfortranarray(source)
    elif layout == "reversed":
        source = source[::-1, ::-1]
    source.flags.writeable = False
    cols = np.arange(542, -1, -1)
    for rows, selection in (
        (source, cols),
        (source[:1024], cols[:512]),
        (source[:1023], cols[:512]),
        (source, cols[:1]),
        (source[:1], cols),
        (source[:0], cols),
        (source, cols[:0]),
    ):
        expected = np.ascontiguousarray(rows[:, selection])
        actual = _project_columns(rows, selection)
        assert actual.dtype == expected.dtype
        assert actual.shape == expected.shape
        assert actual.strides == expected.strides
        assert actual.flags.owndata == expected.flags.owndata
        assert actual.flags.c_contiguous
        assert actual.tobytes() == expected.tobytes()
        assert not np.shares_memory(actual, rows)


def make_panel(root, market, *, sorted_codes=True):
    n, m = 1031, 541
    dates = [
        (dt.date(2000, 1, 1) + dt.timedelta(days=i)).strftime("%Y%m%d")
        for i in range(n)
    ]
    codes = [f"{i:06}" for i in range(m)]
    if not sorted_codes:
        codes[240], codes[401] = codes[401], codes[240]
    folder = {"cn": "cn/panel", "hk": "hk/panel_all", "fund": "cn/fund_panel/fund"}[
        market
    ]
    path = root / folder / "v1"
    path.mkdir(parents=True)
    meta = dict(
        version="v1", shape=[n, m], fields={"close": {}}, dates=dates, symbols=codes
    )
    (path / "metadata.json").write_text(json.dumps(meta))
    (path.parent / "current.json").write_text(json.dumps(dict(version="v1")))
    raw = bits(n, m, "f8")
    np.save(path / "close.npy", raw)
    if market == "cn":
        np.savez(
            path / "corporate_actions.npz",
            shape=[n, m],
            days=[0, 1, 1, 2, n - 2, n - 1],
            cols=[0, 2, 5, m - 1, 3, 1],
            split=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            cash_div=[0.0, -0.0, 2.0, 3.0, 4.0, 5.0],
        )
        read = Data(root).panel
    elif market == "hk":
        read = OverseasData(root).panel
    else:
        data = FundData(root / "cn")

        def read(*args, **kwargs):
            return data.panel("fund", *args, **kwargs)

    return read, raw, codes, dates


@pytest.mark.parametrize("market", ["cn", "hk", "fund"])
def test_read_only_projection_through_public_reader(tmp_path, market):
    read, raw, codes, dates = make_panel(tmp_path, market, sorted_codes=market != "hk")
    order = np.arange(522, -1, -1)
    requested = [codes[i] for i in order]
    panel = read("close", dates[1], dates[-2], symbols=iter(requested))
    expected = np.ascontiguousarray(raw[1:-1, order])
    assert panel.shape == expected.shape
    assert panel.version == "v1"
    assert panel.symbols.tolist() == requested
    assert panel.dates.tolist() == dates[1:-1]
    assert panel["close"].tobytes() == expected.tobytes()
    assert panel["close"].strides == expected.strides
    for arr in (panel["close"], panel.symbols, panel.dates):
        assert not arr.flags.writeable
    if market == "hk":
        assert type(panel["close"]) is np.ndarray
        assert panel._temporary is None
    else:
        assert isinstance(panel["close"], np.memmap)
        contents = io.BytesIO()
        np.save(contents, expected)
        assert Path(panel["close"].filename).read_bytes() == contents.getvalue()
    if market == "cn":
        days, cols, split, cash = panel.corporate_actions()
        assert days.tolist() == [0, 0, len(dates) - 3]
        assert cols.tolist() == [517, 520, 519]
        assert split.tolist() == [3.0, 2.0, 5.0]
        assert cash.tobytes() == np.array([2.0, -0.0, 4.0]).tobytes()
    with pytest.raises(ValueError, match="symbols 不允许重复"):
        read("close", symbols=requested + [requested[0]])
    with pytest.raises(KeyError, match="unknown"):
        read("close", symbols=requested + ["unknown"])
    full = read("close")
    assert full._temporary is None
    assert isinstance(full["close"], np.memmap)
    assert not full["close"].flags.writeable
    assert full["close"].tobytes() == raw.tobytes()


def test_fund_legacy_unsorted_lookup_still_uses_scalar_positions(tmp_path):
    read, raw, codes, _ = make_panel(tmp_path, "fund", sorted_codes=False)
    # 列名倒置时批量二分可能沿用前一位置，把 386 映到 402。
    requested = [codes[381], codes[386], *codes[:62]]
    index = [int(np.searchsorted(codes, c)) for c in requested]
    panel = read("close", symbols=requested)
    assert panel["close"].tobytes() == raw[:, index].tobytes()
