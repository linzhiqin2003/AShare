"""合成夹具测试：ashare.data.crypto.btc5m 只读桥接与 Polymarket 5m 数据加载。"""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from datetime import UTC, datetime

import numpy as np
import polars as pl
import pytest

from ashare.backtest.crypto import crypto_minute_market
from ashare.data.crypto import btc5m
from ashare.data.crypto.timeutil import HOUR, millis


def _write_kline_zip(
    path,
    times_ms: list[int],
    *,
    step_ms: int,
    micro: bool = False,
    base: float = 80_000.0,
    write_checksum: bool = True,
) -> None:
    scale = 1000 if micro else 1
    lines = []
    for i, t in enumerate(times_ms):
        p = base + i
        lines.append(
            f"{t * scale},{p:.2f},{p + 2:.2f},{p - 2:.2f},{p + 1:.2f},1.5,"
            f"{(t + step_ms) * scale - 1},{1.5 * p:.2f},10,0.8,{0.8 * p:.2f},0"
        )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(path.name.replace(".zip", ".csv"), "\n".join(lines) + "\n")
    raw = buf.getvalue()
    path.write_bytes(raw)
    if write_checksum:
        sha = hashlib.sha256(raw).hexdigest()
        path.with_name(path.name + ".CHECKSUM").write_text(
            f"{sha}  {path.name}\n", encoding="utf-8"
        )


def test_load_spot_bars_1m_5m_1s_dedup_checksum_and_market_integration(
    tmp_path,
) -> None:
    # 1) 1m zips: monthly (ms, base=80_000) + overlapping daily (us, base=81_000 -> daily wins)
    t_day = millis("2026-11-01T00:00:00")
    t_10m = [t_day + i * 60_000 for i in range(10)]
    _write_kline_zip(
        tmp_path / "BTCUSDT-1m-2026-11.zip",
        t_10m,
        step_ms=60_000,
        micro=False,
        base=80_000.0,
    )
    _write_kline_zip(
        tmp_path / "BTCUSDT-1m-2026-11-01.zip",
        t_10m,
        step_ms=60_000,
        micro=True,
        base=81_000.0,
    )

    df_1m = btc5m.load_spot_bars(
        t_day, t_day + 10 * 60_000, interval="1m", root=tmp_path, verify_checksum=True
    )
    assert df_1m.height == 10
    assert df_1m["open"][0] == pytest.approx(81_000.0)  # daily overrides monthly
    assert df_1m["open_time"][0] == t_day

    df_5m = btc5m.load_spot_bars(
        t_day, t_day + 10 * 60_000, interval="5m", root=tmp_path
    )
    assert df_5m.height == 2
    assert df_5m["complete"].all()
    assert df_5m["minutes"].to_list() == [5, 5]

    # Directly plugs into crypto_minute_market!
    mkt = crypto_minute_market(
        ["BTCUSDT"],
        t_day,
        t_day + 10 * 60_000,
        kind="spot",
        interval="5m",
        frames={"BTCUSDT": df_5m},
    )
    assert mkt.market.shape == (2, 1)
    assert mkt.arrays["tradable"].all()

    # 2) 1s zip with microsecond timestamps -> 1s & 5s aggregation
    t_30s = [t_day + i * 1_000 for i in range(30)]
    _write_kline_zip(
        tmp_path / "BTCUSDT-1s-2026-11-01.zip",
        t_30s,
        step_ms=1_000,
        micro=True,
        base=82_000.0,
    )
    df_1s = btc5m.load_spot_bars(t_day, t_day + 30_000, interval="1s", root=tmp_path)
    assert df_1s.height == 30
    df_5s = btc5m.load_spot_bars(t_day, t_day + 30_000, interval="5s", root=tmp_path)
    assert df_5s.height == 6
    assert df_5s["seconds"].to_list() == [5] * 6
    assert df_5s["complete"].all()

    # 3) Corrupted checksum rejected when verify_checksum=True
    (tmp_path / "BTCUSDT-1s-2026-11-01.zip.CHECKSUM").write_text(
        "0" * 64 + "  BTCUSDT-1s-2026-11-01.zip\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="SHA-256"):
        btc5m.load_spot_bars(
            t_day, t_day + 30_000, interval="1s", root=tmp_path, verify_checksum=True
        )


def test_load_polymarket_contracts_and_l2_unified_schema(tmp_path) -> None:
    t0_sec = int(datetime(2026, 11, 29, 0, 0, tzinfo=UTC).timestamp())
    t1_sec = t0_sec + 300
    gamma = {
        f"btc-updown-5m-{t0_sec}": {
            "id": "101",
            "conditionId": "0xaaa",
            "eventStartTime": "2026-11-29T00:00:00Z",
            "endDate": "2026-11-29T00:05:00Z",
            "resolutionSource": "https://data.chain.link/streams/btc-usd-twap-60s-streams",
            "outcomes": '["Up", "Down"]',
            "outcomePrices": '["1", "0"]',
            "clobTokenIds": '["tok_up_0", "tok_dn_0"]',
            "feesEnabled": True,
            "feeSchedule": {"rate": 0.05, "exponent": 1},
            "meta": {"priceToBeat": 90000.0, "finalPrice": 90010.5},
        },
        f"btc-updown-5m-{t1_sec}": {
            "id": "102",
            "conditionId": "0xbbb",
            "eventStartTime": "2026-11-29T00:05:00Z",
            "endDate": "2026-11-29T00:10:00Z",
            "resolutionSource": "https://data.chain.link/streams/btc-usd-twap-30s-streams",
            "outcomes": '["Up", "Down"]',
            "outcomePrices": '["0", "1"]',
            "clobTokenIds": '["tok_up_1", "tok_dn_1"]',
            "feesEnabled": True,
            "feeSchedule": {"rate": 0.01, "exponent": 1},
            "meta": {"priceToBeat": 90010.5, "finalPrice": 89995.0},
        },
    }
    (tmp_path / f"gamma-{t0_sec}.json").write_text(json.dumps(gamma), encoding="utf-8")
    (tmp_path / f"price-{t0_sec}.json").write_text(
        json.dumps({str(t0_sec): [[t0_sec + 12, 0.54]]}), encoding="utf-8"
    )

    c_all = btc5m.load_polymarket_contracts(root=tmp_path, include_clob_first=True)
    assert c_all.height == 2
    assert c_all["outcome_up"].to_list() == [1, 0]
    assert c_all["twap_window_s"].to_list() == [60, 30]
    assert c_all["first_clob_up_price"][0] == pytest.approx(0.54)
    assert c_all["first_clob_up_price"][1] is None

    c_60 = btc5m.load_polymarket_contracts(root=tmp_path, twap_window_s=60)
    assert c_60.height == 1
    assert c_60["fee_rate"][0] == pytest.approx(0.05)

    # L2 curves (UInt64 seq) + earlier (Int64 seq) unify cleanly without schema errors.
    (tmp_path / "l2" / "curves").mkdir(parents=True)
    (tmp_path / "l2" / "earlier").mkdir(parents=True)
    base_row = dict(
        up=[True],
        ts=[t0_sec * 1000 + 5000],
        recv=[t0_sec * 1000 + 5050],
        bid_best=[0.52],
        bid_avg10=[0.52],
        bid_fee10=[0.012],
        bid_last10=[0.52],
        bid_avg100=[0.51],
        bid_fee100=[0.012],
        bid_last100=[0.51],
        ask_best=[0.54],
        ask_avg10=[0.54],
        ask_fee10=[0.012],
        ask_last10=[0.54],
        ask_avg100=[0.55],
        ask_fee100=[0.012],
        ask_last100=[0.55],
    )
    pl.DataFrame(
        {
            "t": pl.Series([t0_sec], dtype=pl.Int64),
            "seq": pl.Series([1], dtype=pl.UInt64),
            **base_row,
        }
    ).write_parquet(tmp_path / "l2" / "curves" / "2026-11-29-00.parquet")

    t_early = int(datetime(2026, 11, 18, 5, 0, tzinfo=UTC).timestamp())
    pl.DataFrame(
        {
            "t": pl.Series([t_early], dtype=pl.Int64),
            "seq": pl.Series([2], dtype=pl.Int64),
            **base_row,
        }
    ).write_parquet(tmp_path / "l2" / "earlier" / "2026-11-18-05.parquet")

    l2_all = btc5m.load_polymarket_l2(root=tmp_path)
    assert l2_all.height == 2
    assert l2_all["seq"].dtype == pl.Int64
    assert set(l2_all["source"].to_list()) == {"earlier", "recent"}
    np.testing.assert_array_equal(
        l2_all["t_ms"].to_numpy(), l2_all["t"].to_numpy() * 1000
    )

    # Lazy scan with time pruning returns only recent window.
    l2_slice = btc5m.load_polymarket_l2(
        t0_sec * 1000, t0_sec * 1000 + HOUR, root=tmp_path, lazy=True
    ).collect()
    assert l2_slice.height == 1
    assert l2_slice["source"][0] == "recent"

    # Raw L2 trades table
    tr_dir = tmp_path / "l2" / "data" / "trades" / "2026-11-29"
    tr_dir.mkdir(parents=True)
    pl.DataFrame(
        dict(
            seq=pl.Series([10], dtype=pl.UInt64),
            coin=["btc"],
            slug=[f"btc-updown-5m-{t0_sec}"],
            outcome=["Up"],
            taker_side=["BUY"],
            price=[0.54],
            size=[25.0],
            fee_rate_bps=[100],
            ts=pl.Series([datetime(2026, 11, 29, 0, 1, tzinfo=UTC)]).dt.cast_time_unit(
                "ms"
            ),
            recv=pl.Series(
                [datetime(2026, 11, 29, 0, 1, tzinfo=UTC)]
            ).dt.cast_time_unit("ms"),
        )
    ).write_parquet(tr_dir / "00.parquet")

    tr = btc5m.load_polymarket_trades(
        t0_sec * 1000, t0_sec * 1000 + HOUR, root=tmp_path
    )
    assert tr.height == 1
    assert tr["price"][0] == pytest.approx(0.54)

    info = btc5m.status(root=tmp_path)
    assert info["polymarket_gamma_batches"] == 1
    assert info["polymarket_l2_recent_hours"] == 1
    assert info["polymarket_l2_earlier_hours"] == 1
    assert info["polymarket_l2_trade_files"] == 1


def test_location_json_pointer_resolution(tmp_path, monkeypatch) -> None:
    ext_cache = tmp_path / "external_btc5m"
    ext_cache.mkdir()
    data_root = tmp_path / "data_root"
    ptr_dir = data_root / "crypto_btc5m"
    ptr_dir.mkdir(parents=True)
    (ptr_dir / "LOCATION.json").write_text(
        json.dumps(
            dict(
                path=str(ext_cache),
                moved_at="2026-12-06T12:00:00+00:00",
                files=0,
                bytes=0,
            )
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("ASHARE_DATA_DIR", str(data_root))
    assert btc5m.root_dir() == ext_cache.resolve()


@pytest.mark.parametrize(
    "base,interval,step,case",
    [
        (base, interval, step, case)
        for case in ("sorted", "duplicate", "reverse")
        for base, interval, step in [
            ("1m", "1m", 60000),
            ("1m", "5m", 60000),
            ("1s", "1s", 1000),
            ("1s", "5s", 1000),
        ]
    ]
    + [("1m", "1m", 60000, "day"), ("1s", "1s", 1000, "day")],
)
def test_spot_bars_match_keep_last_across_archives(
    tmp_path, base, interval, step, case
):
    # 两包在各自内部有序还不够，归一成毫秒后需连同边界一起检查。
    edge = millis("2025-01-01T00:00:00")
    earlier = [edge + k * step for k in range(-2409, 0)]
    later = [edge + k * step for k in range(2477)]
    if case == "day":
        earlier, later = earlier[-721:], later[:720]
    elif case == "duplicate":
        earlier.append(later[0])
        later[-2] = later[-1]
    elif case == "reverse":
        later[4], later[5] = later[5], later[4]
    files = [
        tmp_path / f"BTCUSDT-{base}-2024-12.zip",
        tmp_path / f"BTCUSDT-{base}-2025-01.zip",
    ]
    _write_kline_zip(files[0], earlier, step_ms=step, base=2000.0)
    _write_kline_zip(files[1], later, step_ms=step, micro=True, base=30000.0)
    start = earlier[1]
    end = later[-1] + step
    actual = btc5m.load_spot_bars(
        start, end, interval=interval, root=tmp_path, verify_checksum=True
    )
    expected = pl.concat([btc5m._read_vision_zip(f) for f in files])
    expected = expected.filter(
        (pl.col("open_time") >= start) & (pl.col("open_time") < end)
    )
    expected = expected.unique(subset=["open_time"], keep="last").sort("open_time")
    if interval == "5m":
        expected = btc5m.minute.aggregate(expected, interval=300000)
    elif interval == "5s":
        expected = btc5m._aggregate_subminute(expected, 5000)
    assert actual.schema == expected.schema
    assert actual.flags == expected.flags
    assert actual.height == expected.height
    for name in actual.columns:
        assert actual[name].to_numpy().tobytes() == expected[name].to_numpy().tobytes()
    assert actual.write_ipc(None).getvalue() == expected.write_ipc(None).getvalue()


@pytest.mark.parametrize("case", ["missing-price", "missing-time", "off-grid", "long"])
def test_spot_bars_preserve_full_sort_when_layout_matters(tmp_path, monkeypatch, case):
    # 有空值时，IPC 会保留底层槽位。长周期分组的求和可能受物理布局影响。
    ts = np.arange(8193, dtype=np.int64) * 1000 + millis("2024-01-01")
    if case == "off-grid":
        ts[53] += 1
    frame = pl.DataFrame({"open_time": ts, "open": ts / 1000.0})
    if case.startswith("missing"):
        field = "open" if case == "missing-price" else "open_time"
        frame = frame.with_columns(
            pl.when(pl.col("open_time") == ts[500])
            .then(None)
            .otherwise(pl.col(field))
            .alias(field)
        )
    source = pl.concat([frame[:503], frame[503:]])
    (tmp_path / "BTCUSDT-1s-2024-01.zip").touch()
    monkeypatch.setattr(btc5m, "_read_vision_zip", lambda *args, **kwargs: source)
    seen = []

    def before_aggregate(df, bar_ms):
        seen.append(bar_ms)
        return df

    monkeypatch.setattr(btc5m, "_aggregate_subminute", before_aggregate)
    interval = "30s" if case == "long" else "5s"
    actual = btc5m.load_spot_bars(root=tmp_path, interval=interval)
    expected = source.unique(subset=["open_time"], keep="last").sort("open_time")
    assert seen == [30000 if case == "long" else 5000]
    assert actual.write_ipc(None).getvalue() == expected.write_ipc(None).getvalue()
