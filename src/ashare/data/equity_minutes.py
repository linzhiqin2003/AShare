"""日内分时投影。按证券分批，将时间戳放入对应时段，缺柱不移动后面的成交。"""

from __future__ import annotations

import numpy as np
import polars as pl

from .equity_minute_terms import GRIDS, VALUES
from .equity_read import (
    KEYS,
    coordinates,
    day,
    effective,
    raw,
    read_many,
    timestamp_day,
)

CHECKS = {
    grid.prefix + key + suffix
    for grid in GRIDS.values()
    for key in ("vol_gap", "amount_gap", "close_gap", "volume_ok", "valid")
    for suffix in grid.checkpoints
}


def reference(archive, w, specs):
    """独立日线也遵守相同的历史版本区间。只在量额或价格核对时加载。"""
    if not any(s.name in CHECKS for s in specs):
        return None
    cols = ("vol", "amount", "close")
    f = raw(archive, "daily", w, [*KEYS, *cols], lo=w.start)
    if f is None:
        return None
    f = effective(f, w, day("trade_date"), 0)
    f, r, c = coordinates(f, w)
    if f.select(pl.struct(KEYS).is_duplicated().any()).item():
        raise ValueError("独立日线核对出现重复键")
    result = {}
    for k, factor in zip(cols, (100, 1000, 1), strict=True):
        result[k] = np.full(w.listed.shape, np.nan)
        result[k][r, c] = f[k].cast(pl.Float64, strict=False).to_numpy() * factor
    return result


def _corr(x, y):
    a = x - x.mean(axis=1, keepdims=True)
    b = y - y.mean(axis=1, keepdims=True)
    den = np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))
    # 重复浮点数的减均值残差可能并非逐位等于 0。
    return np.where(
        (np.ptp(x, axis=1) > 0) & (np.ptp(y, axis=1) > 0),
        np.clip((a * b).sum(axis=1) / den, -1, 1),
        np.nan,
    )


def _metrics(a, present, extra, check, grid):
    """计算只依赖当日可见值。缺一根柱的累计量、收益路径和波动保留为空。"""
    o, h, low, c, v, m = (a[col] for col in VALUES)
    n = grid.n
    end, pm = n + 1, n // 2 + 1
    last5, last15 = 5 // grid.step, 15 // grid.step
    core = slice(1, end)
    seen = present[:, core]
    vol = v[:, core]
    good_price = (
        np.isfinite(o)
        & np.isfinite(c)
        & np.isfinite(h)
        & np.isfinite(low)
        & (low > 0)
        & (h >= np.maximum(o, c))
        & (low <= np.minimum(o, c))
    )
    good_flow = (
        np.isfinite(m) & np.isfinite(v) & (m >= 0) & (v >= 0) & ((v > 0) | (m == 0))
    )
    valid_vol = np.where(np.isfinite(v) & (v >= 0), v, np.nan)
    valid_amt = np.where(np.isfinite(m) & (m >= 0), m, np.nan)
    post = present[:, end:]

    def after(x):
        return np.where(
            post.any(axis=1), np.where(post, x[:, end:], 0).sum(axis=1), np.nan
        )

    post_vol, post_amt = after(valid_vol), after(valid_amt)
    vv, aa = valid_vol[:, core], valid_amt[:, core]
    sv, sa = vv.sum(axis=1), aa.sum(axis=1)
    all_vol, all_amt = sv + valid_vol[:, 0], sa + valid_amt[:, 0]
    close = np.where(c[:, :end] > 0, c[:, :end], np.nan)
    prices = close[:, 1:]
    ret = np.log(prices / close[:, :-1])
    good = np.isfinite(ret).all(axis=1)
    valid_path = good & (sv > 0)

    def metric(x):
        return np.where(valid_path, x, np.nan)

    def positive(x):
        return np.where(x > 0, x, np.nan)

    svp, sap = positive(sv), positive(sa)
    out = {
        "count": seen.sum(axis=1),
        "traded": ((vol > 0) & seen).sum(axis=1),
        "zero_vol": ((vol == 0) & seen).sum(axis=1),
        "bad_price": (seen & ~good_price[:, core]).sum(axis=1),
        "bad_flow": (seen & ~good_flow[:, core]).sum(axis=1),
        "extra": extra,
        "auction": present[:, 0],
        "auction_share": valid_vol[:, 0] / positive(all_vol),
        "auction_amount_share": valid_amt[:, 0] / positive(all_amt),
        "post_count": post.sum(axis=1),
        "post_bad_price": np.where(
            post.any(axis=1), (post & ~good_price[:, end:]).sum(axis=1), np.nan
        ),
        "post_bad_flow": np.where(
            post.any(axis=1), (post & ~good_flow[:, end:]).sum(axis=1), np.nan
        ),
        "post_vol": post_vol,
        "post_amount": post_amt,
        "post_price": post_amt / positive(post_vol),
        "session_vol": sv,
        "session_amount": sa,
        "session_vwap": sa / svp,
    }
    blank = np.full(len(o), np.nan)
    base_v, base_a, base_c = (check.get(k, blank) for k in ("vol", "amount", "close"))
    # 仅按固定时间截断，不事后选与日线最接近的标签。各截点的缺档独立保留。
    for suffix, stop in grid.checkpoints.items():
        vol_to = all_vol + valid_vol[:, end:stop].sum(axis=1)
        amt_to = all_amt + valid_amt[:, end:stop].sum(axis=1)
        out["vol_gap" + suffix] = vol_to / positive(base_v) - 1
        out["amount_gap" + suffix] = amt_to / positive(base_a) - 1
        out["close_gap" + suffix] = positive(c[:, stop - 1]) / positive(base_c) - 1
        comparable = (
            (base_v > 0) & (base_a > 0) & np.isfinite(vol_to) & np.isfinite(amt_to)
        )
        ok = (np.abs(vol_to - base_v) <= np.maximum(1, 0.001 * base_v)) & (
            np.abs(amt_to - base_a) <= np.maximum(10, 0.001 * base_a)
        )
        out["volume_ok" + suffix] = np.where(comparable, ok.astype(float), np.nan)
        valid = (
            comparable
            & ok
            & (extra == 0)
            & (sv > 0)
            & present[:, :stop].all(axis=1)
            & good_price[:, :stop].all(axis=1)
            & good_flow[:, :stop].all(axis=1)
        )
        out["valid" + suffix] = (
            np.where(present[:, stop - 1], valid, np.nan) if suffix else valid
        )
    for window, (i, j) in grid.periods.items():
        wv = valid_vol[:, i:j].sum(axis=1)
        wa = valid_amt[:, i:j].sum(axis=1)
        by_period = {
            "high": positive(h[:, i:j]).max(axis=1),
            "low": positive(low[:, i:j]).min(axis=1),
            "vol": wv,
            "amount": wa,
            "vwap": wa / positive(wv),
            "ret": np.where(
                present[:, i:j].all(axis=1) & (wv > 0),
                close[:, j - 1] / positive(o[:, i]) - 1,
                np.nan,
            ),
            "vol_share": wv / svp,
            "rv": np.where(
                wv > 0, np.sqrt(np.square(ret[:, i - 1 : j - 1]).sum(axis=1)), np.nan
            ),
        }
        out.update({window + "_" + k: x for k, x in by_period.items()})
    square = np.square(ret)
    rv2 = square.sum(axis=1)
    absolute = np.abs(ret)
    weights = vv / svp[:, None]
    out.update(
        rv=metric(np.sqrt(rv2)),
        rv_up=metric(np.sqrt(np.square(np.maximum(ret, 0)).sum(axis=1))),
        rv_down=metric(np.sqrt(np.square(np.minimum(ret, 0)).sum(axis=1))),
        rv_peak=metric(square.max(axis=1) / positive(rv2)),
        bipower=metric(np.pi / 2 * (absolute[:, 1:] * absolute[:, :-1]).sum(axis=1)),
        skew=metric((square * ret).mean(axis=1) / positive(rv2 / n) ** 1.5),
        kurt=metric((square * square).mean(axis=1) / positive(rv2 / n) ** 2),
        abs_ret=metric(absolute.sum(axis=1)),
        ret_max=metric(ret.max(axis=1)),
        ret_min=metric(ret.min(axis=1)),
        ret_auto=metric(_corr(ret[:, 1:], ret[:, :-1])),
        up_count=metric((ret > 0).sum(axis=1)),
        flat_count=metric((ret == 0).sum(axis=1)),
        reversals=metric((ret[:, 1:] * ret[:, :-1] < 0).sum(axis=1)),
        efficiency=metric(ret.sum(axis=1) / positive(absolute.sum(axis=1))),
        max_drawdown=metric(
            1 - (close / np.maximum.accumulate(close, axis=1)).min(axis=1)
        ),
        max_rebound=metric(
            (close / np.minimum.accumulate(close, axis=1)).max(axis=1) - 1
        ),
        high_slot=np.where(
            (h[:, core] > 0).all(axis=1) & (sv > 0),
            np.argmax(h[:, core], axis=1) + 1,
            np.nan,
        ),
        low_slot=np.where(
            (low[:, core] > 0).all(axis=1) & (sv > 0),
            np.argmin(low[:, core], axis=1) + 1,
            np.nan,
        ),
        peak_slot=np.where(sv > 0, np.argmax(vv, axis=1) + 1, np.nan),
        vol_hhi=np.square(weights).sum(axis=1),
        vol_top=weights.max(axis=1),
        vol_top3=np.partition(weights, -3, axis=1)[:, -3:].sum(axis=1),
        vol_time=(weights * np.arange(1, end)).sum(axis=1),
        amount_hhi=np.square(aa / sap[:, None]).sum(axis=1),
        up_vol_share=metric(np.where(ret > 0, weights, 0).sum(axis=1)),
        down_vol_share=metric(np.where(ret < 0, weights, 0).sum(axis=1)),
        ret_vol_corr=metric(_corr(ret, vv)),
        abs_vol_corr=metric(_corr(absolute, vv)),
        price_vol_corr=_corr(prices, vv),
        vwap_gap=close[:, -1] / positive(out["session_vwap"]) - 1,
        lunch_gap=positive(o[:, pm]) / close[:, pm - 1] - 1,
        tail5=np.where(
            present[:, n - last5 : end].all(axis=1),
            close[:, n] / close[:, n - last5] - 1,
            np.nan,
        ),
        tail15=np.where(
            present[:, n - last15 : end].all(axis=1),
            close[:, n] / close[:, n - last15] - 1,
            np.nan,
        ),
        tail15_vol=vv[:, -last15:].sum(axis=1) / svp,
        first15=np.where(
            present[:, : last15 + 1].all(axis=1),
            close[:, last15] / close[:, 0] - 1,
            np.nan,
        ),
        first15_vol=vv[:, :last15].sum(axis=1) / svp,
    )
    return {grid.prefix + name: values for name, values in out.items()}


def intraday(records, w, specs, reference):
    """同日同标的先按修订与换码规则选版本，再按时钟放入矩阵。"""
    grid = GRIDS[specs[0].source]
    if any(s.source != grid.name for s in specs):
        raise ValueError("同一分时批次不能混合不同频率")
    ticks = np.fromiter(map(int, grid.clock), dtype=np.int16)
    want = {s.name for s in specs}
    computed = any(s.op != "bar" for s in specs)
    needed = list(VALUES) if computed else sorted({s.columns[0] for s in specs})
    f = read_many(records, ["ts_code", "trade_time", *needed])
    if f is None:
        return None
    f = effective(f, w, timestamp_day("trade_time"), 0)
    f, r, c = coordinates(f, w)
    if not len(f):
        return None
    length = len(w.symbols)
    keys, rows = np.unique(r.astype(np.int64) * length + c, return_inverse=True)
    days, codes = np.divmod(keys, length)
    key = (
        f["trade_time"].str.slice(11, 5).str.replace(":", "").cast(pl.Int16).to_numpy()
    )
    slots = np.searchsorted(ticks, key)
    inside = (slots < len(ticks)) & (ticks[np.minimum(slots, len(ticks) - 1)] == key)
    present = np.zeros((len(keys), len(ticks)), dtype=bool)
    pos = rows[inside], slots[inside]
    present[pos] = True
    if present.sum() != inside.sum():
        raise ValueError("同一证券同一时点存在冲突分钟记录")
    data = {}
    for col in needed:
        matrix = np.full(present.shape, np.nan)
        matrix[pos] = f[col].cast(pl.Float64, strict=False).to_numpy()[inside]
        data[col] = matrix
    values = {}
    for i, tick in enumerate(grid.clock):
        for col, matrix in data.items():
            name = grid.prefix + col + "_" + tick
            if name in want:
                values[name] = matrix[:, i]
    if computed:
        extra = np.bincount(rows[~inside], minlength=len(keys))
        checks = {k: v[days, codes] for k, v in (reference or {}).items()}
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            values.update(_metrics(data, present, extra, checks, grid))
    return pl.DataFrame(
        {
            "trade_date": w.dates[days],
            "ts_code": w.symbols[codes],
            **{s.name: values[s.name] for s in specs},
        }
    )
