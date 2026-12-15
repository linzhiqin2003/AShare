"""独立从发布矩阵核对公司行为；不调用构建期的任何对账函数。

前收、因子比、隐含比和差异化摊薄比例 k 都在这里另写一遍：构建与校验共用一个函数时，
函数里的错误会同时骗过两者。
"""

import json

import numpy as np

NOISE = 0.001
EPSILON = 1e-10
_AUDIT_CELLS = 131072


def _previous_close(close, seed):
    """逐行推进前收，返回每日之前的最近有限收盘价及下一块的初始值。"""
    output = np.empty(close.shape)
    last = np.array(seed, dtype=float)
    for i in range(close.shape[0]):
        output[i] = last
        row = close[i]
        last = np.where(np.isfinite(row), row, last)
    return output, last


def _seed(close, start, listed_first):
    seed = np.full(close.shape[1], np.nan)
    listed_first = np.asarray(listed_first)
    if start <= 0 or not listed_first.any():
        return seed

    # 通常前一交易日就能找到绝大多数价格。仍缺前收的少数列才需要继续向前。
    last = np.asarray(close[start - 1])
    fill = listed_first & np.isfinite(last)
    seed[fill] = last[fill]
    pending = np.flatnonzero(listed_first & ~fill)
    end = start - 1
    depth = 8
    while end and pending.size:
        first = max(0, end - min(depth, max(1, _AUDIT_CELLS // pending.size)))
        history = np.asarray(close[first:end])[::-1, pending]
        finite = np.isfinite(history)
        recent = finite.argmax(axis=0)
        found = finite[recent, np.arange(len(pending))]
        seed[pending[found]] = history[recent[found], found]
        pending = pending[~found]
        end = first
        depth = min(depth * 4, 512)
    return seed


def audit_actions(previous, ratio, split, cash, source, listed, *, tolerance, k_min):
    """按来源逐格核对；返回 (失败掩码, 用于报告的有效隐含比, k)。"""
    with np.errstate(all="ignore"):
        has_cash = cash != 0
        # 公告值隐含比：股数乘数 × 前收 / 除息参考价。
        announced = np.where(has_cash, split / (1 - cash / previous), split)
        # 差异化分红：a = P(1+ks)/(P-kc) 解出 k = (a-1) / (a*c/P + s)。
        s = split - 1
        k = np.where(
            has_cash,
            (ratio - 1) / (ratio * cash / previous + s),
            np.where(s > 0, (ratio - 1) / s, np.nan),
        )
        reference = np.where(has_cash, (previous - k * cash) / (1 + k * s), np.nan)
        diluted = np.where(has_cash, previous / reference, 1 + k * s)
    is_diluted = source == 5
    effective = np.where(is_diluted, diluted, announced)
    with np.errstate(all="ignore"):
        error = np.abs(effective / ratio - 1)
    usable = listed & np.isfinite(ratio) & (ratio > 0)
    moved = usable & (np.abs(ratio - 1) > EPSILON)
    event = listed & ((split != 1) | (cash != 0))
    mismatch = moved & ~(error <= tolerance)
    unbacked = event & ~moved
    # 事件来源只有四个代码，不构造整块整数查找索引。
    codes = np.asarray(source)
    backed = (codes == 1) | (codes == 2) | (codes == 3) | (codes == 5)
    wrong_source = listed & ((event & ~backed) | (~event & backed))
    k_bad = listed & is_diluted & ~((k >= k_min) & (k < 1))
    return mismatch | unbacked | wrong_source | k_bad, effective, k, k_bad


def _row_blocks(days, width, *arrays):
    """不拆开同一交易日。形状异常时保留整段检查，避免切片意外截短。"""
    if not all(a.shape == (days, width) for a in arrays):
        yield slice(0, None)
        return
    step = max(1, _AUDIT_CELLS // max(width, 1))
    for start in range(0, days, step):
        yield slice(start, min(start + step, days))


def _examples(mask, examples):
    remaining = 20 - len(examples)
    if remaining > 0:
        i, j = np.nonzero(mask)
        yield from zip(i[:remaining], j[:remaining], strict=True)


def audit_panel(store, dates):
    current = store.root / "panel/current.json"
    if not current.exists():
        return {"status": "not_built"}
    path = current.parent / json.loads(current.read_text())["version"]
    meta = json.loads((path / "metadata.json").read_text())
    ds, symbols = np.array(meta["dates"]), np.array(meta["symbols"])
    start = int(np.searchsorted(ds, dates[0]))
    end = int(np.searchsorted(ds, dates[-1], side="right"))
    if start >= end:
        return {"status": "no_overlap"}
    close = np.load(path / "close.npy", mmap_mode="r")
    factor = np.load(path / "adj_factor.npy", mmap_mode="r")
    listed = np.asarray(np.load(path / "is_listed.npy", mmap_mode="r")[start:end])
    split = np.asarray(np.load(path / "split.npy", mmap_mode="r")[start:end])
    cash = np.asarray(np.load(path / "cash_dividend.npy", mmap_mode="r")[start:end])
    source = np.asarray(np.load(path / "action_source.npy", mmap_mode="r")[start:end])
    seed = _seed(close, start, listed[0])
    closes = np.asarray(close[start:end])
    factors = np.asarray(factor[start:end])
    prior = (
        np.asarray(factor[start - 1 : start])
        if start
        else np.full((1, factors.shape[1]), np.nan)
    )
    reconciliation = dict(
        checked=0, failed=0, diluted_checked=0, diluted_failed=0, examples=[]
    )
    result = dict(
        status="complete",
        checked=0,
        failed=0,
        examples=[],
        reconciliation=reconciliation,
    )
    for rows in _row_blocks(
        end - start, len(symbols), closes, factors, listed, split, cash, source
    ):
        previous, seed = _previous_close(closes[rows], seed)
        block = factors[rows]
        # 整个区间从首日开始时，首行 NaN 会将分母提升到双精度。后续块保持同一类型。
        before = np.vstack((prior, block[:-1]))
        prior = np.asarray(block[-1:], dtype=before.dtype)
        with np.errstate(all="ignore"):
            ratio = block / before
        del before
        live = listed[rows]
        codes = source[rows]
        bad, effective, _, k_bad = audit_actions(
            previous,
            ratio,
            split[rows],
            cash[rows],
            codes,
            live,
            tolerance=meta.get("action_tolerance", 0.005),
            k_min=meta.get("action_k_min", 0.85),
        )
        usable = live & np.isfinite(ratio) & (ratio > 0)
        event = live & ((split[rows] != 1) | (cash[rows] != 0))
        distance = np.abs(ratio - 1)
        reconciliation["checked"] += int(
            ((usable & (distance > EPSILON)) | event).sum()
        )
        reconciliation["failed"] += int(bad.sum())
        reconciliation["diluted_checked"] += int((live & (codes == 5)).sum())
        reconciliation["diluted_failed"] += int(k_bad.sum())
        offset = start + rows.start
        problems = reconciliation["examples"]
        for i, j in _examples(bad, problems):
            problems.append(
                dict(
                    symbol=str(symbols[j]),
                    date=str(ds[offset + i]),
                    ratio=float(ratio[i, j]),
                    theta=float(effective[i, j]),
                    source=int(codes[i, j]),
                )
            )
        changed = usable & (distance > NOISE)
        missing = changed & ~event
        result["checked"] += int(changed.sum())
        result["failed"] += int(missing.sum())
        for i, j in _examples(missing, result["examples"]):
            result["examples"].append(
                dict(symbol=str(symbols[j]), date=str(ds[offset + i]))
            )
    return result


def audit_open_masks(store, dates):
    """用 panelbt 的 tradability 从发布矩阵重算开盘可买、可卖掩码，逐格比对。"""
    from panelbt.markets.ashare import tradability

    current = store.root / "panel/current.json"
    if not current.exists():
        return {"status": "not_built"}
    path = current.parent / json.loads(current.read_text())["version"]
    meta = json.loads((path / "metadata.json").read_text())
    if not {"can_buy_open", "can_sell_open"} <= set(meta["fields"]):
        return {"status": "field_absent"}
    ds, symbols = np.array(meta["dates"]), np.array(meta["symbols"])
    start = int(np.searchsorted(ds, dates[0]))
    end = int(np.searchsorted(ds, dates[-1], side="right"))
    if start >= end:
        return {"status": "no_overlap"}

    def load(name):
        return np.asarray(np.load(path / f"{name}.npy", mmap_mode="r")[start:end])

    buy, sell = tradability(
        load("open"),
        load("high"),
        load("low"),
        load("upper_limit"),
        load("lower_limit"),
        load("is_suspended") | ~load("has_quote"),
    )
    bad = (buy != load("can_buy_open")) | (sell != load("can_sell_open"))
    ii, jj = np.nonzero(bad)
    return dict(
        status="complete",
        checked=int(bad.size),
        failed=int(bad.sum()),
        examples=[
            dict(symbol=str(symbols[j]), date=str(ds[start + i]))
            for i, j in zip(ii[:20], jj[:20], strict=True)
        ],
    )
