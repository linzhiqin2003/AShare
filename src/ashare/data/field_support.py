"""将每个字段的有值格与当日核对标记取交集。分钟价格另查同刻成交量。"""

import re

import numpy as np

# 仅使用已审过取值语义的 0/1 标记。部分后缀相同的列是匹配家数，不能用于此处。
GROUP_CHECKS = {
    "moneyflow": "mf_reconciled",
    "minute_5": "m5_volume_ok",
    "minute_1": "m1_volume_ok",
    "minute_1_am": "m1_volume_ok",
    "minute_1_pm": "m1_volume_ok",
    "minute_1_post": "m1_volume_ok_1530",
    "after_hours": "after_hours_matched",
    "margin_detail": "margin_matched",
    "stk_auction_o": "open_auction_matched",
    "stk_auction_c": "close_auction_matched",
    "stk_auction": "bid_matched",
    "moneyflow_dc": "dc_flow_matched",
    "moneyflow_ths": "ths_flow_matched",
    "cyq_chips": "chip_dist_valid",
    "stk_nineturn": "nine_matched",
    **{k: k + "_sealed_matched" for k in ("ths_upper", "ths_streak")},
    **{f"business_{k}": f"segment_{k}_reconciled" for k in "pids"},
}


def reference_for(group, name):
    ref = GROUP_CHECKS.get(group)
    if ref == "m5_volume_ok" and name.endswith(("_1505", "_1530")):
        ref += name[-5:]
    if ref in ("m1_volume_ok", "m1_volume_ok_1530") and name.endswith(
        ("_1501", "_1505", "_1530")
    ):
        ref = "m1_volume_ok" + name[-5:]
    return ref


def volume_for(name):
    """只把分钟 OHLC 的同一频率、同一时点成交量作为额外条件。"""
    m = re.fullmatch(r"(m[15])_(?:open|high|low|close)_(\d{4})", name)
    return f"{m[1]}_vol_{m[2]}" if m else None


def _counts(mask, top, recent):
    return (
        np.count_nonzero(mask),
        np.count_nonzero(mask & top),
        np.count_nonzero(mask & recent),
    )


class GroupSupport:
    """按年累计。轴依次为字段、全市场/同期成分/近期、有值/未过/通过/通过且同刻量正。"""

    def __init__(self, group, names, sample, year, references):
        self.names = names
        self.refs = [reference_for(group, name) for name in names]
        self.volumes = [volume_for(k) for k in names]
        self.references = references
        self.window = sample.windows[year]
        start, end = sample.limits[year]
        self.top = sample.top[start:end]
        self.recent = sample.recent_start - start
        self.totals = np.zeros((len(names), 3, 4), np.int64)
        self.seen = np.zeros_like(self.window.listed)

    def add(self, frame, rows, cols):
        if not self.window.listed[rows, cols].all():
            raise ValueError("字段核对遇到不在市的证券日")
        if self.seen[rows, cols].any() or len(
            np.unique(rows * self.top.shape[1] + cols)
        ) != len(rows):
            raise ValueError("字段核对遇到重复证券日")
        self.seen[rows, cols] = True
        top = self.top[rows, cols]
        recent = rows >= self.recent
        cache = {}
        for ref in set(self.refs):
            if ref in self.references:
                signal = self.references[ref][rows, cols]
            else:
                signal = frame.column(ref).to_numpy(zero_copy_only=False)
            if not ((signal == 0) | (signal == 1) | np.isnan(signal)).all():
                raise ValueError(f"组核对标记只允许零一或缺失 {ref}")
            ok, bad = signal == 1, signal == 0
            full = np.array(
                (
                    (len(frame), np.count_nonzero(top), np.count_nonzero(recent)),
                    _counts(bad, top, recent),
                    _counts(ok, top, recent),
                ),
                dtype=np.int64,
            ).T
            cache[ref] = ok, bad, full
        # 同一时点的开高低收共享正量条件，缺价时仍须按该字段取交集。
        trades = {}
        for i, (name, ref, vol) in enumerate(
            zip(self.names, self.refs, self.volumes, strict=True)
        ):
            col = frame.column(name)
            if col.null_count == len(frame):
                continue
            ok, bad, full = cache[ref]
            valid = (
                col.is_valid().to_numpy(zero_copy_only=False)
                if col.null_count
                else None
            )
            if valid is None:
                self.totals[i, :, :3] += full
            else:
                for j, mask in enumerate((valid, valid & bad, valid & ok)):
                    self.totals[i, :, j] += _counts(mask, top, recent)
            if vol:
                if vol not in trades:
                    v = frame.column(vol).to_numpy(zero_copy_only=False)
                    positive = ok & (v > 0) & np.isfinite(v)
                    trades[vol] = (positive, _counts(positive, top, recent))
                positive, counts = trades[vol]
                self.totals[i, :, 3] += (
                    counts if valid is None else _counts(valid & positive, top, recent)
                )


_SUFFIXES = (
    "有值且无法核对",
    "有值且核对未过",
    "有值且核对通过",
    "核对后覆盖率",
    "通过且同刻量正",
    "通过且同刻量正覆盖率",
)
SUPPORT_COLUMNS = (
    "同刻成交量字段",
    *(p + s for p in ("全期", "训练期TOP1800", "近252日") for s in _SUFFIXES),
)


def _put(row, prefix, counts, size, observed, priced):
    if counts is None:
        values = (None,) * len(_SUFFIXES)
    else:
        n, bad, ok, active = map(int, counts)
        if not (
            n == observed
            and 0 <= bad <= n <= size
            and 0 <= active <= ok <= n - bad
            and (priced or not active)
        ):
            raise ValueError(f"{row['字段']} {prefix} 核对交集与在市格数不一致")
        values = (
            n - bad - ok,
            bad,
            ok,
            round(ok / size, 10) if size else None,
            active if priced else None,
            round(active / size, 10) if size and priced else None,
        )
    row.update({prefix + k: v for k, v in zip(_SUFFIXES, values, strict=True)})


def append_support(score, annual, counts):
    """先核对分母，再按训练期和最近 252 个交易日标记跨过 80% 门槛的字段。"""
    name = score["字段"]
    if bool(score["核对参照"]) != (counts is not None):
        raise ValueError(f"{name} 核对参照与交集统计不匹配")
    volume = score["同刻成交量字段"] = volume_for(name)
    if counts is not None and set(counts) != {r["年份"] for r in annual}:
        raise ValueError(f"{name} 交集统计年度不全")
    sums = np.zeros((3, 4), np.int64) if counts is not None else None
    for r in annual:
        y = r["年份"]
        a = counts[y] if counts is not None else None
        _put(r, "", None if a is None else a[0], r["在市格数"], r["有值格数"], volume)
        _put(
            r,
            "TOP1800",
            None if a is None else a[1],
            r["TOP1800格数"],
            r["TOP1800有值"],
            volume,
        )
        if a is not None:
            sums[0] += a[0]
            if "2016" <= y <= "2024":
                sums[1] += a[1]
            sums[2] += a[2]
    flags = set()
    for i, (prefix, den, valid) in enumerate(
        (
            ("全期", "在市格数", "非空格数"),
            ("训练期TOP1800", "训练期TOP1800格数", "训练期TOP1800有值"),
            ("近252日", "近252日格数", "近252日有值"),
        )
    ):
        size = score[den]
        result = None if sums is None else sums[i]
        _put(score, prefix, result, size, score[valid], volume)
        if i and size and result is not None:
            n, _, ok, active = map(int, result)
            if n * 5 >= size * 4 > ok * 5:
                flags.add("核对后覆盖不足")
            if volume and ok * 5 >= size * 4 > active * 5:
                flags.add("同刻正量覆盖不足")
            if volume and ok > 0 and active == 0:
                flags.add(
                    "训练期核对后无同刻正量" if i == 1 else "近期核对后无同刻正量"
                )
    return sorted(flags)
