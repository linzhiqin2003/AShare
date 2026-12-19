"""交叉核对已导出的分钟切片与独立日线检查结果。只读，按整年、交易所输出计数。"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl

KEY = ["ts_code", "trade_date"]
PRICES = ["open", "high", "low", "close"]
BARS = PRICES + ["vol", "amount"]
SECTIONS = {"am": (570, 691), "pm": (781, 901), "post": (901, 931)}
GROUPS = ("minute_5", "minute_1", *(f"minute_1_{k}" for k in SECTIONS))


def _clock(minute):
    return f"{minute // 60:02d}{minute % 60:02d}"


def _grid(section, step):
    a, b = SECTIONS[section]
    return [_clock(t) for t in range(a, b) if t % step == 0]


def _candles(frame, field, step, section, *, trades=None):
    columns = [f"m{step}_{field}_{t}" for t in _grid(section, step)]
    values = frame.select(columns).to_numpy()
    if step == 5:
        return values
    # 09:30 属于开盘单列，不与 09:31–09:35 的第一组五分钟合并。
    morning = int(section == "am")
    groups = values[:, morning:].reshape(len(values), -1, 5)
    if trades is not None:
        # 另作诊断。零量柱可能沿用上一笔价格，开收分别取首末个有成交的分钟。
        if field in ("open", "close"):
            i = (
                trades.argmax(axis=2)
                if field == "open"
                else 4 - trades[:, :, ::-1].argmax(axis=2)
            )
            result = np.take_along_axis(groups, i[..., None], axis=2)[:, :, 0]
        elif field == "high":
            result = np.where(trades, groups, -np.inf).max(axis=2)
        else:
            result = np.where(trades, groups, np.inf).min(axis=2)
        result = np.where(trades.any(axis=2), result, np.nan)
    elif field == "open":
        result = groups[:, :, 0]
    elif field == "close":
        result = groups[:, :, 4]
    elif field == "high":
        result = groups.max(axis=2)
    elif field == "low":
        result = groups.min(axis=2)
    else:
        result = groups.sum(axis=2)
    result = np.where(np.isfinite(groups).all(axis=2), result, np.nan)
    return np.column_stack((values[:, 0], result)) if morning else result


def _compare(frame, section, *, on_difference=None, evidence=None):
    """不同频率响应可能不一致，逐项报告偏差，不用一侧强行修补另一侧。"""
    if not len(frame):
        return Counter()
    joint = prices = volumes = amounts = traded = None
    active = active_match = None
    detail = {}
    cols = ["m1_vol_" + t for t in _grid(section, 1) if t != "0930"]
    trades = frame.select(cols).to_numpy().reshape(len(frame), -1, 5) > 0
    for field in BARS:
        a = _candles(frame, field, 1, section)
        b = _candles(frame, field, 5, section)
        comparable = np.isfinite(a) & np.isfinite(b)
        joint = comparable if joint is None else joint & comparable
        delta = np.abs(a - b)
        if field in PRICES:
            close = delta <= 1e-7
            prices = close if prices is None else prices & close
            detail[field] = close
            corrected = _candles(frame, field, 1, section, trades=trades)
            present = np.isfinite(corrected)
            matches = np.abs(corrected - b) <= 1e-7
            active = present if active is None else active & present
            active_match = matches if active_match is None else active_match & matches
        elif field == "vol":
            volumes = delta <= np.maximum(1, np.abs(b) * 0.001)
            traded = (a > 0) | (b > 0)
        else:
            amounts = delta <= np.maximum(10, np.abs(b) * 0.001)
    matched = prices & volumes & amounts
    eligible = joint & traded
    if evidence is not None:
        evidence.check(
            frame.select(KEY),
            section,
            comparable=joint,
            traded=eligible,
            price_diff=eligible & ~prices,
            active_comparable=eligible & active,
            active_price_diff=eligible & active & ~active_match,
            volume_diff=eligible & ~volumes,
            amount_diff=eligible & ~amounts,
        )
    if on_difference is not None:
        # 仅输出可比较区间的偏差位置。无法重算与重算相符两种状态须能区分。
        idx = np.nonzero(eligible & (~matched | (active & ~active_match)))
        rows, bars = idx
        if rows.size:
            times = np.asarray(_grid(section, 5))[bars]
            mask = {
                "price_diff": ~prices,
                "active_comparable": active,
                "active_price_diff": active & ~active_match,
                "volume_diff": ~volumes,
                "amount_diff": ~amounts,
            }
            keys = frame.select(KEY)[rows]
            on_difference(
                keys.with_columns(
                    pl.Series("end_time", times),
                    *(pl.Series(k, values[idx]) for k, values in mask.items()),
                )
            )
    return Counter(
        stockdays=len(frame),
        comparable=int(joint.sum()),
        all_match=int((joint & matched).sum()),
        traded=int(eligible.sum()),
        traded_match=int((eligible & matched).sum()),
        price_diff=int((eligible & ~prices).sum()),
        **{key + "_diff": int((eligible & ~v).sum()) for key, v in detail.items()},
        active_comparable=int((eligible & active).sum()),
        active_price_diff=int((eligible & active & ~active_match).sum()),
        price_diff_resolved=int((eligible & ~prices & active & active_match).sum()),
        # 两种合并规则与同一个五分钟源对照。排除零量也可能使原本相符的价格发生偏差。
        price_diff_introduced=int((eligible & prices & active & ~active_match).sum()),
        price_diff_both=int((eligible & ~prices & active & ~active_match).sum()),
        price_diff_no_active=int((eligible & ~prices & ~active).sum()),
        volume_diff=int((eligible & ~volumes).sum()),
        amount_diff=int((eligible & ~amounts).sum()),
        different_stockdays=int((eligible & ~matched).any(axis=1).sum()),
    )


def _metrics(f, step):
    prefix = f"m{step}_"

    def c(key):
        return pl.col(prefix + key)

    def count(key, expr):
        return expr.fill_null(False).cast(pl.Int64).sum().alias(key)

    checks = [
        pl.len().alias("stockdays"),
        count("complete", c("count") == 240 // step),
        count("missing_open", c("auction") == 0),
        count("post_trade", c("post_vol") > 0),
        count("bad_price", c("bad_price") > 0),
        count("bad_flow", c("bad_flow") > 0),
        count("extra", c("extra") > 0),
    ]
    for clock in (1500, 1501, 1505, 1530):
        if clock == 1501 and step == 5:
            continue
        suffix = "" if clock == 1500 else f"_{clock}"
        valid = c("valid" + suffix) == 1
        ok = c("volume_ok" + suffix) == 1
        close = c("close_gap" + suffix).abs()
        any_missing = (
            (c("count") != 240 // step) | (c("auction") != 1) | (c("traded") < 1)
        )
        bad = (c("bad_flow") != 0) | (c("bad_price") != 0) | (c("extra") != 0)
        checks.extend(
            (
                count(f"comparable_{clock}", c("volume_ok" + suffix).is_not_null()),
                count(f"matched_{clock}", ok),
                count(f"close_comparable_{clock}", close.is_not_null()),
                count(f"close_match_{clock}", close <= 1e-7),
                count(f"valid_{clock}", valid),
                count(f"valid_large_close_gap_{clock}", valid & (close > 0.01)),
                count(
                    f"contradiction_{clock}",
                    valid & (~ok | any_missing | bad).fill_null(True),
                ),
            )
        )
    rows = (
        f.group_by(pl.col("ts_code").str.slice(-2).alias("exchange"))
        .agg(checks)
        .sort("exchange")
        .collect(engine="streaming")
    )
    for col in rows.columns:
        if col.startswith("contradiction_") and rows[col].sum():
            raise ValueError(f"分钟有效性标志与结构或量额不符 {step} {col}")
    return {r.pop("exchange"): r for r in rows.to_dicts()}


def _block(f, codes, section, step):
    selected = [f"m{step}_{key}_{t}" for t in _grid(section, step) for key in BARS]
    return (
        f.filter(pl.col("ts_code").is_between(pl.lit(codes[0]), pl.lit(codes[-1])))
        .select(KEY + selected)
        .collect(engine="streaming")
    )


class _Evidence:
    """按证券日、绝对时间和各项真假逐格比对。另查共同区间外是否多标。"""

    def __init__(self, flags, one, five):
        clocks = [t for part in SECTIONS for t in _grid(part, 5)]
        self.offsets = {t: i for i, t in enumerate(clocks)}
        self.counts = Counter()

        def daily(src, k):
            return src.select(
                *KEY, (pl.col(k) == 1).fill_null(False).alias(k)
            ).collect()

        expected = daily(one, "m1_valid").join(
            daily(five, "m5_valid"), on=KEY, how="inner", validate="1:1"
        )
        self.names = (
            "comparable",
            "traded",
            "price_diff",
            "active_comparable",
            "active_price_diff",
            "volume_diff",
            "amount_diff",
        )
        if set(flags.columns) != set(expected.columns) | set(self.names):
            raise ValueError("双频核查表字段不完整")
        if not expected.sort(KEY).equals(flags.select(expected.columns).sort(KEY)):
            raise ValueError("双频核查表的证券日或日线核对标记不符")
        for k in self.names:
            if flags.schema[k] != pl.UInt64 or flags[k].null_count():
                raise ValueError("双频核查标记类型不符")
        self.flags = flags.select(*KEY, *self.names)

    def batch(self, codes):
        self.part = self.flags.filter(pl.col("ts_code").is_in(codes))

    def check(self, rows, section, **bits):
        aligned = rows.join(
            self.part, on=KEY, how="left", validate="1:1", maintain_order="left"
        )
        if aligned["comparable"].null_count():
            raise ValueError("双频核查缺少共同区间")
        positions = [self.offsets[t] for t in _grid(section, 5)]
        for k in self.names:
            raw = aligned[k].to_numpy().astype("<u8", copy=False)
            decoded = np.unpackbits(
                np.ascontiguousarray(raw).view("u1").reshape(-1, 8),
                axis=1,
                bitorder="little",
            )
            if not np.array_equal(decoded[:, positions], bits[k]):
                raise ValueError(f"双频核查表区间与重算不同 {section} {k}")
            self.counts[k] += int(bits[k].sum())

    def finish(self):
        for k in self.names:
            if self.counts[k] != self.flags[k].bitwise_count_ones().sum():
                raise ValueError(f"双频核查表有额外区间标记 {k}")


def verify(paths, *, block=84, on_difference=None, flags=None):
    """按证券分块，按复合键拼接。可把偏差位置逐块交给回调，不保留原始报价。"""
    if block < 1 or "minute_5" not in paths:
        raise ValueError("需提供五分钟年度文件且批量应为正数")
    scans = {g: pl.scan_parquet(p) for g, p in paths.items()}
    five = scans["minute_5"]
    out = {"minute_5": _metrics(five, 5)}
    if len(scans) == 1:
        if flags is not None and len(flags):
            raise ValueError("单频年度不应有双频核查明细")
        return out
    if set(scans) != set(GROUPS):
        raise ValueError("一分钟复核还需统计、上午、下午和盘后各组")
    one = scans["minute_1"]
    evidence = _Evidence(flags, one, five) if flags is not None else None
    out["minute_1"] = _metrics(one, 1)
    keys = {}
    for s, f in ((1, one), (5, five)):
        frame = f.select(KEY).collect(engine="streaming")
        if frame.is_duplicated().any():
            raise ValueError(f"{s} 分钟统计有重复证券日")
        keys[s] = frame
    shared = keys[1].join(keys[5], on=KEY, how="semi")
    out.update(
        only_one=len(keys[1]) - len(shared),
        only_five=len(keys[5]) - len(shared),
        shared=len(shared),
    )
    exchanges = {}
    symbols = shared["ts_code"].unique().to_list()
    for exchange in sorted({s[-2:] for s in symbols}):
        all_codes = sorted(k for k in symbols if k.endswith(exchange))
        section_counts = {k: Counter() for k in SECTIONS}
        for i in range(0, len(all_codes), block):
            codes = all_codes[i : i + block]
            if evidence is not None:
                evidence.batch(codes)
            for section in SECTIONS:
                a = _block(scans["minute_1_" + section], codes, section, 1)
                b = _block(five, codes, section, 5)
                if not len(a) or not len(b):
                    continue
                both = a.join(b, on=KEY, how="inner", validate="1:1")
                if len(both):
                    both = both.filter(pl.col("ts_code").is_in(codes))
                    section_counts[section].update(
                        _compare(
                            both,
                            section,
                            on_difference=on_difference,
                            evidence=evidence,
                        )
                    )
                del a, b, both
        exchanges[exchange] = section_counts
    out["frequency_check"] = exchanges
    if evidence is not None:
        evidence.finish()
    return out


def _file(folder, key, expected):
    path = folder / key
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != expected["sha256"] or path.stat().st_size != expected["size"]:
        raise ValueError(f"文件校验不通过 {key}")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", required=True, help="交易年")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--stage", type=Path, nargs="+", help="各组的准备目录")
    source.add_argument("--fields-root", type=Path, help="已发布数据根目录")
    parser.add_argument("--block", type=int, default=84)
    args = parser.parse_args()
    year = args.year
    if not year.isascii() or not year.isdigit() or len(year) != 4:
        parser.error("交易年应为四位数字")
    files = {}
    version = None
    if args.stage:
        groups = []
        for path in args.stage:
            meta = (path / "stage.json").read_bytes()
            if (
                hashlib.sha256(meta).hexdigest()
                != (path / "stage.sha256").read_text().strip()
            ):
                raise ValueError("阶段清单摘要不符")
            groups.append((path, json.loads(meta)))
    else:
        from ashare.data.stock_fields import read_pointer
        from ashare.paths import dataset_dir

        parent = dataset_dir("cn", root=args.fields_root) / "stock_fields"
        version = read_pointer(parent)
        folder = parent / version
        meta = (folder / "manifest.json").read_bytes()
        if hashlib.sha256(meta).hexdigest() != version:
            raise ValueError("下载清单摘要不符")
        groups = [(folder, json.loads(meta))]
    digests = {}
    for folder, meta in groups:
        for name in GROUPS:
            key = f"equity/{name}/{year}.parquet"
            if key in meta["files"]:
                if name in files:
                    raise ValueError(f"准备目录含重复文件 {name}")
                info = meta["files"][key]
                files[name] = _file(folder, key, info)
                digests[key] = info["sha256"]
    if (
        "minute_1" in files
        and not pl.scan_parquet(files["minute_1"]).select(pl.len()).collect().item()
    ):
        if any(
            pl.scan_parquet(p).select(pl.len()).collect().item()
            for k, p in files.items()
            if k.startswith("minute_1_")
        ):
            raise ValueError("空一分钟统计有非空时点切片")
        files = {"minute_5": files["minute_5"]}
    flags = None
    if args.fields_root:
        key = f"audit/frequency/{year}.parquet"
        flags = pl.read_parquet(_file(folder, key, meta["files"][key]))
        digests[key] = meta["files"][key]["sha256"]
    result = verify(files, block=args.block, flags=flags)
    print(
        json.dumps(
            dict(year=year, version=version, sha256=digests, checks=result),
            allow_nan=False,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
