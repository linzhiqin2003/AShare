"""一份原始库校验报告内复用的只读表，不跨报告或跨数据根共享。"""

import polars as pl


def _signature(root, entries):
    # 内容寻址的文件也可能被移走、损坏或原位修复。这里仅判断能否复用，
    # 文件内容的独立 SHA-256 核验仍由各自的 check_manifest 完整执行。
    signature = []
    try:
        for entry in entries:
            path = root / entry["file"]
            s = path.stat()
            signature.append(
                (
                    entry["file"],
                    entry.get("file_hash"),
                    entry.get("content_hash"),
                    entry.get("rows"),
                    s.st_dev,
                    s.st_ino,
                    s.st_size,
                    s.st_mtime_ns,
                    s.st_ctime_ns,
                )
            )
    except (KeyError, OSError, TypeError, ValueError):
        return None
    return signature


def read_table(store, name, tables=None, *, retain=None, columns=None):
    """按清单顺序拼表。retain 限定保留列，columns 限定本次读取列。"""
    entries = [
        entry
        for entry in store.manifest().values()
        if entry.get("dataset") == name
        and entry.get("status") == "complete"
        and entry.get("rows")
    ]
    signature = _signature(store.root, entries) if tables is not None else None
    if tables is not None and name in tables:
        previous, saved, full = tables[name]
        if previous == signature:
            if saved.is_empty() or (columns is None and full):
                return saved
            if columns is not None and set(columns) <= set(saved.columns):
                return saved.select(columns)
        del tables[name]
        del previous, saved

    frames = []
    for entry in entries:
        try:
            frames.append(pl.read_parquet(store.root / entry["file"]))
        except Exception:  # noqa: BLE001 - 损坏文件另由 manifest_files 报告。部分结果不能复用。
            signature = None
    frame = pl.concat(frames, how="diagonal_relaxed") if frames else pl.DataFrame()
    if signature is not None:
        full = retain is None or frame.is_empty()
        saved = frame if full else frame.select(retain)
        tables[name] = (signature, saved, full)
        if columns == retain:
            return saved
    return (
        frame.select(columns) if columns is not None and not frame.is_empty() else frame
    )


# 限制查重时同一张哈希表的规模，避免与本轮复用的其他表叠加。
_BATCH = 262_144


def _day_blocks(dates):
    """只在确认日期互不相交时返回批次，不信任分区名及日期排序。"""
    seen, blocks = set(), []
    start = 0
    while start < len(dates):
        part = dates.slice(start, _BATCH)
        runs = part.rle()
        if len(seen) + len(runs) > 65_536:  # 日期过于离散，直接走整表
            return None
        days = runs.struct.field("value")
        size = len(part)
        if start + size < len(dates):
            # 末日可能延伸到下一片。整日留给下批，单日超大时回退。
            if len(runs) == 1:
                return None
            size -= runs.struct.field("len")[-1]
            days = days.head(len(days) - 1)
        if not seen.isdisjoint(days):
            return None
        seen.update(days)
        blocks.append((start, size))
        start += size
    return blocks


def duplicate_keys(frame, keys):
    """保留每一条重复记录及其相对顺序，含缺失键。"""
    frame = frame.select(keys)
    expr = pl.struct(keys).is_duplicated()
    if len(frame) > _BATCH and "trade_date" in keys:
        dates = frame["trade_date"]
        if dates.dtype == pl.String and (blocks := _day_blocks(dates)):
            return pl.concat([frame.slice(i, n).filter(expr) for i, n in blocks])
    return frame.filter(expr)
