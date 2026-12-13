"""因子库接口适配与精度不降低的序列导出。"""

import csv
from pathlib import Path

from .core import CLIError, clean, dumps, store


def find_entry(database, value, optional=False):
    with database.connect() as db:
        exact = db.execute("SELECT id FROM entries WHERE id=?", (value,)).fetchall()
        rows = (
            exact
            or db.execute(
                "SELECT id FROM entries WHERE substr(id,1,?)=? OR name=?",
                (len(value), value, value),
            ).fetchall()
        )
    if len(rows) > 1:
        raise CLIError("条目名称或前缀不唯一，请用完整 id")
    if not rows:
        if optional:
            return None
        raise CLIError(
            "没有这个因子条目", 2, "data_unavailable", "运行 ashare library list --json"
        )
    return database.entry(rows[0]["id"])


def list_entries(args):
    if not 1 <= args.limit <= 10000 or args.offset < 0:
        raise CLIError("limit 须在 1–10000 之间，offset 不能为负")
    keys = (
        "search",
        "status",
        "universe",
        "neutralize",
        "category",
        "rebalance",
        "metric",
        "minimum",
        "maximum",
        "sharpe_min",
        "turnover_max",
        "t_min",
        "sort",
        "group",
        "offset",
        "limit",
    )
    with store() as database:
        return database.library(
            **{k: getattr(args, k) for k in keys}, descending=not args.ascending
        )


def show(args):
    with store() as database:
        result = find_entry(database, args.entry)
        with database.connect() as db:
            has_tags = db.execute(
                "SELECT 1 FROM sqlite_master WHERE name='cli_tags'"
            ).fetchone()
            result["tags"] = (
                [
                    r[0]
                    for r in db.execute(
                        "SELECT tag FROM cli_tags WHERE entry=? ORDER BY tag",
                        (result["id"],),
                    )
                ]
                if has_tags
                else []
            )
        return result


def series(args):
    import numpy as np

    from .data import day

    with store() as database:
        row = find_entry(database, args.entry)
        if args.part == "test":
            from .expressions import prepare

            digest = prepare(row["source"])[0][0].expression.digest
            with np.load(
                database.root / "test-series" / f"{digest}.npz", allow_pickle=False
            ) as saved:
                arrays = dict(saved)
        else:
            names = ["dates"]
            for view, name in (
                ("returns", "pnl.long_short"),
                ("groups", "groups"),
                ("ic", "ic"),
            ):
                if args.view in (view, "all"):
                    names.append(name)
            with database.open_series(row["latest"]) as saved:
                if saved is None:
                    raise CLIError("条目尚无已完成序列", 2, "data_unavailable")
                keys = [f"{args.part}.{name}" for name in names]
                arrays = {k: saved[k] for k in keys if k in saved.files}
    dates = arrays[f"{args.part}.dates"]
    start, end = day(args.start), day(args.end)
    if start and end and start > end:
        raise CLIError("--start 不能晚于 --end")
    keep = (dates >= (start or dates[0])) & (dates <= (end or dates[-1]))
    columns = {}
    if args.view in ("returns", "all"):
        columns["long_short"] = arrays[f"{args.part}.pnl.long_short"][keep]
    if args.view in ("groups", "all"):
        columns.update(
            {
                f"G{i + 1}": group[keep]
                for i, group in enumerate(arrays[f"{args.part}.groups"])
            }
        )
    if args.view in ("ic", "all"):
        if f"{args.part}.ic" not in arrays:
            if args.view == "ic":
                raise CLIError("该窗口没有存档 IC", 2, "data_unavailable")
        else:
            columns["ic"] = arrays[f"{args.part}.ic"][keep]
    items = [
        {
            "date": str(date),
            **{name: values[i].item() for name, values in columns.items()},
        }
        for i, date in enumerate(dates[keep])
    ]
    result = clean({"entry": row["id"], "part": args.part, "items": items})
    if args.output:
        path = Path(args.output)
        if path.suffix.lower() == ".csv":
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=["date", *columns])
                writer.writeheader()
                writer.writerows(result["items"])
        else:
            path.write_text(dumps(result) + "\n", encoding="utf-8")
        result["output"] = str(path)
    return result


def compare(args):
    from ashare.platform.compare import _parse_ids
    from ashare.platform.compare import compare as platform_compare

    with store() as database:
        ids = _parse_ids(
            ",".join(find_entry(database, value)["id"] for value in args.entries)
        )
        result = platform_compare(database, ids, validation=args.validation)
    # 平台传输使用 f32/base64；CLI 返回便于 agent 读取的数值列。
    import base64

    import numpy as np

    result["series"] = {
        key: np.frombuffer(base64.b64decode(v["data"]), dtype="<f4")
        .reshape(v["shape"])
        .tolist()
        for key, v in result["series"].items()
    }
    return result


def rename(args):
    if not args.name.strip() or len(args.name) > 120:
        raise CLIError("名称需要 1–120 个字符")
    with store() as database:
        row = find_entry(database, args.entry)
        with database.connect() as db:
            count = db.execute(
                "UPDATE entries SET name=? WHERE expression_id=?",
                (args.name.strip(), row["expression_id"]),
            ).rowcount
    return {"entry": row["id"], "name": args.name.strip(), "updated": count}


def tag(args):
    if any(not t.strip() or len(t) > 80 for t in args.tags):
        raise CLIError("每个标签需要 1–80 个字符")
    tags = sorted({v.strip() for v in args.tags})
    with store() as database:
        row = find_entry(database, args.entry)
        with database.connect() as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS cli_tags (entry TEXT NOT NULL, tag TEXT NOT NULL, PRIMARY KEY(entry,tag))"
            )
            db.execute("DELETE FROM cli_tags WHERE entry=?", (row["id"],))
            db.executemany(
                "INSERT INTO cli_tags VALUES (?,?)", [(row["id"], t) for t in tags]
            )
    return {"entry": row["id"], "tags": tags}


def export(args):
    from copy import copy

    page = copy(args)
    result = list_entries(page)
    items = list(result["items"])
    while page.offset + len(result["items"]) < result["total"]:
        page.offset += len(result["items"])
        batch = list_entries(page)
        if not batch["items"]:
            break
        items.extend(batch["items"])
        result = batch
    result = result | {"items": items, "offset": args.offset}

    Path(args.output).write_text(dumps(result) + "\n", encoding="utf-8")
    return {
        "output": args.output,
        "exported": len(result["items"]),
        "total": result["total"],
    }
