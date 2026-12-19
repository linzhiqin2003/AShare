"""可转债因子研究入口。输出曲线须显式指定，不进入股票因子库。"""

import json
import sys
from dataclasses import fields
from pathlib import Path

from .core import CLIError, dumps


def research(args):
    from ashare.factor import cb

    if args.fields:
        if args.expr or args.file:
            raise CLIError("--fields 只查询字段，不能同时运行表达式")
        return cb.catalog()
    expressions = list(args.expr or ())
    if args.file:
        text = (
            sys.stdin.read()
            if args.file == "-"
            else Path(args.file).read_text(encoding="utf-8-sig")
        )
        expressions.extend(
            s
            for line in text.splitlines()
            if (s := line.strip()) and not s.startswith("#")
        )
    options = {
        f.name: getattr(args, f.name)
        for f in fields(cb.CBConfig)
        if getattr(args, f.name) is not None
    }
    if args.horizons is not None:
        options["horizons"] = tuple(int(x) for x in args.horizons.split(","))
    if args.neutralize is not None:
        options["neutralize"] = (
            ()
            if args.neutralize == "none"
            else tuple(s.strip() for s in args.neutralize.split(","))
        )
    if args.clauses is not None:
        rows = json.loads(Path(args.clauses).read_text(encoding="utf-8-sig"))
        if (
            not isinstance(rows, list)
            or not rows
            or not all(isinstance(r, dict) for r in rows)
        ):
            raise CLIError("条款文件应为非空 JSON 对象数组")
        options["clauses"] = tuple(cb.Clause(**r) for r in rows)
    try:
        result = cb.research(expressions, cb.CBConfig(**options), curves=args.curves)
    except FileNotFoundError:
        raise CLIError(
            "转债或正股面板未就绪",
            2,
            "data_unavailable",
            "检查 ashare funds sync、funds build 和正股行情覆盖。",
        ) from None
    if not args.output:
        return result
    path = Path(args.output)
    path.write_text(dumps(result) + "\n", encoding="utf-8")
    return dict(
        output=str(path),
        first=result["first"],
        last=result["last"],
        trials=result["trials"],
        warnings=result["warnings"],
        items=[
            dict(
                expression=r["expression"],
                coverage=r["coverage"],
                rank_ic={h: x["mean"] for h, x in r["ic"].items()},
                first_group_annual_return=r["groups"][0]["annual_return"]
                if r["groups"]
                else None,
                warning=r["warning"],
            )
            for r in result["items"]
        ],
    )
