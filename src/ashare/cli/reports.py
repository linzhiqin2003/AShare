"""报告和模拟盘的轻量适配。"""

import json
from pathlib import Path


def show(args):
    from ashare.report import Tearsheet

    report = Tearsheet.load(args.path)
    sections = [v for group in (args.section or []) for v in group.split(",")]
    return json.loads(
        report.text(
            sections or None, "json", lang=args.lang, start=args.start, end=args.end
        )
    )


def html(args):
    from ashare.report import Tearsheet

    output = Tearsheet.load(args.path).save(args.output)
    return {"output": str(output)}


def paper_report(args):
    from ashare.paths import dataset_dir

    root = Path(args.directory) if args.directory else dataset_dir("paper")
    return json.loads((root / "latest.json").read_text(encoding="utf-8"))
