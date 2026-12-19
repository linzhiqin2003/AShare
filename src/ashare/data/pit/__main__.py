"""python -m ashare.data.pit。只在显式指定的研究目录中写入。"""

import argparse
import asyncio
import json
from pathlib import Path

from ashare import data

from . import FinancialDB, build, release, supplement
from .archive import CLOCKS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    fetch = commands.add_parser("fetch")
    fetch.add_argument("folder", type=Path)
    fetch.add_argument("--first", default="20070331")
    fetch.add_argument("--last", default="99991231")
    fetch.add_argument("--kinds", nargs="+", choices=["1", "5"], default=["5"])
    make = commands.add_parser("build")
    make.add_argument("root", type=Path)
    make.add_argument("--batch", action="append", default=[])
    check = commands.add_parser("verify")
    query = commands.add_parser("asof")
    for cmd in (check, query):
        cmd.add_argument("root", type=Path)
        cmd.add_argument("--version")
    query.add_argument("date")
    query.add_argument("symbols", nargs="+")
    query.add_argument("--period")
    query.add_argument("--clock", choices=CLOCKS, default="observed")
    args = parser.parse_args()
    if args.action == "fetch":
        ds = data.open()
        if args.folder.resolve().is_relative_to(ds._store.root.resolve()):
            parser.error("请指定独立于行情库的批次目录")
        periods = [
            v["partition"]
            for v in ds._store.entries("income").values()
            if args.first <= v["partition"] <= args.last
        ]
        asyncio.run(supplement(args.folder, periods, args.kinds))
    elif args.action == "build":
        print(build(args.root, data=data.open(), batches=args.batch))
    elif args.action == "verify":
        path, manifest = release(args.root, args.version, verify=True)
        print(
            json.dumps(
                dict(version=path.name, statistics=manifest["statistics"]), indent=2
            )
        )
    else:
        db = FinancialDB(args.root, version=args.version, clock=args.clock)
        print(db.asof(args.date, args.symbols, period=args.period).write_json())


if __name__ == "__main__":
    main()
