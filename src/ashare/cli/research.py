"""单因子评估与挖掘；序列和搜索快照只存数据目录。"""

import io
import json
import shlex
from pathlib import Path

from .core import CLIError, dumps


def evaluate(args):
    import numpy as np

    from ashare.factor import Evaluator
    from ashare.factor.evaluate import FactorEvaluator
    from ashare.factor.windows import IS, VALIDATION
    from ashare.paths import data_root
    from ashare.platform.runner import PanelCache

    from .expressions import prepare

    panel = PanelCache(str(data_root()))
    is_file = args.expression.endswith(".npy")
    variants, info = ([], {}) if is_file else prepare(args.expression)
    if len(variants) > 1:
        raise CLIError("eval factor 只接受一个表达式")
    expression = variants[0].expression if variants else None
    panel.ensure(
        set(FactorEvaluator.required_fields())
        | set(expression.fields if expression else [])
    )
    values = (
        np.load(args.expression, allow_pickle=False)[: len(panel.dates)]
        if is_file
        else Evaluator().evaluate(expression, panel)
    )
    segments = {
        "is": tuple(np.searchsorted(panel.dates, IS)),
        "validation": tuple(np.searchsorted(panel.dates, VALIDATION)),
    }
    report = FactorEvaluator(
        panel, segments=segments, rebalance=args.rebalance, threads=2
    ).evaluate(values)
    result = info | report.to_dict()
    if args.output:
        Path(args.output).write_text(dumps(result) + "\n", encoding="utf-8")
    return result


def mining_root(args):
    from ashare.factor.mining import default_root

    return Path(args.root) if args.root else default_root()


def mining_panel(space):
    import ashare.data
    from ashare.factor.evaluate import FactorEvaluator

    return ashare.data.open().panel(
        sorted(set(FactorEvaluator.required_fields()) | set(space.fields))
    )


def encode(value):
    from ashare.factor.expression import Expr

    if type(value).__name__ == "BacktestMarket":
        return {"__market__": True}
    if isinstance(value, Expr):
        return {
            "__expr__": value.op,
            "args": [encode(a) for a in value.args],
            "params": list(value.params),
        }
    if isinstance(value, dict):
        return {k: encode(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [encode(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


def decode(value, market=None):
    from ashare.factor.expression import Expr

    if isinstance(value, dict):
        if "__market__" in value:
            if market is None:
                raise CLIError("搜索上下文缺少市场定义", 2, "data_unavailable")
            return market
        if "__expr__" in value:
            return Expr(
                value["__expr__"],
                tuple(decode(a, market) for a in value["args"]),
                tuple(tuple(p) for p in value["params"]),
            )
        return {k: decode(v, market) for k, v in value.items()}
    if isinstance(value, list):
        return [decode(v, market) for v in value]
    return value


def mine(args):
    from ashare.factor.mining import Enumerate, Evolution, Random, Space, Split
    from ashare.factor.mining import mine as search

    root = mining_root(args)
    if not 1 <= args.count <= 10000:
        raise CLIError("--count 须在 1–10000 之间")
    inputs = list(dict.fromkeys(args.research_field or []))
    if args.strategy == "llm":
        from ashare.factor.mining.llm.__main__ import main as llm_main

        argv = [
            "--seed",
            str(args.seed),
            *shlex.split(args.llm_args),
            *(v for name in inputs for v in ("--research-field", name)),
            "--root",
            str(root),
        ]
        try:
            return llm_main(
                argv,
                out=io.StringIO(),
                on_result=lambda result: save_search(root, result, {"llm_args": argv}),
            )
        except SystemExit as error:
            if error.code:
                raise CLIError("LLM 参数不正确；参见原 LLM 入口帮助") from None
            return {"help": "python -m ashare.factor.mining.llm --help"}
    strategy = {
        "enumerate": lambda: Enumerate(limit=args.count),
        "random": lambda: Random(n=args.count, seed=args.seed),
        "evolution": lambda: Evolution(population=args.count, seed=args.seed),
    }[args.strategy]()
    space = Space.default().with_research(*inputs)
    result = search(
        mining_panel(space),
        space=space,
        split=Split.standard(),
        strategy=strategy,
        root=root,
        screen_t=args.screen_t,
        threads=2,
    )
    save_search(root, result, {"research_fields": inputs} if inputs else None)
    return result.to_dict()


def save_search(root, result, loader=None):
    folder = root / "cli-searches"
    folder.mkdir(parents=True, exist_ok=True)
    payload = result.to_dict() | {"context": encode(result.context), "loader": loader}
    (folder / f"{result.summary['search_id']}.json").write_text(
        dumps(payload), encoding="utf-8"
    )


def ledger(args):
    from ashare.factor.mining import open_ledger

    if not 1 <= args.limit <= 10000:
        raise CLIError("--limit 须在 1–10000 之间")
    book = open_ledger(root=mining_root(args))
    records = book.records()
    return {
        "items": records[-args.limit :],
        "total": len(records),
        "skipped_lines": book.skipped_lines,
    }


def mine_status(args):
    from ashare.factor.mining import open_ledger

    book = open_ledger(root=mining_root(args))
    records = book.records()
    return {
        "trials": book.trials(),
        "records": len(records),
        "skipped_lines": book.skipped_lines,
        "unlocked": sorted(
            {r["search_id"] for r in records if r.get("event") == "holdout_unlock"}
        ),
    }


def unlock(args):
    from ashare.factor.mining import SearchResult, Space, open_ledger

    if not args.once:
        raise CLIError("解锁留出段需要 --once", 3, "refused")
    root = mining_root(args)
    paths = list((root / "cli-searches").glob("*.json"))
    found = [p for p in paths if p.stem.startswith(args.search)]
    if len(found) != 1:
        raise CLIError("搜索 id 不存在或不唯一", 2, "data_unavailable")
    payload = json.loads(found[0].read_text())
    key = payload["summary"]["search_id"]
    if any(
        r.get("event") == "holdout_unlock" and r.get("search_id") == key
        for r in open_ledger(root=root).records()
    ):
        raise CLIError("这次搜索的留出段已经解锁", 3, "refused")
    market = None
    loader = payload.get("loader") or {}
    if "llm_args" in loader:
        from ashare.factor.mining.llm.__main__ import _data, _space, parser

        options = parser().parse_args(loader["llm_args"])
        panel, _, extra = _data(options, _space(options))
        market = extra.get("market")
    else:
        panel = mining_panel(
            Space.default().with_research(*loader.get("research_fields", []))
        )
    result = SearchResult(
        payload["candidates"],
        payload["summary"],
        payload["selected"],
        decode(payload["context"], market),
    )
    return {"search_id": key, "items": result.unlock_holdout(panel, root=root)}
