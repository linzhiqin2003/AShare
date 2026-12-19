"""BTC 目录、小时扫描、日频深评与滚动组合。命令不提供后两阶段的解锁选项。"""

import sys
from pathlib import Path

from .core import CLIError


def _select(args):
    from ashare.factor import btc

    expressions = list(args.expr or ())
    if args.file:
        text = (
            sys.stdin.read()
            if args.file == "-"
            else Path(args.file).read_text(encoding="utf-8-sig")
        )
        expressions.extend(
            s for line in text.splitlines() if (s := line.partition("#")[0].strip())
        )
        if not expressions and not args.name and not args.family:
            raise CLIError("表达式文件为空")
    if args.command == "btc catalog" and not (args.name or args.family or expressions):
        return btc.catalog()
    return btc.select(
        names=args.name or (), families=args.family or (), expressions=expressions
    )


def catalog(args):
    from ashare.factor.btc.expressions import FIELDS

    rows = _select(args)
    return dict(
        count=len(rows), fields=sorted(FIELDS), items=[row.describe() for row in rows]
    )


def _observation(spec, *, market=False):
    import polars as pl

    from ashare.data.crypto.timeutil import HOUR
    from ashare.factor.btc import Observations, market_state

    hours, sep, path = spec.partition("=")
    if not sep or not hours.isdecimal() or not path:
        raise CLIError("外部来源须为 非负整数小时数=本地文件.parquet")
    try:
        frame = pl.read_parquet(Path(path).read_bytes())
    except pl.exceptions.PolarsError as error:
        raise CLIError("外部来源不是可读的 Parquet 表") from error
    if market:
        frame = market_state(frame)
    return Observations(frame, max_age_ms=int(hours) * HOUR)


def _study(args):
    from ashare.data import crypto
    from ashare.factor.btc import Features
    from ashare.factor.timing import Settings, Study

    settings = Settings.load(args.study)
    sources = [_observation(s) for s in args.source or ()]
    if args.market:
        sources.append(_observation(args.market, market=True))
    features = None
    if sources or args.spot or args.metrics_root:
        features = Features(
            tuple(sources), spot=args.spot, use_metrics=bool(args.metrics_root)
        )
    ds = crypto.open(args.data, version=args.version)
    return Study(settings, ds, metrics_root=args.metrics_root, features=features)


def sweep(args):
    from ashare.factor import btc

    candidates = _select(args)
    try:
        hours = tuple(int(s) for s in args.hours.split(","))
    except ValueError as error:
        raise CLIError("--hours 应为逗号分隔的正整数") from error
    return btc.sweep(
        _study(args),
        candidates,
        horizons=hours,
        targets=args.targets.split(","),
        top=args.top,
        min_samples=args.min_samples,
        max_corr=args.max_corr,
    )


def evaluate(args):
    from ashare.factor import btc

    candidates = _select(args)
    return btc.evaluate(_study(args), candidates)


def combine(args):
    from ashare.factor import btc

    candidates = _select(args)
    result = btc.combine(
        _study(args),
        candidates,
        method=args.method,
        train_days=args.train_days,
        refit_days=args.refit_days,
        penalty=args.penalty,
        long_only=args.long_only,
    )
    if args.positions:
        return {
            **result.report,
            "available_at": result.available_at,
            "positions": result.positions,
        }
    return result.report
