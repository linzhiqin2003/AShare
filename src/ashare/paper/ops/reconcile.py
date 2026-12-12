"""以实际成交日目标驱动影子回测。净值与各项归因均以开户资金为一单位。"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime
from itertools import islice
from pathlib import Path

import numpy as np
import panelbt
from paperbroker import SCALE

from ashare.backtest.market import market_from_panel

from .accounts import bound
from .context import (
    DATA_LOCK,
    Busy,
    Exit,
    StageResult,
    read_json,
    stage_lock,
    write_json,
)
from .strategy import load


@dataclass
class ReconcileSummary:
    start: str
    end: str
    initial_cash: float
    price_slippage_diff: float
    fee_tax_diff: float
    fill_residual_diff: float
    dividend_cash_diff: float
    unexplained_diff: float
    daily: list[dict]


def _compact(day, account, events):
    # v3 在过期挂单和公司行为之后才计息，随即发出 account、settled。
    # 最后两个余额之差即结息；全天没有其他资金变动时使用上一结算余额。
    balances = (
        e["cash"] + e["frozen"] for e in reversed(events) if e["type"] == "account"
    )
    return dict(
        day=day,
        account=account,
        closing_balances=list(islice(balances, 2)),
        events=[e for e in events if e["type"] in ("fill", "corporate")],
    )


def _reports(events):
    """接受 days/ 归档或 Broker.events(after=0) 的原始事件序列。"""
    grouped = defaultdict(list)
    reports = {}
    for item in events:
        day = str(item["day"] if "day" in item else item["account"]["day"])
        if "events" in item:
            reports[day] = (
                item
                if "closing_balances" in item
                else _compact(day, item["account"], item["events"])
            )
        else:
            grouped[day].append(item)
            if item["type"] == "settled":
                reports[day] = _compact(day, item["account"], grouped.pop(day))
    return reports


def reconcile_backtest_parity(
    broker_events,
    panelbt_result,
    *,
    market,
    dates,
    symbols,
    broker_symbols=None,
    initial_cash=None,
    start=None,
) -> ReconcileSummary:
    """逐日对账。symbols 是面板列序，broker_symbols 是账本稳定 ID 的名称表。

    用同一参考成交价计算股数差的现金影响，再用收盘价计算持股差的市值。
    成交价差与期末估值价差单列。各项分别从流水计算，未解释差额单独报告。
    start 仅筛选输出，持仓与累计归因始终从开户延续。
    """
    r = panelbt_result
    if r.positions is None or r.trades is None:
        raise ValueError("对账需要 record_trades=True")
    capital = float(initial_cash if initial_cash is not None else r.initial_cash)
    dates = [str(d) for d in dates]
    cols = {str(s): i for i, s in enumerate(symbols)}
    names = symbols if broker_symbols is None else broker_symbols
    reports = _reports(broker_events)
    if set(reports) - set(dates):
        raise ValueError("面板未覆盖结算日")
    shadow_trades = defaultdict(list)
    for trade in r.trades:
        shadow_trades[trade.day].append(trade)
    recoveries = defaultdict(float)
    for event in r.delist_events:
        recoveries[event.day] += event.proceeds

    fills_price = fills_quantity = fees = income = 0.0
    previous_cash = previous_flows = round(capital * SCALE)
    marks = np.zeros(len(symbols))
    daily = []
    previous = {}
    for i, day in enumerate(dates):
        if market.cash_div is not None:
            marks = np.maximum(marks - market.cash_div[i], 0)
        if market.split is not None:
            marks /= market.split[i]
        raw = np.asarray(market.exec_price[i])
        marks = np.where(np.isfinite(market.close[i]), market.close[i], marks)
        for t in shadow_trades[i]:
            fills_price += t.qty * (t.price - raw[t.col])
            fills_quantity += t.qty * raw[t.col]
        fills_quantity -= recoveries[i]
        fees += r.commission[i] + r.tax[i] + r.other_fee[i]
        income -= (
            r.dividend_gross[i]
            - r.dividend_tax[i]
            + r.cash_interest[i]
            + r.cash_flow[i]
        )
        report = reports.get(day)
        if report is None:
            continue
        account = report["account"]
        balances = report["closing_balances"]
        if balances:
            before = (
                balances[1]
                if len(balances) == 2
                else previous_cash + account["flows"] - previous_flows
            )
            income += (balances[0] - before) / SCALE
        previous_cash = account["cash"] + account["frozen"]
        previous_flows = account["flows"]
        positions = np.zeros(len(symbols))
        for j, pos in enumerate(account["positions"]):
            if pos["total"]:
                symbol = pos.get("symbol") or names[j]
                positions[cols[symbol]] = pos["total"]

        traded = np.zeros(len(symbols))
        signed_amount = volume = 0.0
        for event in report["events"]:
            if event["type"] == "corporate":
                income += event["dividend"] / SCALE
            elif event["type"] == "fill":
                col = cols[names[event["symbol"]]]
                price = event["price"] / SCALE
                qty = event["qty"] if event["side"] == "buy" else -event["qty"]
                ref = raw[col] if np.isfinite(raw[col]) else price
                fills_price -= qty * (price - ref)
                fills_quantity -= qty * ref
                traded[col] += qty
                signed_amount += qty * price
                volume += abs(qty) * price
        paper_fee = sum(account["day_fees"].values()) / SCALE
        fees -= paper_fee
        cash = (account["cash"] + account["frozen"]) / SCALE
        pretrade_equity = (
            cash
            + signed_amount
            + paper_fee
            + (positions - traded) @ np.where(np.isfinite(raw), raw, marks)
        )
        # 当日账本用的收盘标价可能与研究面板不同（例如收盘快照过期）。
        mark_diff = account["market_value"] / SCALE - positions @ marks
        components = dict(
            price_slippage_diff=(fills_price + mark_diff) / capital,
            fee_tax_diff=fees / capital,
            fill_residual_diff=(fills_quantity + (positions - r.positions[i]) @ marks)
            / capital,
            dividend_cash_diff=(income + account["flows"] / SCALE - capital) / capital,
        )
        nav = account["equity"] / SCALE / capital
        diff = nav - r.nav[i]
        components["unexplained_diff"] = diff - sum(components.values())
        if start is None or day >= start:
            daily.append(
                dict(
                    date=day,
                    paper_nav=nav,
                    backtest_nav=r.nav[i],
                    diff_bps=diff * 10_000,
                    turnover_paper=0.5 * volume / pretrade_equity
                    if pretrade_equity > 0
                    else 0.0,
                    turnover_backtest=r.turnover[i],
                    execution_price_diff=fills_price / capital,
                    closing_mark_diff=mark_diff / capital,
                    paper_cash=cash,
                    backtest_cash=r.cash[i],
                    **components,
                    change={k: v - previous.get(k, 0.0) for k, v in components.items()},
                )
            )
        previous = components
    if not daily:
        raise ValueError("指定区间没有结算日报")
    return ReconcileSummary(
        daily[0]["date"], daily[-1]["date"], capital, **previous, daily=daily
    )


def _executed(directory, day):
    marker = read_json(directory / "ops" / "runs" / f"{day}.json")
    if marker is not None and marker.get("targets") != f"{day}.json":
        return None
    path = directory / "ops" / "targets" / f"{day}.json"
    if not path.exists():
        if marker and marker.get("targets"):
            raise ValueError(f"{day} 已运行的目标文件缺失")
        return None
    from ..runner import load_targets

    target = load_targets(path)
    if target.get("execution_day", day) != day:
        raise ValueError(f"{day} 目标文件的成交日不一致")
    return target["weights"]


def reconcile_account(directory: Path, data_root, start=None, end=None):
    import ashare.data

    selected = [
        p
        for p in sorted((directory / "days").glob("*.json"))
        if not end or p.stem <= end
    ]
    if not selected or (start and selected[-1].stem < start):
        return None
    strategy = load(directory)
    # 仅保留对账所需流水。归档还含订单和逐次账户快照，全量跨日保留会反复复制历史持仓。
    reports = []
    targets = {}
    manifest = read_json(directory / "manifest.json", {})
    names = dict(enumerate(manifest.get("symbols", [])))
    latest = read_json(directory / "latest.json", {})
    for j, pos in enumerate(latest.get("account", {}).get("positions", [])):
        names[pos.get("symbol_id", j)] = pos["symbol"]
    wanted = set()
    fill_ids = set()
    for path in selected:
        archived = read_json(path)
        account = archived["account"]
        report = _compact(
            archived.get("day", account["day"]), account, archived["events"]
        )
        reports.append(report)
        fill_ids.update(e["symbol"] for e in archived["fills"])
        # v2 保留全表，以行号为证券 ID；v3 只保留非空持仓，显式给出 ID。
        for index, pos in enumerate(account["positions"]):
            names[pos.get("symbol_id", index)] = pos["symbol"]
            if pos["total"]:
                wanted.add(pos["symbol"])
        weights = _executed(directory, path.stem)
        if weights is not None:
            targets[path.stem] = weights
            wanted.update(weights)
    if missing := fill_ids - names.keys():
        raise ValueError(f"结算记录缺少证券 ID 对应的代码：{sorted(missing)}")
    wanted.update(names[i] for i in fill_ids)

    s = strategy.settings
    bundle = market_from_panel(
        ashare.data.open(data_root),
        start=selected[0].stem,
        end=selected[-1].stem,
        symbols=sorted(wanted or {names[0]}),
        exec=s["trade_at"],
    )
    dates = {str(d): i for i, d in enumerate(bundle.dates)}
    cols = {str(symbol): j for j, symbol in enumerate(bundle.symbols)}
    rows, pointers, columns, values = [], [0], [], []
    for day, weights in targets.items():
        rows.append(dates[day])
        for symbol, value in sorted(weights.items(), key=lambda kv: cols[kv[0]]):
            columns.append(cols[symbol])
            values.append(value)
        pointers.append(len(columns))
    sparse = panelbt.Targets(rows, pointers, columns, values)
    costs = bundle.costs(
        commission_rate=s["commission"],
        commission_min=s["commission_min"],
        slippage=s["slippage_bps"] / 10_000,
    )
    lot_settings = {} if s["lots"] == "board" else dict(lot_sizes=np.zeros(len(cols)))
    config = bundle.config(
        initial_cash=strategy.initial_cash,
        record_trades=True,
        carry_blocked=s["carry_blocked"],
        dividend_tax_rate=s["dividend_tax"],
        **lot_settings,
    )
    result = panelbt.run(bundle.market, sparse, costs, config)
    summary = reconcile_backtest_parity(
        reports,
        result,
        market=bundle.market,
        dates=bundle.dates,
        symbols=bundle.symbols,
        broker_symbols=names,
        start=start,
    )
    write_json(
        directory / "ops" / "reconcile" / f"{summary.end}.json",
        asdict(summary)
        | dict(
            panel_version=str(bundle.panel.version),
            settings=s,
            attribution_unit="initial_cash",
            cash_currency="CNY",
        ),
    )
    return summary


def reconcile(ctx, accounts=None, start=None, end=None):
    try:
        for day in (start, end):
            if (
                day is not None
                and datetime.strptime(day, "%Y%m%d").strftime("%Y%m%d") != day
            ):
                raise ValueError
        if start and end and start > end:
            raise ValueError
    except ValueError:
        return StageResult(
            "reconcile", Exit.USAGE, "日期须为 YYYYMMDD 且起日不晚于止日"
        )
    directories = dict(bound(ctx))
    if accounts and set(accounts) - directories.keys():
        return StageResult("reconcile", Exit.USAGE, "找不到指定账户")
    outcomes, failed = {}, False
    try:
        with stage_lock(ctx, DATA_LOCK):
            for name in accounts or directories:
                try:
                    summary = reconcile_account(directories[name], ctx.data, start, end)
                    outcomes[name] = summary.end if summary else "区间内没有结算日报"
                except (KeyError, OSError, ValueError) as error:
                    outcomes[name] = str(error)
                    failed = True
    except Busy:
        return StageResult("reconcile", Exit.BUSY, "盘后数据正在更新")
    return StageResult(
        "reconcile",
        Exit.FAILED if failed else Exit.OK,
        "部分账户对账失败" if failed else "对账完成",
        details=dict(accounts=outcomes),
    )
