"""Scalar portfolio policy oracle using an ordinary, policy-free Simulator."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import replace

from .models import PORTFOLIO_COUNTERS, Config, TradeReason, TradesTable
from .step import Simulator


def _scales(rules):
    """Receive one unit return at a time and yield the next volatility scale."""
    window = deque()
    n = rules.vol_window
    half = rules.vol_ewma_halflife
    alpha = None if half is None else 1 - 0.5 ** (1 / half)
    mean = m2 = 0.0
    scale = 1.0
    count = 0
    while True:
        x = yield scale
        count += 1
        if alpha is not None:
            if count == 1:
                mean = x
                continue
            change = x - mean
            mean += alpha * change
            m2 = (1 - alpha) * (m2 + alpha * change * change)
            variance = m2
        else:
            rebuild = False
            if len(window) == n:
                outgoing = window.popleft()
                diff = outgoing - mean
                mean -= diff / (n - 1)
                before = m2
                m2 -= diff * (outgoing - mean)
                rebuild = count % n == 0 or m2 < before * 1e-12
            window.append(x)
            if rebuild:
                mean = m2 = 0.0
                for k, value in enumerate(window, 1):
                    diff = value - mean
                    mean += diff / k
                    m2 += diff * (value - mean)
            else:
                diff = x - mean
                mean += diff / len(window)
                m2 += diff * (x - mean)
            if len(window) < n:
                continue
            variance = max(0.0, m2) / (n - 1)
        realized = math.sqrt(variance) * math.sqrt(rules.vol_periods_per_year)
        scale = rules.vol_target / realized if realized else rules.vol_max_scale
        scale = min(rules.vol_max_scale, max(rules.vol_min_scale, scale))


def _reduction(market, state, cols, ratio):
    """Convert a predetermined fraction into ordinary execution-mark weights."""
    values = []
    long = short = 0.0
    for col in cols:
        price = float(market.exec_price[state.day, col])
        if not math.isfinite(price):
            price = float(state.last[col])
        value = float(state.shares[col]) * price
        values.append(value)
        if value > 0:
            long += value
        else:
            short -= value
    equity = state.cash + long - short
    if equity <= 0 or ratio == 0:
        return ([], [])
    return cols, [value / equity * ratio for value in values]


def run(market, targets, costs=None, config=None):
    """Generate explicit daily targets from past closes, then replay fills."""
    config = config or Config()
    rules = config.portfolio_rules
    if market.futures is not None or targets.kind not in ("weight", "weights"):
        raise ValueError("portfolio_rules require spot weight targets")
    targets.validate_shape(*market.shape)
    # Validate the original plan, as in run(). Internally scaled rows may
    # exceed 100% when vol_max_scale > 1; the cash basket still caps spending.
    if targets.validated:
        if targets.has_negative and not config.margin.allow_short:
            raise ValueError("negative targets require allow_short")
        if (
            not (config.margin.allow_short or config.margin.allow_financing)
            and targets.max_row_sum > 1 + 1e-9
        ):
            raise ValueError("cash account requires row sum <= 1 + 1e-9")
    replay_market = market
    if not targets.validated or (
        rules and rules.vol_target and rules.vol_max_scale > 1
    ):
        replay_market = replace(market, validate=False)
    sim = Simulator(replay_market, costs, replace(config, portfolio_rules=None))
    rows = {}
    for i, d in enumerate(targets.days):
        sl = slice(*targets.indptr[i : i + 2])
        limits = None if targets.limits is None else targets.limits[sl]
        rows[d] = targets.cols[sl], targets.weights[sl], limits
    if rules is None:
        result = sim.run(lambda day, state: rows.get(day))
        result.inputs_validated = market.validated and targets.validated
        return result
    peak = stop_peak = unit = applied = dd_scale = 1.0
    scales = _scales(rules)
    vol = next(scales)
    blocked_through = -1
    wait_for_plan = False
    reductions = stops = scaled = 0
    reasons = {}
    reason = None
    for day in range(sim.n_days):
        if wait_for_plan and day in rows:
            wait_for_plan = False
            stop_peak = unit
        stop_dd = 1 - unit / stop_peak if stop_peak > 0 else 0
        if (
            not wait_for_plan
            and day > blocked_through
            and rules.portfolio_stop is not None
            and stop_dd >= rules.portfolio_stop
        ):
            stops += 1
            wait_for_plan = rules.portfolio_cooldown == -1
            blocked_through = day + max(0, rules.portfolio_cooldown)
        dd = max(0.0, min(1.0, 1 - unit / peak))
        candidate = min((k for t, k in rules.drawdown_tiers if dd >= t), default=1.0)
        if rules.drawdown_recover is None or dd <= rules.drawdown_recover:
            dd_scale = candidate
        else:
            dd_scale = min(candidate, dd_scale)
        scale = dd_scale * vol
        active = dd_scale if rules.vol_rebalance_only else scale
        order = None
        if wait_for_plan or day <= blocked_through:
            order = ([], [])
            applied = 0.0
            reason = TradeReason.PORTFOLIO_STOP
        elif day in rows:
            cols, weights, limits = rows[day]
            order = cols, weights * scale, limits
            scaled += int(vol != 1)
            applied = active
            reason = None
        elif rules.de_risk_on_trigger and active < applied and sim.held_cols.size:
            order = _reduction(market, sim.state, sim.held_cols, active / applied)
            reductions += 1
            applied = active
            reason = TradeReason.PORTFOLIO_DRAWDOWN
        if reason is not None:
            reasons[day] = reason
        record = sim.step(order)
        if not sim.state.pending_cols.size:
            reason = None
        if rules.vol_target is not None and unit > 0:
            vol = scales.send(record.unit_nav / unit - 1.0)
        unit = record.unit_nav
        peak = max(peak, unit)
        stop_peak = unit if day == blocked_through else max(stop_peak, unit)

    result = sim.result()
    result.inputs_validated = market.validated and targets.validated
    result.diagnostics.update(
        zip(PORTFOLIO_COUNTERS, (reductions, stops, scaled), strict=True)
    )
    if result.trades is not None:
        table = result.trades
        tags = table.reason.copy()
        for i, day in enumerate(table.day):
            if tags[i] == TradeReason.REBALANCE and day in reasons:
                tags[i] = reasons[day]
        result.trades = TradesTable(**(table.to_dict() | {"reason": tags}))
    return result
