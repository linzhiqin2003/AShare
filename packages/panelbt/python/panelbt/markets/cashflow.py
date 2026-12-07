"""Cash-flow conversions for accounts held entirely in the security currency."""

from dataclasses import replace

import numpy as np

from ..metrics import (
    _COST_FIELDS,
    _equity_drawdown,
    _principal,
    _vector,
    cashflow_summary,
)


def _rates(fx, flows, spread):
    rates = np.broadcast_to(np.asarray(fx, dtype=float), flows.shape)
    if not np.all(np.isfinite(rates) & (rates > 0)):
        raise ValueError("fx: expected positive finite rates")
    if not np.isscalar(spread) or not np.isfinite(spread) or not 0 <= spread < 1:
        raise ValueError("fx_spread: expected a fraction in [0, 1)")
    return rates


def convert_home_flows(home_flows, fx, *, fx_spread=0.0) -> np.ndarray:
    """Convert signed deposits and withdrawals at home units per security unit."""
    flows = _vector(home_flows, "home_flows")
    rates = _rates(fx, flows, fx_spread)
    return flows / (rates * np.where(flows >= 0, 1 + fx_spread, 1 - fx_spread))


def home_currency_ledger(
    result,
    fx,
    *,
    dates=None,
    home_flows=None,
    initial_cash=None,
    initial_fx=None,
    fx_spread=0.0,
    day_count=365.25,
) -> dict:
    """Mark equity and cash at daily mid FX. All summary amounts are in home currency.

    The initial security-currency principal is purchased at initial_fx (default
    first mid) plus spread. Supply actual home_flows to use settled home amounts,
    or infer them from actual result flows and their directional exchange rates.
    FX spread affects invested capital and returns. total_costs sums engine
    costs converted at each day's mid.
    """
    flows = _vector(result.cash_flow, "cash_flow")
    rates = _rates(fx, flows, fx_spread)
    if not rates.size:
        raise ValueError("home_currency_ledger requires at least one row")
    base = rates[0] if initial_fx is None else float(initial_fx)
    if not np.isfinite(base) or base <= 0:
        raise ValueError("initial_fx: expected a positive finite rate")
    initial = _principal(result, initial_cash) * base * (1 + fx_spread)
    if home_flows is None:
        home = flows * (rates * np.where(flows >= 0, 1 + fx_spread, 1 - fx_spread))
    else:
        home = _vector(home_flows, "home_flows")
        if home.shape != flows.shape:
            raise ValueError("home_flows: expected one actual flow per row")
    equity = result.equity * rates
    cash = result.cash * rates
    previous = np.r_[initial, equity[:-1]]
    denominator = previous + home
    tolerance = (
        8
        * np.finfo(float).eps
        * np.maximum(initial, np.maximum(abs(previous), abs(home)))
    )
    returns = (
        np.divide(
            equity, denominator, out=np.ones_like(equity), where=denominator > tolerance
        )
        - 1
    )
    amounts = {
        k: getattr(result, k) * rates
        for k in (*_COST_FIELDS, "dividend_gross")
        if getattr(result, k) is not None
    }
    marked = replace(
        result,
        equity=equity,
        cash=cash,
        cash_flow=home,
        initial_cash=initial,
        returns=returns,
        **amounts,
    )
    return dict(
        equity_home=equity,
        cash_home=cash,
        flows_home=home,
        cumulative_invested_home=initial + np.cumsum(home),
        equity_drawdown_home=_equity_drawdown(equity, initial),
        summary=cashflow_summary(marked, dates, day_count=day_count),
    )
