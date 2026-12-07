"""NumPy-only period-return analytics with explicit annualization conventions."""

from __future__ import annotations

import numpy as np


def _drawdown(returns):
    wealth = np.r_[1.0, np.cumprod(1 + returns)]
    peaks = np.maximum.accumulate(wealth)
    draw = np.divide(wealth, peaks, out=np.ones_like(wealth), where=peaks != 0) - 1
    duration = longest = 0
    for x in draw[1:]:
        duration = duration + 1 if x < 0 else 0
        longest = max(longest, duration)
    return float(-draw.min()), longest


def _ratio(a, b):
    return float(a / b) if b else float("nan")


def calculate(
    returns,
    *,
    periods_per_year=252,
    risk_free=0.0,
    benchmark=None,
    turnover=None,
    cost_ratio=None,
    allow_bankruptcy=False,
):
    """Summarize simple returns (sample volatility, per-period risk-free rate).

    Sortino uses sqrt(mean(min(r-rf, 0)**2)). Alpha is annualized arithmetic
    CAPM intercept. Excess annual return and excess drawdown use relative wealth.
    Zero-denominator ratios are NaN. Drawdown duration is measured in periods,
    including an unrecovered final drawdown. The initial wealth is a peak.
    """
    r = np.asarray(returns, dtype=float)
    if (
        r.ndim != 1
        or not len(r)
        or not np.isfinite(r).all()
        or (not allow_bankruptcy and (r < -1).any())
    ):
        raise ValueError("returns: expected a nonempty finite vector >= -1")
    if (
        not np.isfinite(periods_per_year)
        or periods_per_year <= 0
        or not np.isfinite(risk_free)
    ):
        raise ValueError("invalid annualization or risk_free")
    p = float(periods_per_year)
    growth = float(np.prod(1 + r))
    annual = float("nan") if (r < -1).any() else growth ** (p / len(r)) - 1
    volatility = float(np.std(r, ddof=1) * np.sqrt(p)) if len(r) > 1 else 0.0
    excess = r - risk_free
    dd, duration = _drawdown(r)
    out = dict(
        cumulative_return=growth - 1,
        annual_return=annual,
        annual_volatility=volatility,
        sharpe=_ratio(float(excess.mean()) * p, volatility),
        sortino=_ratio(
            float(excess.mean()) * np.sqrt(p),
            float(np.sqrt(np.mean(np.minimum(excess, 0) ** 2))),
        ),
        max_drawdown=dd,
        drawdown_duration=duration,
        calmar=_ratio(annual, dd),
    )
    for key, values in (
        ("annual_turnover", turnover),
        ("annual_cost_ratio", cost_ratio),
    ):
        if values is None:
            out[key] = float("nan")
        else:
            a = np.asarray(values, dtype=float)
            if a.shape != r.shape or not np.isfinite(a).all():
                raise ValueError(f"{key}: expected finite vector matching returns")
            out[key] = float(a.mean() * p)
    if benchmark is not None:
        b = np.asarray(benchmark, dtype=float)
        if b.shape != r.shape or not np.isfinite(b).all() or (b <= -1).any():
            raise ValueError("benchmark: expected finite matching returns > -1")
        active = r - b
        tracking = float(np.std(active, ddof=1) * np.sqrt(p)) if len(r) > 1 else 0.0
        relative = (1 + r) / (1 + b) - 1
        beta = _ratio(
            float(np.sum((r - r.mean()) * (b - b.mean()))),
            float(np.sum((b - b.mean()) ** 2)),
        )
        out.update(
            excess_annual_return=float("nan")
            if (r < -1).any()
            else float(np.prod(1 + relative) ** (p / len(r)) - 1),
            tracking_error=tracking,
            information_ratio=_ratio(float(active.mean()) * p, tracking),
            beta=beta,
            alpha=float(((r.mean() - risk_free) - beta * (b.mean() - risk_free)) * p),
            excess_max_drawdown=_drawdown(relative)[0],
        )
    return out


_COST_FIELDS = (
    "commission",
    "tax",
    "other_fee",
    "slippage_cost",
    "impact_cost",
    "dividend_tax",
    "borrow_cost",
    "financing_interest",
)


def _daily_costs(result):
    # Delivery and clearance fees already appear in other_fee.
    return sum(
        getattr(result, k) for k in _COST_FIELDS if getattr(result, k) is not None
    )


def summarize(result, *, periods_per_year=252, risk_free=0.0, benchmark=None):
    """Summarize a single Result, using same-day equity for cost ratios."""
    costs = _daily_costs(result)
    ratio = np.divide(
        costs, result.equity, out=np.zeros_like(costs), where=result.equity > 0
    )
    out = calculate(
        result.returns,
        periods_per_year=periods_per_year,
        risk_free=risk_free,
        benchmark=benchmark,
        turnover=result.turnover,
        cost_ratio=ratio,
        allow_bankruptcy=True,
    )
    out["bankrupt"] = bool(np.any(result.equity <= 0) and result.bankruptcy_events)
    out["geometric_metrics_valid"] = bool(np.all(result.returns >= -1))
    return out


def _vector(values, name):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError(f"{name}: expected a finite one-dimensional series")
    return values


def _dates(values):
    dates = np.asarray(values)
    if dates.ndim != 1:
        raise ValueError("dates: expected a one-dimensional series")
    if dates.dtype.kind != "M":
        # NumPy interprets compact numeric dates as years or epoch offsets.
        dates = [
            f"{s[:4]}-{s[4:6]}-{s[6:]}" if len(s) == 8 and s.isdigit() else s
            for s in map(str, dates)
        ]
    days = np.asarray(dates, dtype="datetime64[D]")
    if np.isnat(days).any():
        raise ValueError("dates: missing date")
    return days


def xirr(cash_flows, dates, *, day_count=365.25) -> float:
    """Annual IRR of dated investor flows (payments negative, receipts positive).

    Equal dates are netted. The search expands from zero in log(1 + rate),
    choosing the first sign-changing bracket (positive side first on a tie).
    A schedule without a bracketed, representable root returns NaN.
    """
    flows = _vector(cash_flows, "cash_flows")
    days = _dates(dates)
    if days.shape != flows.shape or not np.isfinite(day_count) or day_count <= 0:
        raise ValueError("expected matching dates and a positive finite day_count")
    days, inverse = np.unique(days, return_inverse=True)
    amounts = np.bincount(inverse, weights=flows)
    keep = amounts != 0
    amounts, days = amounts[keep], days[keep]
    if not (np.any(amounts < 0) and np.any(amounts > 0)):
        return float("nan")
    years = (days - days[0]).astype(float) / day_count

    # Rescale the discount factors by a common positive factor to avoid
    # overflow near -100%. This preserves both the sign and the Newton step.
    amounts = amounts / np.max(np.abs(amounts))

    def evaluate(log_rate):
        exponents = -years * log_rate
        discounted = amounts * np.exp(exponents - exponents.max())
        return discounted.sum(), -np.dot(years, discounted)

    at_zero = amounts.sum()
    if at_zero == 0:
        return 0.0
    lo = hi = 0.0
    flo = fhi = at_zero
    lower = np.log1p(np.nextafter(-1.0, 0.0))
    upper = np.log(np.finfo(float).max)
    width = 0.125
    while lo > lower or hi < upper:
        right = min(width, upper)
        fr, _ = evaluate(right)
        if fr == 0 or np.signbit(fr) != np.signbit(fhi):
            lo, hi, flo = hi, right, fhi
            break
        left = max(-width, lower)
        fl, _ = evaluate(left)
        if fl == 0 or np.signbit(fl) != np.signbit(flo):
            lo, hi, flo = left, lo, fl
            break
        lo, hi, flo, fhi = left, right, fl, fr
        width *= 2
    else:
        return float("nan")
    x = (lo + hi) / 2
    for _ in range(160):
        fx, derivative = evaluate(x)
        if fx == 0:
            break
        if np.signbit(fx) == np.signbit(flo) and flo != 0:
            lo = x
        else:
            hi = x
        candidate = x - fx / derivative if derivative else np.nan
        # Fall back to bisection when Newton leaves the bracket or stalls.
        if not lo < candidate < hi:
            candidate = (lo + hi) / 2
        if abs(candidate - x) <= 2 * np.finfo(float).eps * max(1.0, abs(x)):
            x = candidate
            break
        x = candidate
    return float(np.expm1(x))


def _principal(result, initial_cash):
    value = result.initial_cash if initial_cash is None else initial_cash
    if value is None:
        equity, nav = np.asarray(result.equity), np.asarray(result.nav)
        if nav.ndim != 1 or not nav.size or nav[0] == 0:
            raise ValueError("initial_cash is required for this legacy Result")
        value = equity[0] / nav[0]
        if value <= 0:
            raise ValueError("initial_cash is required for this legacy Result")
    if not np.isscalar(value) or not np.isfinite(value) or value < 0:
        raise ValueError("initial_cash: expected a finite nonnegative amount")
    return float(value)


def cumulative_invested(result, *, initial_cash=None) -> np.ndarray:
    """Initial capital plus cumulative actual deposits less actual withdrawals.

    New Results store initial_cash (including zero). Older archives use
    equity[0] / nav[0] when defined. An explicit initial_cash takes precedence.
    """
    return _principal(result, initial_cash) + np.cumsum(
        _vector(result.cash_flow, "cash_flow")
    )


def _equity_drawdown(equity, initial):
    peaks = np.maximum.accumulate(np.maximum(equity, initial))
    return np.divide(peaks - equity, peaks, out=np.zeros_like(equity), where=peaks > 0)


def cashflow_summary(
    result,
    dates=None,
    *,
    initial_cash=None,
    periods_per_year=252,
    risk_free=0.0,
    benchmark=None,
    day_count=365.25,
) -> dict:
    """Money-weighted performance and a separate time-weighted summary.

    Total invested includes initial capital and deposits. Payouts count towards
    the return multiple. Drawdown and paper loss are positive loss magnitudes.
    The paper-loss percentage uses net invested capital at the largest currency
    loss. Peak index -1 refers to initial capital before the first close.
    Initial capital and terminal equity use the first and last supplied dates;
    without dates XIRR is NaN.
    """
    initial = _principal(result, initial_cash)
    flows = _vector(result.cash_flow, "cash_flow")
    equity = _vector(result.equity, "equity")
    if not equity.size or equity.shape != flows.shape:
        raise ValueError(
            "expected a nonempty single-strategy Result with matching flows"
        )
    invested = initial + np.cumsum(flows)
    deposits = float(np.maximum(flows, 0).sum())
    withdrawals = float(np.maximum(-flows, 0).sum())
    gross = initial + deposits
    profit = float(equity[-1] - invested[-1])
    loss = np.maximum(invested - equity, 0)
    worst = int(np.argmax(loss))
    dd = _equity_drawdown(equity, initial)
    trough = int(np.argmax(dd))
    peak = int(np.argmax(equity[: trough + 1]))
    irr = float("nan")
    if dates is not None:
        investor = -flows
        investor[0] -= initial
        investor[-1] += equity[-1]
        irr = xirr(investor, dates, day_count=day_count)
    dividend = float(np.sum(result.dividend_gross))
    return dict(
        initial_cash=initial,
        total_deposits=deposits,
        total_withdrawals=withdrawals,
        total_invested=gross,
        net_invested=float(invested[-1]),
        final_equity=float(equity[-1]),
        net_profit=profit,
        total_return=_ratio(profit, gross),
        return_multiple=_ratio(equity[-1] + withdrawals, gross),
        xirr=irr,
        equity_max_drawdown=float(dd[trough]),
        equity_peak_idx=peak if equity[peak] >= initial else -1,
        equity_trough_idx=trough,
        worst_paper_loss=float(loss[worst]),
        worst_paper_loss_pct=_ratio(loss[worst], invested[worst])
        if invested[worst] > 0
        else float("nan"),
        worst_paper_loss_idx=worst,
        total_dividend_gross=dividend,
        total_dividend_net=dividend - float(np.sum(result.dividend_tax)),
        total_commission=float(np.sum(result.commission)),
        total_costs=float(np.sum(_daily_costs(result))),
        twr=summarize(
            result,
            periods_per_year=periods_per_year,
            risk_free=risk_free,
            benchmark=benchmark,
        ),
    )
