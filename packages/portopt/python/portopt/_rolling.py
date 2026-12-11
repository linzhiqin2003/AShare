"""In-place rolling descriptors with a row-major, portable checkpoint layout."""

import numpy as np

from . import _core

SUMS = (
    "beta_sum",
    "vol_sum",
    "momentum_sum",
    "turnover_sum",
    "cmra_sum",
    "cmra_prefix",
)
COUNTS = (
    "beta_count",
    "vol_count",
    "momentum_count",
    "turnover_count",
    "cmra_count",
    "cmra_valid_prefix",
)


def rolling_descriptors_batch(
    state,
    returns,
    total_mv,
    is_listed,
    is_suspended,
    turnover_rate,
    listing_ages,
    end_day,
    *,
    risk_free=None,
    beta_window=252,
    beta_half_life=63.0,
    momentum_skip=21,
    momentum_window=504,
    momentum_half_life=126.0,
    min_listing_days=60,
    min_descriptor_days=20,
    output_first=None,
    threads=0,
):
    """Advance a live checkpoint through end_day and return day-major descriptor arrays.

    Source arrays (or sliceable lazy fields) start at day zero. A checkpoint
    with trimmed market buffers is extended. output_first can skip replay outputs.
    """
    first = int(state["day"]) + 1
    output_first = first if output_first is None else output_first
    if not (
        0 <= first <= end_day < len(returns) and first <= output_first <= end_day + 1
    ):
        raise ValueError("Invalid descriptor batch dates")
    n = returns.shape[1]
    dates = end_day + 1 - output_first
    out = np.empty((dates, 8, n))
    counts = np.empty((dates, 3, n), dtype=np.int64)
    start = max(0, first - max(beta_window, momentum_skip + momentum_window, 252))
    rows = slice(start, end_day + 1)
    window = np.asarray(returns[rows])
    cap = np.asarray(total_mv[rows])
    turnover = np.asarray(turnover_rate[rows])
    single_precision = [a.dtype == np.float32 for a in (window, cap, turnover)]

    def logs(lag):
        # NumPy's platform log1p can differ by one ulp from scalar libm.
        # Evaluate only the incoming and expired rows, retaining checkpoint bits.
        lo = max(first - lag, 1)
        hi = end_day + 1 - lag
        length = end_day + 1 - first
        if hi <= lo:
            return np.zeros((length, n))
        y = window[lo - start : hi - start]
        rf = 0.0 if risk_free is None else risk_free[lo:hi]
        if np.ndim(rf) == 1:
            rf = np.asarray(rf)[:, None]
        values = np.log1p(np.maximum(y + rf, -0.999999999)) - np.log1p(rf)
        if len(values) == length:
            return np.ascontiguousarray(values, dtype=float)
        result = np.zeros((length, n))
        result[-len(values) :] = values
        return result

    decay = [2 ** (-1 / h) for h in (beta_half_life, 42, momentum_half_life)]
    market, valid = state["market"], state["market_valid"]
    if market.shape != valid.shape or market.ndim != 1 or len(market) < first:
        raise ValueError("Invalid market checkpoint")
    if len(market) <= end_day:
        # Persisted checkpoints only contain the observed market prefix.
        market = np.pad(market, (0, end_day + 1 - len(market)))
        valid = np.pad(valid, (0, end_day + 1 - len(valid)))
    _core.rolling_descriptors_batch(
        [*(state[key] for key in SUMS), out],
        [*(state[key] for key in COUNTS), counts],
        market,
        valid,
        np.ascontiguousarray(window, dtype=float),
        np.ascontiguousarray(cap, dtype=float),
        np.ascontiguousarray(is_listed[rows], dtype=bool),
        np.ascontiguousarray(is_suspended[rows], dtype=bool),
        np.ascontiguousarray(turnover, dtype=float),
        np.ascontiguousarray(listing_ages[rows], dtype=np.int32),
        [logs(i) for i in (0, momentum_skip, momentum_skip + momentum_window)],
        [start, first, end_day, output_first],
        [beta_window, momentum_skip, momentum_window],
        decay,
        [d**w for d, w in zip(decay, (beta_window, 252, momentum_window), strict=True)],
        min_descriptor_days,
        min_listing_days,
        single_precision,
        threads,
    )
    state.update(day=end_day, market=market, market_valid=valid)
    return {
        **{
            name: out[:, j]
            for j, name in enumerate(("beta", "hsigma", "dastd", "momentum", "cmra"))
        },
        "turnover_sum": out[:, 5:],
        "turnover_count": counts,
    }
