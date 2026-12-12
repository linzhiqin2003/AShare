"""Validated zero-copy binding and NumPy result assembly."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from . import _core
from .models import (
    _TARGET_KINDS,
    _ZERO_BOOL,
    _ZERO_F64,
    _ZERO_I64,
    COUNTERS,
    CRYPTO_COUNTERS,
    CRYPTO_METRICS,
    EXTRA_COUNTERS,
    METRICS,
    PORTFOLIO_COUNTERS,
    RULE_COUNTERS,
    Config,
    Costs,
    DelistEvent,
    ExpiryEvent,
    LiquidationEvent,
    Market,
    Result,
    Rules,
    SparsePositions,
    SummaryBatchResult,
    Targets,
    TradesTable,
    array,
    vector,
)


def _time_vector(value, t, name, *, nonnegative=True):
    """Keep large scalar time-series parameters length-1 to avoid O(T) allocations."""
    try:
        a = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"{name}: expected a numeric scalar or length {t} vector"
        ) from exc
    if a.ndim == 0:
        v = float(a)
        if not np.isfinite(v) or (nonnegative and v < 0):
            kind = "nonnegative " if nonnegative else ""
            raise ValueError(f"{name}: expected finite {kind}values")
        result = np.full(t if t <= 64 else 1, v, dtype=np.float64)
        result.flags.writeable = False
        return result
    a = array(a, name, np.float64, 1)
    if a.shape != (t,):
        raise ValueError(f"{name}: expected scalar or length {t}")
    if not np.isfinite(a).all() or (nonnegative and (a < 0).any()):
        kind = "nonnegative " if nonnegative else ""
        raise ValueError(f"{name}: expected finite {kind}values")
    return a


def _panel(value, t, n, name, *, optional=False):
    if value is None and optional:
        return np.empty((0, 0))
    a = np.asarray(value, dtype=float)
    if a.ndim == 0:
        a = a.reshape(1, 1)
    elif a.shape == (t,):
        a = a.reshape(t, 1)
    if a.shape not in ((1, 1), (t, 1), (t, n)):
        raise ValueError(f"{name}: expected scalar, T or T×N")
    if not np.isfinite(a).all() or (a < 0).any():
        raise ValueError(f"{name}: expected finite nonnegative values")
    return array(a, name, np.float64, 2)


_EMPTY = np.empty(0)
_EMPTY.flags.writeable = False


def _constant(value, expanded, expected):
    """Test already-validated account terms without scanning scalar broadcasts."""
    return (
        value == expected
        if type(value) in (float, int)
        else np.all(expanded == expected)
    )


def _percent(value, t, n, name):
    """Rule percentage as a flat array of length 0, 1, N or T×N."""
    if value is None:
        return _EMPTY
    a = np.asarray(value, dtype=np.float64)
    if a.ndim == 0:
        a = a.reshape(1)
    elif a.ndim == 1:
        if a.shape != (n,):
            raise ValueError(f"{name}: expected scalar, length N or T×N")
    elif a.shape == (t, n):
        a = a.ravel()
    else:
        raise ValueError(f"{name}: expected scalar, length N or T×N")
    if np.any(np.isinf(a) | (a <= 0)):
        raise ValueError(f"{name}: expected positive fractions or NaN")
    return array(a, name, np.float64, 1)


def _rules(market: Market, rules: Rules | None, any_limits: bool):
    """Kernel rule arguments, or None when neither rules nor limits are used."""
    if rules is None:
        if any_limits:
            raise ValueError("limits: limit targets require Config(rules=Rules(...))")
        return None
    if not isinstance(rules, Rules):
        raise ValueError("rules: expected Rules")
    if market.futures is not None and any_limits:
        # Limit openings size against spot cash and margin only; with futures
        # collateral in the account they could overbuy (SPEC, mixed panels).
        raise ValueError(
            "limits: limit targets are not supported in markets with futures columns"
        )
    if market.open is None or market.high is None or market.low is None:
        raise ValueError("rules: Market needs open, high and low panels")
    timing = {"open": 0, "close": 1, "average": 2}.get(rules.fill_time)
    if timing is None:
        raise ValueError("fill_time: expected open, close or average")
    if rules.both_hit not in ("stop", "target"):
        raise ValueError("both_hit: expected stop or target")
    if rules.limit_valid not in ("day", "until_next"):
        raise ValueError("limit_valid: expected day or until_next")
    if rules.limit_fill not in ("cross", "touch"):
        raise ValueError("limit_fill: expected cross or touch")
    for name in ("max_hold", "cooldown"):
        value = getattr(rules, name)
        if value is not None and (
            not isinstance(value, int | np.integer)
            or isinstance(value, bool)
            or value < (1 if name == "max_hold" else 0)
        ):
            raise ValueError(
                f"{name}: expected None or an integer >= "
                f"{1 if name == 'max_hold' else 0}"
            )
    for name in ("dividend_adjusts_cost", "sell_lock"):
        if not isinstance(getattr(rules, name), bool):
            raise ValueError(f"{name}: expected bool")
    t, n = market.shape
    arrays = [market.open.ravel(), market.high.ravel(), market.low.ravel()]
    arrays += [
        _percent(getattr(rules, k), t, n, k)
        for k in ("stop_loss", "take_profit", "trailing_stop")
    ]
    if market.futures is not None:
        # Rules act on spot columns only. A scalar applies to spot columns; a
        # per-security or T×N value must be NaN (disabled) on futures columns.
        fut = np.asarray(market.futures.is_future, dtype=bool)
        for k, a in zip(
            ("stop_loss", "take_profit", "trailing_stop"), arrays[3:], strict=True
        ):
            ndim = np.ndim(getattr(rules, k))
            if ndim == 1:
                bad = ~np.isnan(a[fut])
            elif ndim == 2:
                bad = ~np.isnan(a.reshape(t, n)[:, fut])
            else:
                continue
            if np.any(bad):
                raise ValueError(
                    f"{k}: rules act on spot columns only; set futures columns to NaN"
                )
    terms = (
        int(rules.max_hold or 0),
        timing,
        rules.both_hit == "target",
        -1 if rules.cooldown is None else int(rules.cooldown),
        rules.dividend_adjusts_cost,
        rules.sell_lock,
        rules.limit_valid == "until_next",
        rules.limit_fill == "touch",
    )
    return arrays, terms


def _prepare(
    market: Market, targets: Sequence[Targets], costs: Costs, config: Config
) -> tuple:
    if not isinstance(market, Market):
        raise ValueError("market: expected Market")
    t, n = market.shape
    if config.portfolio_rules is not None and market.futures is not None:
        raise ValueError("portfolio_rules: spot only, incompatible with futures")
    margin = config.margin
    for target in targets:
        if not isinstance(target, Targets):
            raise ValueError("targets: expected Targets")
    # Bounds, sign, integer-contract and row-sum checks for all plans run in
    # the kernel, in parallel, before any simulation starts.
    names = (
        "commission_rate",
        "commission_min",
        "commission_per_share",
        "commission_max_rate",
        "impact_exponent",
    )
    scalars = [getattr(costs, k) for k in names]
    scalars[1] = 0.0 if scalars[1] is None else scalars[1]
    scalars[3] = -1.0 if scalars[3] is None else scalars[3]
    cnames = (
        "initial_cash",
        "max_participation",
        "delist_recovery",
        "cash_buffer",
        "trade_band",
    )
    scalars += [getattr(config, k) for k in cnames]
    for i, (name, value) in enumerate(zip((*names, *cnames), scalars, strict=True)):
        if i == 3 and costs.commission_max_rate is None:
            continue
        try:
            valid = np.isscalar(value) and np.isfinite(value) and value >= 0
        except (TypeError, ValueError, OverflowError):
            valid = False
        if not valid:
            raise ValueError(f"{name}: expected finite nonnegative scalar")
    if costs.impact_exponent <= 0:
        raise ValueError("impact_exponent: expected > 0")
    for name in ("max_participation", "delist_recovery", "cash_buffer"):
        if getattr(config, name) > 1:
            raise ValueError(f"{name}: expected [0, 1]")
    if costs.impact_k is not None and market.volume is None:
        raise ValueError("impact_k requires volume")
    if margin.margin_call not in ("liquidate", "record"):
        raise ValueError("margin_call: expected liquidate or record")
    vectors = [
        _time_vector(getattr(costs, k), t, k)
        for k in (
            "tax_sell",
            "tax_buy",
            "fee_rate_sell",
            "fee_rate_buy",
            "fee_per_share_sell",
            "fee_per_share_buy",
        )
    ]
    vectors += [
        vector(config.min_qty, n, "min_qty"),
        vector(config.qty_step, n, "qty_step"),
    ]
    vectors += [
        _time_vector(getattr(config, k), t, k)
        for k in ("dividend_tax_rate", "cash_rate")
    ]
    if (vectors[8] > 1).any():
        raise ValueError("dividend_tax_rate: expected [0, 1]")
    vectors += [_time_vector(config.cash_flow, t, "cash_flow", nonnegative=False)]
    vectors += [
        _time_vector(getattr(margin, k), t, k)
        for k in (
            "long_initial",
            "short_initial",
            "long_maintenance",
            "short_maintenance",
            "financing_rate",
        )
    ]
    ef, eb = np.empty((0, 0)), np.empty((0, 0), bool)
    floats = [
        getattr(market, k) if getattr(market, k) is not None else ef
        for k in ("exec_price", "close", "volume")
    ]
    # Dense action inputs remain in these slots for legacy snapshot fingerprints.
    floats += (
        [ef, ef]
        if market.actions is not None
        else [ef if a is None else a for a in (market.split, market.cash_div)]
    )
    slip = _panel(costs.slippage, t, n, "slippage")
    if (slip >= 1).any():
        raise ValueError("slippage: expected < 1")
    # Slippage and impact require scalar or full panels; borrow additionally accepts T.
    if np.asarray(costs.slippage).ndim == 1:
        raise ValueError("slippage: expected scalar or T×N")
    impact = _panel(costs.impact_k, t, n, "impact_k", optional=True)
    if costs.impact_k is not None and np.asarray(costs.impact_k).shape != (t, n):
        raise ValueError("impact_k: expected T×N")
    floats += [slip, impact, _panel(margin.borrow_rate, t, n, "borrow_rate")]
    eb = eb.view(np.uint8)
    masks = [
        getattr(market, k).view(np.uint8) if getattr(market, k) is not None else eb
        for k in ("can_buy", "can_sell", "delist", "can_short")
    ]
    plans = [
        (
            x.days,
            x.indptr,
            x.cols,
            x.weights,
            _TARGET_KINDS[x.kind],
            _EMPTY if x.limits is None else x.limits,
        )
        for x in targets
    ]
    # The cash specialization is chosen by the account terms alone; futures
    # columns do not change how the spot side of a cash account is executed.
    classic = (
        not margin.allow_short
        and not margin.allow_financing
        and _constant(margin.long_initial, vectors[11], 1)
        and _constant(margin.long_maintenance, vectors[13], 0)
        and _constant(margin.short_maintenance, vectors[14], 0)
    )
    flags = [
        config.carry_blocked,
        config.record_trades,
        margin.allow_short,
        margin.allow_financing,
        margin.short_proceeds_usable,
        margin.margin_call == "liquidate",
        classic,
    ]
    if not isinstance(config.reinvest_dividends, bool):
        raise ValueError("reinvest_dividends: expected bool")
    if config.record_positions == "sparse":
        flags.extend((market.crypto_spot, config.reinvest_dividends, False, True))
    elif config.records_positions != config.record_trades:
        flags.extend(
            (market.crypto_spot, config.reinvest_dividends, config.records_positions)
        )
    elif config.reinvest_dividends:
        flags.extend((market.crypto_spot, True))
    elif market.crypto_spot:
        flags.append(True)
    if market.futures is None:
        futures = (
            np.empty(0, dtype=np.uint8),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.int64),
            [],
        )
    else:
        f = market.futures
        futures = (
            f.is_future.view(np.uint8),
            f.multiplier,
            f.expiry,
            [
                f.settlement,
                f.margin_rate,
                f.fee_rate,
                f.fee_per_contract,
                f.delivery_fee_rate,
                f.delivery_fee_per_contract,
            ],
        )
        if f.has_crypto:
            empty = np.empty((0, 0))
            futures[3].extend(
                empty if getattr(f, k) is None else getattr(f, k)
                for k in (
                    "funding",
                    "maint_rate",
                    "qty_step",
                    "min_qty",
                    "min_notional",
                )
            )
            futures[3].extend(
                [empty] * 5
                if f.liquidation is None
                else [
                    getattr(f.liquidation, k)
                    for k in (
                        "mark_open",
                        "mark_high",
                        "mark_low",
                        "clearance_fee_rate",
                        "tier_cap",
                    )
                ]
            )
    return (
        floats,
        masks,
        plans,
        vectors,
        scalars,
        flags,
        market.first_delist,
        (
            market.action_indptr,
            market.action_cols,
            market.first_close,
            market.action_split,
            market.action_div,
        ),
        futures,
    )


def _checks(targets: Sequence[Targets], config: Config) -> tuple:
    """Per-plan content flags and the account context for kernel checks."""
    margin = config.margin
    return (
        [x.validated for x in targets],
        (margin.allow_short, not margin.allow_financing and not margin.allow_short),
    )


def _rule_args(market: Market, targets: Sequence[Targets], config: Config):
    return _rules(market, config.rules, any(x.limits is not None for x in targets))


def _validated(market: Market, targets: Sequence[Targets]) -> bool:
    return market.validated and all(x.validated for x in targets)


def _portfolio_args(config):
    rules = config.portfolio_rules
    if rules is None:
        return None
    return (
        rules.drawdown_tiers,
        rules.drawdown_recover,
        rules.de_risk_on_trigger,
        rules.portfolio_stop,
        rules.portfolio_cooldown,
        rules.vol_target,
        rules.vol_window,
        rules.vol_ewma_halflife,
        rules.vol_periods_per_year,
        rules.vol_min_scale,
        rules.vol_max_scale,
        rules.vol_rebalance_only,
    )


def _rule_keys(size):
    if size == len(PORTFOLIO_COUNTERS):
        return PORTFOLIO_COUNTERS
    if size == len(RULE_COUNTERS):
        return RULE_COUNTERS
    return RULE_COUNTERS + PORTFOLIO_COUNTERS


def _diagnostics(raw: dict[str, Any]) -> dict:
    out = dict(zip(COUNTERS, raw["counts"][: len(COUNTERS)], strict=True))
    if raw["rule_counts"]:
        out.update(
            zip(_rule_keys(len(raw["rule_counts"])), raw["rule_counts"], strict=True)
        )
    return out


def _result(
    raw: dict[str, Any], validated: bool = True, crypto: bool = False, initial_cash=None
) -> Result:
    metrics = METRICS + (CRYPTO_METRICS if crypto else ())
    counters = EXTRA_COUNTERS + (CRYPTO_COUNTERS if crypto else ())
    values = {
        k: raw["daily"][i].astype(np.int64)
        if k.startswith("n_")
        else raw["daily"][i].astype(bool)
        if k == "margin_call"
        else raw["daily"][i]
        for i, k in enumerate(metrics)
    }
    return Result(
        **values,
        wallet_balance=raw.get("wallet_balance"),
        unrealized=raw.get("unrealized"),
        positions=SparsePositions(
            (raw["daily"].shape[1], len(raw["contribution"])), *raw["positions"]
        )
        if isinstance(raw["positions"], tuple)
        else raw["positions"],
        trades=TradesTable(*raw["trades"]) if raw["trades"] is not None else None,
        delist_events=[DelistEvent(*x) for x in raw["events"]],
        diagnostics=_diagnostics(raw),
        coverage=dict(
            zip(
                counters,
                raw["counts"][len(COUNTERS) : len(COUNTERS) + len(counters)],
                strict=True,
            )
        ),
        contribution=raw["contribution"],
        liquidation_events=[LiquidationEvent(*x) for x in raw["liquidations"]],
        bankruptcy_events=raw["bankruptcies"],
        expiry_events=[ExpiryEvent(*x) for x in raw["expiries"]],
        inputs_validated=validated,
        initial_cash=initial_cash,
    )


def run(
    market: Market,
    targets: Targets,
    costs: Costs | None = None,
    config: Config | None = None,
) -> Result:
    """Execute targets on their given rows without shifting signals."""
    config = config or Config()
    prepared = _prepare(market, [targets], costs or Costs(), config)
    raw = _core.run(
        *prepared,
        *_checks([targets], config),
        1,
        _rule_args(market, [targets], config),
        _portfolio_args(config),
    )[0]
    return _result(
        raw,
        _validated(market, [targets]),
        bool(market.futures and market.futures.has_crypto),
        config.initial_cash,
    )


_F64_METRICS_BASE = tuple(
    k for k in METRICS if not k.startswith("n_") and k != "margin_call"
)
_F64_METRICS_CRYPTO = _F64_METRICS_BASE + CRYPTO_METRICS
_I64_METRICS = tuple(k for k in METRICS if k.startswith("n_"))


def run_batch(
    market: Market,
    targets: Sequence[Targets],
    costs: Costs | None = None,
    config: Config | None = None,
    threads: int = 0,
    *,
    max_position_bytes: int | None = None,
) -> Result:
    """Share one market across K strategies. Zero threads uses the available CPUs.

    Index the returned Result by strategy. Unwritten daily metrics are read-only
    broadcast arrays. Sparse recording returns one SparsePositions per strategy.
    max_position_bytes limits the dense holdings allocation only. Other results,
    sparse positions, inputs and workspace are outside this optional limit.
    """
    if not isinstance(threads, int) or isinstance(threads, bool) or threads < 0:
        raise ValueError("threads: expected nonnegative integer")
    config = config or Config()
    if max_position_bytes is not None and (
        isinstance(max_position_bytes, bool)
        or not isinstance(max_position_bytes, int)
        or max_position_bytes < 0
    ):
        raise ValueError("max_position_bytes: expected a nonnegative integer or None")
    if config.records_positions and config.record_positions != "sparse":
        if not isinstance(market, Market):
            raise ValueError("market: expected Market")
        # Python integer products cannot wrap. Check before preparing or copying
        # any inputs, even when only trade recording was explicitly requested.
        t, n = market.shape
        required = len(targets) * t * n * 8
        if required > np.iinfo(np.intp).max or (
            max_position_bytes is not None and required > max_position_bytes
        ):
            raise MemoryError(
                f"dense positions require {required} bytes; reduce the batch size "
                "or set record_positions='sparse' or False"
            )
    return _batch_result(
        _core.run_batch(
            *_prepare(market, targets, costs or Costs(), config),
            *_checks(targets, config),
            threads,
            _rule_args(market, targets, config),
            _portfolio_args(config),
        ),
        *market.shape,
        config.record_trades,
        _validated(market, targets),
        bool(market.futures and market.futures.has_crypto),
        bool(market.futures and market.futures.liquidation),
        config.initial_cash,
        record_positions=config.record_positions,
    )


def run_batch_summary(
    market: Market,
    targets: Sequence[Targets],
    costs: Costs | None = None,
    config: Config | None = None,
    threads: int = 0,
) -> SummaryBatchResult:
    """Return per-strategy scalars, keeping one return series per worker.

    Executes the exact same kernel as `run_batch` without allocating (K, T) daily
    arrays, ideal for large parameter sweeps on long intraday panels (e.g. 5m crypto).
    """
    if not isinstance(threads, int) or isinstance(threads, bool) or threads < 0:
        raise ValueError("threads: expected nonnegative integer")
    config = config or Config()
    crypto = bool(market.futures and market.futures.has_crypto)
    raw = _core.run_batch_summary(
        *_prepare(market, targets, costs or Costs(), config),
        *_checks(targets, config),
        threads,
        _rule_args(market, targets, config),
        _portfolio_args(config),
    )
    counters = EXTRA_COUNTERS + (CRYPTO_COUNTERS if crypto else ())
    counts = raw["counts"]
    diagnostics = {k: counts[:, i] for i, k in enumerate(COUNTERS)}
    if config.portfolio_rules is not None:
        names = (RULE_COUNTERS if config.rules else ()) + PORTFOLIO_COUNTERS
        diagnostics.update(
            {
                k: counts[:, i]
                for i, k in enumerate(names, len(COUNTERS) + len(counters))
            }
        )
    return SummaryBatchResult(
        final_nav=raw["final_nav"],
        final_unit_nav=raw["final_unit_nav"],
        final_equity=raw["final_equity"],
        final_cash=raw["final_cash"],
        max_drawdown=raw["max_drawdown"],
        return_mean=raw["return_mean"],
        return_std=raw["return_std"],
        total_turnover=raw["total_turnover"],
        total_commission=raw["total_commission"],
        total_tax=raw["total_tax"],
        total_other_fee=raw["total_other_fee"],
        total_slippage=raw["total_slippage"],
        total_impact=raw["total_impact"],
        total_funding=raw["total_funding"] if crypto else None,
        total_clearance_fee=raw["total_clearance_fee"] if crypto else None,
        total_bankruptcy_deficit=raw["total_bankruptcy_deficit"] if crypto else None,
        diagnostics=diagnostics,
        coverage={k: counts[:, len(COUNTERS) + i] for i, k in enumerate(counters)},
        inputs_validated=_validated(market, targets),
    )


def _batch_result(
    raw,
    t,
    n,
    record,
    validated=True,
    crypto=False,
    wallet=False,
    initial_cash=None,
    *,
    record_positions=None,
):
    metrics = METRICS + (CRYPTO_METRICS if crypto else ())
    counters = EXTRA_COUNTERS + (CRYPTO_COUNTERS if crypto else ())
    if isinstance(raw, dict) and raw.get("packed"):
        f64_keys = _F64_METRICS_CRYPTO if crypto else _F64_METRICS_BASE
        counts = raw["counts"]
        shape = (counts.shape[0], t)

        def plane(value, zero):
            return np.broadcast_to(zero, shape) if value is None else value

        daily = {
            k: plane(v, _ZERO_F64)
            for k, v in zip(f64_keys, raw["daily_f64"], strict=True)
        }
        daily.update(
            {
                k: plane(v, _ZERO_I64)
                for k, v in zip(_I64_METRICS, raw["daily_i64"], strict=True)
            }
        )
        daily["margin_call"] = plane(raw["margin_call"], _ZERO_BOOL)
        rule_counts = raw["rule_counts"]
        return Result(
            **daily,
            wallet_balance=raw.get("wallet_balance")
            if "wallet_balance" in raw
            else (np.empty((0, t)) if wallet else None),
            unrealized=raw.get("unrealized")
            if "unrealized" in raw
            else (np.empty((0, t)) if wallet else None),
            positions=[SparsePositions((t, n), *row) for row in raw["positions"]]
            if isinstance(raw["positions"], list)
            else raw["positions"],
            trades=[TradesTable(*row) for row in raw["trades"]]
            if raw["trades"] is not None
            else None,
            diagnostics={key: counts[:, i] for i, key in enumerate(COUNTERS)}
            | (
                {}
                if rule_counts is None
                else {
                    k: rule_counts[:, i]
                    for i, k in enumerate(_rule_keys(rule_counts.shape[1]))
                }
            ),
            coverage={
                key: counts[:, len(COUNTERS) + i] for i, key in enumerate(counters)
            },
            delist_events=[[DelistEvent(*e) for e in row] for row in raw["events"]],
            liquidation_events=[
                [LiquidationEvent(*e) for e in row] for row in raw["liquidations"]
            ],
            bankruptcy_events=raw["bankruptcies"],
            expiry_events=[[ExpiryEvent(*e) for e in row] for row in raw["expiries"]],
            contribution=raw["contribution"],
            inputs_validated=validated,
            initial_cash=initial_cash,
        )
    if record_positions is None:
        record_positions = record
    if not record and not record_positions:
        # Assemble one contiguous daily tensor without K intermediate Results.
        tensor = (
            np.stack([x["daily"] for x in raw])
            if raw
            else np.empty((0, len(METRICS) + len(CRYPTO_METRICS), t))
        )
        counts = np.asarray([x["counts"] for x in raw], dtype=np.int64).reshape(
            len(raw), len(COUNTERS) + len(counters)
        )
        rule_counts = (
            np.asarray([x["rule_counts"] for x in raw], dtype=np.int64)
            if raw and raw[0]["rule_counts"]
            else None
        )
        daily = {
            key: tensor[:, i].astype(np.int64)
            if key.startswith("n_")
            else tensor[:, i].astype(bool)
            if key == "margin_call"
            else tensor[:, i]
            for i, key in enumerate(metrics)
        }
        return Result(
            **daily,
            **{
                k: np.stack([x[k] for x in raw])
                if raw and k in raw[0]
                else np.empty((0, t))
                if wallet
                else None
                for k in ("wallet_balance", "unrealized")
            },
            positions=None,
            trades=None,
            diagnostics={key: counts[:, i] for i, key in enumerate(COUNTERS)}
            | (
                {}
                if rule_counts is None
                else {
                    k: rule_counts[:, i]
                    for i, k in enumerate(_rule_keys(rule_counts.shape[1]))
                }
            ),
            coverage={
                key: counts[:, len(COUNTERS) + i] for i, key in enumerate(counters)
            },
            delist_events=[[DelistEvent(*e) for e in x["events"]] for x in raw],
            liquidation_events=[
                [LiquidationEvent(*e) for e in x["liquidations"]] for x in raw
            ],
            bankruptcy_events=[x["bankruptcies"] for x in raw],
            expiry_events=[[ExpiryEvent(*e) for e in x["expiries"]] for x in raw],
            contribution=np.stack([x["contribution"] for x in raw])
            if raw
            else np.empty((0, n)),
            inputs_validated=validated,
            initial_cash=initial_cash,
        )
    results = [_result(x, validated, crypto) for x in raw]
    metrics += tuple(
        k for k in ("wallet_balance", "unrealized") if wallet or (raw and k in raw[0])
    )
    daily = {
        k: np.stack([getattr(x, k) for x in results])
        if results
        else np.empty(
            (0, t),
            dtype=bool
            if k == "margin_call"
            else np.int64
            if k.startswith("n_")
            else float,
        )
        for k in metrics
    }
    return Result(
        **daily,
        positions=[x.positions for x in results]
        if record_positions == "sparse"
        else (
            np.stack([x.positions for x in results]) if results else np.empty((0, t, n))
        )
        if record_positions
        else None,
        trades=[x.trades for x in results] if record else None,
        delist_events=[x.delist_events for x in results],
        diagnostics={
            k: np.array([x.diagnostics[k] for x in results], dtype=np.int64)
            for k in (results[0].diagnostics if results else COUNTERS)
        },
        coverage={
            k: np.array([x.coverage[k] for x in results], dtype=np.int64)
            for k in counters
        },
        contribution=np.stack([x.contribution for x in results])
        if results
        else np.empty((0, n)),
        liquidation_events=[x.liquidation_events for x in results],
        bankruptcy_events=[x.bankruptcy_events for x in results],
        expiry_events=[x.expiry_events for x in results],
        inputs_validated=validated,
        initial_cash=initial_cash,
    )
