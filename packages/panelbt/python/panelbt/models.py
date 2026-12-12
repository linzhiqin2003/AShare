"""Public array models and NumPy input validation."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field, fields
from enum import IntEnum
from functools import cached_property
from operator import index
from reprlib import recursive_repr
from typing import Any, Literal, overload

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]


def array(value: ArrayLike, name: str, dtype: Any, ndim: int) -> NDArray:
    try:
        a = np.asarray(value)
        if dtype == np.int64 and (
            a.dtype.kind not in "iu" or (a.size and np.any(a > np.iinfo(np.int64).max))
        ):
            raise ValueError(f"{name}: expected int64 integer indices")
        a = np.ascontiguousarray(a, dtype=dtype)
    except (TypeError, OverflowError, ValueError) as exc:
        raise ValueError(
            f"{name}: expected an array convertible to {np.dtype(dtype)}; {exc}"
        ) from exc
    if a.ndim != ndim:
        raise ValueError(f"{name}: expected {ndim} dimensions, got shape {a.shape}")
    # Do not change the caller's writable flag; the caller must not mutate aliases.
    a = a.view()
    a.flags.writeable = False
    return a


def nonnegative(
    a: NDArray, name: str, *, nan: bool = False, positive: bool = False
) -> None:
    bad = np.isinf(a) | ((a <= 0) if positive else (a < 0))
    if not nan:
        bad |= np.isnan(a)
    if np.any(bad):
        raise ValueError(
            f"{name}: expected finite {'positive' if positive else 'nonnegative'} values"
            + (" or NaN" if nan else "")
        )


def vector(value: ArrayLike, size: int, name: str) -> FloatArray:
    try:
        a = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"{name}: expected a numeric scalar or length {size} vector"
        ) from exc
    if a.ndim == 0:
        value = a.item()
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{name}: expected finite nonnegative values")
        result = np.full(size, value)
        result.flags.writeable = False
        return result
    a = array(a, name, np.float64, 1)
    if a.shape != (size,):
        raise ValueError(
            f"{name}: expected scalar or length {size}, got shape {a.shape}"
        )
    nonnegative(a, name)
    return a


def future_rate(value: ArrayLike, shape: tuple[int, int], name: str) -> FloatArray:
    """Scalar, (1, N) per contract, (T, 1) per day, or T×N.

    One-dimensional input is rejected: a length-N and a length-T vector are
    indistinguishable when T equals N, so the axis must be explicit.
    """
    t, n = shape
    try:
        a = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"{name}: expected a numeric scalar, (1, N), (T, 1) or T×N"
        ) from exc
    if a.ndim == 0:
        a = a.reshape(1, 1)
    elif a.ndim == 1:
        raise ValueError(
            f"{name}: a 1-D rate is ambiguous; pass shape (1, N) per contract "
            "or (T, 1) per day"
        )
    if a.ndim == 2 and a.shape == (t, 1) and n != 1:
        # Per-day rates are expanded once; the kernel reads 1, N or T×N.
        a = np.repeat(a, n, axis=1)
    if a.shape not in ((1, 1), (1, n), (t, n)):
        raise ValueError(f"{name}: expected scalar, (1, N), (T, 1) or T×N")
    # Values are checked in the kernel (`_core.validate_futures`).
    return array(a, name, np.float64, 2)


@dataclass(frozen=True)
class Liquidation:
    """Exchange liquidation marks, clearance rate and first-tier notional cap."""

    mark_open: ArrayLike
    mark_high: ArrayLike
    mark_low: ArrayLike
    clearance_fee_rate: ArrayLike
    tier_cap: ArrayLike


@dataclass(frozen=True)
class Futures:
    """Contract columns, settlement, expiry and explicitly supplied exchange costs.

    `is_future` marks each column. Expiry is the inclusive panel row on which
    cash settlement occurs; T means the contract expires after the panel.
    """

    is_future: ArrayLike
    multiplier: ArrayLike
    margin_rate: ArrayLike
    settlement: ArrayLike
    expiry: ArrayLike
    fee_rate: ArrayLike = 0.0
    fee_per_contract: ArrayLike = 0.0
    delivery_fee_rate: ArrayLike = 0.0
    delivery_fee_per_contract: ArrayLike = 0.0
    funding: ArrayLike | None = None
    maint_rate: ArrayLike | None = None
    liquidation: Liquidation | None = None
    exec_at_open: bool = False
    qty_step: ArrayLike | None = None
    min_qty: ArrayLike | None = None
    min_notional: ArrayLike | None = None

    @property
    def has_crypto(self) -> bool:
        """Whether any optional hourly-futures inputs were supplied."""
        return (
            self.funding is not None
            or self.maint_rate is not None
            or self.qty_step is not None
            or self.min_qty is not None
            or self.min_notional is not None
            or self.liquidation is not None
        )

    def validated(
        self, shape: tuple[int, int], market: Market, validate: bool = True
    ) -> Futures:
        """Convert and shape-check; with `validate`, check values in the kernel."""
        from . import _core

        t, n = shape
        kind = array(self.is_future, "is_future", np.bool_, 1)
        multiplier = array(self.multiplier, "multiplier", np.float64, 1)
        expiry = array(self.expiry, "expiry", np.int64, 1)
        settlement = array(self.settlement, "settlement", np.float64, 2)
        if kind.shape != (n,) or multiplier.shape != (n,) or expiry.shape != (n,):
            raise ValueError(
                "futures: is_future, multiplier and expiry require length N"
            )
        if settlement.shape != shape:
            raise ValueError("settlement: expected T×N matching market prices")
        if not kind.any():
            raise ValueError("is_future: expected at least one futures column")
        names = (
            "margin_rate",
            "fee_rate",
            "fee_per_contract",
            "delivery_fee_rate",
            "delivery_fee_per_contract",
        )
        rates = {name: future_rate(getattr(self, name), shape, name) for name in names}
        extra = {}
        for name in ("funding", "qty_step", "min_qty", "min_notional"):
            value = getattr(self, name)
            if value is not None:
                a = array(value, name, np.float64, 2)
                if a.shape != shape:
                    raise ValueError(f"{name}: expected T×N matching market prices")
                extra[name] = a
        if self.maint_rate is not None:
            extra["maint_rate"] = future_rate(self.maint_rate, shape, "maint_rate")
        liq = self.liquidation
        if liq is not None:
            if not isinstance(liq, Liquidation):
                raise ValueError("liquidation: expected Liquidation")
            if not kind.all() or self.exec_at_open is not True:
                raise ValueError(
                    "liquidation requires all futures and exec_at_open=True"
                )
            marks = {}
            for name in ("mark_open", "mark_high", "mark_low"):
                a = array(getattr(liq, name), name, np.float64, 2)
                if a.shape != shape:
                    raise ValueError(f"{name}: expected T×N matching market prices")
                marks[name] = a
            for name in ("clearance_fee_rate", "tier_cap"):
                marks[name] = future_rate(getattr(liq, name), shape, name)
            extra["liquidation"] = Liquidation(**marks)
        elif self.min_notional is not None:
            raise ValueError("min_notional requires liquidation.mark_open")
        if extra:
            # Content checks live in Rust; they also protect validate=False from
            # nonsensical contract units and structural risk configuration.
            empty = np.empty((0, 0))
            _core.validate_crypto(
                kind.view(np.uint8),
                rates["margin_rate"],
                [
                    extra.get(k, empty)
                    for k in (
                        "funding",
                        "maint_rate",
                        "qty_step",
                        "min_qty",
                        "min_notional",
                    )
                ],
                []
                if liq is None
                else [
                    getattr(extra["liquidation"], k)
                    for k in (
                        "mark_open",
                        "mark_high",
                        "mark_low",
                        "clearance_fee_rate",
                        "tier_cap",
                    )
                ],
                t,
            )
        if validate:
            none = np.empty((0, 0), np.uint8)
            _core.validate_futures(
                kind.view(np.uint8),
                multiplier,
                expiry,
                settlement,
                market.action_cols,
                market.action_split,
                market.action_div,
                none if market.delist is None else market.delist.view(np.uint8),
                list(rates.items()),
            )
        return Futures(
            kind,
            multiplier,
            rates.pop("margin_rate"),
            settlement,
            expiry,
            **rates,
            **extra,
            exec_at_open=self.exec_at_open,
        )


@dataclass(frozen=True)
class CorporateActions:
    """Non-neutral split and cash-dividend cells in strict row-major order."""

    days: IntArray
    cols: IntArray
    split: FloatArray
    cash_div: FloatArray
    shape: tuple[int, int]

    def __post_init__(self):
        if (
            not isinstance(self.shape, (tuple, list))
            or len(self.shape) != 2
            or any(
                isinstance(x, bool) or not isinstance(x, (int, np.integer)) or x < 0
                for x in self.shape
            )
        ):
            raise ValueError("actions.shape: expected two nonnegative dimensions")
        object.__setattr__(self, "shape", tuple(map(int, self.shape)))
        for name in ("days", "cols", "split", "cash_div"):
            dtype = np.int64 if name in ("days", "cols") else np.float64
            value = getattr(self, name)
            if np.ndim(value) != 1:
                raise ValueError(f"actions.{name}: expected a 1-D column")
            if dtype == np.int64 and isinstance(value, (list, tuple)) and not value:
                value = np.empty(0, np.int64)
            object.__setattr__(self, name, array(value, name, dtype, 1))
        d, c = self.days, self.cols
        if not len(d) == len(c) == len(self.split) == len(self.cash_div):
            raise ValueError("actions: columns must have equal lengths")
        if (
            (d < 0).any()
            or (d >= self.shape[0]).any()
            or (c < 0).any()
            or (c >= self.shape[1]).any()
        ):
            raise ValueError("actions: indices outside market shape")
        if ((d[1:] < d[:-1]) | ((d[1:] == d[:-1]) & (c[1:] <= c[:-1]))).any():
            raise ValueError("actions: expected strictly ordered (day, col) indices")

    @classmethod
    def from_dense(
        cls, split, cash_div, *, nan_as_none=True, validate=True
    ) -> CorporateActions:
        from . import _core

        s = array(split, "split", np.float64, 2)
        d = array(cash_div, "cash_div", np.float64, 2)
        return cls(*_core.extract_actions(s, d, nan_as_none, validate), shape=s.shape)

    def _dense_column(self, name):
        dense = np.full(self.shape, 1.0 if name == "split" else 0.0)
        dense[self.days, self.cols] = getattr(self, name)
        return dense

    def to_dense(self) -> tuple[FloatArray, FloatArray]:
        return self._dense_column("split"), self._dense_column("cash_div")


class _ActionColumn(np.lib.mixins.NDArrayOperatorsMixin):
    """Lazy dense compatibility view for code reading Market.split or cash_div."""

    def __init__(self, actions, name):
        self.actions, self.name = actions, name

    @cached_property
    def _array(self):
        values = self.actions._dense_column(self.name)
        values.flags.writeable = False
        return values

    def __array__(self, dtype=None, copy=None):
        return np.array(self._array, dtype=dtype, copy=copy)

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._array, name)

    def __getitem__(self, key):
        return self._array[key]

    def __len__(self):
        return self.actions.shape[0]

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        return getattr(ufunc, method)(
            *(x._array if isinstance(x, _ActionColumn) else x for x in inputs), **kwargs
        )


@dataclass(frozen=True)
class Market:
    """Aligned, validated, borrowed read-only market panels."""

    exec_price: ArrayLike
    close: ArrayLike
    can_buy: ArrayLike
    can_sell: ArrayLike
    volume: ArrayLike | None = None
    split: ArrayLike | None = None
    cash_div: ArrayLike | None = None
    delist: ArrayLike | None = None
    can_short: ArrayLike | None = None
    futures: Futures | None = None
    # Daily bars for declarative rules and limit targets (see `Rules`).
    open: ArrayLike | None = None
    high: ArrayLike | None = None
    low: ArrayLike | None = None
    crypto_spot: bool = field(default=False, kw_only=True)
    validate: bool = field(default=True, kw_only=True)
    actions: CorporateActions | None = field(default=None, kw_only=True)
    first_delist: IntArray = field(init=False, repr=False)
    first_close: IntArray = field(init=False, repr=False)
    action_indptr: IntArray = field(init=False, repr=False)
    action_cols: IntArray = field(init=False, repr=False)
    action_split: FloatArray = field(init=False, repr=False)
    action_div: FloatArray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        from . import _core

        # Thin layer: dtype, dimensions, memory layout and matching shapes are
        # always checked here; per-cell values are checked in the kernel.
        sparse = self.actions
        if sparse is not None:
            if not isinstance(sparse, CorporateActions):
                raise ValueError("actions: expected CorporateActions")
            for name in ("split", "cash_div"):
                value = getattr(self, name)
                # dataclasses.replace may pass back our own lazy compatibility view.
                if (
                    isinstance(value, _ActionColumn)
                    and value.actions is sparse
                    and value.name == name
                ):
                    object.__setattr__(self, name, None)
                elif value is not None:
                    raise ValueError("actions: cannot also supply split or cash_div")
        shape = None
        for name in (
            "exec_price",
            "close",
            "can_buy",
            "can_sell",
            "volume",
            "split",
            "cash_div",
            "delist",
            "can_short",
            "open",
            "high",
            "low",
        ):
            value = getattr(self, name)
            if value is None:
                continue
            dtype = (
                np.bool_
                if name in ("can_buy", "can_sell", "delist", "can_short")
                else np.float64
            )
            a = array(value, name, dtype, 2)
            if shape is None:
                shape = a.shape
                if 0 in shape:
                    raise ValueError("exec_price: expected a nonempty T×N panel")
            if a.shape != shape:
                raise ValueError(
                    f"{name}: expected shape {shape} matching exec_price, got {a.shape}"
                )
            object.__setattr__(self, name, a)
        if any(
            getattr(self, key) is None
            for key in ("exec_price", "close", "can_buy", "can_sell")
        ):
            raise ValueError(
                "Market: exec_price, close, can_buy and can_sell are required"
            )
        if not isinstance(self.crypto_spot, bool) or (
            self.crypto_spot and self.futures is not None
        ):
            raise ValueError("crypto_spot: expected bool, spot-only market")
        if not isinstance(self.validate, bool):
            raise ValueError("validate: expected bool")
        empty, none = np.empty((0, 0)), np.empty((0, 0), np.uint8)
        bars = [getattr(self, k) for k in ("open", "high", "low")]
        if self.validate and any(b is not None for b in bars):
            _core.validate_ohlc(
                *(empty if b is None else b for b in bars),
            )

        def floats(name):
            value = getattr(self, name)
            return empty if value is None else value

        def masks(name):
            value = getattr(self, name)
            return none if value is None else value.view(np.uint8)

        # Content checks (if requested), the first delist row and the sparse
        # daily corporate-action index are computed in parallel in Rust.
        if sparse is not None and sparse.shape != shape:
            raise ValueError("actions: shape must match the market")
        action_args = (
            ()
            if sparse is None
            else (sparse.days, sparse.cols, sparse.split, sparse.cash_div)
        )
        prepared = _core.prepare_market(
            self.exec_price,
            self.close,
            masks("can_buy"),
            masks("can_sell"),
            floats("volume"),
            floats("split"),
            floats("cash_div"),
            masks("delist"),
            masks("can_short"),
            self.validate,
            *action_args,
        )
        for name, a in zip(
            (
                "first_delist",
                "first_close",
                "action_indptr",
                "action_cols",
                "action_split",
                "action_div",
            ),
            prepared,
            strict=True,
        ):
            a.flags.writeable = False
            object.__setattr__(self, name, a)
        if self.futures is not None:
            if not isinstance(self.futures, Futures):
                raise ValueError("futures: expected a Futures specification")
            object.__setattr__(
                self,
                "futures",
                self.futures.validated(self.shape, self, self.validate),
            )

        if sparse is not None:
            for name in ("split", "cash_div"):
                object.__setattr__(self, name, _ActionColumn(sparse, name))

    @property
    def validated(self) -> bool:
        """Whether every cell passed the content checks at construction."""
        return self.validate

    @property
    def shape(self) -> tuple[int, int]:
        return self.exec_price.shape  # type: ignore[union-attr]


_TARGET_KINDS = {
    "weight": 0,
    "weights": 0,
    "shares": 1,
    "delta_cash": 2,
    "delta_shares": 3,
}


def _target_kind(kind, limits=None):
    if kind not in _TARGET_KINDS:
        raise ValueError("kind: expected weights, shares, delta_cash or delta_shares")
    code = _TARGET_KINDS[kind]
    if code >= 2 and limits is not None:
        raise ValueError("limits are incompatible with delta targets")
    return code


@dataclass(frozen=True)
class Targets:
    """Sparse plan. Omitted columns keep their holdings for incremental orders."""

    days: ArrayLike
    indptr: ArrayLike
    cols: ArrayLike
    weights: ArrayLike
    kind: str = "weights"
    # Limit price per entry; NaN is an ordinary target (needs `Config.rules`).
    limits: ArrayLike | None = None
    validate: bool = field(default=True, kw_only=True)
    has_negative: bool = field(init=False, repr=False)
    max_row_sum: float = field(init=False, repr=False)

    def __post_init__(self) -> None:
        from . import _core

        for name in ("days", "indptr", "cols", "weights"):
            dtype = np.float64 if name == "weights" else np.int64
            value = getattr(self, name)
            # Empty lists have no dtype; create integer indices explicitly.
            if dtype == np.int64 and np.asarray(value).size == 0:
                value = np.asarray(value, dtype=np.int64)
            object.__setattr__(self, name, array(value, name, dtype, 1))
        kind_code = _target_kind(self.kind, self.limits)
        if not isinstance(self.validate, bool):
            raise ValueError("validate: expected bool")
        if self.limits is not None:
            limits = array(self.limits, "limits", np.float64, 1)
            if limits.shape != self.weights.shape:
                raise ValueError("limits: expected one limit per target entry")
            if np.any(np.isinf(limits) | (limits <= 0)):
                raise ValueError("limits: expected positive limit prices or NaN")
            object.__setattr__(self, "limits", limits)
        d, p, c, w = self.days, self.indptr, self.cols, self.weights
        # Pointer and index structure is always checked; day order, finite
        # weights and duplicate columns only with `validate`.
        ordered, negative, row_max = _core.check_plan(
            d, p, c, w, self.validate, kind_code
        )
        if not ordered:
            rows = np.repeat(np.arange(len(d)), np.diff(p))
            order = np.lexsort((c, rows))
            object.__setattr__(self, "cols", array(c[order], "cols", np.int64, 1))
            object.__setattr__(
                self, "weights", array(w[order], "weights", np.float64, 1)
            )
            if self.limits is not None:
                object.__setattr__(
                    self, "limits", array(self.limits[order], "limits", np.float64, 1)
                )
            ordered, negative, row_max = _core.check_plan(
                d, p, self.cols, self.weights, False, kind_code
            )
            if not ordered and self.validate:
                raise ValueError(
                    "cols: duplicate columns in a rebalance row are not allowed"
                )
        # Immutable plans can cache context-independent validation summaries.
        object.__setattr__(self, "has_negative", negative)
        object.__setattr__(self, "max_row_sum", row_max)

    @property
    def validated(self) -> bool:
        """Whether the plan passed the content checks at construction."""
        return self.validate

    def snapshot(self) -> Targets:
        """Copy the sparse plan into immutable buffers for later or concurrent reuse.

        Keep input aliases stable until this call returns. Construction recomputes
        validation summaries from the copied values, preserving the validation mode.
        """

        def freeze(a):
            return np.frombuffer(a.tobytes(), dtype=a.dtype)

        return Targets(
            freeze(self.days),
            freeze(self.indptr),
            freeze(self.cols),
            freeze(self.weights),
            kind=self.kind,
            limits=None if self.limits is None else freeze(self.limits),
            validate=self.validate,
        )

    def validate_shape(self, t: int, n: int) -> None:
        if len(self.days) and self.days[-1] >= t:
            raise ValueError(f"days: expected index < T={t}")
        if len(self.cols) and np.max(self.cols) >= n:
            raise ValueError(f"cols: expected index < N={n}")

    @classmethod
    def from_dense(
        cls,
        weights: ArrayLike,
        *,
        kind: str = "weights",
        limits: ArrayLike | None = None,
        validate: bool = True,
        first_day: int = 0,
    ) -> Targets:
        """Dense rows: all-NaN = no target; NaN elsewhere = 0.

        `first_day` gives the absolute row index of a window within the market.
        `limits` (T×N, NaN = ordinary) attaches a limit price to a cell; a
        cell with a limit is kept even when its weight is 0 (a limit exit).
        """
        from . import _core

        w = array(weights, "weights", np.float64, 2)
        if (
            isinstance(first_day, bool)
            or not isinstance(first_day, (int, np.integer))
            or not 0 <= int(first_day) <= 2**63 - max(1, len(w))
        ):
            raise ValueError("first_day: expected a nonnegative int64 window")
        lim = None
        if limits is not None:
            lim = array(limits, "limits", np.float64, 2)
            if lim.shape != w.shape:
                raise ValueError("limits: expected the shape of weights")
        kind_code = _target_kind(kind, limits)
        if not isinstance(validate, bool):
            raise ValueError("validate: expected bool")
        days, indptr, cols, values, lim_out, has_neg, max_sum = _core.from_dense(
            w, np.empty((0, 0)) if lim is None else lim, validate, kind_code
        )
        # The converter owns these indices. Set their coordinates before
        # freezing the plan, retaining the validation summaries from Rust.
        if first_day:
            days += int(first_day)
        for a in (days, indptr, cols, values):
            a.flags.writeable = False
        if lim is not None:
            lim_out.flags.writeable = False
        obj = object.__new__(cls)
        object.__setattr__(obj, "days", days)
        object.__setattr__(obj, "indptr", indptr)
        object.__setattr__(obj, "cols", cols)
        object.__setattr__(obj, "weights", values)
        object.__setattr__(obj, "kind", kind)
        object.__setattr__(obj, "limits", None if lim is None else lim_out)
        object.__setattr__(obj, "validate", validate)
        object.__setattr__(obj, "has_negative", has_neg)
        object.__setattr__(obj, "max_row_sum", max_sum)
        return obj

    def to_dense(self, t: int, n: int) -> FloatArray:
        if not isinstance(t, int) or not isinstance(n, int) or t < 0 or n < 0:
            raise ValueError("T/N: expected nonnegative integers")
        self.validate_shape(t, n)
        w = np.full((t, n), np.nan)
        w[self.days] = 0
        rows = np.repeat(self.days, np.diff(self.indptr))
        w[rows, self.cols] = self.weights
        return w


@dataclass(frozen=True, kw_only=True)
class Costs:
    """Per-fill commission, directional taxes/fees and execution costs."""

    commission_rate: float = 2.5e-4
    commission_min: float | None = 5.0
    tax_sell: ArrayLike = 0.0
    tax_buy: ArrayLike = 0.0
    fee_rate_buy: ArrayLike = 1e-5
    slippage: ArrayLike = 5e-4
    fee_rate_sell: ArrayLike = 1e-5
    commission_per_share: float = 0.0
    commission_max_rate: float | None = None
    fee_per_share_buy: ArrayLike = 0.0
    fee_per_share_sell: ArrayLike = 0.0
    impact_k: ArrayLike | None = None
    impact_exponent: float = 0.5


@dataclass(frozen=True)
class MarginModel:
    """Equity-based spot margin model; all rates are per period, not annual."""

    allow_short: bool = False
    long_initial: ArrayLike = 1.0
    short_initial: ArrayLike = 1.0
    long_maintenance: ArrayLike = 0.0
    short_maintenance: ArrayLike = 0.0
    allow_financing: bool = False
    short_proceeds_usable: bool = False
    financing_rate: ArrayLike = 0.0
    borrow_rate: ArrayLike = 0.0
    margin_call: str = "liquidate"


@dataclass(frozen=True, kw_only=True)
class Rules:
    """Declarative exits and limit orders executed inside the kernel.

    `fill_time` says where `exec_price` sits in the day ("open", "close" or
    "average") and decides whether rules act after or before the day's
    rebalance. Percentages are positive fractions: a scalar, a length-N
    vector or a T×N panel; NaN disables a cell. Requires `Market` open, high
    and low panels. With futures columns they act on spot columns only and
    limit targets are rejected. See SPEC.md.

    `limit_fill="cross"` (default) fills a limit buy only when the day's low
    is strictly below the limit (a sell: the high strictly above); "touch"
    also fills when the low (high) only equals it, which is optimistic.
    `sell_lock=True` (A-share T+1) is the default for every market; set it to
    False elsewhere.
    """

    fill_time: str
    stop_loss: ArrayLike | None = None
    take_profit: ArrayLike | None = None
    trailing_stop: ArrayLike | None = None
    max_hold: int | None = None
    both_hit: str = "stop"
    cooldown: int | None = None
    dividend_adjusts_cost: bool = False
    sell_lock: bool = True
    limit_valid: str = "day"
    limit_fill: str = "cross"


@dataclass(frozen=True)
class PortfolioRules:
    """Causal exposure policy for spot weight plans. See SPEC.md for the clock."""

    drawdown_tiers: tuple[tuple[float, float], ...] = ()
    drawdown_recover: float | None = None
    de_risk_on_trigger: bool = True
    portfolio_stop: float | None = None
    portfolio_cooldown: int = 0
    vol_target: float | None = None
    vol_window: int = 20
    vol_ewma_halflife: float | None = None
    vol_periods_per_year: float = 252.0
    vol_min_scale: float = 0.0
    vol_max_scale: float = 1.0
    vol_rebalance_only: bool = True

    def __post_init__(self):
        def number(name, x):
            if isinstance(x, bool) or not isinstance(
                x, (float, int, np.integer, np.floating)
            ):
                raise ValueError(f"{name}: expected a finite number")
            try:
                value = float(x)
            except OverflowError as e:
                raise ValueError(f"{name}: expected a finite number") from e
            if not np.isfinite(value):
                raise ValueError(f"{name}: expected a finite number")
            return value

        try:
            tiers = tuple(
                (number("threshold", t), number("scale", k))
                for t, k in self.drawdown_tiers
            )
        except (TypeError, ValueError) as e:
            raise ValueError(
                "drawdown_tiers: expected finite (threshold, scale) pairs"
            ) from e
        previous, scale = 0.0, 1.0
        for t, k in tiers:
            if not previous < t < 1 or not 0 <= k <= scale:
                raise ValueError(
                    "drawdown_tiers: thresholds must increase in (0, 1) and scales must not increase in [0, 1]"
                )
            previous, scale = t, k
        object.__setattr__(self, "drawdown_tiers", tiers)
        for key in ("de_risk_on_trigger", "vol_rebalance_only"):
            if not isinstance(getattr(self, key), bool):
                raise ValueError(f"{key}: expected bool")
        for key, minimum in (("portfolio_cooldown", -1), ("vol_window", 2)):
            x = getattr(self, key)
            if (
                isinstance(x, bool)
                or not isinstance(x, (int, np.integer))
                or not minimum <= int(x) < 2**63
            ):
                raise ValueError(f"{key}: expected an integer >= {minimum}")
            object.__setattr__(self, key, int(x))
        for key in (
            "drawdown_recover",
            "portfolio_stop",
            "vol_target",
            "vol_ewma_halflife",
            "vol_periods_per_year",
            "vol_min_scale",
            "vol_max_scale",
        ):
            x = getattr(self, key)
            if x is not None or key in (
                "vol_periods_per_year",
                "vol_min_scale",
                "vol_max_scale",
            ):
                object.__setattr__(self, key, number(key, x))
        if self.drawdown_recover is not None and (
            not tiers or not 0 <= self.drawdown_recover < tiers[0][0]
        ):
            raise ValueError(
                "drawdown_recover: requires tiers and 0 <= recovery < first threshold"
            )
        if self.portfolio_stop is None and self.portfolio_cooldown:
            raise ValueError("portfolio_cooldown requires portfolio_stop")
        if self.portfolio_stop is not None and not 0 < self.portfolio_stop < 1:
            raise ValueError("portfolio_stop: expected (0, 1)")
        for key in ("vol_target", "vol_ewma_halflife", "vol_periods_per_year"):
            x = getattr(self, key)
            if x is not None and x <= 0:
                raise ValueError(f"{key}: expected a positive number")
        if not 0 <= self.vol_min_scale <= self.vol_max_scale:
            raise ValueError("expected 0 <= vol_min_scale <= vol_max_scale")


@dataclass(frozen=True)
class Config:
    """Account settings and recording options.

    By default, positions follow trade recording. Set record_positions to True
    for a dense holdings matrix, False to omit it, or "sparse" for CSR rows.
    """

    initial_cash: float = 1e7
    min_qty: ArrayLike = 100.0
    qty_step: ArrayLike = 100.0
    max_participation: float = 0.0
    carry_blocked: bool = True
    delist_recovery: float = 1.0
    cash_buffer: float = 0.0
    record_trades: bool = False
    trade_band: float = 0.0
    dividend_tax_rate: ArrayLike = 0.0
    cash_flow: ArrayLike = 0.0
    cash_rate: ArrayLike = 0.0
    margin: MarginModel = field(default_factory=MarginModel)
    rules: Rules | None = None
    reinvest_dividends: bool = False
    record_positions: bool | Literal["sparse"] | None = None
    portfolio_rules: PortfolioRules | None = None

    def __post_init__(self):
        mode = self.record_positions
        if (
            mode is not None
            and not isinstance(mode, bool)
            and not (isinstance(mode, str) and mode == "sparse")
        ):
            raise ValueError("record_positions: expected None, bool, or 'sparse'")
        if self.portfolio_rules is not None and not isinstance(
            self.portfolio_rules, PortfolioRules
        ):
            raise ValueError("portfolio_rules: expected PortfolioRules or None")

    @property
    def records_positions(self) -> bool:
        return (
            self.record_trades
            if self.record_positions is None
            else bool(self.record_positions)
        )


class TradeReason(IntEnum):
    """Why a fill happened: target rows (including carried and forced fills) or a rule."""

    REBALANCE = 0
    STOP_LOSS = 1
    TAKE_PROFIT = 2
    TRAILING_STOP = 3
    MAX_HOLD = 4
    LIMIT = 5
    PORTFOLIO_DRAWDOWN = 6
    PORTFOLIO_STOP = 7


@dataclass(frozen=True, slots=True)
class Trade:
    day: int
    col: int
    qty: float
    price: float
    commission: float
    tax: float
    other_fee: float
    slippage_cost: float
    impact_cost: float = 0.0
    reason: TradeReason = TradeReason.REBALANCE


_TRADE_COLUMNS = tuple(f.name for f in fields(Trade))
_TRADE_DTYPES = (np.int64, np.int64, *(np.float64,) * 7, np.uint8)


class TradesTable(Sequence[Trade]):
    """Read-only fill columns. Indexing boxes one fill and slicing borrows columns."""

    __slots__ = _TRADE_COLUMNS
    day: IntArray
    col: IntArray
    qty: FloatArray
    price: FloatArray
    commission: FloatArray
    tax: FloatArray
    other_fee: FloatArray
    slippage_cost: FloatArray
    impact_cost: FloatArray
    reason: NDArray[np.uint8]

    def __init__(
        self,
        day,
        col,
        qty,
        price,
        commission,
        tax,
        other_fee,
        slippage_cost,
        impact_cost,
        reason,
    ):
        columns = (
            day,
            col,
            qty,
            price,
            commission,
            tax,
            other_fee,
            slippage_cost,
            impact_cost,
            reason,
        )
        for name, value, dtype in zip(
            _TRADE_COLUMNS, columns, _TRADE_DTYPES, strict=True
        ):
            a = np.asarray(value, dtype=dtype).view()
            if a.ndim != 1 or len(a) != len(day):
                raise ValueError(f"{name}: expected 1-D trade columns of equal length")
            a.flags.writeable = False
            setattr(self, name, a)

    def __len__(self) -> int:
        return len(self.day)

    def __bool__(self) -> bool:
        return bool(len(self))

    @overload
    def __getitem__(self, key: int) -> Trade: ...
    @overload
    def __getitem__(self, key: slice) -> TradesTable: ...
    def __getitem__(self, key):
        if isinstance(key, slice):
            return TradesTable(*(getattr(self, name)[key] for name in _TRADE_COLUMNS))
        i = index(key)
        return Trade(
            int(self.day[i]),
            int(self.col[i]),
            float(self.qty[i]),
            float(self.price[i]),
            float(self.commission[i]),
            float(self.tax[i]),
            float(self.other_fee[i]),
            float(self.slippage_cost[i]),
            float(self.impact_cost[i]),
            TradeReason(int(self.reason[i])),
        )

    def __iter__(self) -> Iterator[Trade]:
        return (self[i] for i in range(len(self)))

    def to_list(self) -> list[Trade]:
        return list(self)

    def to_dict(self) -> dict[str, np.ndarray]:
        return {name: getattr(self, name) for name in _TRADE_COLUMNS}

    @classmethod
    def empty(cls) -> TradesTable:
        return cls(*(np.empty(0, dtype) for dtype in _TRADE_DTYPES))

    @classmethod
    def from_trades(cls, trades: Sequence[Trade]) -> TradesTable:
        if isinstance(trades, cls):
            return trades
        return cls(
            *(
                np.fromiter(
                    (getattr(t, name) for t in trades), dtype=dtype, count=len(trades)
                )
                for name, dtype in zip(_TRADE_COLUMNS, _TRADE_DTYPES, strict=True)
            )
        )

    def __eq__(self, other):
        if isinstance(other, TradesTable):
            return all(
                np.array_equal(getattr(self, k), getattr(other, k))
                for k in _TRADE_COLUMNS
            )
        if isinstance(other, (list, tuple)):
            return len(self) == len(other) and all(
                a == b for a, b in zip(self, other, strict=True)
            )
        return NotImplemented

    def __repr__(self) -> str:
        return f"TradesTable({len(self)} fills)"


@dataclass(frozen=True, slots=True, eq=False)
class SparsePositions:
    """Closing holdings in CSR format, with sorted nonzero columns in each row."""

    shape: tuple[int, int]
    indptr: IntArray
    cols: IntArray
    shares: FloatArray

    def __post_init__(self):
        t, n = map(index, self.shape)
        object.__setattr__(self, "shape", (t, n))
        for key, dtype in (
            ("indptr", np.int64),
            ("cols", np.int64),
            ("shares", np.float64),
        ):
            a = array(getattr(self, key), key, dtype, 1)
            object.__setattr__(self, key, np.asarray(memoryview(a).toreadonly()))
        ptr = self.indptr
        if (
            min(t, n) < 0
            or ptr.size != t + 1
            or ptr[0] != 0
            or ptr[-1] != self.nnz
            or self.cols.size != self.nnz
            or np.any(ptr[1:] < ptr[:-1])
            or np.any(self.cols < 0)
            or np.any(self.cols >= n)
            or np.any(self.shares == 0)
        ):
            raise ValueError("invalid sparse positions")
        if self.nnz:
            unordered = self.cols[1:] <= self.cols[:-1]
            # A column can repeat or decrease at a boundary between days.
            starts = ptr[1:-1]
            unordered[starts[(starts > 0) & (starts < self.nnz)] - 1] = False
            if unordered.any():
                raise ValueError(
                    "sparse position columns must increase within each row"
                )

    @property
    def nnz(self) -> int:
        return self.shares.size

    def row(self, day: int) -> tuple[IntArray, FloatArray]:
        """Borrow the column indices and signed quantities at one close."""
        day = index(day)
        if day < 0:
            day += self.shape[0]
        if not 0 <= day < self.shape[0]:
            raise IndexError("position day out of range")
        span = slice(self.indptr[day], self.indptr[day + 1])
        return self.cols[span], self.shares[span]

    def todense(self) -> FloatArray:
        """Materialize the T by N holdings matrix."""
        dense = np.zeros(self.shape, dtype=np.float64)
        rows = np.repeat(np.arange(self.shape[0]), np.diff(self.indptr))
        dense[rows, self.cols] = self.shares
        return dense

    def row_counts(self) -> IntArray:
        """Count strictly positive holdings on each day."""
        nonempty = self.indptr[1:] != self.indptr[:-1]
        counts = np.zeros(self.shape[0], dtype=np.int64)
        counts[nonempty] = np.add.reduceat(
            self.shares > 0, self.indptr[:-1][nonempty], dtype=np.int64
        )
        return counts

    def active_columns(self) -> IntArray:
        """Return the sorted columns held long or short at any close."""
        return np.unique(self.cols)


@dataclass(frozen=True, slots=True)
class DelistEvent:
    day: int
    col: int
    qty: float
    price: float
    proceeds: float


@dataclass(frozen=True, slots=True)
class LiquidationEvent:
    day: int
    col: int
    qty: float


@dataclass(frozen=True, slots=True)
class ExpiryEvent:
    day: int
    col: int
    qty: float
    settlement: float
    fee: float


METRICS = (
    "nav",
    "cash",
    "turnover",
    "commission",
    "tax",
    "other_fee",
    "slippage_cost",
    "n_blocked_buy",
    "n_blocked_sell",
    "impact_cost",
    "dividend_gross",
    "dividend_tax",
    "cash_flow",
    "withdrawal_shortfall",
    "cash_interest",
    "returns",
    "unit_nav",
    "long_value",
    "short_value",
    "borrow_cost",
    "financing_interest",
    "margin_usage",
    "margin_call",
    "equity",
    "n_reduction_clipped",
    "n_invalid_quote",
    "futures_pnl",
    "futures_margin",
    "delivery_fee",
    "n_expired_target",
)
CRYPTO_METRICS = (
    "funding",
    "clearance_fee",
    "bankruptcy_deficit",
)
# Immutable scalar buffers are shared by every omitted plane, including across batches.
_ZERO_F64 = np.frombuffer(bytes(8), dtype=np.float64).reshape(())
_ZERO_I64 = np.frombuffer(bytes(8), dtype=np.int64).reshape(())
_ZERO_BOOL = np.frombuffer(bytes(1), dtype=np.bool_).reshape(())


# The NAV array anchors the batch shape in a compact archive.
_DAILY_ZEROS = {
    key: _ZERO_BOOL
    if key == "margin_call"
    else _ZERO_I64
    if key.startswith("n_")
    else _ZERO_F64
    for key in (*METRICS, *CRYPTO_METRICS)
    if key != "nav"
}


# The original counters stay separate so the unchanged long-only generator
# continues to assert that every original branch was actually exercised.
COUNTERS = (
    "trades",
    "blocked_buy",
    "blocked_sell",
    "cash_scaled",
    "min_commission",
    "delist",
    "dividend",
    "split",
    "carry_trade",
)
EXTRA_COUNTERS = (
    "shares_target",
    "trade_band",
    "dividend_tax",
    "cash_flow",
    "withdrawal_shortfall",
    "cash_interest",
    "impact",
    "per_share_fee",
    "commission_cap",
    "open_short",
    "cover_short",
    "margin_scaled",
    "borrow_cost",
    "short_dividend",
    "margin_call",
    "liquidation",
    "bankruptcy",
    "financing_interest",
    "reduction_clipped",
    "invalid_quote",
    "genuine_bankruptcy",
    "reversal",
    "futures_open",
    "futures_close",
    "futures_margin_scaled",
    "futures_margin_call",
    "futures_liquidation",
    "futures_expiry",
    "expired_target",
    "futures_rounded_to_zero",
)
CRYPTO_COUNTERS = (
    "funding_paid",
    "funding_received",
    "liquidation_open",
    "liquidation_post_trade",
    "liquidation_intraday",
    "liquidation_close",
    "liquidation_single",
    "liquidation_multi",
    "liquidation_mixed",
    "liquidation_lambda_one",
    "liquidation_nondecreasing",
    "clearance_capped",
    "bankruptcy_deficit",
    "tier_cap_exceeded",
    "futures_rule_scaled",
    "futures_min_notional",
    "futures_reduce_exempt",
    "futures_full_close",
    "futures_reopen",
)
# Present in `Result.diagnostics` only when `Config.rules` is set.
PORTFOLIO_COUNTERS = (
    "portfolio_dd_triggers",
    "portfolio_stop_triggers",
    "portfolio_vol_scales",
)
RULE_COUNTERS = (
    "stop_loss",
    "take_profit",
    "trailing_stop",
    "max_hold",
    "rule_deferred",
    "reentry_blocked",
    "limit_filled",
    "limit_unfilled",
    "limit_blocked",
)


@dataclass
class Result:
    nav: FloatArray
    cash: FloatArray
    turnover: FloatArray
    commission: FloatArray
    tax: FloatArray
    other_fee: FloatArray
    slippage_cost: FloatArray
    n_blocked_buy: IntArray
    n_blocked_sell: IntArray
    delist_events: list[DelistEvent] | list[list[DelistEvent]]
    trades: TradesTable | list[TradesTable] | None = None
    positions: FloatArray | SparsePositions | list[SparsePositions] | None = None
    diagnostics: dict[str, int | IntArray] = field(default_factory=dict)
    impact_cost: FloatArray | None = None
    dividend_gross: FloatArray | None = None
    dividend_tax: FloatArray | None = None
    cash_flow: FloatArray | None = None
    withdrawal_shortfall: FloatArray | None = None
    cash_interest: FloatArray | None = None
    returns: FloatArray | None = None
    unit_nav: FloatArray | None = None
    long_value: FloatArray | None = None
    short_value: FloatArray | None = None
    borrow_cost: FloatArray | None = None
    financing_interest: FloatArray | None = None
    margin_usage: FloatArray | None = None
    margin_call: BoolArray | None = None
    equity: FloatArray | None = None
    n_reduction_clipped: IntArray | None = None
    n_invalid_quote: IntArray | None = None
    futures_pnl: FloatArray | None = None
    futures_margin: FloatArray | None = None
    delivery_fee: FloatArray | None = None
    n_expired_target: IntArray | None = None
    funding: FloatArray | None = None
    clearance_fee: FloatArray | None = None
    bankruptcy_deficit: FloatArray | None = None
    wallet_balance: FloatArray | None = None
    unrealized: FloatArray | None = None
    contribution: FloatArray | None = None
    liquidation_events: list = field(default_factory=list)
    bankruptcy_events: list = field(default_factory=list)
    expiry_events: list[ExpiryEvent] | list[list[ExpiryEvent]] = field(
        default_factory=list
    )
    coverage: dict = field(default_factory=dict)
    # True when the market and every plan of this run passed content checks.
    inputs_validated: bool = True
    initial_cash: float | None = None

    def __getitem__(self, strategy: int) -> Result:
        """Select a strategy from a batch, borrowing its array rows."""
        if self.nav.ndim != 2:
            raise TypeError("strategy indexing requires a batch Result")
        i = index(strategy)
        values = {}
        for f in fields(self):
            value = getattr(self, f.name)
            if isinstance(value, dict):
                value = {k: int(v[i]) for k, v in value.items()}
            elif isinstance(value, (np.ndarray, list)):
                value = value[i]
            values[f.name] = value
        return Result(**values)

    def to_npz(self, path, *, compact: bool = False) -> None:
        """Save a pickle-free archive. Compact batches may require a v4 reader."""
        import json
        from dataclasses import asdict

        arrays = {k: v for k, v in vars(self).items() if isinstance(v, np.ndarray)}

        def encode(value):
            if hasattr(value, "__dataclass_fields__"):
                return asdict(value)
            if isinstance(value, np.ndarray):
                return value.tolist()
            if isinstance(value, np.generic):
                return value.item()
            raise TypeError(type(value).__name__)

        meta = {k: v for k, v in vars(self).items() if k not in arrays}
        sparse = isinstance(self.positions, (SparsePositions, list))
        version = 3 if sparse else 2
        if compact and self.nav.ndim == 2:
            # Only omit the engine's immutable scalar broadcasts. Independent
            # arrays, including negative zeros, must retain their exact bits.
            omitted = [
                key
                for key, zero in _DAILY_ZEROS.items()
                if (v := arrays.get(key)) is not None
                and v.shape == self.nav.shape
                and v.dtype == zero.dtype
                and v.strides == (0, 0)
                and not v.flags.writeable
                and np.shares_memory(v, zero)
            ]
            if omitted:
                version = 4
                meta["zero_daily"] = omitted
                meta["sparse_positions"] = sparse
                for key in omitted:
                    del arrays[key]
        if sparse:
            positions = meta.pop("positions")
            rows = positions if isinstance(positions, list) else [positions]
            for i, row in enumerate(rows):
                for key in ("indptr", "cols", "shares"):
                    arrays[f"positions__{i}__{key}"] = getattr(row, key)
        trades = meta.pop("trades", None)
        if trades is not None:
            if self.nav.ndim == 1:
                columns = TradesTable.from_trades(trades).to_dict()
            else:
                tables = [TradesTable.from_trades(row) for row in trades]
                arrays["trades__indptr"] = np.cumsum(
                    [0, *map(len, tables)], dtype=np.int64
                )
                columns = {
                    k: np.concatenate([getattr(table, k) for table in tables])
                    if tables
                    else np.empty(0, dtype)
                    for k, dtype in zip(_TRADE_COLUMNS, _TRADE_DTYPES, strict=True)
                }
            arrays.update({f"trades__{k}": v for k, v in columns.items()})
        arrays["metadata"] = np.array(json.dumps(meta, default=encode))
        arrays["format_version"] = np.array(version)
        if hasattr(path, "write"):
            np.savez_compressed(path, **arrays)
            return

        # Never truncate a previous result if compression or publication fails.
        import os
        from pathlib import Path
        from tempfile import NamedTemporaryFile
        from zipfile import ZIP_DEFLATED, ZipFile

        name = os.fsdecode(path)
        target = Path(name if name.endswith(".npz") else name + ".npz")
        if target.is_symlink():
            target = target.resolve()
        stream = NamedTemporaryFile(dir=target.parent, delete=False)
        temporary = Path(stream.name)
        try:
            # NumPy 2.1 does not close its ZipFile on a failed member write.
            # Own both lifetimes, closing the archive before the temporary file.
            with stream, ZipFile(stream, "w", compression=ZIP_DEFLATED) as archive:
                for key, value in arrays.items():
                    with archive.open(f"{key}.npy", "w", force_zip64=True) as member:
                        np.lib.format.write_array(member, value, allow_pickle=False)
            if target.exists():
                temporary.chmod(target.stat().st_mode & 0o777)
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)

    @classmethod
    def from_npz(cls, path) -> Result:
        """Load a versioned archive with pickle explicitly disabled."""
        import json

        with np.load(path, allow_pickle=False) as archive:
            version = archive["format_version"].item()
            if version not in (1, 2, 3, 4):
                raise ValueError("unsupported Result archive version")
            values = json.loads(archive["metadata"].item())
            values.update(
                {
                    k: archive[k]
                    for k in archive.files
                    if k not in ("metadata", "format_version")
                    and not k.startswith(("trades__", "positions__"))
                }
            )
            sparse = version == 3
            if version == 4:
                nav = values.get("nav")
                omitted = values.pop("zero_daily", None)
                sparse = values.pop("sparse_positions", None)
                if (
                    not isinstance(nav, np.ndarray)
                    or nav.ndim != 2
                    or not isinstance(sparse, bool)
                    or sparse != ("positions" not in values)
                    or not isinstance(omitted, list)
                    or not omitted
                    or any(
                        not isinstance(k, str) or k not in _DAILY_ZEROS or k in values
                        for k in omitted
                    )
                    or len(set(omitted)) != len(omitted)
                ):
                    raise ValueError("zero_daily: invalid compact batch metadata")
                for key in omitted:
                    values[key] = np.broadcast_to(_DAILY_ZEROS[key], nav.shape)
            if sparse:
                nav = values["nav"]
                shape = (nav.shape[-1], values["contribution"].shape[-1])
                positions = [
                    SparsePositions(
                        shape,
                        *(
                            archive[f"positions__{i}__{key}"]
                            for key in ("indptr", "cols", "shares")
                        ),
                    )
                    for i in range(1 if nav.ndim == 1 else len(nav))
                ]
                values["positions"] = positions[0] if nav.ndim == 1 else positions
            if version >= 2 and "trades__day" in archive:
                table = TradesTable(*(archive[f"trades__{k}"] for k in _TRADE_COLUMNS))
                if "trades__indptr" in archive:
                    ptr = archive["trades__indptr"]
                    if (
                        ptr.shape != (len(values["nav"]) + 1,)
                        or ptr.dtype != np.int64
                        or ptr[0] != 0
                        or ptr[-1] != len(table)
                        or (ptr[1:] < ptr[:-1]).any()
                    ):
                        raise ValueError("trades: invalid batch offsets")
                    values["trades"] = [
                        table[a:b] for a, b in zip(ptr[:-1], ptr[1:], strict=True)
                    ]
                else:
                    values["trades"] = table

        if version == 1 and values.get("trades") is not None:

            def legacy_table(rows):
                return TradesTable.from_trades([Trade(**row) for row in rows])

            rows = values["trades"]
            values["trades"] = (
                legacy_table(rows)
                if values["nav"].ndim == 1
                else [legacy_table(x) for x in rows]
            )

        def restore(items, kind):
            return [
                restore(x, kind) if isinstance(x, list) else kind(**x) for x in items
            ]

        for key, kind in (
            ("delist_events", DelistEvent),
            ("liquidation_events", LiquidationEvent),
            ("expiry_events", ExpiryEvent),
        ):
            if key in values and values[key] is not None:
                values[key] = restore(values[key], kind)
        # Version-1 archives created before futures support have no future fields.
        for key in (
            "futures_pnl",
            "futures_margin",
            "delivery_fee",
        ):
            if key not in values:
                values[key] = np.zeros_like(values["nav"])
        # Missing opt-in fields mean disabled, not an enabled all-zero panel.
        for key in CRYPTO_METRICS:
            values.setdefault(key, None)
        if "n_expired_target" not in values:
            values["n_expired_target"] = np.zeros_like(values["n_blocked_buy"])
        for key in ("diagnostics", "coverage"):
            values[key] = {
                k: np.asarray(v, dtype=np.int64) if isinstance(v, list) else v
                for k, v in values[key].items()
            }
        return cls(**values)

    def to_frame(self, index=None):
        """Return daily fields as a pandas DataFrame (optional dependency)."""
        import pandas as pd

        if self.nav.ndim != 1:
            raise ValueError("to_frame requires a single-strategy Result")
        names = (
            *METRICS,
            *(
                k
                for k in (*CRYPTO_METRICS, "wallet_balance", "unrealized")
                if vars(self).get(k) is not None
            ),
        )
        return pd.DataFrame({k: getattr(self, k) for k in names}, index=index)


@dataclass(frozen=True)
class SummaryBatchResult:
    """Per-strategy scalar summaries returned by `run_batch_summary`."""

    final_nav: FloatArray
    final_unit_nav: FloatArray
    final_equity: FloatArray
    final_cash: FloatArray
    max_drawdown: FloatArray
    return_mean: FloatArray
    return_std: FloatArray
    total_turnover: FloatArray
    total_commission: FloatArray
    total_tax: FloatArray
    total_other_fee: FloatArray
    total_slippage: FloatArray
    total_impact: FloatArray
    total_funding: FloatArray | None = None
    total_clearance_fee: FloatArray | None = None
    total_bankruptcy_deficit: FloatArray | None = None
    diagnostics: dict[str, IntArray] = field(default_factory=dict)
    coverage: dict[str, IntArray] = field(default_factory=dict)
    inputs_validated: bool = True


class _MissingWallet:
    """Old snapshots retain all old fields but cannot reconstruct entry P&L."""

    _unavailable_fields = frozenset(
        (
            "wallet_balance",
            "unrealized",
            "transferable",
            "entry_price",
            "notional",
            "initial_margin",
        )
    )

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if hasattr(cls, "__dataclass_fields__"):
            # Own metadata only: never mutate the regular State/Result schema.
            cls.__dataclass_fields__ = {
                name: value
                for name, value in cls.__dataclass_fields__.items()
                if name not in cls._unavailable_fields
            }

    @recursive_repr()
    def __repr__(self):
        if not hasattr(type(self), "__dataclass_fields__"):
            return super().__repr__()
        values = ", ".join(
            f"{f.name}={getattr(self, f.name)!r}" for f in fields(self) if f.repr
        )
        return f"{type(self).__qualname__}({values})"

    def __getattribute__(self, name):
        if name in type(self)._unavailable_fields:
            raise ValueError("wallet ledger unavailable after legacy snapshot restore")
        return super().__getattribute__(name)


class _LegacyWalletResult(_MissingWallet, Result):
    pass
