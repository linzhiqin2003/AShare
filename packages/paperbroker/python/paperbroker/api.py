"""Typed public API. Monetary integers use 1/10,000 currency units; time is epoch ms."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field, replace
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from numpy.typing import NDArray

from ._core import BrokerCore

if TYPE_CHECKING:
    from .journal import QuoteStore

SCALE = 10_000
COLUMNS = (
    "symbol",
    "time",
    "last",
    "open",
    "high",
    "low",
    "previous",
    "volume",
    "amount",
    "ask",
    "ask_size",
    "bid",
    "bid_size",
    "upper",
    "lower",
    "halted",
    "auction_volume",
    "auction_kind",
)
QuoteArray = NDArray[np.int64]
Side = Literal["buy", "sell"]
Phase = Literal[
    "preopen", "open_auction", "continuous", "break", "close_auction", "closed"
]
Event = dict[str, Any]


def money(value: float | str | Decimal) -> int:
    """Convert currency to fixed point, with decimal half-up rounding."""
    return int(
        (Decimal(str(value)) * SCALE).quantize(Decimal(1), rounding=ROUND_HALF_UP)
    )


@dataclass(frozen=True)
class Costs:
    commission_ppm: int = 250
    minimum: int = 50_000
    sell_tax_ppm: int = 500
    buy_tax_ppm: int = 0
    fee_rate_buy_ppm: int = 0
    fee_rate_sell_ppm: int = 0
    commission_max_ppm: int | None = None


@dataclass(frozen=True)
class Lots:
    step: int = 100
    minimum: int = 0


@dataclass(frozen=True)
class Instrument:
    """Versioned per-security rule profile; amounts are fixed-point integers."""

    tick: int = 100
    t_plus_one: bool = True
    costs: Costs = field(default_factory=Costs)
    lots: Lots = field(default_factory=Lots)
    profile_id: str = "cash-equity-v1"
    cost_model: str = "simple-v1"
    lot_model: str = "minimum-step-v1"


@dataclass(frozen=True)
class MarketConfig:
    tick: int = 100
    participation_ppm: int = 100_000
    t_plus_one: bool = True
    enforce_bands: bool = True
    slippage_ticks: int = 0
    slippage_ppm: int = 0
    costs: Costs = field(default_factory=Costs)
    lots: Lots = field(default_factory=Lots)
    margin_model: str = "cash"
    utc_offset_seconds: int = 28_800
    instruments: dict[str, Instrument] = field(default_factory=dict)

    dividend_tax_ppm: int = 0

    @classmethod
    def ashare(cls, **kwargs: Any) -> MarketConfig:
        """A-share cash profile with deliberately simple provisional costs/lots."""
        return cls(**kwargs)


def native_costs(costs: Costs) -> dict:
    """Preserve the original version-3 representation of default terms."""
    terms = asdict(costs)
    for key in ("buy_tax_ppm", "fee_rate_buy_ppm", "fee_rate_sell_ppm"):
        if type(terms[key]) is int and terms[key] == 0:
            del terms[key]
    if terms["commission_max_ppm"] is None:
        del terms["commission_max_ppm"]
    return terms


def native_profile(config: MarketConfig, symbol: str) -> dict:
    profile = config.instruments.get(symbol) or Instrument(
        tick=config.tick,
        t_plus_one=config.t_plus_one,
        costs=config.costs,
        lots=config.lots,
    )
    return asdict(profile) | dict(name=symbol, costs=native_costs(profile.costs))


def _profiles(config: MarketConfig, symbols: Iterable[str]) -> Iterator[dict]:
    # One template per expansion. Each output still owns both nested mappings.
    default = None
    for symbol in symbols:
        if symbol in config.instruments:
            yield native_profile(config, symbol)
        elif default is None:
            default = native_profile(config, symbol)
            yield default
        else:
            yield default | dict(
                name=symbol, costs=default["costs"].copy(), lots=default["lots"].copy()
            )


def native_config(
    config: MarketConfig, symbols: list[str], initial_cash: float
) -> dict:
    # Avoid recursively converting the entire overrides table just to discard it.
    base = (
        replace(config, instruments={})
        if type(config) is MarketConfig and config.instruments
        else config
    )
    settings = asdict(base)
    settings["costs"] = native_costs(config.costs)
    settings["symbols"] = len(symbols)
    settings["initial_cash"] = money(initial_cash)
    settings["instruments"] = list(_profiles(config, symbols))
    if type(config.dividend_tax_ppm) is int and config.dividend_tax_ppm == 0:
        del settings["dividend_tax_ppm"]
    return settings


def _journal_config(
    config: MarketConfig, initial_cash: float, path: Path
) -> tuple[dict, list[str]]:
    manifest = json.loads(path.read_bytes())
    if manifest.get("version") != 3:
        raise ValueError(
            "unsupported journal version; use an explicit offline migration"
        )
    original = manifest["config"]

    def stable(c: dict) -> dict:
        return {k: v for k, v in c.items() if k not in ("symbols", "instruments")}

    # Recheck every original profile, including retired symbols. Requested additions
    # receive their own profiles only after recovery, when they can be journaled.
    if stable(original) != stable(native_config(config, [], initial_cash)):
        raise ValueError("journal configuration mismatch")
    profiles = original["instruments"]
    expected = _profiles(config, (p["name"] for p in profiles))
    for profile, current in zip(profiles, expected, strict=True):
        if profile != current:
            raise ValueError("journal instrument profile mismatch")
    return original, list(manifest["symbols"])


class Broker:
    """Own a native engine, optionally with a synchronous write-ahead journal."""

    def __init__(
        self,
        symbols: list[str],
        initial_cash: float = 1_000_000,
        config: MarketConfig | None = None,
        *,
        journal: str | Path | None = None,
        quote_store: QuoteStore | None = None,
        read_only: bool = False,
        snapshot_retention: int = 3,
        quote_retention_days: int = 20,
    ) -> None:
        if not symbols or len(set(symbols)) != len(symbols):
            raise ValueError("symbols must be nonempty and unique")
        if snapshot_retention < 1 or quote_retention_days < 0:
            raise ValueError("invalid retention policy")
        self.snapshot_retention = snapshot_retention
        self.quote_retention_days = quote_retention_days
        requested = list(symbols)
        self.config = config or MarketConfig()
        path = Path(journal) / "manifest.json" if journal is not None else None
        if path is not None and path.exists():
            settings, self.symbols = _journal_config(self.config, initial_cash, path)
        else:
            self.symbols = requested
            settings = native_config(self.config, requested, initial_cash)
        self.symbol_ids = {s: i for i, s in enumerate(self.symbols)}
        self._core = BrokerCore(json.dumps(settings))
        del settings
        self._pending: list[Event] = []
        self.history: list[Event] = []
        self.request_id = 0
        # Pre-rounding share targets at the last execution attempt.
        self.last_target_shares: dict[str, Decimal] = {}
        self.daily_states: dict[str, Event] = {}
        self.journal = None
        if journal is not None:
            from .journal import Journal

            self.journal = Journal(
                Path(journal), self, quote_store, read_only=read_only
            )
            try:
                self._sync_symbols()
                additions = [s for s in requested if s not in self.symbol_ids]
                if additions and not read_only:
                    self.append_symbols(additions)
            except BaseException as error:
                # A failed constructor cannot hand the caller a context manager.
                # Release the writer lock even if the traceback stays alive.
                try:
                    self.journal.close()
                except OSError as close_error:
                    error.add_note(f"Journal close also failed: {close_error}")
                raise

    def _sync_symbols(self) -> None:
        self.symbols = self._core._symbol_names()
        self.symbol_ids = {s: i for i, s in enumerate(self.symbols)}

    def append_symbols(self, symbols: list[str], time: int | None = None) -> Event:
        """Append stable IDs through the WAL; retired names are never renumbered."""
        return self.apply(
            dict(
                type="append",
                time=time if time is not None else self._core._clock(),
                instruments=list(_profiles(self.config, symbols)),
            )
        )

    def _capture(self, *, replaying: bool = False) -> list[Event]:
        events = json.loads(self._core.events())
        if events:
            day = events[-1]["day"]
            # A replay has no consumers until recovery finishes. The core tags
            # every event in a batch with one day, so only rescan on rollover.
            if not replaying or not self.history or self.history[-1]["day"] != day:
                self.history = [e for e in self.history if e["day"] == day]
                self.daily_states = {
                    k: v for k, v in self.daily_states.items() if int(k) == day
                }
            if not replaying:
                self._pending = [e for e in self._pending if e["day"] == day]
                self._pending.extend(events)
        self.history.extend(events)
        if any(e["type"] == "settled" for e in events):
            summary = self.summary()
            self.daily_states = {str(summary["day"]): summary}
            if self.journal is not None and not self.journal.read_only:
                self.journal.archive(summary)
        return events

    def report_inputs(self) -> tuple[Event, list[str], list[int], list[Event]]:
        """Return detached account, names, marks and orders from the same ledger state."""
        account, names, marks, orders = json.loads(self._core.report_inputs())
        return account, names, marks, orders

    def summary(self) -> Event:
        """Compact report data, with positions identified explicitly by symbol ID."""
        account, _, marks, orders = self.report_inputs()
        account["positions"] = [
            p
            | dict(
                symbol=self.symbols[i],
                symbol_id=i,
                mark=marks[i],
                market_value=p["total"] * marks[i],
                cost_price=p["cost"] / p["total"] if p["total"] else 0,
            )
            for i, p in enumerate(account["positions"])
            if p["total"] or p["frozen"] or p["cost"]
        ]
        return dict(
            version=3,
            day=account["day"],
            money_scale=SCALE,
            account=account,
            fills=[e for e in self.history if e["type"] == "fill"],
            orders=orders,
            events=list(self.history),
        )

    def apply(self, event: Event) -> Event:
        """Apply an event using fixed-point amounts and integer symbol IDs."""
        encoded = json.dumps(
            event, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        if self.journal is not None:
            self.journal.apply(encoded)
        else:
            self._core.apply(encoded)
        try:
            self.request_id += 1
            events = self._capture()
            if event["type"] == "append":
                self._sync_symbols()
        except BaseException:
            # The input is committed, but the snapshot metadata may be stale.
            if self.journal is not None:
                self.journal.broken = True
            raise
        return {
            "request_id": self.request_id,
            "accepted": not any(e["type"] == "rejected" for e in events),
            "order_id": next(
                (e["id"] for e in events if e["type"] == "accepted"), None
            ),
            "events": events,
        }

    def feed(self, quotes: QuoteArray, *, received_at: int | None = None) -> None:
        """Borrow a C-contiguous int64 N×18 array without copying it to Rust."""
        if (
            quotes.dtype != np.int64
            or quotes.ndim != 2
            or quotes.shape[1] != len(COLUMNS)
            or not quotes.flags.c_contiguous
        ):
            raise ValueError("quotes must be C-contiguous int64 N x 18")
        if self.journal is not None:
            self.journal.feed(quotes, received_at)
            try:
                self._capture()
            except BaseException:
                self.journal.broken = True
                raise
        else:
            self._core.feed(quotes, received_at)
            self._capture()

    def session(self, time: int, day: int, phase: Phase) -> Event:
        return self.apply({"type": "session", "time": time, "day": day, "phase": phase})

    def order(
        self,
        time: int,
        symbol: str | int,
        side: Side,
        qty: int,
        price: float,
        kind: Literal["limit", "market"] = "limit",
    ) -> Event:
        """Submit a DAY order. Market orders require an explicit protection price."""
        return self.apply(
            {
                "type": "order",
                "time": time,
                "symbol": self.symbol_ids.get(symbol, len(self.symbols))
                if isinstance(symbol, str)
                else symbol,
                "side": side,
                "kind": kind,
                "qty": qty,
                "price": money(price),
            }
        )

    def cancel(self, time: int, order_id: int) -> Event:
        return self.apply({"type": "cancel", "time": time, "id": order_id})

    def transfer(self, time: int, amount: float) -> Event:
        return self.apply({"type": "transfer", "time": time, "amount": money(amount)})

    def settle(
        self,
        time: int,
        day: int,
        actions: list[Event] | None = None,
        interest: float = 0,
    ) -> Event:
        return self.apply(
            {
                "type": "settle",
                "time": time,
                "day": day,
                "actions": actions or [],
                "interest": money(interest),
            }
        )

    def target_weights(
        self, time: int, weights: dict[str, float], *, protection_ticks: int = 2
    ) -> list[Event]:
        """Reconcile targets, retaining compatible resting orders and sharing buying power.

        Call again after fills. Sales release cash on a later quote, so rotating a
        portfolio intentionally takes multiple reconciliation passes.
        """
        if (
            set(weights) - self.symbol_ids.keys()
            or any(not np.isfinite(w) or w < 0 for w in weights.values())
            or sum((Decimal(str(w)) for w in weights.values()), Decimal(0)) > 1
            or protection_ticks < 0
        ):
            raise ValueError("invalid target weights")
        equity, rows, orders = self._core._target_state()
        resting_by_symbol: dict[int, list[tuple[int, int]]] = {}
        for i, order_id, signed in orders:
            resting_by_symbol.setdefault(i, []).append((order_id, signed))
        del orders
        plans = []
        results = []
        self.last_target_shares.clear()
        for row in rows:
            i = row.symbol
            symbol = self.symbols[i]
            shares = Decimal(str(weights.get(symbol, 0))) * equity / row.last
            self.last_target_shares[symbol] = shares
            if row.halted:
                continue
            step = row.step
            minimum = max(step, row.minimum)
            target = int(shares) // step * step
            delta = target - row.total
            resting = resting_by_symbol.get(i, ())
            pending = sum(signed for _, signed in resting)
            if pending and delta * pending > 0 and abs(pending) <= abs(delta) + step:
                delta -= pending
            else:
                for order_id, _ in resting:
                    results.append(self.cancel(time, order_id))
            if not delta:
                continue
            side: Side = "buy" if delta > 0 else "sell"
            tick = row.tick
            touch = row.ask if side == "buy" else row.bid
            protection = (touch if touch > 0 else row.last) + (
                1 if side == "buy" else -1
            ) * protection_ticks * tick
            protection = (
                (protection + tick - 1) // tick if side == "buy" else protection // tick
            ) * tick
            if row.upper > 0:
                protection = min(protection, row.upper)
            if row.lower > 0:
                protection = max(protection, row.lower)
            qty = abs(delta)
            if side == "sell":
                # A cancellation above can have released frozen shares.
                available = self._core._sellable(i)
                qty = min(qty, available)
                if step > 1 and qty % step not in (0, available % step):
                    # Preserve the whole residual lot, or use whole lots only.
                    residual = available % step
                    qty = (
                        ((qty - residual) // step * step + residual)
                        if qty >= residual
                        else qty // step * step
                    )
                if step == 1 and qty < minimum and qty != available:
                    qty = 0
            else:
                qty = qty // step * step
            if qty and (side == "sell" or qty >= minimum):
                plans.append([side, i, qty, protection, step, minimum])
        del rows, resting_by_symbol

        def required(symbol: int, qty: int, price: int) -> int:
            value = qty * price
            return value + self._core.buy_fees(symbol, value)

        buys = [p for p in plans if p[0] == "buy"]
        cash = self._core._cash()
        need = sum(required(p[1], p[2], p[3]) for p in buys)
        if need > cash:
            # Allocate in proportion to all shortfalls, not symbol iteration order.
            for p in buys:
                step = p[4]
                p[2] = p[2] * cash // need // step * step
        for side, i, qty, protection, step, minimum in sorted(
            plans, key=lambda p: p[0] == "buy"
        ):
            if side == "buy":
                cash = self._core._cash()
                if qty and required(i, qty, protection) > cash:
                    # All fixed fees are nondecreasing, including capped minimums.
                    # Search whole lots using the same exact fee calculation.
                    low, high = 0, qty // step
                    while high - low > 1:
                        mid = (low + high) // 2
                        if required(i, mid * step, protection) <= cash:
                            low = mid
                        else:
                            high = mid
                    qty = low * step
                if qty < minimum:
                    continue
            if qty:
                results.append(
                    self.apply(
                        dict(
                            type="order",
                            time=time,
                            symbol=i,
                            side=side,
                            kind="limit",
                            qty=qty,
                            price=protection,
                        )
                    )
                )
        return results

    def account(self) -> Event:
        """Return exact integers; cost is total cost basis, not price per share."""
        return json.loads(self._core.account())

    def events(self, after: int | None = None) -> list[Event]:
        """Drain today's pending events, or read durable events strictly after a cursor.

        Persist the last consumed ``seq`` to deduplicate after a restart. Archived
        days are read on demand when a journal is configured.
        """
        if after is None:
            events, self._pending = self._pending, []
            return events
        if after < 0:
            raise ValueError("event cursor must be nonnegative")
        events = {}
        if self.journal:
            for path in sorted((self.journal.directory / "days").glob("*.json")):
                for e in json.loads(path.read_bytes())["events"]:
                    if e["seq"] > after:
                        events[e["seq"]] = e
        for e in self.history:
            if e["seq"] > after:
                events[e["seq"]] = e
        return [events[key] for key in sorted(events)]

    def session_state(self) -> Event:
        """Return day, time, phase and settled_day as of this call."""
        return json.loads(self._core.session_state())

    def quote_snapshot(self) -> list[list[int] | None]:
        """Copy the latest rows in symbol ID order, with None for missing quotes."""
        return self._core.quote_snapshot()

    def dump(self) -> bytes:
        """Return canonical deterministic state bytes (excluding the output queue)."""
        return self._core.dump().encode()

    def checkpoint(self) -> None:
        if self.journal is None:
            raise ValueError("no journal configured")
        self.journal.checkpoint()

    def close(self) -> None:
        if self.journal is not None:
            self.journal.close()

    def __enter__(self) -> Broker:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
