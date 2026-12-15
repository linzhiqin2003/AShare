"""Event-driven strategies over the sparse native Simulator."""

from __future__ import annotations

import json
import math
import zlib
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
from numpy.typing import ArrayLike

from .models import Config, Costs, Market, Result
from .step import DayRecord, Simulator, _market_digest

Asset = int | str
_FIELDS = frozenset(("close", "open", "high", "low", "volume", "exec_price"))
_MAGIC = b"PBTSTRAT1"
_ARRAY_TYPES = (np.ndarray, np.generic)
_VIEW_BYTES = 4096


@dataclass(frozen=True, slots=True)
class PositionView:
    """One immutable position at the prepared boundary."""

    col: int
    symbol: str | None
    shares: float
    cost: float
    entry_day: int
    last_price: float
    market_value: float
    weight: float
    unrealized_pnl: float
    unrealized_return: float


def _readonly(view):
    return np.asarray(memoryview(view).toreadonly())


def _finite(value, name):
    try:
        x = float(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"{name}: expected a finite number") from exc
    if not math.isfinite(x):
        raise ValueError(f"{name}: expected a finite number")
    return x


class Context:
    """Pre-trade account, causal market slices and orders for one strategy.

    After a step the context moves to the next prepared boundary. The final
    boundary has day == n_days and no current open, date or trading masks.
    """

    def __init__(self, simulator: Simulator, *, dates=None, symbols=None):
        self._sim = simulator
        self._market = simulator._market
        self._initial = simulator._config.initial_cash
        self._kind = "weight" if simulator.kind == "weights" else simulator.kind
        self._shape = self._market.shape
        if dates is not None and len(dates) != self.n_days:
            raise ValueError("dates: expected one date per row")
        self._dates = dates
        self._symbols = None if symbols is None else tuple(symbols)
        self._cols = {}
        if self.symbols is not None:
            if len(self.symbols) != self.n_securities or not all(
                isinstance(s, str) for s in self.symbols
            ):
                raise ValueError("symbols: expected one string per column")
            self._cols = {s: i for i, s in enumerate(self.symbols)}
            if len(self._cols) != self.n_securities:
                raise ValueError("symbols: duplicate symbol")
        self._unit_nav = self._peak_nav = 1.0
        self._accepting = False
        self._refresh()

    def _refresh(self, record=None):
        # Only scalar state and live views. In particular no pending arrays
        # or exchange wallet vectors are copied on this path.
        self._boundary = self._sim._core.scalars()
        if record is not None:
            self._unit_nav = record.unit_nav
            self._peak_nav = max(self.peak_nav, self.unit_nav)
        self._positions = self._held = None
        self._orders = {}
        self._replace = False
        self._flow = None

    @property
    def day(self) -> int:
        return self._boundary[0]

    @property
    def cash(self) -> float:
        return self._boundary[1]

    @property
    def equity(self) -> float:
        return self._boundary[2]

    @property
    def margin_call(self) -> bool:
        return self._boundary[3]

    @property
    def bankrupt(self) -> bool:
        return self._boundary[4]

    @property
    def unit_nav(self) -> float:
        return self._unit_nav

    @property
    def peak_nav(self) -> float:
        return self._peak_nav

    @property
    def n_days(self) -> int:
        return self._shape[0]

    @property
    def n_securities(self) -> int:
        return self._shape[1]

    @property
    def symbols(self) -> tuple[str, ...] | None:
        return self._symbols

    @property
    def date(self):
        if self._dates is not None and self.day < self.n_days:
            return self._dates[self.day]
        return None

    @property
    def nav(self) -> float:
        return self.equity / self._initial if self._initial > 0 else self.unit_nav

    @property
    def drawdown(self) -> float:
        return 1.0 - self.unit_nav / self.peak_nav

    @property
    def held_cols(self) -> np.ndarray:
        if self._held is None:
            self._held = self._sim.held_cols
        return self._held

    def _col(self, asset: Asset) -> int:
        if isinstance(asset, str):
            if asset not in self._cols:
                raise ValueError(
                    f"unknown symbol {asset!r}, supply symbols= when using names"
                )
            return self._cols[asset]
        if (
            isinstance(asset, (int, np.integer))
            and not isinstance(asset, bool)
            and 0 <= asset < self.n_securities
        ):
            return int(asset)
        raise ValueError(
            f"asset: expected column in [0, {self.n_securities}) or known symbol"
        )

    def position(self, asset: Asset) -> PositionView | None:
        """Direct O(1) lookup without materializing other positions."""
        i = self._col(asset)
        shares, last, basis, cost, _, entry = self._sim._views
        q = float(shares[i])
        if q == 0:
            return None
        price, avg, multiplier = float(last[i]), float(cost[i]), 1.0
        f = self._market.futures
        if f is not None and f.is_future[i]:
            price = avg = float(basis[i])
            multiplier = float(f.multiplier[i])
        value = q * price * multiplier
        pnl = q * (price - avg) * multiplier
        return PositionView(
            i,
            None if self.symbols is None else self.symbols[i],
            q,
            avg,
            int(entry[i]),
            price,
            value,
            value / self.equity if self.equity > 0 else 0.0,
            pnl,
            pnl / (abs(q) * avg * multiplier) if avg > 0 else 0.0,
        )

    @property
    def positions(self) -> Mapping[Asset, PositionView]:
        if self._positions is None:
            positions = {}
            for col in self.held_cols:
                p = self.position(col)
                if p is not None:
                    positions[p.col if p.symbol is None else p.symbol] = p
            self._positions = MappingProxyType(positions)
        return self._positions

    def _panel(self, field):
        if field not in _FIELDS:
            raise ValueError(f"unknown history field {field!r}")
        panel = getattr(self._market, field)
        if panel is None:
            raise ValueError(f"Market.{field} is required")
        return panel

    def history(
        self, field: str, window: int, asset: Asset | None = None
    ) -> np.ndarray:
        """Borrow up to window completed rows, always excluding day."""
        if (
            isinstance(window, bool)
            or not isinstance(window, (int, np.integer))
            or window < 0
        ):
            raise ValueError("window: expected a nonnegative integer")
        span = slice(max(0, self.day - int(window)), self.day)
        data = self._panel(field)[span]
        return _readonly(data if asset is None else data[:, self._col(asset)])

    def prev_close(self, asset: Asset | None = None):
        if self.day:
            return self.history("close", 1, asset)[0]
        if asset is None:
            return np.broadcast_to(np.nan, (self.n_securities,))
        self._col(asset)
        return math.nan

    def _today(self, panel, asset):
        if self.day >= self.n_days:
            raise ValueError("simulation finished")
        if asset is None:
            return _readonly(panel[self.day])
        return panel[self.day, self._col(asset)].item()

    def open_price(self, asset: Asset | None = None):
        return self._today(self._panel("open"), asset)

    def can_buy(self, asset: Asset | None = None):
        return self._today(self._market.can_buy, asset)

    def can_sell(self, asset: Asset | None = None):
        return self._today(self._market.can_sell, asset)

    def _require(self, *modes):
        if self._kind not in modes:
            raise ValueError(
                "order requires " + " or ".join(f"kind={m!r}" for m in modes)
            )
        if not self._accepting:
            raise ValueError("submit orders and flows in on_start or on_bar")

    def _set(self, col, value, limit):
        value = _finite(value, "order")
        if limit is not None:
            if self._kind.startswith("delta_"):
                raise ValueError("limit orders require kind='weight' or kind='shares'")
            limit = _finite(limit, "limit")
            if limit <= 0:
                raise ValueError("limit: expected a positive price")
        self._orders[col] = (value, limit)

    def order_target_percent(
        self, asset: Asset, weight: float, *, limit: float | None = None
    ):
        """Set one target. Other holdings retain their last marked weights."""
        self._require("weight")
        self._set(self._col(asset), weight, limit)

    def order_target_weights(
        self,
        weights: Mapping[Asset, float] | tuple[ArrayLike, ArrayLike],
        *,
        clear_others: bool = True,
    ):
        """Replace the whole row, or patch it with clear_others=False."""
        self._require("weight")
        items = (
            weights.items()
            if isinstance(weights, Mapping)
            else zip(*weights, strict=True)
        )
        updates = {}
        for asset, value in items:
            i = self._col(asset)
            if i in updates:
                raise ValueError("duplicate asset in target weights")
            updates[i] = (_finite(value, "weight"), None)
        if clear_others:
            self._orders.clear()
            self._replace = True
        self._orders.update(updates)

    def order_target_shares(
        self, asset: Asset, shares: float, *, limit: float | None = None
    ):
        self._require("shares")
        self._set(self._col(asset), shares, limit)

    def order_shares(
        self, asset: Asset, delta_shares: float, *, limit: float | None = None
    ):
        self._require("shares", "delta_shares")
        i = self._col(asset)
        base = (
            float(self._sim._views[0][i])
            if self._kind == "shares" and not self._replace
            else 0.0
        )
        self._set(
            i,
            self._orders.get(i, (base, None))[0]
            + _finite(delta_shares, "delta_shares"),
            limit,
        )

    def order_value(
        self, asset: Asset, delta_cash: float, *, limit: float | None = None
    ):
        self._require("delta_cash")
        i = self._col(asset)
        self._set(
            i,
            self._orders.get(i, (0.0, None))[0] + _finite(delta_cash, "delta_cash"),
            limit,
        )

    def close_position(self, asset: Asset):
        self._require("weight", "shares", "delta_shares")
        i = self._col(asset)
        value = -float(self._sim._views[0][i]) if self._kind == "delta_shares" else 0.0
        self._set(i, value, None)

    def close_all(self):
        self._require("weight", "shares", "delta_shares")
        self._orders.clear()
        self._replace = True
        if self._kind == "delta_shares":
            for col in self.held_cols:
                self.close_position(col)

    def _transfer(self, amount, sign):
        self._require(self._kind)
        amount = _finite(amount, "amount")
        if amount < 0:
            raise ValueError("amount must be nonnegative")
        self._flow = (self._flow or 0.0) + sign * amount

    def deposit(self, amount: float):
        self._transfer(amount, 1)

    def withdraw(self, amount: float):
        self._transfer(amount, -1)

    def _row(self):
        if not self._orders and not self._replace:
            return None
        if not self._replace and self._kind in ("weight", "shares"):
            for i in self.held_cols:
                if i not in self._orders:
                    value = (
                        self.position(i).weight
                        if self._kind == "weight"
                        else float(self._sim._views[0][i])
                    )
                    self._orders[int(i)] = (value, None)
        cols = np.fromiter(self._orders, dtype=np.int64)
        values = np.fromiter((v for v, _ in self._orders.values()), dtype=float)
        if any(lim is not None for _, lim in self._orders.values()):
            return (
                cols,
                values,
                [
                    lim if lim is not None else np.nan
                    for _, lim in self._orders.values()
                ],
            )
        return cols, values


class Strategy:
    """Override the hooks needed by the strategy. Submit orders before execution."""

    def on_start(self, ctx: Context) -> None:
        """Initialize before the first bar."""

    def on_bar(self, ctx: Context) -> None:
        """Decide orders for ctx.day."""

    def on_after_bar(self, ctx: Context, record: DayRecord) -> None:
        """Inspect record.day at the next prepared boundary."""

    def on_end(self, ctx: Context, result: Result) -> None:
        """Inspect the completed result."""

    def state_dict(self) -> dict:
        """Return snapshot state. Override with load_state_dict for custom objects."""
        return vars(self).copy()

    def load_state_dict(self, state: dict) -> None:
        """Restore state saved by state_dict()."""
        vars(self).clear()
        vars(self).update(state)


def _pack(value):
    # Preserve integer keys and tuple/list distinctions without executable payloads.
    if isinstance(value, dict):
        return ["map", [[_pack(k), _pack(v)] for k, v in value.items()]]
    if isinstance(value, (list, tuple)):
        return [
            "tuple" if isinstance(value, tuple) else "list",
            [_pack(v) for v in value],
        ]
    if isinstance(value, _ARRAY_TYPES) and value.dtype.kind in "biufmMUS":
        # Subclasses may customize tobytes(), e.g. to fill a masked array.
        # A byte view also works for datetimes without a PEP 3118 format.
        plain = type(value) is np.ndarray
        if (
            plain
            and value.nbytes >= _VIEW_BYTES
            and value.ndim
            and value.flags.c_contiguous
        ):
            data = memoryview(value.view("u1")).hex()
        else:
            data = value.tobytes().hex()
        return [
            "array",
            value.dtype.str,
            list(value.shape),
            data,
            not plain and isinstance(value, np.generic),
        ]
    if value is None or type(value) in (str, int, float, bool):
        return value
    raise ValueError(
        "unsupported snapshot state, override state_dict and load_state_dict"
    )


def _unpack(item):
    if not isinstance(item, list):
        return item
    if item[0] == "array":
        _, dtype, shape, data, scalar = item
        # Keep the extra buffer owner out of states with many small arrays.
        if len(data) < 2 * _VIEW_BYTES:
            arr = np.frombuffer(bytes.fromhex(data), dtype=dtype).copy()
        else:
            arr = np.frombuffer(bytearray.fromhex(data), dtype=dtype)
        arr = arr.reshape(shape)
        return arr[()] if scalar else arr
    if item[0] == "map":
        return {_unpack(k): _unpack(v) for k, v in item[1]}
    values = [_unpack(v) for v in item[1]]
    return tuple(values) if item[0] == "tuple" else values


class StrategyRunner:
    """Drive one strategy instance. Snapshots are taken between complete steps."""

    def __init__(
        self,
        market: Market,
        strategy: Strategy,
        costs: Costs | None = None,
        config: Config | None = None,
        *,
        dates=None,
        symbols=None,
        kind="weight",
    ):
        self._bind(
            Simulator(market, costs, config, kind=kind), strategy, dates, symbols
        )

    def _bind(self, sim, strategy, dates, symbols):
        self.simulator = sim
        self.strategy = strategy
        self.ctx = Context(sim, dates=dates, symbols=symbols)
        self._result = None

    @property
    def day(self) -> int:
        """Index of the next bar, or n_days if the simulation is complete."""
        return self.ctx.day

    def step(self) -> DayRecord:
        ctx = self.ctx
        if ctx.day >= ctx.n_days:
            raise ValueError("simulation finished")
        ctx._accepting = True
        try:
            if ctx.day == 0:
                self.strategy.on_start(ctx)
            self.strategy.on_bar(ctx)
            record = self.simulator.step(ctx._row(), flow=ctx._flow)
        finally:
            ctx._accepting = False
        ctx._refresh(record)
        self.strategy.on_after_bar(ctx, record)
        return record

    def run(self) -> Result:
        while self.ctx.day < self.ctx.n_days:
            self.step()
        if self._result is None:
            self._result = self.simulator.result()
            self.strategy.on_end(self.ctx, self._result)
        return self._result

    def _metadata(self):
        cls = type(self.strategy)
        dates = self.ctx._dates
        # Simulator fingerprints OHLC only with per-position rules. Strategies
        # can query these panels even when those rules are disabled.
        history = []
        if self.simulator._config.rules is None:
            for name in ("open", "high", "low"):
                panel = getattr(self.ctx._market, name)
                history.append(
                    None
                    if panel is None
                    else _market_digest([panel], self.ctx.n_securities, False).hex()
                )
        return [
            history,
            cls.__module__,
            cls.__qualname__,
            _pack(self.ctx.symbols),
            None if dates is None else [str(d) for d in dates],
        ]

    def snapshot(self) -> bytes:
        if self.ctx._accepting:
            raise ValueError("snapshot requires a completed step")
        data = json.dumps(
            [
                self._metadata(),
                self.ctx.unit_nav,
                self.ctx.peak_nav,
                _pack(self.strategy.state_dict()),
                self._result is not None,
            ],
            separators=(",", ":"),
        ).encode()
        header = _MAGIC + len(data).to_bytes(8, "little")
        payload = self.simulator.snapshot()
        checksum = zlib.crc32(payload, zlib.crc32(data, zlib.crc32(header)))
        return b"".join((header, data, payload, checksum.to_bytes(4, "little")))

    @classmethod
    def restore(
        cls,
        snapshot: bytes,
        market: Market,
        strategy: Strategy,
        costs: Costs | None = None,
        config: Config | None = None,
        *,
        dates=None,
        symbols=None,
        kind="weight",
    ) -> StrategyRunner:
        """Restore into a supplied strategy of the same type, without replaying hooks."""
        # Freeze mutable inputs before verifying the exact bytes we will parse.
        if type(snapshot) is not bytes:
            snapshot = bytes(memoryview(snapshot))
        if (
            not snapshot.startswith(_MAGIC)
            or zlib.crc32(memoryview(snapshot)[:-4]).to_bytes(4, "little")
            != snapshot[-4:]
        ):
            raise ValueError("invalid strategy snapshot or checksum")
        start = len(_MAGIC) + 8
        end = start + int.from_bytes(snapshot[len(_MAGIC) : start], "little")
        if end > len(snapshot) - 4:
            raise ValueError("invalid strategy snapshot length")
        meta, unit, peak, state, ended = json.loads(snapshot[start:end])
        sim = Simulator.restore(snapshot[end:-4], market, costs, config, kind=kind)
        runner = cls.__new__(cls)
        runner._bind(sim, strategy, dates, symbols)
        if meta != runner._metadata():
            raise ValueError("snapshot market, strategy, dates or symbols differ")
        runner.ctx._unit_nav, runner.ctx._peak_nav = unit, peak
        if ended:
            runner._result = sim.result()
        strategy.load_state_dict(_unpack(state))
        return runner


def run_strategy(
    market: Market,
    strategy: Strategy,
    costs: Costs | None = None,
    config: Config | None = None,
    *,
    dates=None,
    symbols=None,
    kind="weight",
) -> Result:
    """Run the strategy to completion and return the ordinary panelbt Result."""
    return StrategyRunner(
        market, strategy, costs, config, dates=dates, symbols=symbols, kind=kind
    ).run()
