"""申报前统一风控。每个账户共用一个守卫，成交以当日查询结果为准。"""

import json
import logging
import math
import time
from collections import Counter, deque
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from threading import RLock
from zoneinfo import ZoneInfo

from .protocol import BrokerAdapter, HookPlugin
from .types import (
    BrokerConnectionError,
    BrokerError,
    BrokerQueryError,
    ConnectionStatus,
    OrderRequest,
    OrderSide,
    OrderStatus,
    RiskRejectedError,
    make_client_order_id,
)

_LOG = logging.getLogger(__name__)
_TZ = ZoneInfo("Asia/Shanghai")
_DEFAULT = object()


@dataclass(frozen=True)
class RiskConfig:
    # 单独构造配置时默认演练。只有未指定开关且适配器明确声明模拟时才自动放行。
    dry_run: bool = field(default_factory=lambda: _DEFAULT)
    max_order_notional: float | None = None
    max_position_weight: float | None = None
    max_daily_orders: int | None = 2000
    max_orders_per_second: float | None = 5.0
    max_price_deviation: float | None = 0.05
    check_sellable: bool = True
    blacklist: frozenset[str] = frozenset()

    def __post_init__(self):
        object.__setattr__(self, "_implicit", self.dry_run is _DEFAULT)
        if self._implicit:
            object.__setattr__(self, "dry_run", True)
        if type(self.dry_run) is not bool or type(self.check_sellable) is not bool:
            raise ValueError("dry_run 和 check_sellable 须为布尔值")
        if not isinstance(self.blacklist, (list, set, frozenset, tuple)) or not all(
            isinstance(s, str) and s.strip() for s in self.blacklist
        ):
            raise ValueError("blacklist 须为证券代码列表")
        object.__setattr__(self, "blacklist", frozenset(self.blacklist))
        for key in (
            "max_daily_orders",
            "max_orders_per_second",
            "max_order_notional",
            "max_position_weight",
            "max_price_deviation",
        ):
            v = getattr(self, key)
            if v is not None and (
                type(v) not in (int, float)
                or not math.isfinite(v)
                or v < 0
                or (key == "max_daily_orders" and type(v) is not int)
                or (key == "max_position_weight" and v > 1)
            ):
                raise ValueError(f"风控上限 {key} 无效")


def audit(path: Path | None, **record) -> None:
    """仅写调用点白名单字段，排除选项、自由文本、异常消息和上下文。"""
    line = json.dumps(record, ensure_ascii=False, allow_nan=False)
    if path is None:
        _LOG.info("%s", line)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def query(method):
    result = method()
    if result is None:
        raise BrokerQueryError(f"{method.__name__} 查询失败")
    return result


class RiskGuard:
    def __init__(
        self,
        adapter: BrokerAdapter,
        config: RiskConfig | None = None,
        hooks: list[HookPlugin] | None = None,
        *,
        clock=time.time,
        audit_path: Path | None = None,
        context: dict | None = None,
    ):
        self.adapter = adapter
        config = config or RiskConfig()
        self.config = (
            replace(config, dry_run=False)
            if config._implicit and adapter.is_live is False
            else config
        )
        self.hooks = list(hooks or [])
        self.context = dict(
            context or {}, broker=adapter.name, dry_run=self.config.dry_run
        )
        self.clock = clock
        self.audit_path = Path(audit_path) if audit_path is not None else None
        self._lock = RLock()
        self.paused = False
        self._recent = deque()
        self._day = ""
        self._count = 0
        self._submitted = set()
        self._uncertain = set()
        self._reported_error = None
        self._fills = set()
        if self.audit_path and self.audit_path.exists():
            with self.audit_path.open(encoding="utf-8") as handle:
                for line in handle:
                    row = json.loads(line)
                    status = row.get("status")
                    if status == "sending" or (
                        status == "dry_run" and self.config.dry_run
                    ):
                        self._record(row["time"], row["client_order_id"])
                        if status == "sending":
                            self._uncertain.add(row["client_order_id"])
                    elif status == "submitted":
                        self._uncertain.discard(row["client_order_id"])

    def _now(self) -> float:
        t = self.clock() if callable(self.clock) else self.clock.now()
        if isinstance(t, datetime):
            return (t if t.tzinfo else t.replace(tzinfo=_TZ)).timestamp()
        return float(t)

    def _write(self, status, **fields):
        audit(self.audit_path, time=self._now(), status=status, **fields)

    def pause(self):
        with self._lock:
            self.paused = True
            self._write("paused")

    def resume(self):
        with self._lock:
            self._write("resumed")
            self.paused = False

    def notify_error(self, stage, error, **fields):
        if self._reported_error is error:
            return
        self._reported_error = error
        for hook in self.hooks:
            try:
                hook.on_error(stage, error, self.context)
            except Exception:
                _LOG.error("错误通知钩子执行失败")
        self._write(
            "rejected" if isinstance(error, RiskRejectedError) else "error",
            stage=stage,
            error=type(error).__name__,
            rule=error.rule if isinstance(error, RiskRejectedError) else None,
            **fields,
        )

    def cancel_all(self) -> list[str]:
        """人工主动全撤，返回已受理的编号；单笔失败仍继续尝试其余订单。"""
        with self._lock:
            accepted, failures = [], []
            try:
                for order in query(self.adapter.orders):
                    if order.status.is_active():
                        try:
                            if self.adapter.cancel(order.client_order_id):
                                accepted.append(order.client_order_id)
                        except Exception as exc:
                            failures.append(exc)
                self._write("cancel_all", accepted=accepted, failures=len(failures))
                if failures:
                    raise failures[0]
                return accepted
            except Exception as error:
                self.notify_error("cancel_all", error)
                raise

    def _advance(self, now):
        day = datetime.fromtimestamp(now, _TZ).date().isoformat()
        if day != self._day:
            self._day, self._count = day, 0
        rate = self.config.max_orders_per_second
        window = max(1, 1 / rate) if rate else 1
        while self._recent and self._recent[0] <= now - window:
            self._recent.popleft()

    def _record(self, now, cid):
        self._advance(now)
        self._recent.append(now)
        self._count += 1
        self._submitted.add(cid)

    def _check(self, order):
        c = self.config
        if self.paused:
            raise RiskRejectedError("paused", "已暂停申报")
        if self.adapter.status() != ConnectionStatus.CONNECTED:
            raise BrokerConnectionError("券商未连接")
        if order.symbol in c.blacklist:
            raise RiskRejectedError("blacklist", "证券在禁止交易名单内")
        price = order.limit_price or order.reference_price
        if c.max_order_notional is not None and (
            not price or price * order.quantity > c.max_order_notional
        ):
            raise RiskRejectedError("max_order_notional", "单笔金额超限或缺少计价价格")
        if (
            c.max_price_deviation is not None
            and order.limit_price
            and order.reference_price
        ):
            ref = order.reference_price
            if abs(order.limit_price - ref) > ref * c.max_price_deviation + math.ulp(
                ref
            ):
                raise RiskRejectedError("max_price_deviation", "限价偏离参考价过大")
        if c.check_sellable and order.side == OrderSide.SELL:
            sellable = sum(
                p.sellable
                for p in query(self.adapter.positions)
                if p.symbol == order.symbol
            )
            if order.quantity > sellable:
                raise RiskRejectedError("check_sellable", "委托数量超过可卖股数")
        if c.max_position_weight is not None and order.side == OrderSide.BUY:
            equity = query(self.adapter.cash).equity
            if not price or not math.isfinite(equity) or equity <= 0:
                raise RiskRejectedError("max_position_weight", "估值不可用")
            held = sum(
                p.market_value or p.quantity * (p.mark or price)
                for p in query(self.adapter.positions)
                if p.symbol == order.symbol
            )
            pending = sum(
                o.remaining * (o.limit_price or price)
                for o in query(self.adapter.orders)
                if o.symbol == order.symbol
                and o.side == OrderSide.BUY
                and not o.status.is_terminal()
            )
            projected = held + pending + order.quantity * price
            if (
                not math.isfinite(projected)
                or projected > equity * c.max_position_weight
            ):
                raise RiskRejectedError(
                    "max_position_weight", "预计持仓权重超限或估值不可用"
                )
        now = self._now()
        self._advance(now)
        if c.max_daily_orders is not None and self._count >= c.max_daily_orders:
            raise RiskRejectedError("max_daily_orders", "已达单日申报上限")
        rate = c.max_orders_per_second
        if rate is not None and (rate == 0 or len(self._recent) >= max(1, int(rate))):
            raise RiskRejectedError("max_orders_per_second", "已达申报速率上限")
        return now

    def submit(self, order: OrderRequest) -> str | None:
        with self._lock:
            cid = order.client_order_id or make_client_order_id()
            stage = "orders"
            try:
                if cid in self._uncertain:
                    if not any(
                        o.client_order_id == cid and o.status != OrderStatus.UNKNOWN
                        for o in query(self.adapter.orders)
                    ):
                        raise BrokerQueryError("委托结果未确认，禁止重复申报")
                    self._write("submitted", client_order_id=cid)
                    self._uncertain.remove(cid)
                if cid in self._submitted:
                    return cid
                order = replace(order, client_order_id=cid)
                stage = "on_before_order"
                for hook in self.hooks:
                    order = hook.on_before_order(order, self.context)
                    if order is None:
                        self._write("vetoed", client_order_id=cid, hook=hook.name)
                        return None
                    if not isinstance(
                        order, OrderRequest
                    ) or order.client_order_id not in (None, cid):
                        raise TypeError("钩子须返回原编号的 OrderRequest 或 None")
                    if order.client_order_id is None:
                        order = replace(order, client_order_id=cid)
                stage = "risk"
                now = self._check(order)
                details = order.to_dict()
                details.pop("reason")
                status = "dry_run" if self.config.dry_run else "sending"
                audit(self.audit_path, time=now, status=status, **details)
                self._record(now, cid)
                if self.config.dry_run:
                    return cid
                stage = "submit"
                self._uncertain.add(cid)
                if self.adapter.submit(order) != cid:
                    raise BrokerError("券商返回了不一致的客户订单号")
                self._write("submitted", client_order_id=cid)
                self._uncertain.remove(cid)
                stage = "on_after_order"
                for hook in self.hooks:
                    hook.on_after_order(order, cid, self.context)
                return cid
            except Exception as error:
                self.notify_error(stage, error, client_order_id=cid)
                raise

    def poll_events(self):
        """推送只起唤醒作用。按成交编号去重；无编号时保留相同成交的出现次数。"""
        stage = "events"
        try:
            events = query(self.adapter.events)
            if self.hooks:
                stage = "trades"
                day = datetime.fromtimestamp(self._now(), _TZ).date()
                counts = Counter()
                for fill in query(self.adapter.trades):
                    counts[fill] += 1
                    key = (
                        day,
                        fill.client_order_id,
                        fill.trade_id or (fill, counts[fill]),
                    )
                    if key not in self._fills:
                        stage = "on_fill"
                        for hook in self.hooks:
                            hook.on_fill(fill, self.context)
                        self._fills.add(key)
            return events
        except Exception as error:
            self.notify_error(stage, error)
            raise

    def notify_settled(self, day: str, report: dict) -> None:
        try:
            for hook in self.hooks:
                hook.on_day_settled(day, report, self.context)
        except Exception as error:
            self.notify_error("on_day_settled", error)
            raise
