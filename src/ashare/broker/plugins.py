"""按入口点严格发现券商、行情和钩子。只缓存完整注册成功的快照。"""

import inspect
import keyword
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from importlib import metadata
from types import MappingProxyType

from .protocol import BrokerAdapter, FeedAdapter, HookPlugin
from .types import PluginError

BROKER_ENTRY_POINTS = "ashare.brokers"
FEED_ENTRY_POINTS = "ashare.feeds"
HOOK_ENTRY_POINTS = "ashare.hooks"
MOD_ENTRY_POINTS = "ashare.mods"


@dataclass(frozen=True)
class BrokerPlugin:
    name: str
    factory: Callable[..., BrokerAdapter]
    description: str = ""
    is_live: bool = True
    origin: str = "ashare"


@dataclass(frozen=True)
class FeedPlugin:
    name: str
    factory: Callable[..., FeedAdapter]
    description: str = ""
    origin: str = "ashare"


@dataclass(frozen=True)
class HookPluginSpec:
    name: str
    factory: Callable[..., HookPlugin]
    description: str = ""
    origin: str = "ashare"


@dataclass(frozen=True)
class PluginRegistry:
    brokers: Mapping[str, BrokerPlugin]
    feeds: Mapping[str, FeedPlugin]
    hooks: Mapping[str, HookPluginSpec]


def valid_name(name):
    return isinstance(name, str) and name.isidentifier() and not keyword.iskeyword(name)


def _signature(fn, origin):
    try:
        if inspect.iscoroutinefunction(fn):
            raise TypeError
        return inspect.signature(fn)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"入口点 {origin} 须为可检查签名的同步函数") from exc


class PluginHub:
    """组合入口的登记对象。不同类别可以同名，同类不允许覆盖。"""

    def __init__(self, origin="ashare"):
        self._origin = origin
        self.brokers, self.feeds, self.hooks = {}, {}, {}

    def _add(self, table, spec):
        if not valid_name(spec.name):
            raise PluginError(self._origin, f"名字须为标识符：{spec.name!r}")
        if spec.name in table:
            raise PluginError(
                self._origin, f"{spec.name} 重名，已由 {table[spec.name].origin} 登记"
            )
        sig = _signature(spec.factory, self._origin)
        if any(
            p.kind == p.POSITIONAL_ONLY and p.default is p.empty
            for p in sig.parameters.values()
        ):
            raise TypeError(f"入口点 {self._origin} 的工厂必须能通过关键字传参")
        if isinstance(spec, BrokerPlugin) and type(spec.is_live) is not bool:
            raise TypeError(f"入口点 {self._origin} 的 is_live 须为布尔值")
        table[spec.name] = replace(spec, origin=self._origin)

    def add_broker(self, name, factory=None, description="", is_live=True):
        self._add(
            self.brokers,
            name
            if isinstance(name, BrokerPlugin)
            else BrokerPlugin(name, factory, description, is_live),
        )

    def add_feed(self, name, factory=None, description=""):
        self._add(
            self.feeds,
            name
            if isinstance(name, FeedPlugin)
            else FeedPlugin(name, factory, description),
        )

    def add_hook(self, name, factory=None, description=""):
        self._add(
            self.hooks,
            name
            if isinstance(name, HookPluginSpec)
            else HookPluginSpec(name, factory, description),
        )

    def registry(self):
        return PluginRegistry(
            *(MappingProxyType(dict(t)) for t in (self.brokers, self.feeds, self.hooks))
        )


_GROUPS = {
    BROKER_ENTRY_POINTS: (BrokerPlugin, PluginHub.add_broker),
    FEED_ENTRY_POINTS: (FeedPlugin, PluginHub.add_feed),
    HOOK_ENTRY_POINTS: (HookPluginSpec, PluginHub.add_hook),
    MOD_ENTRY_POINTS: None,
}
_cache = None


def _load(hub, group, ep):
    origin = hub._origin = f"{group}:{ep.name} = {ep.value}"
    try:
        entry = ep.load()
    except Exception as error:
        raise ImportError(f"无法加载入口点 {origin}") from error
    if group == MOD_ENTRY_POINTS:
        sig = _signature(entry, origin)
        if len(sig.parameters) != 1 or next(iter(sig.parameters.values())).kind not in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            raise TypeError(f"入口点 {origin} 须为 register(hub)")
        try:
            entry(hub)
        except PluginError:
            raise
        except Exception as error:
            raise PluginError(origin, f"注册失败（{type(error).__name__}）") from error
        return
    spec, add = _GROUPS[group]
    if isinstance(entry, spec):
        if entry.name != ep.name:
            raise PluginError(origin, "声明名称与入口点名称不符")
        add(hub, entry)
    else:
        options = (
            {"is_live": getattr(entry, "is_live", True)} if spec is BrokerPlugin else {}
        )
        add(hub, ep.name, entry, **options)


def discover(*, refresh=False, entry_points=None) -> PluginRegistry:
    from .builtin import register

    global _cache
    if entry_points is None and _cache is not None and not refresh:
        return _cache
    hub = PluginHub()
    register(hub)
    if entry_points is None:
        # 按组调用也会逐个遍历所有发行包。枚举一次，只保留本次要注册的入口。
        found = [
            (ep.group, ep) for ep in metadata.entry_points() if ep.group in _GROUPS
        ]
    elif isinstance(entry_points, Mapping):
        found = [(g, ep) for g, entries in entry_points.items() for ep in entries]
    else:
        found = [(ep.group, ep) for ep in entry_points]
    for group, ep in sorted(found, key=lambda pair: (pair[1].name, pair[0])):
        _load(hub, group, ep)
    result = hub.registry()
    if entry_points is None:
        _cache = result
    return result


def _create(table, name, protocol, options):
    if name not in table:
        raise PluginError(name, f"未登记，可选 {sorted(table)}")
    spec = table[name]
    try:
        item = spec.factory(**options)
    except Exception as error:
        raise PluginError(
            spec.origin, f"{name} 构造失败（{type(error).__name__}）"
        ) from error
    if not isinstance(item, protocol):
        raise TypeError(f"入口点 {spec.origin} 的 {name} 没有返回 {protocol.__name__}")
    if protocol is BrokerAdapter and type(item.is_live) is not bool:
        raise TypeError(f"入口点 {spec.origin} 的 is_live 须为布尔值")
    return item


def create_broker(name, **options) -> BrokerAdapter:
    return _create(discover().brokers, name, BrokerAdapter, options)


def create_feed(name, **options) -> FeedAdapter:
    return _create(discover().feeds, name, FeedAdapter, options)


def create_hook(name, **options) -> HookPlugin:
    return _create(discover().hooks, name, HookPlugin, options)


def list_plugins() -> dict:
    registry = discover()
    return {
        group: {
            name: {k: v for k, v in vars(spec).items() if k != "factory"}
            for name, spec in sorted(table.items())
        }
        for group, table in vars(registry).items()
    }
