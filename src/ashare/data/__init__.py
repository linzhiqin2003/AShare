"""研究、回测和模拟盘的数据读取入口。价格量额均为统一单位。"""

from ashare.paths import dataset_dir

from .cb_rules import CB, CBMarket, PutEvent, cb_market, coupon_cashflows
from .cb_rules import LOT as CB_LOT
from .equity_fields import EQUITY_HELP
from .field_cache import clear_field_cache
from .moneyflow import FLOW_HELP
from .pit_fields import ALL_PIT, PIT_HELP, PITField
from .reader import Data, Panel, research_field
from .stock_fields import MissingFieldGroupError


def open(root=None, market="cn", **options) -> Data:
    """只读打开市场；已取得数组固定版本，旧代清理后再次读取须重新 open。

    ``market="hk"`` / ``"us"`` 打开港股、美股（``OverseasData``），可选 ``universe="sample"``
    取 2010 年起的样本面板，默认 ``"all"``（按交易日的全部证券）。
    A 股可用 stock_fields="published" 指定下载版，"raw" 只读本地源档案。
    默认 "auto" 在无本地研究清单且有下载版时使用下载版。
    """
    if market in ("hk", "us"):
        from .overseas_reader import OverseasData

        return OverseasData(root, market, **options)
    stock_fields = options.pop("stock_fields", "auto")
    if options:
        raise TypeError(f"A 股不接受参数 {sorted(options)}")
    return Data(root, market, stock_fields=stock_fields)


def market_history(data: Data, name: str, *, as_of: str):
    """返回决策日已可见的独立市场表历史，按归属日和市场键保留最新可见修订。"""
    from .market_asof import visible_history

    table = data.context_table(name)
    return visible_history(name, table, as_of, data._meta["dates"])


def minute_checks(data: Data, year: int | str, *, end_time: str | None = None):
    """下载版的双频核查表。默认给出股票日区间数，指定截止时刻则返回该区间的布尔标记。"""
    from .field_frequency import read_checks

    if data._published is None:
        raise ValueError('双频核查表需要以 stock_fields="published" 打开下载版')
    data._published.require()
    return read_checks(data._published.file, year, end_time)


def market_root(root=None, market="cn"):
    """数据目录下某个市场的目录（只解析路径，不读文件）。给数据状态页这类要看文件签名的只读用途。"""
    return dataset_dir(market, root=root)


def read_manifest(root=None, market="cn"):
    """原始库清单（只读，不加写锁）；还没有清单时返回空字典。"""
    from .store import Store

    folder = dataset_dir(market, root=root)
    if not (
        (folder / "manifest.sqlite3").exists() or (folder / "manifest.json").exists()
    ):
        return {}
    return Store(root, market, readonly=True).manifest()


def index_names():
    """指数代码 → 简称：基准名单的中文简称，股票池指数没有中文简称的用别名（如 csi300）。"""
    from .catalog import BENCHMARKS, INDEXES

    names = dict(BENCHMARKS)
    for alias, code in INDEXES.items():
        names.setdefault(code, alias)
    return names


def research_fields(*, edition=None):
    """可选研究字段的 {字段名: (单位, 中文说明)}；不读取本地数据。"""
    if edition == 1:
        return {**PIT_HELP, **FLOW_HELP}
    if edition not in (None, 2):
        raise ValueError("不支持的扩展字段版本")
    return {**ALL_PIT, **FLOW_HELP, **EQUITY_HELP}


def published_fields(metadata, *, root=None, explicit=False):
    """只读与行情元数据匹配的下载目录，返回版次、版本号和逐项质量。

    默认与 open 的来源选择一致。显式查看下载版时允许本地另有研究归档。
    没有对应目录返回 None。已下载但损坏或版本不符则拒绝返回。
    """
    from ashare.paths import DataLocationError

    from .research_sync import research_root
    from .stock_fields import EXTENDED, Published

    if not metadata:
        return None
    public = dataset_dir("cn", root=root) / "stock_fields"
    if not (public / "current.json").exists():
        return None
    if not explicit:
        try:
            private = research_root(root) / "cn"
        except DataLocationError:
            return None
        if any((private / f).exists() for f in ("manifest.sqlite3", "manifest.json")):
            return None
    package = Published(public, metadata)
    package.require()
    edition = 2 if package.meta["format"] == EXTENDED else 1
    quality = {}
    if edition == 2:
        quality = {k: package.quality(k) for k in (*field_specs(), *research_fields())}
    return dict(
        edition=edition,
        version=package.version,
        quality=quality,
        exact_panel_match=package.exact_panel_match,
        coverage_end=package.coverage_end,
        behind_days=package.behind_days,
        is_subset=package.is_subset,
        groups=list(package.subset.get("groups", ())) if package.subset else ["all"],
    )


def field_unit(name):
    """面板字段的单位（字段不在目录里时为空串）。"""
    from .catalog import FIELDS

    spec = FIELDS.get(name)
    return spec.unit if spec else research_fields().get(name, ("", ""))[0]


def base_field_labels():
    """基础面板字段名到中文名称的映射副本，供研究台和数据字典共用。"""
    from .field_labels import LABELS

    return dict(LABELS)


def field_specs():
    """返回面板字段目录的只读副本（字段名 → FieldSpec）。"""
    from .catalog import FIELDS

    return dict(FIELDS)


__all__ = [
    "CB",
    "CB_LOT",
    "CBMarket",
    "Data",
    "MissingFieldGroupError",
    "Panel",
    "PITField",
    "PutEvent",
    "base_field_labels",
    "cb_market",
    "clear_field_cache",
    "coupon_cashflows",
    "field_specs",
    "field_unit",
    "index_names",
    "market_history",
    "minute_checks",
    "market_root",
    "open",
    "published_fields",
    "read_manifest",
    "research_field",
    "research_fields",
]
