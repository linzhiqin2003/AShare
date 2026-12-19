"""发布前用采集时相同的日历、证券代码集合和参数范围逐一反查源分区。"""

import hashlib
import logging

import polars as pl

from .catalog import (
    DATASETS,
    FIELDS,
    FINANCIAL,
    REPORT_SOURCES,
    RESEARCH_DATASETS,
    SYMBOL_ALIASES,
)
from .equity_fields import GROUPS
from .equity_sources import FEEDS, LOCAL_DOCS, MARKET_CONTEXT, PRICE_AUDIT, REALTIME
from .equity_sync import (
    _basket_members,
    _fund_codes,
    confirmed_chip_gap,
    listed_by_year,
    mapped_symbols,
    plan,
)
from .financial_terms import DOC_IDS
from .research_sync import QUARTERS, quarter_end
from .stock_fields import _digest, _regular

LOG = logging.getLogger(__name__)
REPLACED = {"share_float": "unlock_stock"}
BASE_DOCS = {
    "trade_cal": 26,
    "stock_basic": 25,
    "index_weight": 96,
    "index_member": 182,
    "dividend": 103,
    "adj_factor": 28,
    **LOCAL_DOCS,
}
USABLE = (set(FEEDS) - REPLACED.keys()) | set(LOCAL_DOCS) | RESEARCH_DATASETS


def source_name(name):
    if name in FEEDS:
        return FEEDS[name].api
    return DATASETS[name].api


def reference(name):
    if name == "moneyflow_hsgt":
        return "https://datacube.foundersc.com/document/2?doc_id=47"
    if name == "index_member":
        return "https://datacube.foundersc.com/document/2?doc_id=182"
    if name in FEEDS:
        doc = FEEDS[name].doc
    elif name in RESEARCH_DATASETS:
        doc = DOC_IDS[REPORT_SOURCES.get(name, (name, None))[0]]
    else:
        doc = BASE_DOCS.get(name)
    return f"https://tushare.pro/document/2?doc_id={doc}" if doc else ""


def _expected(data, sample, name, versions):
    dates = sample.w.calendar.tolist()
    start, end = dates[0], dates[-1]
    if name == "moneyflow":
        return {d for d in dates if d >= "20100104"}
    if name in LOCAL_DOCS:
        if DATASETS[name].partition == "day":
            return {d for d in dates if d >= (DATASETS[name].coverage_start or start)}
        return set(versions)
    if name in RESEARCH_DATASETS:
        hi = quarter_end(end, 4 if name == "forecast" else 0)
        return {
            f"{y:04d}{q}"
            for y in range(int(start[:4]), int(hi[:4]) + 1)
            for q in QUARTERS
            if start <= f"{y:04d}{q}" <= hi
        }
    feed = FEEDS[name]
    store = data._research.extra
    # 包含预热报告、期末前披露的预告及次年后续交易日所需的前期数据。
    if feed.partition in ("month", "calendar", "period"):
        start = feed.start
        if name in ("forecast_wide", "guidance_text"):
            end = quarter_end(end, 4)
    members = None
    codes = []
    if feed.partition == "symbol_year":
        members = listed_by_year(sample.base)
        minimum = {"factor_value": "2019", "minute_1": "2024"}.get(name)
        if minimum:
            earliest = min((p[:4] for p in versions), default=minimum)
            start = max(start, min(minimum, earliest) + "0101")
    elif feed.partition == "basket_year":
        members = _basket_members(store, name, start, end)
    elif feed.partition == "symbol":
        labels = set(sample.w.symbols.tolist())
        codes = sorted(
            labels
            | {r["old"] for r in SYMBOL_ALIASES if r["new"] in labels}
            | set(data._research.bse_aliases)
        )
    elif feed.partition in ("bond", "board"):
        codes = mapped_symbols(store, feed.partition)
    elif feed.partition == "fund":
        codes = _fund_codes(store)
    return {part for part, _ in plan(name, start, end, dates, codes, listed=members)}


def _partition_bounds(keys):
    return (min(keys), max(keys)) if keys else (None, None)


def _interval(partitions, kind):
    # 禁止通过质量附表导出机构清单或未公开的代码。
    if kind in (
        "symbol",
        "all",
        "catalog",
        "lookup",
        "fund",
        "bond",
        "board",
        "static",
        "industry",
    ):
        return None, None
    keys = [p[:4] if kind in ("symbol_year", "basket_year") else p for p in partitions]
    return _partition_bounds(keys)


def _old_chip_probe(entry, expected, versions):
    """早期旧代码探测不是正式采集范围。必须从对应当年新代码档案读到换码前的数据。"""
    part = entry["partition"]
    error = entry.get("refresh_error") or {}
    if (
        part in expected
        or entry.get("status") != "failed"
        or error.get("category") != "api_error"
        or "指定数据不存在" not in error.get("detail", "")
        or "_" not in part
    ):
        return False
    year, old = part.split("_", 1)
    for item in SYMBOL_ALIASES:
        replacement = year + "_" + item["new"]
        if (
            old != item["old"]
            or replacement not in expected
            or replacement not in versions
        ):
            continue
        v = versions[replacement][-1]
        if not v.rows:
            return False
        f = pl.read_parquet(v.path, columns=["trade_date", "ts_code"])
        return (
            f.filter(
                (pl.col("ts_code") == item["new"])
                & pl.col("trade_date").str.starts_with(year)
                & (pl.col("trade_date") <= item["old_last"])
            ).height
            > 0
        )
    return False


def inventory(data, sample, name, *, verify_files=True, presence=None):
    archive = data._research
    versions = archive.versions(name)
    expected = _expected(data, sample, name, versions)
    missing = expected - set(versions)
    if name in LOCAL_DOCS:
        entries = archive.primary.entries(name).values()
    elif name in FINANCIAL:
        entries = [
            *archive.primary.entries(name).values(),
            *archive.extra.entries(name).values(),
        ]
    else:
        entries = archive.extra.entries(name).values()
    failures = []
    replaced = 0
    unavailable = []
    calendar = set(sample.w.calendar.tolist()) if name == "cyq_chips" else set()
    for e in entries:
        if e.get("status") == "complete" and not e.get("refresh_error"):
            continue
        if name == "cyq_chips" and _old_chip_probe(e, expected, versions):
            replaced += 1
        elif (
            name == "cyq_chips"
            and e["partition"] in missing
            and confirmed_chip_gap(e, calendar)
        ):
            unavailable.append(
                (e["partition"], e["absence"]["trade_date"], e["checked_at"])
            )
        else:
            failures.append(e["partition"])
    files = 0
    rows = 0
    nonempty = []
    digest = hashlib.sha256()
    for proof in sorted(unavailable):
        digest.update(repr(proof).encode())
    for part, versions_for_part in versions.items():
        if versions_for_part[-1].rows:
            nonempty.append(part)
            rows += versions_for_part[-1].rows
        for row in versions_for_part:
            if verify_files:
                _regular(row.path)
                if _digest(row.path) != row.file_hash:
                    raise ValueError(f"源分区摘要错误 {name}/{part}")
            files += 1
            digest.update(
                repr(
                    (part, row.file_hash, row.digest, row.rows, str(row.seen))
                ).encode()
            )
    if presence is not None:
        presence.collect(name, versions)
    if name in FEEDS:
        kind = FEEDS[name].partition
    else:
        kind = DATASETS[name].partition
    first, last = _interval(versions, kind)
    a, b = _interval(nonempty, kind)
    flags = []
    if not versions:
        flags.append("缺源")
    if len(missing) > len(unavailable):
        flags.append("缺分区")
    if unavailable:
        flags.append("供应商明确无数据（按年度、单日和不限制日期三次核对），未计为空表")
    if failures:
        flags.append("同步未完成")
    if not nonempty:
        flags.append("全空源")
    elif len(nonempty) < len(versions):
        flags.append("含空分区")
    if name in ("basket_sh", "basket_sz"):
        flags.append("按历史日清单选取基金，2007 年沪市用当年场内基金份额记录选取候选")
    if name == "cyq_chips":
        flags.append(
            "已换代码用新代码查询历史。早期旧代码无数据的探测保留记录并核对换码前样本"
        )
    if name == "factor_value":
        flags.append("按历史上市证券年采集，成品因子有回写风险")
    if name == "minute_5":
        flags.append("按历史上市证券年采集五分钟线，开盘记录单列，关注 m5_valid")
    if name == "minute_1":
        flags.append(
            "一分钟与五分钟分开采集，开盘和盘后单列，先按实际覆盖年份筛选，关注 m1_valid"
        )
    if name in REALTIME:
        flags.append("面板末期在市股票的实时快照，按实际采集日核对，禁止历史回填")
    if name == "fund_holdings":
        flags.append("场内、场外、清盘及季度档案历史基金代码。按公告批次，不跨公告累加")
    if name == "fund_portfolio":
        flags.append("按季档案用于月末截面、补充历史代码及交叉核对，不与单日公告相加")
    if name in (
        "slb_sec_detail",
        "slb_sec",
        "slb_len_mm",
        "hk_hold",
        "moneyflow_hsgt",
        "stk_account",
    ):
        flags.append("历史口径或披露频率发生变化")
    if name in MARKET_CONTEXT:
        flags.append("市场序列，不计入个股字段")
    if name.startswith(("company_", "profile_", "fund_info_")) or name in (
        "bond_underwriter",
        "bond_guarantee",
        "bond_snapshot",
        "hm_list",
        "stock_ownership",
        "bse_mapping",
        "ths_index",
        "ths_member",
    ):
        flags.append("现况核查，不回填")
    if name.endswith(("_type11", "_type12")):
        flags.append("仅核查")
    if name in PRICE_AUDIT:
        flags.append("前复权或计算截至日风险，单独核查，不计入因子输入")
    return {
        "分区源": name,
        "接口": source_name(name),
        "分区口径": kind,
        "请求首期": first,
        "请求末期": last,
        "有行首期": a,
        "有行末期": b,
        "预计分区": len(expected),
        "已有分区": len(versions),
        "缺分区": len(missing),
        "复核无数据": len(unavailable),
        "未核实缺分区": len(missing) - len(unavailable),
        "同步异常": len(failures),
        "范围外换码探测": replaced,
        "空分区": len(versions) - len(nonempty),
        "含修订文件数": files,
        "最近快照行数": rows,
        "标记": "、".join(flags),
        "摘要": digest.hexdigest(),
        "口径参考": reference(name),
    }


def check_provider(data):
    rows = data._research.versions("factor_list")["all"][-1]
    actual = pl.read_parquet(rows.path, columns=["factor_name"])[
        "factor_name"
    ].to_list()
    registered = {f.vendor for f in GROUPS["factor_value"].items.values()}
    if len(set(actual)) != len(actual) or set(actual) != registered:
        raise ValueError("股票因子目录出现增删或重名，请核查登记簿后再发布")


def inspect_sources(data, names, *, only_gaps=False, hashes=False):
    """分区盘点。空表、供应商确认无数据、尚未成功同步分别计数。"""
    from .field_stats import Sample

    requested = set(names) if names else set(USABLE)
    if requested - USABLE:
        raise ValueError(f"未登记的发布来源 {sorted(requested - USABLE)}")
    sample = Sample(data)
    rows = []
    gaps = 0
    blocked = []
    for name in sorted(requested):
        try:
            item = inventory(data, sample, name, verify_files=hashes)
            if name == "factor_list" and item["最近快照行数"]:
                check_provider(data)
            stop = bool(
                not item["已有分区"] or item["未核实缺分区"] or item["同步异常"]
            )
            gaps += item["复核无数据"]
            issue = stop or bool(item["复核无数据"] or item["空分区"])
        except (OSError, ValueError, KeyError, pl.exceptions.PolarsError) as exc:
            # 不能因为名册尚未同步就把明细的预期分区数猜成零，也不返回私有原路径。
            item = {
                "分区源": name,
                "接口": source_name(name),
                "标记": "无法核查来源或前置档案",
                "原因类别": type(exc).__name__,
                "口径参考": reference(name),
            }
            issue = stop = True
        finally:
            data._research._sources.pop(name, None)
        if stop:
            blocked.append(name)
        if not only_gaps or issue:
            rows.append(item | {"阻止发布": stop})
    return dict(
        panel_version=data.version,
        source_tables=len(requested),
        verified_files=hashes,
        blocked=blocked,
        confirmed_absent=gaps,
        items=rows,
    )


def verify_sources(data, sample, *, presence):
    refs = set(FIELDS[n].dataset for n in FIELDS)
    if refs - BASE_DOCS.keys():
        raise ValueError("基础字段缺少引用信息")
    items = []
    for name in sorted(USABLE):
        LOG.info("核对发布来源 %s", name)
        info = inventory(data, sample, name, presence=presence)
        if not info["已有分区"] or info["未核实缺分区"] or info["同步异常"]:
            raise ValueError(f"{name} 存在缺分区或失败，停止发布。请先用同步命令补齐")
        items.append(info)
        if name == "factor_list":
            check_provider(data)
        data._research._sources.pop(name, None)
    return items
