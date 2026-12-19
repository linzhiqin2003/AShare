"""第二版研究字段封版。分组缓存、质量表、血缘清单和核对附表必须整体通过校验。"""

import errno
import hashlib
import logging
import os
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path

import polars as pl

from ashare.paths import dataset_dir

from .catalog import FIELDS
from .equity_fields import EQUITY_FIELDS
from .export_fields import _as_text
from .field_audit import export_audit
from .field_context import export_context
from .field_distribution import financial_checks
from .field_equivalence import equivalents
from .field_frequency import export_frequency, group_alerts
from .field_lineage import lineage
from .field_populations import populations
from .field_presence import Presence
from .field_price_stage import price_stage
from .field_quality import MAGNITUDES, catalogue
from .field_scales import scales
from .field_scope import scope
from .field_sources import verify_sources
from .field_stage import batches, stages
from .field_stats import Sample, Summary
from .moneyflow import FLOW_HELP
from .pit_fields import ALL_PIT
from .stock_fields import (
    EXTENDED,
    _check_folder,
    _encoded,
    _file_info,
    _files,
    validate_release,
)
from .store import atomic_json

LOG = logging.getLogger(__name__)


def _guide(counts, columns, sample):
    return f"""# A 股研究字段

行情区间为 {sample.w.start} 至 {sample.w.end}，共 {len(sample.w.dates):,} 个交易日和 {len(sample.w.symbols):,} 个历史代码。
请同时下载 manifest.json 中 panel_version 指定的 cn-panel，校验清单再读取。所有日期按北京时间 YYYYMMDD，字符型证券代码须保留交易所后缀。

## 从哪里开始

剔除开盘交易约束后，全期有 {counts["cross_section"]:,} 列在至少 60 个交易日有 20 只以上股票的非空值，且当日存在不同取值。近 252 个交易日符合这一条件的有 {counts["recent_cross_section"]:,} 列。这个计数衡量能否形成可排序截面，不检验预测能力，也未排除所有复核项。

price_audit.csv 单列前复权技术指标、同接口行情估值对照和两套每日更新周月线。按表和年保存，分母为上市期内核查行，含修订。calculation_end 是计算截至日，可能晚于交易标签。first_seen 是本地首次观测日。不得直接用作历史信号，不能计入表达式字段。

sources.csv 中「缺分区」含经核实的供应商缺口，「复核无数据」单列年度、单日和不限定日期三次均明确返回无数据的筹码分布请求。「空分区」仅表示正常返回零行。未核实缺分区、同步异常都会阻止发布。

financial_checks.csv 按每个非空股票日等权，显示原 115 项及其他时点财报的全样本分位、异常量级与非预期负值的影响范围。两项计数存在交集，合计看「触发任一复核线股票日」。分位数只供核查，禁止用于提前设定历史交易阈值。

原科目有值组、同批冲突组按来源的证券、报告期、披露日、可见边界、报表类型、版本和观测时间分组。只算日期合法、截至末日已可见且适用的批次，计数不按在市日加权。非空有限值不唯一的组记为冲突，其中新旧北交所代码在该列均有值的另行计数。至少 100 个有值组且冲突率超过 5% 标为集中。同一科目衍生口径共享统计，跨科目比值留空。此处只计同批输入冲突，无法推断每个交易日是否受影响。

- fields.csv 共 {counts["registered"]:,} 个登记字段，含基础行情。逐列说明单位、含义、来源、可用时点和风险。原始列、单季、滚动、不同报表类型和更正事件分别登记，不能相加作为独立信息源。
- quality.csv 中有值 {counts["nonempty"]:,} 个，有变化 {counts["varying"]:,} 个。剔除两个开盘交易约束后有值且非常数 {counts["varying_expression"]:,} 个。先按筛选层和质量标记选用，再看 annual.csv 中的逐年覆盖和单日股票宽度。没有按回测收益筛选。
- 成品因子另查截面刻度。可用日至少 100 只股票有值时，计算仅有 2 至 10 档、仅有 0 和 1、符合百分秩的天数。百分秩要求至少 20 种值，所有值与升序平均秩除以有值只数相差不超过 1e-8。单年至少 60 天可查、相应比例至少 80% 时，质量表注明年份。检验只描述数值特征，不能据此推定原公式或换算单位。
- 分市场覆盖按当日在市证券计算。末日状态事后诊断把股票按面板末日是否在市分开，同一市场和自然年内分别计算覆盖率，以两组在市格数较小值为权重汇总。差值为末日不在市组减仍在市组。可比权重至少一万且绝对差距达到 20 个百分点才提示方向。分母为零时留空。这个末日划分使用事后信息，不得用于历史选股，未参与字段分级。
- 组通过率按同一核对参照的非空股票日计算，组内字段共享这一统计，不要跨字段累加。某一年至少有 100 个可比股票日且超过 5% 未通过，标记为组核对偏差集中。做研究时使用核对参照本身逐日筛选，不能用后验的全年通过率回填。
- 有核对参照时，逐列统计有值且无法核对、未通过、通过的股票日数。核对后覆盖率取通过且本字段有值的格数除以原在市分母。分钟价格另外给出同刻成交量字段及通过且同刻量正覆盖率。训练期 TOP1800 或近 252 日加入上述条件后覆盖率从至少 80% 降至不足 80% 的，分别提示“核对后覆盖不足”或“同刻正量覆盖不足”，不列为高覆盖候选。其他字段的相应统计留空。
- 分钟价格在训练期 TOP1800 或近 252 个交易日有值且通过核对的记录中，没有同刻成交量为正的，分别标记“训练期核对后无同刻正量”或“近期核对后无同刻正量”。没有通过样本时不加该标记。
- frequency_days.csv 按交易日和市场标出一分钟与五分钟之间的量额偏差、两种合并方法均有的价格偏差。两频都通过日线核对仍可能存在差异。共同股票日或双通过股票日至少 100 个且相应偏差占比达到 5% 时标为集中。组级提醒不代表每个切片都受影响。由 ashare.data.minute_checks(d, 2021, end_time="0935") 读取 audit/frequency/ 年表，不必重复下载两种频率。先看 traded 是否为真，再看 flow_diff、both_price_diff 等。分时核对数据仅限事后检查，不可提前回填。
- 同值参照表示整个在市范围数值和缺失位置相同的可变字段，按名称排序取第一个。全空、恒定、开盘买卖约束不参与去重。
- scope.csv 逐页核对股票目录与纳入的关联接口，列出未请求列、补充列、组合入口和不可用接口。已登记表示接入代码和去向明确，实际可用范围以质量表为准。
- columns.csv 将 {columns["apis"]} 个接口的 {columns["columns"]:,} 个接口与列名组合去重，逐一说明进入字段、用作键或保留核对的情况。来源按代码表和原始列名统计，含必要的标识、日期和计算依赖。sources.csv 另列扩展归档分区、空分区、异常和版本摘要。基础行情的原始档案不随包分发。
- source_columns.csv 对每个归档的每一列区分整源无行、缺列与已存列全空。按分区最新版本或面板构建时固定的输入统计，非空率分母为该源总行数。非空只表示存储时非 NULL，含零、非有限数和占位字符串。各源样本可能重叠，请勿合并计算。实际个股可用性看 quality.csv。
- 质量分母是该日在市证券，包含停牌。TOP1800 指 2016–2024 年沪深 300、中证 500、中证 1000 的当日历史成分并集，近期指最后 252 个交易日。历史截面中不一定恰有 1,800 只。覆盖率是 0 到 1 的比例。年表中 TOP1800 列对所有年份计算，训练期汇总只选上述年份。
- 全期低于 5% 标极稀疏，低于 50% 标低覆盖。另标近期不足、整年断档、单日不足 20 只、零值占比至少 98%、绝对值超过 1e20、全空和常数。训练期成分和近期覆盖都至少 80% 且未触发主要风险的普通连续字段才进入高覆盖候选。该分层不能证明预测力、可交易性或真实历史可得性。稀疏事件只在可用日出现，缺观测保留为空。
- 年表的数值标记可定位异常年份。标记越界指超出 0 到 1，另标疑似占位价格、部分占比越界、偿还额和转股等非预期负值。量级偏大按绝对值检查，阈值为{"、".join(f"{k} {v:g}" for k, v in MAGNITUDES.items())}。超过阈值可能由分母接近零等原因形成，保留原数值，按需复核。

## 时间和文件

- 只提供 disclosed 历史披露代理。初次导入可能包含历史追溯调整，后续快照按实际观测约束。不能作为严格 observed 回放的证据。交易日收盘后产生的字段不能用于当天开盘决策。
- axes.json 与基础行情日期及代码顺序完全一致。基础 {len(FIELDS)} 列在行情包。financial 下每列一个 Parquet，按 ts_code、first_date、last_date、value 保存，两端都包含，默认财报有效期 270 个自然日。报告缺季不拼接，母公司与合并报表不可交叉补值。
- moneyflow 按年保存，先检查 mf_reconciled。equity 下每组每年一个 Parquet。两者共用 trade_date、ts_code，日期是可用交易日。按键连接，不能假定文件行顺序，未记录的证券日无值。更正事件差值仅与同主体、同报告期、同口径的此前可见值比较。
- context/flow_exceptions.parquet 供独立核查在市但被标准资金流面板排除的北交所或缺行情记录。source_date 是归属日，observed_on 是版本观测日。双侧各自相符和合计相符分别标记，缺行情或不可比时留空。禁止将核查表补入标准面板。
- 筹码价格基准、供应商历史技术指标和成品因子可能被重算。行业与基金、调研等缺少独立公开时刻的资料按各字段代理说明筛选。名单缺行不能一律作否定推断。不得把港股通、借券等规则变化产生的缺失填 0。
- audit 中的 11、12 类原始科目见 report_audit.csv，可能含事后生成的标签。仅作历史核对，不计为因子输入。context.csv 说明独立市场序列和公司现况，均不计入个股字段。市场表按 source_date 和市场键保存，回放时只接受 available_on 非空且不晚于决策日的行，同一归属日取最新可见 snapshot。first_seen 是本地采集日。现况表没有 available_on，不得回填。

## 读取示例

```python
import ashare.data as ad

data = ad.open(stock_fields="published")
print(data.field_quality("mf_net_main_amount"))
panel = data.panel(["mf_reconciled", "mf_net_main_amount", "fi_roic"],
                   start="20240101", end="20241231", include_actions=False)
print(panel["mf_net_main_amount"].shape)
print(data.context_table("margin").tail(3))
```

无需引擎也可按 fields.csv 的分组用 Polars 直接读取。例如在本目录中按有效日期取财务列。

```python
import polars as pl

d = "20241231"
f = pl.scan_parquet("financial/fi_roic.parquet").filter(
    (pl.col("first_date") <= d) & (pl.col("last_date") >= d)
).collect()
print(f.height)
```
"""


def _attach(source, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, dest)
    except OSError as e:
        if e.errno not in (errno.EXDEV, errno.EPERM, errno.ENOTSUP, errno.EMLINK):
            raise
        shutil.copyfile(source, dest)


def _collect(data, sample, root, folder):
    stats = defaultdict(dict)
    info = {}
    for _batch, stage_path, meta, _ in stages(data, sample, root, batches(sample)):
        for key, value in meta["files"].items():
            if key in info:
                raise ValueError(f"发布组文件重叠 {key}")
            _attach(stage_path / key, folder / key)
            info[key] = value
        for year, payload in meta["stats"].items():
            for name, row in payload.items():
                if year in stats[name]:
                    raise ValueError(f"发布统计发生重叠 {name}/{year}")
                stats[name][year] = Summary(**row)
    return stats, info


def _assemble(data, sample, root, folder, sources, presence):
    stats, info = _collect(data, sample, root, folder)
    LOG.info("生成逐项质量表和原列去向")
    aliases = equivalents(data, sample, folder, stats)
    populations_by_year = populations(data, sample, folder, stats)
    LOG.info("导出隔离的年报与分时核查表")
    _as_text(folder / "report_audit.csv", export_audit(data, folder))
    frequency = export_frequency(folder, sample.windows)
    _as_text(folder / "frequency_days.csv", frequency.write_csv(include_bom=True))
    LOG.info("按可用日复核成品因子的截面刻度")
    counts, csv = catalogue(
        data,
        sample,
        stats,
        aliases=aliases,
        provider_scales=scales(folder, sample.windows),
        populations=populations_by_year,
        frequency_alerts=group_alerts(frequency),
        sources=sources,
    )
    column_counts, mapping = lineage()
    for key, content in csv.items():
        _as_text(folder / key, content)
    _as_text(
        folder / "sources.csv",
        pl.DataFrame(sources, infer_schema_length=None).write_csv(include_bom=True),
    )
    _as_text(folder / "columns.csv", mapping)
    _as_text(
        folder / "source_columns.csv",
        pl.DataFrame(presence.rows, infer_schema_length=None).write_csv(
            include_bom=True
        ),
    )
    _as_text(folder / "scope.csv", scope(mapping, sources))
    _as_text(
        folder / "financial_checks.csv",
        financial_checks(folder, sample.w.dates.tolist(), csv["fields.csv"]),
    )
    _as_text(folder / "README.md", _guide(counts, column_counts, sample))
    axes = dict(dates=sample.w.dates.tolist(), symbols=sample.w.symbols.tolist())
    _as_text(folder / "axes.json", _encoded(axes).decode())
    LOG.info("导出行情核查与市场背景表")
    prepared, meta, _ = price_stage(data, sample, root)
    for key, item in meta["files"].items():
        if key in info:
            raise ValueError(f"行情核查文件与个股字段重叠 {key}")
        _attach(prepared / key, folder / key)
        info[key] = item
    _as_text(folder / "context.csv", export_context(data, folder))
    years = list(sample.windows)
    paths = _files(years, EXTENDED)
    if info.keys() - paths:
        raise ValueError("缓存包含非白名单的路径")
    for key in sorted(paths - info.keys()):
        info[key] = _file_info(folder / key)
    return dict(
        format=EXTENDED,
        panel_version=data.version,
        research_version=data.research_version,
        first=sample.w.start,
        last=sample.w.end,
        years=years,
        shape=sample.w.listed.shape,
        policy="disclosed",
        max_age_days=270,
        base_fields=len(FIELDS),
        financial_fields=len(ALL_PIT),
        flow_fields=len(FLOW_HELP),
        equity_fields=len(EQUITY_FIELDS),
        quality=counts,
        duplicate_groups=len(set(aliases.values())),
        duplicate_members=len(aliases),
        distinct_varying_expression=counts["varying_expression"]
        - len(aliases)
        + len(set(aliases.values())),
        lineage=column_counts,
        source_partitions=sum(s["已有分区"] for s in sources),
        source_tables=len(sources),
        source_columns=len(presence.rows),
        files=info,
    )


def publish(data, root):
    """失败时原产品和指针保持不变。不合格的字段允许带标记公开，失败的源分区不允许。"""
    if data._published is not None:
        raise ValueError("导出需要本地源档案")
    sample = Sample(data)
    presence = Presence()
    sources = verify_sources(data, sample, presence=presence)
    presence.collect_panel(data)
    parent = dataset_dir("cn", root=root, create=True) / "stock_fields"
    parent.mkdir(parents=True, exist_ok=True)
    _check_folder(parent)
    with tempfile.TemporaryDirectory(prefix=".building-", dir=parent) as tmp:
        folder = Path(tmp) / "release"
        folder.mkdir()
        manifest = _assemble(data, sample, root, folder, sources, presence)
        blob = _encoded(manifest)
        version = hashlib.sha256(blob).hexdigest()
        _as_text(folder / "manifest.json", blob.decode())
        dest = parent / version
        LOG.info("逐文件核对发布内容")
        if dest.exists():
            validate_release(dest, version)
        else:
            validate_release(folder, version)
            os.rename(folder, dest)
        atomic_json(parent / "current.json", dict(version=version))
    return {k: v for k, v in manifest.items() if k != "files"} | dict(
        version=version,
        fields=manifest["quality"]["registered"],
        objects=len(manifest["files"]) + 1,
        bytes=sum(x["size"] for x in manifest["files"].values()) + len(blob),
    )
