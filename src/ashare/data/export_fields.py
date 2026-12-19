"""只读取档案并生成供团队共享的只读扩展字段。"""

import hashlib
import os
import tempfile
from pathlib import Path

import numpy as np
import polars as pl

from ashare.paths import dataset_dir

from .catalog import DATASETS, FIELDS, RESEARCH_DATASETS
from .field_labels import LABELS
from .financial_terms import TERMS
from .moneyflow import FLOW_HELP
from .pit_fields import PIT_HELP
from .reader import Data
from .research_verify import _inventory
from .stock_fields import (
    FORMAT,
    _encoded,
    _file_info,
    _files,
    _intervals,
    _years,
    validate_release,
)
from .store import assert_no_secret, atomic_json

README = """# A 股财报时点和个股资金流

本目录为团队只读行情，用于内部研究。字段名、源表、单位、原始换算、可见时点和非空计数见 fields.csv。基础字段在另行下载的 cn-panel 中。本包内数值已按目标单位转换，百分比用小数表示，不要再乘换算系数。

- 48 个基础字段、221 个财报字段和 24 个资金流字段共 293 个。本批核对的 115 个财报科目已包含其中。开盘可买和可卖标记只供交易层使用，余下 291 个字段可直接写入 Alpha 表达式。表达式中的 open、high、low、close、vwap 和 volume 还会应用复权因子。直接读面板得到原值。
- fields.csv 的源单位和乘数适用于原始科目。计算单季、TTM、同比等口径后使用“单位”一列。多列派生时“源列或依赖”是依赖列表，分隔符不代表除法，具体算法见“含义”。缺失和零需分别处理。
- axes.json 记录基础面板的交易日和证券。日期格式均为 YYYYMMDD。
- financial/ 下每个科目一份 Parquet，ts_code 是证券，first_date 至 last_date 是 value 适用的交易日区间，首尾都包含。同一证券未覆盖的日期为缺失，切勿无限期前填。按证券、起始交易日排序。
- moneyflow/ 下每个交易年一份 Parquet，以 trade_date 和 ts_code 为键，未出现的股票日为缺失。资金流只用于当日盘后。mf_reconciled 为 1 表示分档买卖两侧各自与行情成交额相差不超过 1%。为 0 的源值仍保留，缺失不能视为通过。北交所不纳入面板。2010-01-04、2010-03-30 缺整日深市，部分年份对账偏差集中，使用过滤前后应对齐股票池。
- 首份财报按披露代理 disclosed 回放，自公告日与实际公告日两者较晚者之后的首个交易日可用，默认有效期 270 天。三张主表限一般工商业。历史源被覆盖的旧版本不能恢复，无法用本包做严格观测回放。
- fi_gross_profit 为毛利金额，fi_gross_margin 为毛利率。fi_bps_yoy 相对上年末，fi_cfps_yoy 对应每股经营净现金流。fi_profit_to_op 保留供应商原始比率，实测分母更符合营业总收入。fi_adminexp_of_gr 实测包含研发费用。
- fin_total_cost_ytd、fi_op_income、fi_gc_of_gr、fi_q_gc_to_gr 与供应商 total_cogs 口径对应。2019 年起对账时，需区分包含减值影响的 total_cogs 与剔除两类减值的 total_opcost。fin_taxes_surcharges_ytd 直接使用披露税额。total_opcost 仅用于核对，未作为字段发布。
- manifest.json 绑定基础面板、交易年、研究源版本与所有文件的 SHA-256。请确认所用基础面板版本与 panel_version 一致。下载数据后可通过支持 cn-fields 的 ashare.data.open(stock_fields="published").panel(...) 直接读取，也可单独读取 Parquet。

```python
from pathlib import Path
import polars as pl

root = Path(".")  # 当前发布版本目录
day = "20241231"
earnings = pl.read_parquet(root / "financial/fi_profit_dedt.parquet").filter(
    (pl.col("first_date") <= day) & (pl.col("last_date") >= day)
)
flow = pl.scan_parquet(root / f"moneyflow/{day[:4]}.parquet").filter(
    (pl.col("trade_date") == day) & (pl.col("mf_reconciled") == 1)
).select("ts_code", "mf_net_main_amount").collect()
print(earnings.join(flow, on="ts_code").height)
```
"""


def _as_text(path, text):
    assert_no_secret(text)
    path.write_text(text, encoding="utf-8")


def _dictionary(ds, counts):
    rows = []
    for name in ds.fields(include_research=True):
        if name not in counts:
            continue
        info = ds.field(name)
        spec = FIELDS.get(name)
        if spec:
            group = "cn-panel"
            source = spec.dataset
            origin = spec.raw
            scale = spec.scale if origin else None
            raw_unit = None
            if origin:
                raw_unit = DATASETS[source].units.get(origin)
                if scale == 0.01:
                    raw_unit = "%"
                elif scale == 1:
                    raw_unit = spec.unit
            label = LABELS.get(name, name)
        else:
            group = "financial" if name in PIT_HELP else "moneyflow"
            source = info.get("table", "派生")
            origin = info.get("column") or " / ".join(info["dependencies"])
            scale = info.get("scale")
            raw_unit = info.get("source_unit")
            label = info["description"]
        rows.append(
            {
                "字段": name,
                "类别": group,
                "含义": label,
                "单位": info["unit"],
                "源表": source,
                "源列或依赖": origin,
                "源单位": raw_unit,
                "源值乘数": scale,
                "时间范围": info.get("period_basis"),
                "观察口径": info.get("mode"),
                "可用时点": info["known_at"],
                "数据类型": info["dtype"],
                "非空格数": counts[name],
                "口径参考": info.get("reference"),
                "本批核对": "是" if name in TERMS else "否",
                "用途": "开盘交易约束"
                if name in {"can_buy_open", "can_sell_open"}
                else "研究输入",
            }
        )
    return pl.DataFrame(rows, infer_schema_length=None).write_csv(include_bom=True)


def _sources(ds, dates):
    for name in sorted(RESEARCH_DATASETS):
        r = _inventory(ds._research, name, None)
        if (
            not r["partitions"]
            or r["corrupt"]
            or r["incomplete"]
            or r["refresh_errors"]
        ):
            raise ValueError(f"{name} 未完成同步或存在损坏，请先核查源归档")
    flow = ds._research.versions("moneyflow")
    expected = {d for d in dates if d >= "20100104"}
    missing = sorted(expected - set(flow))
    if missing:
        raise ValueError(f"缺少资金流交易日 {missing[0]} 等共 {len(missing)} 天")


def _write_financial(ds, folder, counts):
    folder.mkdir()
    # 共用稀疏索引，逐字段展开和压缩，避免同时持有上百份逐日矩阵。
    p = ds.panel(PIT_HELP, include_actions=False)
    for name in PIT_HELP:
        values = p[name]
        counts[name] = int(np.count_nonzero(np.isfinite(values)))
        intervals = _intervals(p.dates, p.symbols, values)
        intervals.write_parquet(folder / f"{name}.parquet", compression="zstd")
        del values, intervals


def _write_flows(ds, folder, dates, counts):
    folder.mkdir()
    counts.update(dict.fromkeys(FLOW_HELP, 0))
    for year in _years(dates):
        days = [s for s in dates if s.startswith(year)]
        panel = ds.panel(FLOW_HELP, start=days[0], end=days[-1], include_actions=False)
        active = np.zeros(panel.shape, bool)
        for name in FLOW_HELP:
            valid = np.isfinite(panel[name])
            counts[name] += int(np.count_nonzero(valid))
            active |= valid
        r, c = np.nonzero(active)
        data = pl.DataFrame(
            {
                "trade_date": panel.dates[r],
                "ts_code": panel.symbols[c],
                **{k: panel[k][r, c] for k in FLOW_HELP},
            }
        ).with_columns(pl.col(pl.Float64).fill_nan(None))
        data.write_parquet(folder / f"{year}.parquet", compression="zstd")
        del data, panel


def export(ds, root):
    """在独立路径完成全部写入、核对后，才原子更新版本指针。"""
    if ds._published is not None:
        raise ValueError("导出需使用本地源档案，不能从下载版再次发布")
    base = ds.panel(FIELDS, include_actions=False)
    dates = base.dates.tolist()
    years = _years(dates)
    _sources(ds, dates)
    parent = dataset_dir("cn", root=root, create=True) / "stock_fields"
    if parent.is_symlink():
        raise ValueError("发布目录不能是软链接")
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".building-", dir=parent) as tmp:
        folder = Path(tmp) / "release"
        folder.mkdir()
        counts = {k: int(np.isfinite(base[k]).sum()) for k in FIELDS}
        _write_financial(ds, folder / "financial", counts)
        _write_flows(ds, folder / "moneyflow", dates, counts)
        empty = [k for k, v in counts.items() if not v]
        if empty:
            raise ValueError(f"存在全空字段，停止发布 {empty}")
        _as_text(folder / "fields.csv", _dictionary(ds, counts))
        _as_text(folder / "README.md", README)
        _as_text(
            folder / "axes.json",
            _encoded(dict(dates=dates, symbols=base.symbols.tolist())).decode(),
        )
        info = {key: _file_info(folder / key) for key in sorted(_files(years))}
        manifest = dict(
            format=FORMAT,
            panel_version=ds.version,
            research_version=ds.research_version,
            first=dates[0],
            last=dates[-1],
            years=years,
            shape=base.shape,
            policy="disclosed",
            max_age_days=270,
            base_fields=len(FIELDS),
            financial_fields=len(PIT_HELP),
            flow_fields=len(FLOW_HELP),
            files=info,
        )
        blob = _encoded(manifest)
        _as_text(folder / "manifest.json", blob.decode())
        version = hashlib.sha256(blob).hexdigest()
        dest = parent / version
        if not dest.exists():
            validate_release(folder, version)
            os.rename(folder, dest)
        else:
            validate_release(dest, version)
        atomic_json(parent / "current.json", dict(version=version))
    return {k: v for k, v in manifest.items() if k != "files"} | dict(
        version=version,
        fields=len(counts),
        objects=len(info) + 1,
        bytes=sum(x["size"] for x in info.values()) + len(blob),
    )


def add_parser(commands):
    parser = commands.add_parser(
        "export-fields", help="导出只读研究版本，--extended 包含全登记簿和质量表"
    )
    parser.add_argument(
        "--output-root", type=Path, help="发布数据根目录，默认使用输入数据根"
    )
    parser.add_argument(
        "--extended", action="store_true", help="导出含低覆盖标记的第二版个股全字段"
    )
    parser.add_argument(
        "--prepare",
        nargs="+",
        help="只预处理，指定 base、moneyflow、financial、个股组名或单独指定 audit_prices，不切换发布版本",
    )
    parser.add_argument("--years", nargs="+", help="仅预处理指定年份的大体量组")
    parser.add_argument(
        "--inventory",
        nargs="*",
        help="只读盘点第二版源分区，可列出分区源名，留空时盘点全部",
    )
    parser.add_argument(
        "--only-gaps",
        action="store_true",
        help="只列出含空分区、已确认无数据或存在阻塞项的源",
    )
    parser.add_argument(
        "--hashes", action="store_true", help="盘点时加验原始文件摘要，耗时较长"
    )


def run(args):
    inspect = getattr(args, "inventory", None)
    if inspect is not None:
        if (
            not args.extended
            or args.years
            or args.prepare
            or args.output_root is not None
        ):
            raise ValueError("--inventory 只与 --extended 盘点选项配合使用")
        from .field_sources import inspect_sources

        return inspect_sources(
            Data(args.root, stock_fields="raw"),
            inspect,
            only_gaps=args.only_gaps,
            hashes=args.hashes,
        )
    if getattr(args, "only_gaps", False) or getattr(args, "hashes", False):
        raise ValueError("--only-gaps 和 --hashes 需配合 --inventory")
    data = Data(args.root, stock_fields="raw")
    root = args.output_root if args.output_root is not None else args.root
    if (args.prepare or args.years) and not args.extended:
        raise ValueError("--prepare 和 --years 仅用于 --extended")
    if args.years and not args.prepare:
        raise ValueError("--years 仅用于 --prepare")
    if args.prepare:
        if "audit_prices" in args.prepare:
            if args.prepare != ["audit_prices"] or args.years:
                raise ValueError("audit_prices 按全期单独预处理")
            from .field_price_stage import prepare_prices

            return prepare_prices(data, root)
        from .field_stage import prepare

        return prepare(data, root, args.prepare, args.years)
    if args.extended:
        from .field_release import publish

        return publish(data, root)
    return export(data, root)
