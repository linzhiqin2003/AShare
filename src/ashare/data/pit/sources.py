"""合并财报字段与 Tushare 补抓。下载批次与原始日更库隔离。"""

import asyncio
import hashlib
import json
import os
import re
import uuid
from pathlib import Path

import polars as pl

from ..sources.tushare import Tushare

KEYS = (
    "ts_code",
    "end_date",
    "ann_date",
    "f_ann_date",
    "report_type",
    "comp_type",
    "update_flag",
)
ITEMS = {
    "income": (
        "revenue",
        "oper_cost",
        "operate_profit",
        "n_income",
        "n_income_attr_p",
        "sell_exp",
        "admin_exp",
        "fin_exp",
        "assets_impair_loss",
        "rd_exp",
    ),
    "cashflow": (
        "n_cashflow_act",
        "c_pay_acq_const_fiolta",
        "c_fr_sale_sg",
        "c_paid_goods_s",
        "n_cashflow_inv_act",
        "n_cash_flows_fnc_act",
    ),
    "balancesheet": (
        "total_assets",
        "total_liab",
        "money_cap",
        "accounts_receiv",
        "inventories",
        "acct_payable",
        "contract_liab",
        "total_cur_assets",
        "total_cur_liab",
        "total_hldr_eqy_exc_min_int",
        "fix_assets_total",
    ),
}


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_text(path, content):
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}")
    try:
        tmp.write_text(content, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


async def supplement(folder, periods, kinds=("5",), *, source=None):
    """每批使用新目录。中断可续，只有清单完整的批次可用于建库。"""
    folder = Path(folder)
    periods = sorted(set(periods))
    kinds = sorted(set(kinds))
    if (
        not periods
        or not kinds
        or set(kinds) - {"1", "5"}
        or any(not re.fullmatch(r"[0-9]{4}(0331|0630|0930|1231)", p) for p in periods)
    ):
        raise ValueError("需指定季末和报表类型 1 或 5")
    if source is None:
        async with Tushare(rate=65, concurrency=3, retries=3, budget=3000) as client:
            return await supplement(folder, periods, kinds, source=client)
    folder.mkdir(exist_ok=True, parents=True)
    contract = json.dumps(
        dict(periods=periods, kinds=kinds, fields=ITEMS), sort_keys=True
    )
    request = folder / "request.json"
    if request.exists() and request.read_text() != contract:
        raise ValueError("续传参数不符，请指定新目录")
    atomic_text(request, contract)
    results = {}

    async def collect(table):
        cols = KEYS + ITEMS[table]
        for kind in kinds:
            for i, period in enumerate(periods):
                name = f"{table}-{kind}-{period}.parquet"
                output = folder / name
                stamp = output.with_suffix(".json")
                if stamp.is_file():
                    rec = json.loads(stamp.read_text())
                    if digest(output) != rec["sha256"]:
                        raise ValueError(f"批次损坏 {name}")
                else:
                    fetched = await source.fetch(
                        table + "_vip",
                        {"period": period, "report_type": kind},
                        fields=",".join(cols),
                        page_size=2000,
                        timeout=300,
                    )
                    f = fetched.table
                    if len(f) == 0:
                        if kind == "1":
                            raise ValueError(f"空的主表分区 {name}")
                        f = pl.DataFrame(schema=dict.fromkeys(cols, pl.String))
                    if not set(cols).issubset(f.columns) or (
                        len(f)
                        and (
                            set(f["end_date"].to_list()) != {period}
                            or set(f["report_type"].cast(pl.String).to_list()) != {kind}
                        )
                    ):
                        raise ValueError(
                            f"字段、报告期或报表类型不符 {name} {set(cols) - set(f.columns)}"
                        )
                    tmp = output.with_suffix(".part")
                    f.select(cols).with_columns(
                        pl.lit(fetched.fetched_at).alias("_fetched_at")
                    ).write_parquet(tmp)
                    os.replace(tmp, output)
                    rec = dict(
                        sha256=digest(output),
                        rows=len(f),
                        fetched_at=fetched.fetched_at,
                    )
                    atomic_text(stamp, json.dumps(rec, sort_keys=True))
                results[name] = rec
                if i % 10 == 0 or i == len(periods) - 1:
                    print(table, kind, period, i + 1, "/", len(periods), flush=True)

    await asyncio.gather(*(collect(t) for t in ITEMS))
    atomic_text(folder / "batch.json", json.dumps(results, sort_keys=True, indent=2))
    return results
