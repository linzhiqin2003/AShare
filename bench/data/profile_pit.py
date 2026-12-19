"""按真实披露窗口检查可扩展的财报原始数值列。只读，不查询收益，CSV 写到标准输出。"""

import argparse
import sys

import numpy as np
import polars as pl

import ashare.data as ad
from ashare.data.catalog import FINANCIAL, STATEMENTS
from ashare.data.research_verify import MEMBERS


def ratio(n, d):
    return round(int(n) / int(d), 8) if d else None


def profile(ds, sources, start, end, policy="disclosed", company_type="1"):
    base = ds.panel(
        [*MEMBERS, "is_listed"], start=start, end=end, include_actions=False
    )
    if not len(base.dates):
        raise ValueError("区间内没有交易日")
    mask = np.logical_or.reduce([base[k] for k in MEMBERS]) & base["is_listed"]
    years, offsets = np.unique(base.dates.astype("U4"), return_index=True)
    totals = np.add.reduceat(mask.sum(axis=1), offsets)
    total = int(totals.sum())
    result = []
    for source in dict.fromkeys(sources):
        cols = ds.pit_columns(source).to_dicts()
        if not cols:
            raise ValueError(f"{source} 无可检查数值列，请先同步数据")
        print(f"{source}  {len(cols)} 列", file=sys.stderr, flush=True)
        kind = company_type if source in STATEMENTS else None
        specs = {
            "raw_" + c["column"]: ad.PITField(
                source, c["column"], unit="源单位", company_type=kind
            )
            for c in cols
        }
        p = ds.panel(
            specs,
            start=start,
            end=end,
            policy=policy,
            custom=specs,
            include_actions=False,
        )
        for k, info in zip(specs, cols, strict=True):
            a = p[k]
            valid = np.isfinite(a) & mask
            daily = valid.sum(axis=1)
            counts = np.add.reduceat(daily, offsets)
            n = int(counts.sum())
            zero = np.count_nonzero(valid & (a == 0))
            yearly = {
                str(year): ratio(v, d)
                for year, v, d in zip(years, counts, totals, strict=True)
            }
            observed_days = p.dates[daily > 0]
            result.append(
                {
                    "源表": source,
                    "源列": info["column"],
                    "企业类型": kind,
                    "预设字段": " ".join(info["registered"])
                    if kind in (None, "1")
                    else "",
                    "样本股票日": total,
                    "有值股票日": n,
                    "覆盖率": ratio(n, total),
                    "最低年度覆盖率": min(
                        (v for v in yearly.values() if v is not None), default=None
                    ),
                    "有值中零值率": ratio(zero, n),
                    "最早有值交易日": str(observed_days[0]) if n else None,
                    "最晚有值交易日": str(observed_days[-1]) if n else None,
                    **yearly,
                    "起始交易日": str(p.dates[0]),
                    "结束交易日": str(p.dates[-1]),
                    "时点策略": policy,
                    "研究库默认版本": ds.research_version,
                    "自定义面板版本": p.version,
                }
            )
            del a, valid
        del p
    return pl.DataFrame(result, infer_schema_length=None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root")
    parser.add_argument("--start", default="20160101")
    parser.add_argument("--end", default="20241231")
    parser.add_argument(
        "--datasets", nargs="+", choices=FINANCIAL, default=tuple(FINANCIAL)
    )
    parser.add_argument("--company-type", default="1")
    parser.add_argument(
        "--policy", choices=["disclosed", "observed"], default="disclosed"
    )
    args = parser.parse_args()
    table = profile(
        ad.open(args.root),
        args.datasets,
        args.start,
        args.end,
        args.policy,
        args.company_type,
    )
    sys.stdout.write(table.write_csv(include_bom=True))


if __name__ == "__main__":
    main()
