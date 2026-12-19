"""只读逐格比较本地回放与实际下载版。报告只输出分组计数和字段名。"""

import argparse
import json
from pathlib import Path

import numpy as np

import ashare.data as ad
from ashare.data.moneyflow import FLOW_HELP
from ashare.data.pit_fields import PIT_HELP
from ashare.data.stock_fields import validate_release


def compare(original, download, *, verbose=False):
    if original.version != download.version:
        raise ValueError("基础面板不一致")
    ver = download.research_version
    source = download._published
    if source is None:
        raise ValueError("需要明确指定下载版")
    meta = validate_release(source.folder, ver)
    if meta["research_version"] != original.research_version:
        raise ValueError("下载版的回放版本与源档案不匹配")
    totals = {}
    errors = []

    def check(group, names, first=None, last=None, symbols=None):
        left = original.panel(names, first, last, symbols, include_actions=False)
        right = download.panel(names, first, last, symbols, include_actions=False)
        if not np.array_equal(left.dates, right.dates) or not np.array_equal(
            left.symbols, right.symbols
        ):
            raise ValueError(f"{group} 交易日或证券不一致")
        row = totals.setdefault(
            group, dict(cells=0, finite=0, missing_diff=0, value_diff=0)
        )
        for pos, name in enumerate(names):
            a, b = left[name], right[name]
            if a.dtype != b.dtype or a.shape != b.shape or b.flags.writeable:
                raise ValueError(f"{name} 类型、形状或只读属性不一致")
            row["cells"] += int(a.size)
            missing = 0
            different = 0
            for i in range(0, len(a), 256):
                x, y = a[i : i + 256], b[i : i + 256]
                valid = np.isfinite(x)
                row["finite"] += int(valid.sum())
                missing += int(np.count_nonzero(np.isnan(x) != np.isnan(y)))
                different += int(
                    np.count_nonzero((x != y) & ~(np.isnan(x) | np.isnan(y)))
                )
            if missing or different:
                errors.append(
                    dict(
                        group=group,
                        name=name,
                        first=first,
                        last=last,
                        missing=missing,
                        different=different,
                    )
                )
            row["missing_diff"] += missing
            row["value_diff"] += different
            if verbose and (pos + 1) % 20 == 0:
                import sys

                print(group, first, pos + 1, flush=True, file=sys.stderr)
            del a, b

    check("base", original.fields())
    # 逐表读取复用稀疏的财政报告期索引，同时限制大面板的临时内存。
    from ashare.data.catalog import FINANCIAL
    from ashare.data.pit_fields import PIT_FIELDS, RATIOS

    for table in FINANCIAL:
        check(
            "financial", [k for k, spec in PIT_FIELDS.items() if spec.source == table]
        )
    check("financial", list(RATIOS))
    for year in meta["years"]:
        dates = [d for d in original._meta["dates"] if d.startswith(year)]
        check("flows", list(FLOW_HELP), dates[0], dates[-1])
    # 非单调投影、停牌、季报公布窗口和相邻端点裁剪。
    dates = original._meta["dates"]
    end = min(max("20241031", dates[0]), dates[-1])
    start = max(dates[0], "20240930") if end >= "20240930" else dates[0]
    check(
        "projection",
        [*PIT_HELP, *FLOW_HELP, "close"],
        start,
        end,
        original._meta["symbols"][::-197],
    )
    return dict(
        version=ver, source=original.research_version, groups=totals, errors=errors
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--download", type=Path, required=True)
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()
    result = compare(
        ad.open(args.root, stock_fields="raw"),
        ad.open(args.download, stock_fields="published"),
        verbose=args.verbose,
    )
    print(json.dumps(result, ensure_ascii=False))
    if result["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
