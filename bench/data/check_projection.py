"""按研究员实际的非整年窗口、非排序股票池，逐列比较来源回放和发布包。"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

import ashare.data as ad
from ashare.data.catalog import FIELDS, SYMBOL_ALIASES
from ashare.data.equity_fields import GROUPS
from ashare.data.equity_read import Window, data_block
from ashare.data.moneyflow import FLOW_HELP, flow_arrays
from ashare.data.pit import PITMatrix
from ashare.data.pit_fields import ALL_SPECS, RATIOS
from ashare.data.stock_fields import EXTENDED, Published, PublishedMatrix
from ashare.paths import dataset_dir


def subset(data, step):
    """固定步长逆序抽样，额外纳入各市场、上市更名、银行与非银行证券。"""
    if step < 1:
        raise ValueError("抽样步长必须为正")
    axis = data._meta["symbols"]
    active = set(axis[::-step])
    active.update(a["new"] for a in SYMBOL_ALIASES)
    active.update(
        (
            "000001.SZ",
            "000004.SZ",
            "000858.SZ",
            "300750.SZ",
            "600000.SH",
            "600519.SH",
            "601318.SH",
            "688981.SH",
            "920799.BJ",
            "920819.BJ",
        )
    )
    return [k for k in reversed(axis) if k in active]


def _arrays(panel, frame, fields):
    day = {d: i for i, d in enumerate(panel.dates)}
    code = {s: i for i, s in enumerate(panel.symbols)}
    d = np.array([day[x] for x in frame["trade_date"]], dtype=np.int64)
    c = np.array([code[x] for x in frame["ts_code"]], dtype=np.int64)
    if not panel["is_listed"][d, c].all() or len(np.unique(d * len(code) + c)) != len(
        d
    ):
        raise ValueError(f"{fields[0]} 投影出现非在市行或重复值")
    for name in fields:
        out = np.full(panel.shape, np.nan)
        out[d, c] = frame[name].to_numpy()
        yield out


def _measure(a, b, group, field, *, aggregate=False):
    if a.shape != b.shape or a.dtype != b.dtype:
        raise ValueError(f"{group}/{field} 形状或类型不一致")
    finite = np.isfinite(a)
    if np.isinf(a).any() or np.isinf(b).any():
        raise ValueError(f"{group}/{field} 发现无穷值")
    common = finite & np.isfinite(b)
    exact = int(np.count_nonzero(common & (a != b)))
    # 分组求和与加权均值受并行归约顺序影响。缺失分布、财报与资金流逐格严格相等。
    bad = (
        int(np.count_nonzero(common & ~np.isclose(a, b, rtol=1e-12, atol=1e-12)))
        if aggregate and exact
        else exact
    )
    return Counter(
        fields=1,
        cells=int(a.size),
        finite=int(finite.sum()),
        missing_diff=int(np.count_nonzero(finite != np.isfinite(b))),
        value_diff=bad,
        roundoff=exact - bad,
    )


def compare(
    data, release, *, start=None, end=None, step=53, groups=None, verbose=False
):
    """只汇总计数，异常日志定位到字段，不输出用户行情或账户信息。"""
    release.require()
    if (
        release.meta["format"] != EXTENDED
        or release.meta["panel_version"] != data.version
    ):
        raise ValueError("基础面板或数据格式不符")
    selected = (
        list(dict.fromkeys(groups))
        if groups
        else ["base", "moneyflow", "financial", *GROUPS]
    )
    unknown = set(selected) - {"base", "moneyflow", "financial", *GROUPS}
    if unknown:
        raise ValueError(f"未知字段组 {sorted(unknown)}")
    calendar = np.array(data._meta["dates"], dtype="U8")
    symbols = subset(data, step)
    panel = data.panel(
        ["is_listed", "has_quote", "amount"], start, end, symbols, include_actions=False
    )
    if not all(panel.shape) or panel.symbols.tolist() != symbols:
        raise ValueError("检查窗口为空或股票投影顺序错误")
    window = Window(calendar, panel.dates, panel.symbols, panel["is_listed"])
    archive = data._research
    errors, metrics = {}, {}
    total = Counter()

    def check(name, a, b, *, aggregate=False):
        stats = _measure(a, b, group, name, aggregate=aggregate)
        row.update(stats)
        total.update(stats)
        if stats["missing_diff"] or stats["value_diff"]:
            errors[name] = stats

    for group in selected:
        if verbose:
            print(group, file=sys.stderr, flush=True)
        row = metrics[group] = Counter()
        if group == "base":
            # cn-fields 与 cn-panel 共享基础行情。以完整母轴取子集，核实读者乱序投影。
            full = data.panel(
                list(FIELDS), window.start, window.end, include_actions=False
            )
            scoped = data.panel(
                list(FIELDS), window.start, window.end, symbols, include_actions=False
            )
            positions = {k: i for i, k in enumerate(full.symbols)}
            ix = [positions[k] for k in symbols]
            for name in FIELDS:
                mask = panel["is_listed"]
                check(name, full[name][:, ix][mask], scoped[name][mask])
            del full, scoped
        elif group == "moneyflow":
            keys = list(FLOW_HELP)
            raw = flow_arrays(archive, panel, keys, "disclosed")
            saved = release.flows(panel, keys)
            for name in keys:
                check(name, raw[name], saved[name])
        elif group == "financial":
            by_source = {}
            for name, spec in ALL_SPECS.items():
                by_source.setdefault(spec.stream[0], []).append(name)
            for keys in [*by_source.values(), list(RATIOS)]:
                left = PITMatrix(
                    archive, panel, keys, "disclosed", 270, {}, full_width=False
                )
                right = PublishedMatrix(release, panel, keys)
                for name in keys:
                    check(name, left[name], right[name])
                del left, right
        else:
            g = GROUPS[group]
            keys = list(g.items)
            # 不沿用导出分块。跨节日和跨年核对短窗口预热、证券过滤和上年末的可见信息。
            f = data_block(archive, window, g, keys)
            saved = release.equity(g, window, keys)
            for k, x, y in zip(
                keys, _arrays(panel, f, keys), _arrays(panel, saved, keys), strict=True
            ):
                check(k, x, y, aggregate=True)
            del f, saved
            for source in g.sources:
                archive._sources.pop(source, None)
    return dict(
        version=release.version,
        first=window.start,
        last=window.end,
        shape=panel.shape,
        totals=total,
        groups=metrics,
        errors=errors,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True, help="采集数据根目录")
    p.add_argument(
        "--fields-root", type=Path, required=True, help="待检查的下载版根目录"
    )
    p.add_argument("--start", default="20240927")
    p.add_argument("--end", default="20241115")
    p.add_argument("--step", type=int, default=53)
    p.add_argument("--groups", nargs="+")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()
    data = ad.open(args.root, stock_fields="raw")
    release = Published(
        dataset_dir("cn", root=args.fields_root) / "stock_fields", data._meta
    )
    release.require()
    if release.meta["research_version"] != data.research_version:
        raise ValueError("档案或研究口径已变化，无法复核相同版本")
    out = compare(
        data,
        release,
        start=args.start,
        end=args.end,
        step=args.step,
        groups=args.groups,
        verbose=args.verbose,
    )
    print(json.dumps(out, ensure_ascii=False, allow_nan=False))
    if out["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
