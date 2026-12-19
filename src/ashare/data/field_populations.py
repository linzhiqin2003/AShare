"""对已准备的数据按交易所和样本末日状态交叉计数。仅作事后覆盖诊断。"""

from collections import defaultdict

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .catalog import FIELDS
from .equity_fields import EQUITY_FIELDS
from .field_support import GROUP_CHECKS, GroupSupport, reference_for
from .moneyflow import FLOW_HELP
from .pit_fields import ALL_PIT

MARKETS = {"SH": "沪市", "SZ": "深市", "BJ": "北交所"}
WIDTH = len(MARKETS) * 2


def _positions(column, axis):
    result = pc.index_in(column, value_set=pa.array(axis, type=column.type))
    if result.null_count:
        raise ValueError("分市场复核遇到面板外坐标")
    return result.to_numpy(zero_copy_only=False)


def _groups(w):
    # 同一市场按末日仍在市、末日不在市排列。禁止用末日状态覆盖历史在市掩码。
    codes = {k: 2 * i for i, k in enumerate(MARKETS)}
    groups = np.array(
        [codes.get(s.rsplit(".", 1)[-1], -1) for s in w.symbols], dtype=np.int32
    )
    if (groups < 0).any():
        raise ValueError("沪深京以外的证券无法进行分市场覆盖核查")
    return groups + (~w.listed[-1]).astype(np.int32)


def _daily(path, names, symbols, groups, support=None):
    """用 Arrow 列有效位分组，空值不计入。限制单批有效位的内存占用。"""
    counts = np.zeros((len(names), WIDTH), dtype=np.int64)
    with pq.ParquetFile(path) as file:
        size = min(131072, max(1, 8_000_000 // len(names)))
        columns = ["ts_code", *names]
        if support is not None:
            columns.append("trade_date")
        for f in file.iter_batches(columns=columns, batch_size=size, use_threads=False):
            cols = _positions(f.column(0), symbols)
            labels = groups[cols]
            if support is not None:
                rows = _positions(f.column("trade_date"), support.window.dates)
                support.add(f, rows, cols)
            full = np.bincount(labels, minlength=WIDTH)
            for i in range(len(names)):
                col = f.column(i + 1)
                if col.null_count == len(f):
                    continue
                if not col.null_count:
                    counts[i] += full
                    continue
                valid = col.is_valid().to_numpy(zero_copy_only=False)
                counts[i] += np.bincount(labels[valid], minlength=WIDTH)
    return counts


def _cross_checks(folder, group, names, year, w):
    """只允许一分钟切片取同频统计组的核对列。跨表缺行保留为不可核对。"""
    refs = sorted({reference_for(group, k) for k in names} - set(names))
    if not refs:
        return {}
    if group not in ("minute_1_am", "minute_1_pm", "minute_1_post"):
        raise ValueError(f"{group} 缺少同组核对列")
    frame = pq.read_table(
        folder / f"equity/minute_1/{year}.parquet",
        columns=["trade_date", "ts_code", *refs],
        use_threads=False,
    )
    rows = _positions(frame["trade_date"], w.dates)
    cols = _positions(frame["ts_code"], w.symbols)
    if (
        len(np.unique(rows * len(w.symbols) + cols)) != len(frame)
        or not w.listed[rows, cols].all()
    ):
        raise ValueError("一分钟核对表含重复或非在市证券日")
    result = {}
    for ref in refs:
        out = np.full(w.listed.shape, np.nan)
        out[rows, cols] = frame[ref].to_numpy(zero_copy_only=False)
        result[ref] = out
    return result


def _fiscal(path, sample, groups):
    """财报按有效区间的起止日做差分，跨年按实际在市交易日分摊。"""
    w = sample.w
    f = pq.read_table(
        path, columns=["ts_code", "first_date", "last_date"], use_threads=False
    )
    if not len(f):
        return np.zeros((len(sample.windows), WIDTH), dtype=np.int64)
    a, b = (_positions(f[k], w.dates) for k in ("first_date", "last_date"))
    labels = groups[_positions(f["ts_code"], w.symbols)]
    size = (len(w.dates) + 1) * WIDTH
    delta = np.bincount(a * WIDTH + labels, minlength=size) - np.bincount(
        (b + 1) * WIDTH + labels, minlength=size
    )
    cumulative = delta.reshape(-1, WIDTH).cumsum(axis=0)
    starts = np.array([span[0] for span in sample.limits.values()])
    return np.add.reduceat(cumulative[:-1], starts, axis=0)


def _rate(n, d):
    return round(int(n) / int(d), 10) if d else None


def diagnostic(valid, denominators):
    """仅在同年同市场两组都有样本时比较。零分母保留为空。"""
    counts = np.asarray(valid, dtype=np.int64).reshape(-1, len(MARKETS), 2)
    base = np.asarray(denominators, dtype=np.int64).reshape(-1, len(MARKETS), 2)
    if counts.shape != base.shape or (counts < 0).any() or (counts > base).any():
        raise ValueError("分市场有值数超出在市分母")
    weights = base.min(axis=2)
    total = int(weights.sum())
    rates = np.divide(
        counts, base, where=base > 0, out=np.zeros_like(counts, dtype=np.float64)
    )
    # 统一权重后比较，避免两组股票上市年份或所属市场的构成差异主导结果。
    pooled = (rates * weights[:, :, None]).sum(axis=(0, 1)) / total if total else None
    gap = round(float(pooled[1] - pooled[0]), 10) if total else None
    if total < 10000:
        flag = "可比权重不足一万"
    elif gap <= -0.20:
        flag = "末日不在市组低至少20个百分点"
    elif gap >= 0.20:
        flag = "末日不在市组高至少20个百分点"
    else:
        flag = "差距不足20个百分点"
    per_market = {}
    for i, market in enumerate(MARKETS.values()):
        per_market[market + "覆盖率"] = _rate(counts[:, i].sum(), base[:, i].sum())
    return per_market | {
        "同年同市场比较权重": total,
        "末日仍在市组可比覆盖率": round(float(pooled[0]), 10) if total else None,
        "末日不在市组可比覆盖率": round(float(pooled[1]), 10) if total else None,
        "末日不在市组覆盖差": gap,
        "末日状态事后诊断": flag,
    }


class Populations:
    def __init__(self, sample):
        self.years = list(sample.windows)
        self.index = _groups(sample.w)
        self.base = np.zeros((len(self.years), WIDTH), dtype=np.int64)
        for i, w in enumerate(sample.windows.values()):
            self.base[i] = np.bincount(
                self.index, weights=w.listed.sum(axis=0), minlength=WIDTH
            )
        self.counts = {}
        self.support = defaultdict(dict)

    def append(self, score, annual):
        name = score["字段"]
        valid = self.counts[name]
        if [row["年份"] for row in annual] != self.years:
            raise ValueError(f"{name} 分市场核查的年度不一致")
        for i, row in enumerate(annual):
            pop, hit = self.base[i], valid[i]
            if int(pop.sum()) != row["在市格数"] or int(hit.sum()) != row["有值格数"]:
                raise ValueError(
                    f"{name}/{self.years[i]} 分市场有值数或分母与全市场不符"
                )
            for j, market in enumerate(MARKETS.values()):
                a, b = 2 * j, 2 * j + 1
                row[market + "在市格数"] = int(pop[a] + pop[b])
                row[market + "有值"] = int(hit[a] + hit[b])
                row[market + "末日不在市组格数"] = int(pop[b])
                row[market + "末日不在市组有值"] = int(hit[b])
        score.update(diagnostic(valid, self.base))


def populations(data, sample, folder, names):
    """同一遍读表统计两个独立口径。末日状态不参与逐格核对、分级和字段输入。"""
    report = Populations(sample)
    daily = defaultdict(list)
    base = []
    shape = report.base.shape
    for k in names:
        if k in ALL_PIT:
            report.counts[k] = _fiscal(
                folder / f"financial/{k}.parquet", sample, report.index
            )
            continue
        if k in FIELDS:
            base.append(k)
        elif k in FLOW_HELP:
            daily["moneyflow"].append(k)
        else:
            daily["equity/" + EQUITY_FIELDS[k].group].append(k)
        report.counts[k] = np.zeros(shape, dtype=np.int64)
    for i, (year, w) in enumerate(sample.windows.items()):
        if base:
            p = data.panel(base, w.start, w.end, include_actions=False)
            if not np.array_equal(p.dates, w.dates) or not np.array_equal(
                p.symbols, w.symbols
            ):
                raise ValueError("基础面板分市场核查坐标不一致")
            for k in base:
                hits = (np.isfinite(p[k]) & w.listed).sum(axis=0)
                report.counts[k][i] = np.bincount(
                    report.index, weights=hits, minlength=WIDTH
                )
            del p
        for group, fields in daily.items():
            path = folder / f"{group}/{year}.parquet"
            key = group.removeprefix("equity/")
            support = None
            if key in GROUP_CHECKS:
                refs = _cross_checks(folder, key, fields, year, w)
                support = GroupSupport(key, fields, sample, year, refs)
            counts = _daily(path, fields, w.symbols, report.index, support)
            if support is not None:
                for k, values in zip(fields, support.totals, strict=True):
                    report.support[k][year] = values
            for k, v in zip(fields, counts, strict=True):
                report.counts[k][i] = v
    return report
