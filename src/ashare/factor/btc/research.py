"""仅在挖掘期扫描小时因子，日频正式检验复用 Study 的试验身份和闸门。"""

from itertools import product

import numpy as np
import panelops

from ashare.data.crypto.storage import digest, encoded
from ashare.factor import Evaluator
from ashare.factor.prediction import information_coefficient

from .expressions import VERSION, HourlyPanel, unique

TARGETS = ("return", "volatility", "downside")


def record(study, kind, specs):
    """探索计入总尝试数，不能作为深评缓存或名单凭证。"""
    cfg = study.settings
    identity = [VERSION, kind, cfg.value["symbol"], cfg.dates_hash]
    tests = [digest(encoded([*identity, spec])) for spec in specs]
    with study.ledger.locked():
        study.ledger.records()
        study.ledger.append(
            "mining",
            "exploration",
            test_hash=digest(encoded(tests)),
            tests=tests,
            kind=kind,
            specs=specs,
            data_versions=study.data_versions,
        )


def _labels(panel, horizon, target):
    """时刻 i 的信息到 i+1 开盘可用；窗口含 i+1 到 i+h 的结算。"""
    frame = panel.frame
    price = frame["open"].to_numpy()
    valid = panel.good & np.isfinite(price) & (price > 0)
    out = np.full(len(price), np.nan)
    if len(price) < horizon + 2:
        return out
    left = np.arange(1, len(price) - horizon)
    right = left + horizon
    count = np.r_[0, np.cumsum(~valid)]
    ok = count[right + 1] == count[left]
    entry = price[left]
    with np.errstate(invalid="ignore", divide="ignore"):
        if target == "downside":
            low = frame["low"].to_numpy()
            minimum = panelops.ts_min(
                np.where(low > 0, low, np.nan)[:, None], horizon, min_periods=horizon
            )
            y = np.maximum(0, 1 - minimum[right - 1, 0] / entry)
        else:
            if target == "return":
                rate = frame["funding_rate"].to_numpy()
                values = np.where(
                    np.isnan(rate), 0, rate * frame["funding_price"].to_numpy()
                )
            else:
                values = np.square(np.diff(np.log(price)))
            # 缺失的结算价格或行情只污染跨越该缺口的窗口。
            total = panelops.ts_sum(values[:, None], horizon, min_periods=horizon)[
                right - 1, 0
            ]
            y = (
                (price[right] - entry - total) / entry
                if target == "return"
                else np.sqrt(np.maximum(total, 0))
            )
    out[left - 1] = np.where(ok & np.isfinite(y), y, np.nan)
    return out


def _choose(rows, values, top, max_corr):
    ranked = sorted(rows, key=lambda r: (-abs(r["ic"]), r["digest"]))
    chosen = []
    for row in ranked:
        if max_corr < 1:
            corr = [
                information_coefficient(
                    values[row["digest"]], values[prior["digest"]], method="pearson"
                )
                for prior in chosen
            ]
            if any(not np.isfinite(c) or abs(c) > max_corr for c in corr):
                continue
        chosen.append(row)
        if len(chosen) == top:
            break
    return chosen


def sweep(
    study,
    candidates,
    *,
    horizons=(1, 4, 24, 168),
    targets=("return",),
    top=10,
    min_samples=100,
    max_corr=1.0,
):
    """按目标和小时期限分别给出有符号 Rank IC，排序取绝对值。"""
    candidates = unique(candidates)
    horizons, targets = tuple(horizons), tuple(targets)
    if not horizons or any(type(h) is not int or h < 1 for h in horizons):
        raise ValueError("持有小时数必须为正整数")
    if not targets or set(targets) - set(TARGETS):
        raise ValueError(f"目标须为 {TARGETS}")
    if (
        type(top) is not int
        or top < 1
        or type(min_samples) is not int
        or min_samples < 3
        or not 0 <= max_corr <= 1
    ):
        raise ValueError("top、min_samples 或 max_corr 非法")
    panel = HourlyPanel(study.view())
    lo, hi = study.settings.bounds("mining")
    period = (panel.dates >= lo) & (panel.dates < hi)
    unavailable, active = [], {}
    for c in candidates:
        missing = sorted(c.expression.fields - set(panel.frame.columns))
        if missing:
            unavailable.append(dict(name=c.name, missing=missing))
        else:
            active[c.expression.digest] = c
    if not active:
        raise ValueError(
            f"没有可计算的因子，缺少字段 {sorted({k for r in unavailable for k in r['missing']})}"
        )
    groups = list(product(dict.fromkeys(targets), dict.fromkeys(horizons)))
    labels = {k: _labels(panel, k[1], k[0])[period] for k in groups}
    specs = [[key, target, h] for key in active for target, h in groups]
    record(study, "hourly", specs)
    ranked = {k: [] for k in groups}
    values = {}
    nodes = {key: c.expression for key, c in active.items()}
    for key, raw in Evaluator().evaluate_many(nodes, panel):
        x = raw[period, 0]
        if max_corr < 1:
            values[key] = x
        for group, y in labels.items():
            n = int(np.count_nonzero(np.isfinite(x) & np.isfinite(y)))
            if n < min_samples:
                continue
            ic = information_coefficient(x, y)
            if np.isfinite(ic):
                ranked[group].append(dict(**active[key].describe(), ic=ic, n=n))
    return dict(
        stage="mining",
        data_version=study.data_version,
        available=len(active),
        unavailable=unavailable,
        tests=len(specs),
        attempts=study.summary()["attempts"],
        groups=[
            dict(
                target=k[0],
                hours=k[1],
                eligible=len(rows),
                items=_choose(rows, values, top, max_corr),
            )
            for k, rows in ranked.items()
        ],
    )


def evaluate(study, candidates):
    """正式日频检验。返回检验身份，可用于随后冻结名单。"""
    results = []
    for c in unique(candidates):
        result = study.evaluate(c.factor)
        results.append(
            dict(
                **c.describe(),
                test_hash=result["test_hash"],
                n=result["n"],
                ic=result["descriptive"]["spearman"],
                t=result["t"],
                p=result["p"],
                reason=result.get("reason"),
            )
        )
    summary = study.summary()
    for item in results:
        item["q"] = summary["q"][item["test_hash"]]
    return dict(
        stage="mining",
        data_version=study.data_version,
        attempts=summary["attempts"],
        items=results,
    )
