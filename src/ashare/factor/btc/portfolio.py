"""单标的滚动组合。每折仅以已结算的过去数据估计参数。"""

from dataclasses import dataclass

import numpy as np

from ashare.data.crypto.timeutil import DAY, HOUR
from ashare.factor import Evaluator
from ashare.factor.prediction import information_coefficient, purged_walk_forward
from ashare.factor.timing import backtest
from ashare.factor.timing.inference import labels

from .expressions import HourlyPanel, unique
from .research import record

METHODS = ("equal", "ic", "ridge")


def _standardize(train, test):
    good = np.isfinite(train)
    n = good.sum(axis=0)
    mu = np.where(good, train, 0).sum(axis=0) / np.maximum(n, 1)
    center = np.where(good, train - mu, 0)
    scale = np.sqrt((center * center).sum(axis=0) / np.maximum(n - 1, 1))
    active = (n >= 3) & (scale > 0) & np.isfinite(scale)
    divisor = np.where(active, scale, 1)
    return (
        center / divisor,
        np.where(np.isfinite(test), (test - mu) / divisor, 0),
        active,
    )


def _fit(train, y, test, method, penalty):
    z, query, active = _standardize(train, test)
    w = np.zeros(train.shape[1])
    if method == "equal":
        w[active] = 1
    elif method == "ic":
        for j in np.flatnonzero(active):
            ic = information_coefficient(train[:, j], y)
            if np.isfinite(ic):
                w[j] = ic
    else:
        good = np.isfinite(y) & np.any(np.isfinite(train[:, active]), axis=1)
        if good.sum() >= 3 and np.std(y[good]) > 0:
            features = z[good][:, active]
            target = y[good] - y[good].mean()
            gram = features.T @ features
            w[active] = np.linalg.solve(
                gram + penalty * np.eye(len(gram)), features.T @ target
            )
    total = np.abs(w).sum()
    if total:
        w /= total
    return query @ w, w


@dataclass(frozen=True)
class Combination:
    """只含滚动预测段，available_at 对应可下单时刻。"""

    available_at: np.ndarray
    positions: np.ndarray
    report: dict


def combine(
    study,
    candidates,
    *,
    method="equal",
    train_days=365,
    refit_days=30,
    penalty=1.0,
    long_only=False,
):
    """仅在挖掘期滚动估计并用真实规则回测。验证与确认必须另走原有名单流程。"""
    candidates = unique(candidates)
    if method not in METHODS or type(long_only) is not bool:
        raise ValueError("组合方式或多空开关无效")
    if (
        type(train_days) is not int
        or train_days < 3
        or type(refit_days) is not int
        or refit_days < 1
    ):
        raise ValueError("训练期至少三天，更新周期须为正整数天")
    if type(penalty) not in (int, float) or not np.isfinite(penalty) or penalty <= 0:
        raise ValueError("岭回归惩罚须大于零")
    cfg = study.settings.value
    start, end = study.settings.bounds("mining")
    horizon = cfg["horizon"]
    panel = HourlyPanel(study.view())
    keep = (panel.dates >= start) & (panel.dates % DAY == cfg["trade_hour"] * HOUR)
    at = panel.dates[keep]
    if len(at) <= train_days + horizon:
        raise ValueError("挖掘期没有足够的滚动预测日期")
    if at[-1] + DAY < end:
        raise ValueError("挖掘期结尾缺少小时面板")
    splits = purged_walk_forward(
        len(at), train_size=train_days, test_size=refit_days, horizon=horizon
    )
    spec = dict(
        method=method,
        train_days=train_days,
        refit_days=refit_days,
        trade_hour=cfg["trade_hour"],
        horizon=horizon,
        long_only=long_only,
        digests=[c.expression.digest for c in candidates],
    )
    if method == "ridge":
        spec["penalty"] = float(penalty)
    # 加权方式均对列置换对称，改变展示顺序不产生新试验。
    record(study, "combination", [{**spec, "digests": sorted(spec["digests"])}])
    x = np.column_stack(
        [
            v[keep, 0]
            for _, v in Evaluator().evaluate_many(
                [c.expression for c in candidates], panel
            )
        ]
    )
    sample = labels(study._dataset, (at, x[:, 0]), study.settings, "mining")
    if not np.array_equal(sample["entries"], at):
        raise ValueError("日历不完整，拒绝压缩缺失日期")
    y = sample["y"]
    pos = np.zeros(len(at))
    folds = []
    for train, test in splits:
        score, w = _fit(x[train], y[train], x[test], method, penalty)
        pos[test] = np.clip(score, 0 if long_only else -1, 1)
        folds.append(
            dict(
                last_exit=int(at[train[-1]] + horizon * DAY),
                first_signal=int(at[test[0]]),
                days=len(test),
                weights=w.tolist(),
            )
        )
    if not any(any(row["weights"]) for row in folds):
        raise ValueError("所有训练折均无有效权重，请检查数据覆盖和常数因子")
    idx = splits[0].test_idx[0]
    at, pos = at[idx:], pos[idx:]
    # daily_targets 只接受左端日标，减一天后交给适配器做唯一移位。
    strategies = backtest.compare(
        study._dataset, study.settings, (at - DAY, pos[:, None]), int(at[0]), end
    )
    report = dict(
        stage="mining",
        data_version=study.data_version,
        settings=spec,
        factors=[c.describe() for c in candidates],
        folds=folds,
        strategies=strategies,
        days=len(at),
        attempts=study.summary()["attempts"],
    )
    return Combination(at, pos, report)
