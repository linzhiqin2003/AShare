"""共用同一份时点券池和账户规则的单因子、模板与批量检验。"""

from dataclasses import asdict

import numpy as np
import panelbt
import panelops

from ashare.backtest.cb import _rebalance_rows
from ashare.data import cb_market
from ashare.factor import Evaluator, field
from ashare.factor.evaluate import _clean, ic_summary
from ashare.factor.groupbt.portfolio import assign_groups, group_targets
from ashare.factor.stats import adjust
from ashare.platform.language import parse

from .inputs import FIELDS, OPTION, STOCK, CBConfig, CBInputs
from .labels import forward_returns

MAX_TRIALS = 64
DEFAULT = CBConfig()


def expand(expressions, *, limit=MAX_TRIALS):
    """沿用受限表达式语法，隔离股票因子注册表。相同计算图只测一次。"""
    if type(limit) is not int or not 1 <= limit <= MAX_TRIALS:
        raise ValueError(f"单批上限应在 1–{MAX_TRIALS} 之间")
    nodes = {k: field(k) for k in FIELDS}
    if isinstance(expressions, str):
        expressions = [expressions]
    unique = {}
    requested = 0
    for source in expressions:
        if not isinstance(source, str):
            raise ValueError("转债因子表达式须为文本")
        for v in parse(source, factors={}, field_nodes=nodes):
            requested += 1
            if requested > limit:
                raise ValueError(f"单批最多展开 {limit} 个候选")
            if not v.expression.fields or not v.expression.fields <= FIELDS.keys():
                raise ValueError("转债表达式须且只能使用转债研究字段")
            unique.setdefault(v.expression.digest, v)
    if not unique:
        raise ValueError("请提供转债因子表达式")
    return requested, list(unique.values())


def _summary(result, benchmark=None, *, curves):
    summary = panelbt.metrics.summarize(result, benchmark=benchmark)
    summary.update(
        final_nav=result.nav[-1],
        coupon_cash=(result.dividend_gross - result.dividend_tax).sum(),
    )
    if curves:
        summary["nav"] = result.nav
    return summary


def _neutralize(values, pool, exposures):
    x = np.ascontiguousarray(np.where(pool & np.isfinite(values), values, np.nan))
    if not exposures:
        return x
    residual = panelops.cs_neutralize(x, exposures=exposures, mask=pool)
    # 暴露解释了全部截面时不能用浮点残差选券。
    valid = np.isfinite(residual)
    scale = np.max(np.abs(x), axis=1, initial=0, where=valid)
    amplitude = np.max(np.abs(residual), axis=1, initial=0, where=valid)
    keep = (valid.sum(axis=1) > len(exposures) + 1) & (amplitude > 1e-12 * scale)
    return np.where(keep[:, None], residual, np.nan)


class CBStudy:
    """按区间固定行情、券池和多期收益。日收益与分组组合净值均按原面板日历返回。"""

    def __init__(self, funds, config=DEFAULT, *, stocks=None):
        self.config = config
        self.inputs = CBInputs(funds, config, stocks)
        self.pool = self.inputs.pool
        self.dates = self.inputs.dates
        self.cm = cb_market(
            funds,
            start=config.start,
            end=config.end,
            exec="open",
            include_coupons=True,
            exit_on_notice=True,
        )
        if not (
            np.array_equal(self.dates, self.cm.dates)
            and np.array_equal(self.inputs.symbols, self.cm.symbols)
        ):
            raise ValueError("转债行情和信号轴不一致")
        # 到期公告也会关闭买入资格。只从公告后第一行起移出信号池。
        self.pool &= np.arange(len(self.dates))[:, None] < self.cm.exit_rows
        self.orders = np.asarray(
            _rebalance_rows(self.dates, config.rebalance), dtype=int
        )
        if not len(self.orders) or len(self.dates) <= max(config.horizons) + 1:
            raise ValueError("区间不能覆盖调仓或最长持有期")
        self.exposures = self.inputs.exposures()
        self.labels = {
            h: forward_returns(
                self.cm, self.pool, h, max_carry=config.max_carry, tax=config.tax
            )
            for h in config.horizons
        }
        self.costs = self.cm.costs(
            commission_rate=config.commission, slippage=config.slippage
        )
        self.account = self.cm.config(
            initial_cash=config.capital,
            coupon_tax_rate=config.tax,
            record_trades=False,
            record_positions=False,
            carry_blocked=True,
        )

    def _targets(self, weights):
        # 权重仅在此处从信号日移至下一交易日，未调仓行维持原仓。
        while np.any(excess := weights.sum(axis=1) > 1.0):
            weights[excess] = np.nextafter(weights[excess], 0.0)
        dense = np.full(self.cm.shape, np.nan)
        dense[self.orders] = weights
        return self.cm.targets(dense)

    def _portfolios(self, scores, curves):
        g = self.config.groups
        x = scores[self.orders - 1]
        # 仅用信号日决定是否可分组，不能用能否形成未来收益标签来过滤组合。
        usable = np.array([np.unique(row[np.isfinite(row)]).size >= g for row in x])
        if not usable.any():
            return dict(
                group_days=0,
                groups=[],
                benchmark=None,
                warning="没有调仓日满足分组所需的不同因子值数量",
            )
        x[~usable] = np.nan
        ids = assign_groups(x, g)
        targets = [self._targets(group_targets(ids, k)) for k in range(g)]
        # 与分组使用相同的可打分截面和日程。空截面全部清仓，不拿现金对比满仓基准。
        targets.append(self._targets(group_targets(ids >= 0, 1)))
        batch = panelbt.run_batch(
            self.cm.market, targets, self.costs, self.account, threads=2
        )
        base = batch[g]
        return dict(
            group_days=int(usable.sum()),
            benchmark=_summary(base, curves=curves),
            groups=[_summary(batch[i], base.returns, curves=curves) for i in range(g)],
            warning=None
            if usable.all()
            else f"{int((~usable).sum())} 个调仓日无法分组，组合和基准均以清仓为目标",
        )

    def evaluate(self, values, *, curves=False):
        """检验一张已按日期和转债代码排好的分数矩阵，分数越高越优先。"""
        scores = np.asarray(values, dtype=float)
        if scores.shape != self.pool.shape:
            raise ValueError("因子形状与转债面板不匹配")
        scores = _neutralize(scores, self.pool, self.exposures)
        metrics = {}
        for h, label in self.labels.items():
            valid = np.isfinite(scores) & np.isfinite(label.values)
            rank = panelops.rank_ic(scores, label.values)
            ic = panelops.ic(scores, label.values)
            # 按实际最晚退出跨度修正重叠检验。跨越窗口末端的观测已经留空。
            span = max(
                h,
                int(
                    np.max(
                        label.end - np.arange(len(self.dates))[:, None] - 1,
                        where=valid,
                        initial=0,
                    )
                ),
            )
            r = ic_summary(rank, span)
            metrics[str(h)] = dict(
                r,
                observations=int(valid.sum()),
                pearson=ic_summary(ic, span),
                overlap=span,
            )
            if curves:
                metrics[str(h)]["daily_rank_ic"] = rank
        return _clean(
            dict(
                ic=metrics,
                coverage=float(np.isfinite(scores).sum())
                / max(1, int(self.pool.sum())),
                **self._portfolios(scores, curves),
            )
        )

    def research(self, expressions, *, curves=False, limit=MAX_TRIALS):
        requested, variants = expand(expressions, limit=limit)
        return self._run(variants, requested, curves)

    def _run(self, variants, requested, curves):
        items = []
        expressions = [v.expression for v in variants]
        for index, values in Evaluator().evaluate_many(
            expressions, self.inputs, mask=self.pool, memory_limit=256 << 20
        ):
            v = variants[index]
            items.append(
                dict(
                    expression=v.source,
                    id=v.expression.digest,
                    **self.evaluate(values, curves=curves),
                )
            )
        for h in self.config.horizons:
            tests = [item["ic"][str(h)] for item in items]
            for test, p in zip(
                tests,
                adjust([r["p"] if r["p"] is not None else np.nan for r in tests]),
                strict=True,
            ):
                test["holm_p"] = p
        used = set().union(*(e.fields for e in expressions))
        warnings = []
        if used & {
            "bond_floor",
            "bond_premium",
            "model_value",
            "model_gap",
            "credit_spread",
        } or set(self.config.neutralize) & {"debt", "credit"}:
            warnings.append(
                "原始纯债估值方法未公开，信用利差按当前票息近似，不等同于评级。"
            )
        if used & OPTION:
            warnings.append(
                "欧式转股权按面值 100 元近似，不含提前行权、下修、回售或强赎决策。"
            )
        if any(x.endswith("_progress") for x in used):
            warnings.append(
                ("逐券条款" if self.config.clauses else "通用假设情景")
                + "只统计价格条件，不代表实际行权。"
            )
        diagnostic = self.cm.diagnostics
        missing = len(diagnostic["delisted_without_redemption"])
        unpriced = len(diagnostic["redemption_price_missing"])
        if missing or unpriced:
            warnings.append(
                f"全市场面板有 {missing} 只摘牌券缺少有效赎回公告，{unpriced} 只公告缺金额。"
                "若持有至无法定价的摘牌，收益标签留空，组合沿用最后估值，可能偏乐观。"
            )
        if diagnostic["coupon_rate_missing"]:
            warnings.append(
                f"面板中有 {diagnostic['coupon_rate_missing']} 笔周年日缺票面利率，未计票息。"
            )
        stock_used = bool(
            used & (STOCK.keys() | {"stock_return", "stock_volatility"})
            or (used & OPTION and self.config.volatility is None)
        )
        return _clean(
            dict(
                config=asdict(self.config),
                version=self.inputs.version,
                stock_version=self.inputs.stocks.version if stock_used else None,
                first=self.dates[0],
                last=self.dates[-1],
                days=len(self.dates),
                dates=self.dates if curves else None,
                pool_median=np.median(self.pool.sum(axis=1)),
                rebalance_days=len(self.orders),
                labels={h: r.counts for h, r in self.labels.items()},
                diagnostics={
                    k: len(v) if isinstance(v, list) else v
                    for k, v in diagnostic.items()
                },
                requested=requested,
                trials=len(items),
                items=items,
                warnings=warnings,
            )
        )


def research(expressions, config=DEFAULT, *, root=None, curves=False, limit=MAX_TRIALS):
    """批量入口。语法和变体数先校验，再打开本地数据。"""
    from ashare.data import open as open_data

    requested, variants = expand(expressions, limit=limit)
    data = open_data(root)
    return CBStudy(data.funds(), config, stocks=data)._run(variants, requested, curves)
