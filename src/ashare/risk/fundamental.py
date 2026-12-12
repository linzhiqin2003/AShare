"""按公开方法实现的基本面因子模型；不是 MSCI 模型的数值复刻。"""

from dataclasses import dataclass

import numpy as np
import portopt

from .data import _listing_ages
from .engine import ew_covariance, ew_variance, factor_covariance
from .kernels import psd
from .window import WindowVariances

STYLE_NAMES = (
    "size",
    "beta",
    "momentum",
    "residual_volatility",
    "nonlinear_size",
    "liquidity",
    "book_to_price",
    "earnings_yield",
)


@dataclass(frozen=True)
class FundamentalConfig:
    industry_codes: tuple[int, ...] = tuple(range(31))
    min_listing_days: int = 60
    min_descriptor_days: int = 20
    winsor_mad: float = 5.0
    beta_window: int = 252
    beta_half_life: float = 63.0
    momentum_window: int = 504
    momentum_skip: int = 21
    momentum_half_life: float = 126.0
    vol_half_life: float = 84.0
    corr_half_life: float = 504.0
    vol_lags: int = 5
    corr_lags: int = 2
    specific_half_life: float = 84.0
    specific_corr_half_life: float = 252.0
    specific_lags: int = 5
    history: int = 1008
    structural_days: int = 252
    shrinkage: float = 0.1
    regime_half_life: float = 42.0
    regime: bool = True
    eigen_simulations: int = 0
    eigen_seed: int = 871
    eigen_scale: float = 1.0
    variance_floor: float = 1e-10
    cold_specific_variance: float = 0.02**2
    cold_factor_variance: float = 0.005**2
    # 特质风险三个指数加权方差：逐日递推（相对误差 ≤1e-12）或每天从头算。
    specific_incremental: bool = True
    specific_reanchor_days: int = 252
    # 行业因子的名字（与 industry_codes 一一对应），因子名为 industry_<名字>；
    # None 时沿用 industry_<编码>。只改名字，不影响任何数值。
    industry_names: tuple[str, ...] | None = None

    def __post_init__(self):
        if (
            len(set(self.industry_codes)) != len(self.industry_codes)
            or -1 in self.industry_codes
        ):
            raise ValueError("industry_codes: 需要唯一编码，-1 保留给未知行业")
        if self.industry_names is not None:
            names = tuple(self.industry_names)
            if (
                len(names) != len(self.industry_codes)
                or len(set(names)) != len(names)
                or any(not isinstance(x, str) or not x or x == "unknown" for x in names)
            ):
                raise ValueError(
                    "industry_names: 需要与 industry_codes 等长、唯一、非空，且不能叫 unknown"
                )
            object.__setattr__(self, "industry_names", names)
        if (
            self.min_listing_days < 1
            or self.min_descriptor_days < 2
            or self.history < 2
            or self.beta_window < 2
            or self.momentum_window < 1
            or self.momentum_skip < 0
            or self.structural_days < 1
            or not isinstance(self.specific_reanchor_days, int)
            or self.specific_reanchor_days < 1
        ):
            raise ValueError("样本窗口过短")
        if not isinstance(self.specific_incremental, bool) or isinstance(
            self.specific_reanchor_days, bool
        ):
            raise ValueError(
                "specific_incremental 须为 bool，specific_reanchor_days 须为整数"
            )
        for name in (
            "beta_half_life",
            "momentum_half_life",
            "vol_half_life",
            "corr_half_life",
            "specific_half_life",
            "specific_corr_half_life",
            "regime_half_life",
            "winsor_mad",
            "variance_floor",
            "cold_specific_variance",
            "cold_factor_variance",
        ):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name}: 必须为正有限值")
        if (
            min(
                self.vol_lags,
                self.corr_lags,
                self.specific_lags,
                self.eigen_simulations,
                self.shrinkage,
            )
            < 0
        ):
            raise ValueError("滞后、模拟次数、收缩参数不能为负")
        if (
            not np.isfinite(self.shrinkage)
            or not np.isfinite(self.eigen_scale)
            or self.eigen_scale < 0
        ):
            raise ValueError("收缩和特征调整参数必须为非负有限数")


def industry_factor_names(config):
    """行业因子名（含末尾的 industry_unknown），顺序与暴露矩阵的列一致。"""
    labels = (
        config.industry_codes
        if config.industry_names is None
        else config.industry_names
    )
    return tuple(f"industry_{x}" for x in labels) + ("industry_unknown",)


def _onehot_groups(industries):
    """若 industries 每行最多一个 1 其余为 0，返回长度 N 的组号（无组为 -1），否则 None。"""
    if industries.ndim != 2 or industries.shape[1] == 0:
        return None
    if industries.dtype == bool:
        counts = industries.sum(axis=1)
        if np.any(counts > 1):
            return None
        ids = np.argmax(industries, axis=1)
        return np.where(counts == 1, ids, -1)
    if not np.all((industries == 0.0) | (industries == 1.0)):
        return None
    counts = np.count_nonzero(industries, axis=1)
    if np.any(counts > 1):
        return None
    ids = np.argmax(industries, axis=1)
    return np.where(counts == 1, ids, -1)


def standardize(
    values, cap, estimation, industries, size=None, limit=5.0, *, group_ids=None
):
    """MAD 截断后，以行业和市值拟合缺失值；最后作估计池标准化。"""
    x = np.asarray(values, dtype=float).copy()
    est = estimation & np.isfinite(cap) & (cap > 0)
    observed = est & np.isfinite(x)
    if not observed.any():
        return np.zeros(len(x))
    med = np.median(x[observed])
    mad = 1.4826 * np.median(np.abs(x[observed] - med))
    if mad > 0:
        x = np.clip(x, med - limit * mad, med + limit * mad)
    missing = ~np.isfinite(x)
    if missing.any():
        n_obs = int(observed.sum())
        if n_obs >= 2:
            gids = _onehot_groups(industries) if group_ids is None else group_ids
            imputed = False
            if gids is not None:
                g_obs = gids[observed]
                if np.all(g_obs >= 0):
                    n_groups = industries.shape[1]
                    x_obs = x[observed]
                    counts = np.bincount(g_obs, minlength=n_groups)
                    has = counts > 0
                    sum_x = np.bincount(g_obs, weights=x_obs, minlength=n_groups)
                    mean_x = np.divide(sum_x, counts, out=np.zeros(n_groups), where=has)
                    g_miss = gids[missing]
                    supported_rel = (g_miss >= 0) & has[np.maximum(g_miss, 0)]
                    if size is None:
                        x_fill = np.empty(len(g_miss), dtype=float)
                        if supported_rel.any():
                            x_fill[supported_rel] = mean_x[g_miss[supported_rel]]
                        if not supported_rel.all():
                            x_fill[~supported_rel] = float(x_obs.mean())
                        x[missing] = x_fill
                        imputed = True
                    else:
                        s_obs = size[observed]
                        sum_s = np.bincount(g_obs, weights=s_obs, minlength=n_groups)
                        mean_s = np.divide(
                            sum_s, counts, out=np.zeros(n_groups), where=has
                        )
                        dx = x_obs - mean_x[g_obs]
                        ds = s_obs - mean_s[g_obs]
                        denom = float(ds @ ds)
                        scale_s = float(s_obs @ s_obs) + float(n_obs)
                        if denom > 1e-20 * scale_s:
                            # Frisch-Waugh-Lovell：互斥行业截距 + 单列市值回归的精确闭式解。
                            beta_size = float(dx @ ds) / denom
                            coef_g = np.where(has, mean_x - beta_size * mean_s, 0.0)
                            s_miss = size[missing]
                            x_fill = np.empty(len(g_miss), dtype=float)
                            if supported_rel.any():
                                x_fill[supported_rel] = (
                                    coef_g[g_miss[supported_rel]]
                                    + beta_size * s_miss[supported_rel]
                                )
                            if not supported_rel.all():
                                unsup = ~supported_rel
                                mx = float(x_obs.mean())
                                ms = float(s_obs.mean())
                                ds0 = s_obs - ms
                                den0 = float(ds0 @ ds0)
                                if den0 > 1e-20 * scale_s:
                                    b1 = float((x_obs - mx) @ ds0) / den0
                                    b0 = mx - b1 * ms
                                    x_fill[unsup] = b0 + b1 * s_miss[unsup]
                                else:
                                    fallback = np.column_stack((np.ones(len(x)), size))
                                    beta = np.linalg.lstsq(
                                        fallback[observed], x_obs, rcond=1e-12
                                    )[0]
                                    x_fill[unsup] = beta[0] + beta[1] * s_miss[unsup]
                            x[missing] = x_fill
                            imputed = True
            if not imputed:
                design = (
                    industries if size is None else np.column_stack((industries, size))
                )
                coef = np.linalg.lstsq(design[observed], x[observed], rcond=1e-12)[0]
                x[missing] = design[missing] @ coef
                # 未见过的行业不能把零系数当作零原始暴露；回退到全池的 Size 回归。
                known_groups = industries[observed].any(axis=0)
                unsupported = missing & ~industries[:, known_groups].any(axis=1)
                if unsupported.any():
                    fallback = (
                        np.ones((len(x), 1))
                        if size is None
                        else np.column_stack((np.ones(len(x)), size))
                    )
                    beta = np.linalg.lstsq(
                        fallback[observed], x[observed], rcond=1e-12
                    )[0]
                    x[unsupported] = fallback[unsupported] @ beta
        else:
            x[missing] = med
    mean = np.average(x[est], weights=cap[est])
    sd = np.std(x[est])
    return (x - mean) / sd if sd > 1e-12 else np.zeros_like(x)


def orthogonalize(values, controls, cap, estimation):
    design = np.column_stack((np.ones(len(values)), controls))
    weights = np.sqrt(cap[estimation])
    weights /= max(weights.mean(), 1e-30)
    de = design[estimation]
    ve = values[estimation]
    gram = (de.T * weights) @ de
    eig = np.linalg.eigvalsh(gram)
    if eig[-1] > 0 and eig[0] > eig[-1] * 1e-18:
        coef = np.linalg.solve(gram, (de.T * weights) @ ve)
    else:
        rw = np.sqrt(weights)
        coef = np.linalg.lstsq(de * rw[:, None], ve * rw, rcond=1e-12)[0]
    return values - design @ coef


def _log_excess(source, returns, start, end):
    """简单超额收益还原为 log(1+r)−log(1+rf)，不把两种定义混用。"""
    from .rolling import _log1p_contiguous

    excess = returns[start:end]
    try:
        rf = np.asarray(source["risk_free"][start:end])
    except KeyError:
        rf = 0.0
        rf_log = np.log1p(0.0)
    else:
        if rf.ndim == 1:
            rf = rf[:, None]
        rf_log = _log1p_contiguous(rf)
    return _log1p_contiguous(np.maximum(excess + rf, -0.999999999)) - rf_log


@dataclass
class _ExposureBatch:
    designs: np.ndarray
    names: tuple
    estimation: np.ndarray
    cap: np.ndarray

    @classmethod
    def from_rows(cls, rows):
        designs, names, estimation, cap = zip(*rows, strict=True)
        return cls(np.stack(designs), names, np.stack(estimation), np.stack(cap))

    def __getitem__(self, i):
        return self.designs[i], self.names[i], self.estimation[i], self.cap[i]


def exposures_batch(
    source,
    days,
    c,
    external,
    external_names,
    listing_ages,
    descriptors,
    threads,
    *,
    as_arrays=False,
):
    """同一批连续交易日共用滚动结果，每个截面的排序和浮点归约顺序固定。"""
    rows = slice(days[0], days[-1] + 1)
    names = ("country",) + industry_factor_names(c) + STYLE_NAMES
    ex = None
    if external is not None:
        ex = np.asarray(external[rows], dtype=float)
        if ex.shape != (len(days), listing_ages.shape[1], len(external_names)) or len(
            set(external_names)
        ) != len(external_names):
            raise ValueError("external: 形状或名称错误")
        names += tuple(external_names)
    industry = np.asarray(source["industry"][rows])
    if industry.dtype.kind not in "ibf" or not all(
        isinstance(code, (int, np.integer)) and -(1 << 63) <= int(code) < 1 << 63
        for code in c.industry_codes
    ):
        # 自定义数据源可用大整数或字符串行业编码，保留原始比较语义。
        rows = [
            _exposures_reference(
                source,
                day,
                c,
                external,
                external_names,
                listing_ages,
                {name: value[j] for name, value in descriptors.items()},
            )
            for j, day in enumerate(days)
        ]
        return _ExposureBatch.from_rows(rows) if as_arrays else rows
    b, est, cap = portopt.exposures_batch(
        source["total_mv"][rows],
        source["is_listed"][rows],
        source["is_suspended"][rows],
        listing_ages[rows],
        industry,
        c.industry_codes,
        source["pb"][rows],
        source["pe_ttm"][rows],
        descriptors,
        external=ex,
        min_listing_days=c.min_listing_days,
        min_descriptor_days=c.min_descriptor_days,
        winsor_mad=c.winsor_mad,
        threads=threads,
    )
    batch = _ExposureBatch(b, (names,) * len(days), est, cap)
    return batch if as_arrays else list(batch)


def exposures_at(
    source,
    returns,
    day,
    config,
    external=None,
    external_names=(),
    *,
    listing_ages=None,
    rolling=None,
):
    """day 收盘暴露；单日调用按与序列相同的顺序回放前缀。"""
    from .rolling import RollingDescriptors

    if listing_ages is None:
        listing_ages = _listing_ages(source, day + 1)
    if rolling is None:
        rolling = RollingDescriptors(source, returns, config, listing_ages)
    raw = {name: value[None] for name, value in rolling.at(day).items()}
    return exposures_batch(
        source, [day], config, external, external_names, listing_ages, raw, 1
    )[0]


def _exposures_reference(source, day, c, external, external_names, listing_ages, raw):
    """以 NumPy 拟合一个截面，支持非整数行业标签。"""
    cap = np.asarray(source["total_mv"][day], dtype=float)
    raw_size = np.log(np.where(np.isfinite(cap) & (cap > 0), cap, np.nan))
    cap = np.where(np.isfinite(cap) & (cap > 0), cap, 1.0)
    listed = np.asarray(source["is_listed"][day], bool)
    est = (
        listed
        & (listing_ages[day] >= c.min_listing_days)
        & ~np.asarray(source["is_suspended"][day], bool)
    )
    est &= np.isfinite(source["total_mv"][day]) & (source["total_mv"][day] > 0)
    codes = np.asarray(source["industry"][day])
    n_known = len(c.industry_codes)
    group_ids = np.full(len(cap), n_known, dtype=np.intp)
    for idx, code in enumerate(c.industry_codes):
        group_ids[codes == code] = idx
    inds = np.zeros((len(cap), n_known + 1), dtype=bool)
    inds[np.arange(len(cap)), group_ids] = True
    # 冷启动时只用于暴露标度，正式收益回归仍使用 est。
    scale_est = (
        est if est.any() else (listed if listed.any() else np.ones(len(cap), bool))
    )

    def norm(v, size=None):
        return standardize(
            v, cap, scale_est, inds, size, c.winsor_mad, group_ids=group_ids
        )

    size = norm(raw_size)
    beta, hsigma, dastd, momentum, cmra = (
        raw[name] for name in ("beta", "hsigma", "dastd", "momentum", "cmra")
    )
    beta, momentum = norm(beta, size), norm(momentum, size)
    residual = (
        0.74 * norm(dastd, size) + 0.16 * norm(cmra, size) + 0.10 * norm(hsigma, size)
    )
    residual = norm(
        orthogonalize(residual, np.column_stack((size, beta)), cap, scale_est), size
    )
    nonlinear = norm(orthogonalize(size**3, size, cap, scale_est), size)
    liquidity = np.zeros(len(cap))
    for j, (window, weight) in enumerate(((21, 0.35), (63, 0.35), (252, 0.30))):
        total_sum, count = raw["turnover_sum"][j], raw["turnover_count"][j]
        # 完整历史等于公开公式的月/季/年分母；短史按可观测交易日折算。
        total = total_sum * 21 / np.maximum(count, 1)
        v = np.log(np.maximum(total, 1e-30))
        v[(count < min(c.min_descriptor_days, window)) | (total <= 0)] = np.nan
        liquidity += weight * norm(v, size)
    liquidity = norm(orthogonalize(liquidity, size, cap, scale_est), size)

    def inverse(field):
        v = np.asarray(source[field][day], dtype=float)
        return norm(
            np.divide(
                1, v, out=np.full_like(v, np.nan), where=np.isfinite(v) & (v != 0)
            ),
            size,
        )

    style = np.column_stack(
        (
            size,
            beta,
            momentum,
            residual,
            nonlinear,
            liquidity,
            inverse("pb"),
            inverse("pe_ttm"),
        )
    )
    names = ("country",) + industry_factor_names(c) + STYLE_NAMES
    b = np.column_stack((np.ones(len(cap)), inds, style))
    if external is not None:
        ex = np.asarray(external[day], dtype=float)
        if ex.shape != (len(cap), len(external_names)) or len(
            set(external_names)
        ) != len(external_names):
            raise ValueError("external: 形状或名称错误")
        b = np.column_stack((b, *[norm(ex[:, j], size) for j in range(ex.shape[1])]))
        names += tuple(external_names)
    return b, names, est, cap


def eigen_adjustment(
    covariance, observations, half_life, simulations=100, seed=871, scale=1.0
):
    """USE4 附录 B 的高斯 Monte Carlo 调整，固定种子保证可重算。"""
    eig, vec = np.linalg.eigh(covariance)
    root = vec * np.sqrt(np.maximum(eig, 0))
    rng = np.random.default_rng(seed)
    ratios = np.zeros(len(eig))
    for _ in range(simulations):
        sample = rng.normal(size=(observations, len(eig))) @ root.T
        estimate = ew_covariance(sample, half_life)
        values, vectors = np.linalg.eigh(estimate)
        truth = np.sum(vectors * (covariance @ vectors), axis=0)
        ratios += np.divide(
            truth, values, out=np.ones_like(values), where=values > 1e-15
        )
    multiplier = 1 + scale * (np.sqrt(ratios / simulations) - 1)
    return psd((vec * (eig * multiplier**2)) @ vec.T)


def specific_variance(residuals, b, cap, config, estimation=None):
    """residuals 是 T×N 残差窗口；也可以是已经算好的 `WindowVariances`（逐日分块累加）。"""
    c = config
    if isinstance(residuals, WindowVariances):
        base, corr0, corrnw, count = residuals
    else:
        from .specific import direct_variances

        base, corr0, corrnw = direct_variances(residuals, c)
        count = np.isfinite(residuals).sum(axis=0)
    return portopt.specific_variance(
        base,
        corr0,
        corrnw,
        count,
        b,
        cap,
        count > 0 if estimation is None else estimation,
        c.variance_floor,
        c.cold_specific_variance,
        c.structural_days,
        c.shrinkage,
    )


def estimate_covariances(factor_returns, residuals, b, cap, config, estimation=None):
    c = config
    f = factor_covariance(
        factor_returns,
        c.vol_half_life,
        c.corr_half_life,
        min(c.vol_lags, len(factor_returns) - 1),
        min(c.corr_lags, len(factor_returns) - 1),
    )
    if c.eigen_simulations:
        f = eigen_adjustment(
            f,
            len(factor_returns),
            c.vol_half_life,
            c.eigen_simulations,
            c.eigen_seed,
            c.eigen_scale,
        )
    d, base_d = specific_variance(residuals, b, cap, c, estimation)
    base_f = ew_variance(factor_returns, c.vol_half_life)
    return f, d, base_f, base_d


def cross_sectional_bias(realized, predicted_variance, weights=None):
    w = np.ones(len(realized)) if weights is None else np.asarray(weights)
    valid = (
        np.isfinite(realized)
        & np.isfinite(predicted_variance)
        & (predicted_variance > 1e-12)
        & np.isfinite(w)
        & (w > 0)
    )
    if not valid.any():
        return np.nan
    w = np.where(valid, w, 0)
    return float(
        np.sum(
            w
            * np.divide(
                realized**2,
                predicted_variance,
                out=np.zeros_like(realized),
                where=valid,
            )
        )
        / w.sum()
    )
