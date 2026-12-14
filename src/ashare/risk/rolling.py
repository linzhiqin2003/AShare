"""行情描述子的固定窗口递推；从同一前缀起点归约，追加与全量顺序一致。"""

import numpy as np
import portopt


def _log1p_contiguous(x):
    """在正步长 C 连续缓冲区上计算 np.log1p，避免 x86 AVX-512 负步长/标量路径 1 ULP 偏差。"""
    arr = np.ascontiguousarray(x)
    if arr.ndim == 0:
        return np.log1p(arr.reshape(1))[0]
    if any(s < 0 for s in arr.strides) or (
        arr.size == 1 and any(s != arr.itemsize for s in arr.strides)
    ):
        arr = arr.copy(order="C")
    return np.log1p(arr)


class RollingDescriptors:
    def __init__(self, source, returns, config, listing_ages):
        self.source, self.returns, self.config, self.ages = (
            source,
            returns,
            config,
            listing_ages,
        )
        self.day = -1
        n = returns.shape[1]
        self.market = np.zeros(len(returns))
        self.market_valid = np.zeros(len(returns), bool)
        self.beta_sum = np.zeros((6, n))
        self.beta_count = np.zeros(n, dtype=np.int64)
        self.vol_sum = np.zeros((3, n))
        self.vol_count = np.zeros(n, dtype=np.int64)
        self.momentum_sum = np.zeros((2, n))
        self.momentum_count = np.zeros(n, dtype=np.int64)
        self.turnover_sum = np.zeros((3, n))
        self.turnover_count = np.zeros((3, n), dtype=np.int64)
        self.cmra_sum = np.zeros(n)
        self.cmra_count = np.zeros(n, dtype=np.int64)
        self.cmra_prefix = np.zeros((253, n))
        self.cmra_valid_prefix = np.zeros((253, n), dtype=np.int64)

    def _return(self, day, market=False):
        n = self.returns.shape[1]
        if day < 1:
            return np.zeros((6 if market else 3, n)), np.zeros(n, bool)
        y = self.returns[day]
        valid = np.isfinite(y)
        if market:
            valid &= self.market_valid[day]
        y = np.where(valid, y, 0.0)
        if market:
            x = self.market[day]
            return np.array(
                [valid.astype(float), valid * x, y, valid * x * x, y * x, y * y]
            ), valid
        return np.array([valid.astype(float), y, y * y]), valid

    def _momentum(self, day):
        n = self.returns.shape[1]
        if day < 1:
            return np.zeros((2, n)), np.zeros(n, bool)
        y = self.returns[day]
        valid = np.isfinite(y)
        try:
            rf = self.source["risk_free"][day]
        except KeyError:
            rf = None
        if rf is None:
            rf = 0.0
            rf_log = np.log1p(0.0)
        else:
            rf_log = _log1p_contiguous(rf)
        value = _log1p_contiguous(np.maximum(y + rf, -0.999999999)) - rf_log
        return np.array([valid.astype(float), np.where(valid, value, 0.0)]), valid

    def _turnover(self, day):
        n = self.returns.shape[1]
        if day < 0:
            return np.zeros(n), np.zeros(n, bool)
        x = self.source["turnover_rate"][day]
        valid = self.source["is_listed"][day].astype(bool) & np.isfinite(x) & (x >= 0)
        return np.where(valid, x, 0.0), valid

    @staticmethod
    def _update(sums, counts, new, old, decay, window):
        sums *= decay
        sums += new[0]
        sums -= decay**window * old[0]
        counts += new[1].astype(np.int64) - old[1].astype(np.int64)

    def _at_reference(self, day):
        if day < self.day:
            # 历史按需查询可重新播放前缀；不使用未来的递推状态。
            self.__init__(self.source, self.returns, self.config, self.ages)
        c = self.config
        for t in range(self.day + 1, day + 1):
            if t >= 1:
                cap = self.source["total_mv"][t - 1]
                ok = (
                    np.isfinite(self.returns[t])
                    & np.isfinite(cap)
                    & (cap > 0)
                    & self.source["is_listed"][t - 1].astype(bool)
                    & ~self.source["is_suspended"][t - 1].astype(bool)
                    & (self.ages[t - 1] >= c.min_listing_days)
                )
                weights = np.where(ok, cap, 0.0)
                total = weights.sum()
                self.market_valid[t] = total > 0
                self.market[t] = (
                    (weights * np.nan_to_num(self.returns[t])).sum() / total
                    if total > 0
                    else 0.0
                )
            self._update(
                self.beta_sum,
                self.beta_count,
                self._return(t, True),
                self._return(t - c.beta_window, True),
                2 ** (-1 / c.beta_half_life),
                c.beta_window,
            )
            self._update(
                self.vol_sum,
                self.vol_count,
                self._return(t),
                self._return(t - 252),
                2 ** (-1 / 42),
                252,
            )
            log_values, log_valid = self._momentum(t)
            log_valid = log_valid & np.isfinite(log_values[1])
            self.cmra_sum += np.where(log_valid, log_values[1], 0.0)
            self.cmra_count += log_valid.astype(np.int64)
            self.cmra_prefix[t % 253] = self.cmra_sum
            self.cmra_valid_prefix[t % 253] = self.cmra_count
            m = t - c.momentum_skip
            self._update(
                self.momentum_sum,
                self.momentum_count,
                self._momentum(m),
                self._momentum(m - c.momentum_window),
                2 ** (-1 / c.momentum_half_life),
                c.momentum_window,
            )
            new, valid = self._turnover(t)
            for j, window in enumerate((21, 63, 252)):
                old, old_valid = self._turnover(t - window)
                self.turnover_sum[j] += new - old
                self.turnover_count[j] += valid.astype(np.int64) - old_valid.astype(
                    np.int64
                )
        self.day = day
        w, sx, sy, sxx, sxy, syy = self.beta_sum / np.maximum(self.beta_sum[0], 1e-30)
        vx = np.maximum(sxx - sx * sx, 0.0)
        cov = sxy - sx * sy
        beta = np.divide(cov, vx, out=np.zeros_like(cov), where=vx > 1e-20)
        hsigma = np.sqrt(np.maximum(syy - sy * sy - beta * cov, 0.0))
        beta[self.beta_count < c.min_descriptor_days] = np.nan
        hsigma[self.beta_count < c.min_descriptor_days] = np.nan
        _, vmean, vsquare = self.vol_sum / np.maximum(self.vol_sum[0], 1e-30)
        dastd = np.sqrt(np.maximum(vsquare - vmean * vmean, 0.0))
        dastd[self.vol_count < c.min_descriptor_days] = np.nan
        momentum = self.momentum_sum[1] / np.maximum(self.momentum_sum[0], 1e-30)
        momentum[self.momentum_count < c.min_descriptor_days] = np.nan
        cmra = np.full(self.returns.shape[1], np.nan)
        if day >= 252:
            # 共同的当日累计项在极差中抵消，只需十二个回看端点。
            endpoints = self.cmra_prefix[(day - np.arange(1, 13) * 21) % 253]
            enough = self.cmra_count - self.cmra_valid_prefix[(day - 252) % 253] == 252
            cmra[enough] = np.ptp(endpoints[:, enough], axis=0)
        return {
            "cmra": cmra,
            "beta": beta,
            "hsigma": hsigma,
            "dastd": dastd,
            "momentum": momentum,
            "turnover_sum": self.turnover_sum.copy(),
            "turnover_count": self.turnover_count.copy(),
        }

    def _native(self, end, output_first, threads=0):
        c = self.config
        try:
            rf = self.source["risk_free"]
        except KeyError:
            rf = None
        return portopt.rolling_descriptors_batch(
            vars(self),
            self.returns,
            self.source["total_mv"],
            self.source["is_listed"],
            self.source["is_suspended"],
            self.source["turnover_rate"],
            self.ages,
            end,
            risk_free=rf,
            beta_window=c.beta_window,
            beta_half_life=c.beta_half_life,
            momentum_skip=c.momentum_skip,
            momentum_window=c.momentum_window,
            momentum_half_life=c.momentum_half_life,
            min_listing_days=c.min_listing_days,
            min_descriptor_days=c.min_descriptor_days,
            output_first=output_first,
            threads=threads,
        )

    def _compatible(self):
        # 其他数值类型保留 numpy 原始的中间运算精度。
        return self.returns.dtype in (np.float32, np.float64) and all(
            getattr(self.source[name], "dtype", None) in (np.float32, np.float64)
            for name in ("total_mv", "turnover_rate")
        )

    def at(self, day):
        if day == self.day or not self._compatible():
            return self._at_reference(day)
        if day < self.day:
            self.__init__(self.source, self.returns, self.config, self.ages)
        # 单日远期查询也按小批回放，避免一次分配整段对数收益。
        while day - self.day > 64:
            end = self.day + 64
            self._native(end, end + 1)
        values = self._native(day, day)
        return {name: value[0] for name, value in values.items()}

    def batch(self, days, threads=0):
        """按给定日期返回描述子；连续日期在同一批中推进。"""
        if not len(days):
            return {}
        first, last = days[0], days[-1]
        if (
            type(self).at is _DEFAULT_AT
            and self._compatible()
            and first > self.day
            and list(days) == list(range(first, last + 1))
        ):
            return self._native(last, first, threads)
        rows = [self.at(day) for day in days]
        return {name: np.stack([row[name] for row in rows]) for name in rows[0]}

    def checkpoint(self):
        """仅保留递推量和市场收益序列，不复制行情面板。"""
        return {name: value.copy() for name, value in self._checkpoint_views().items()}

    def _checkpoint_views(self):
        """暂借递推数组，调用方必须在下次递推前完成复制。"""
        state = {
            name: getattr(self, name)
            for name in (
                "beta_sum",
                "beta_count",
                "vol_sum",
                "vol_count",
                "momentum_sum",
                "momentum_count",
                "turnover_sum",
                "turnover_count",
                "cmra_sum",
                "cmra_count",
                "cmra_prefix",
                "cmra_valid_prefix",
            )
        }
        state.update(
            day=np.array(self.day),
            market=self.market[: self.day + 1],
            market_valid=self.market_valid[: self.day + 1],
        )
        return state

    def restore(self, state):
        day = int(state["day"])
        if not -1 <= day < len(self.returns):
            raise ValueError("递推检查点超出输入日期范围")
        for name, value in state.items():
            if name in ("market", "market_valid"):
                getattr(self, name)[: len(value)] = value
            elif name != "day":
                if getattr(self, name).shape != value.shape:
                    raise ValueError("递推检查点证券维度不同")
                setattr(self, name, value.copy())
        self.day = day


_DEFAULT_AT = RollingDescriptors.at
