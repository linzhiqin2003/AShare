"""防前视未来收益与涨跌方向标签。"""

from __future__ import annotations

import numpy as np


def funding_rates_from_market(crypto_market) -> np.ndarray:
    """从 ``CryptoMarket`` 提取每根 bar 右边界多头支付的资金费率（无量纲小数，T×N）。

    现货市场无资金费，返回全零矩阵；U 本位永续按 ``funding / (mark_close * multiplier)`` 换算。
    """
    t_len, n = crypto_market.market.shape
    if crypto_market.kind != "usdm" or "funding" not in crypto_market.arrays:
        return np.zeros((t_len, n), dtype=np.float64)
    funding = np.asarray(crypto_market.arrays["funding"], dtype=np.float64)
    mark_close = np.asarray(crypto_market.arrays["mark_close"], dtype=np.float64)
    mult = np.array(
        [float(p["multiplier"]) for p in crypto_market.profiles], dtype=np.float64
    )
    denom = mark_close * mult[None, :]
    out = np.zeros_like(funding)
    mask = np.isfinite(funding) & np.isfinite(denom) & (denom > 0.0) & (funding != 0.0)
    out[mask] = funding[mask] / denom[mask]
    return out


def forward_returns(
    open_price,
    close_price=None,
    horizon: int = 1,
    *,
    execution: str = "open",
    log_return: bool = False,
    funding_rate=None,
    valid=None,
) -> np.ndarray:
    """计算严格防前视的未来 ``horizon`` 根 bar 收益标签（支持 1-D 与 2-D）。

    约定在 bar ``t`` 收盘时（使用截至 ``close[t]`` 的信息）产生预测：
    - ``execution="open"``（默认，严格可交易）：在下一根 bar 开盘 ``open[t + 1]`` 建仓，
      持有 ``horizon`` 根 bar 后在 ``open[t + 1 + horizon]`` 平仓；尾部 ``horizon + 1`` 行为 NaN。
    - ``execution="close"``（理论收收口径）：从 ``close[t]`` 到 ``close[t + horizon]``；
      尾部 ``horizon`` 行为 NaN。
    - ``funding_rate``：若提供每根 bar 右边界的多头资金费率，则扣除持仓期间
      ``k in [t + 1, t + horizon]`` 累计资金费率（与 ``panelbt`` 结算边界一致）。
    - ``valid``：可选布尔掩码，要求入场与出场 bar 均有效，否则标签置 NaN。
    """
    if not isinstance(horizon, (int, np.integer)) or horizon < 1:
        raise ValueError("horizon 须为正整数")
    horizon = int(horizon)
    if execution not in ("open", "close"):
        raise ValueError("execution 只能是 'open' 或 'close'")

    src = (
        open_price
        if execution == "open"
        else (close_price if close_price is not None else open_price)
    )
    arr = np.asarray(src, dtype=np.float64)
    if arr.ndim not in (1, 2):
        raise ValueError("价格数组须为 1-D (T,) 或 2-D (T, N)")
    t_len = arr.shape[0]
    out = np.full(arr.shape, np.nan, dtype=np.float64)

    offset = 1 if execution == "open" else 0
    usable = t_len - offset - horizon
    if usable <= 0:
        return out

    p_in = arr[offset : offset + usable]
    p_out = arr[offset + horizon : offset + horizon + usable]
    ok = np.isfinite(p_in) & np.isfinite(p_out) & (p_in > 0.0) & (p_out > 0.0)

    if valid is not None:
        v = np.asarray(valid, dtype=bool)
        if v.shape != arr.shape:
            raise ValueError(f"valid 形状 {v.shape} 与价格形状 {arr.shape} 不一致")
        ok &= (
            v[offset : offset + usable]
            & v[offset + horizon : offset + horizon + usable]
        )

    ret = np.full(p_in.shape, np.nan, dtype=np.float64)
    if ok.any():
        ratio = np.empty(p_in.shape, dtype=np.float64)
        ratio[ok] = p_out[ok] / p_in[ok]
        ret[ok] = np.log(ratio[ok]) if log_return else (ratio[ok] - 1.0)

    if funding_rate is not None:
        fr = np.asarray(funding_rate, dtype=np.float64)
        if fr.shape != arr.shape:
            raise ValueError(
                f"funding_rate 形状 {fr.shape} 与价格形状 {arr.shape} 不一致"
            )
        # 持仓跨越 bar k = t+1 .. t+horizon，用前缀和 O(T) 汇总区间资金费与有效性。
        fr_bad = ~np.isfinite(fr)
        fr_clean = np.where(fr_bad, 0.0, fr)
        zero_row = np.zeros((1,) + arr.shape[1:], dtype=np.float64)
        csum = np.concatenate([zero_row, np.cumsum(fr_clean, axis=0)], axis=0)
        bad_csum = np.concatenate(
            [np.zeros((1,) + arr.shape[1:], dtype=np.int64), np.cumsum(fr_bad, axis=0)],
            axis=0,
        )
        # 索引 t 对应区间 [t + 1, t + horizon] -> csum[t + 1 + horizon] - csum[t + 1]
        fund_sum = csum[1 + horizon : 1 + horizon + usable] - csum[1 : 1 + usable]
        fund_bad = (
            bad_csum[1 + horizon : 1 + horizon + usable] - bad_csum[1 : 1 + usable]
        ) > 0
        if log_return:
            # 扣除资金费后按 log(max(exp(r) - fund, ...)) 等价近似，若净值非正则置 NaN
            adj = np.exp(ret) - fund_sum
            valid_adj = ok & (~fund_bad) & (adj > 0.0)
            ret = np.where(valid_adj, np.log(np.where(valid_adj, adj, 1.0)), np.nan)
        else:
            ret = np.where(ok & (~fund_bad), ret - fund_sum, np.nan)

    out[:usable] = ret
    return out


def direction_labels(
    fwd_ret,
    *,
    deadzone: float = 0.0,
    drop_zero: bool = True,
) -> np.ndarray:
    """将未来收益转换为二分类涨跌标签（涨=1.0，跌=0.0，死区或缺失=NaN）。

    - ``deadzone > 0``：``fwd_ret > deadzone -> 1.0``，``fwd_ret < -deadzone -> 0.0``，
      落入 ``[-deadzone, +deadzone]`` 的横盘噪声置 NaN。
    - ``deadzone == 0`` 且 ``drop_zero=True``（默认）：严格为 0 的平盘置 NaN，避免涨跌失衡；
      若 ``drop_zero=False`` 则 ``<= 0`` 归为 0.0。
    """
    if not np.isfinite(deadzone) or deadzone < 0.0:
        raise ValueError("deadzone 须为非负有限数")
    r = np.asarray(fwd_ret, dtype=np.float64)
    out = np.full(r.shape, np.nan, dtype=np.float64)
    finite = np.isfinite(r)
    out[finite & (r > deadzone)] = 1.0
    if deadzone > 0.0 or drop_zero:
        out[finite & (r < -deadzone)] = 0.0
    else:
        out[finite & (r <= 0.0)] = 0.0
    return out
