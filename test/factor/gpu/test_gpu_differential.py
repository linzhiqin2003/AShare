"""GPU float32 算子对 panelops float64 的差分测试（docs/GPU_MINING.md「精确性约定」）。

来源：docs/GPU_PROBE.md 第四节（算子级误差实测）与第六节（差分测试要求）。判据：

- 缺失位置逐格一致（停牌、上市前、退市后、常数窗口、正负无穷、窗口不满）；
- 数值误差 = |gpu − cpu| / max(|cpu|, 该输出有限值绝对值的中位数)，不超过下面的容差。
  容差取探针实测最大值放宽一个量级：均值类实测 ≤ 1e-6 → 1e-5；标准差、z 分、相关 ≤ 1e-4 →
  1e-3；差分 ≤ 3e-4（相消）→ 3e-3。探针之后补的偏度、斜率、截面 z 分按标准差一类、EMA
  按均值一类（本机实测偏度 2e-4、斜率 3e-6、截面 z 分 1e-5、EMA 3e-7）；
- 排名类（时序、截面排名，极值位置）：float64 下不相等、float32 下相等的格子会并列取平均，
  与 CPU 不同的格子比例 ≤ 0.1%（探针实测 0–0.016%）；
- Rank IC 日值绝对误差 ≤ 1e-3（探针实测 4e-4）。

没装 MLX 或没有 GPU 时整个文件 skip。
"""

import numpy as np
import panelops
import pytest

from ashare.factor.mining.gpu import available

OK, WHY = available()
pytestmark = pytest.mark.skipif(not OK, reason=f"GPU 不可用：{WHY}")

MEAN_TOL = 1e-5
SPREAD_TOL = 1e-3
DELTA_TOL = 3e-3
RANK_CELLS = 1e-3
RANK_IC_TOL = 1e-3

T, N = 160, 67  # N 不是 32、256 的倍数：线程组边界


def adversarial(seed=0):
    """带停牌、上市前、退市后、常数窗口、大量并列、正负无穷的一对面板（x 为正，y 有正负）。"""
    rng = np.random.default_rng(seed)
    x = 20 * np.exp(np.cumsum(rng.normal(0, 0.02, (T, N)), axis=0))
    y = rng.normal(0, 1, (T, N))
    x[rng.random((T, N)) < 0.03] = np.nan  # 零星缺失
    x[40:52, 5] = np.nan  # 停牌
    x[:30, 6] = np.nan  # 上市前
    x[120:, 7] = np.nan  # 退市后
    x[60:90, 8] = 13.25  # 常数窗口
    y[60:90, 8] = -0.5
    x[:, 9:15] = np.round(x[:, 9:15])  # 大量并列
    y[:, 9:15] = np.round(y[:, 9:15])
    x[100, 16] = np.inf
    x[101, 17] = -np.inf
    y[102, 18] = np.inf
    y[rng.random((T, N)) < 0.02] = np.nan
    y[70:75, 20] = 0.0  # 零：log、除法的定义域边界
    return np.ascontiguousarray(x), np.ascontiguousarray(y)


@pytest.fixture(scope="module")
def be():
    from ashare.factor.mining.gpu.backend import MLXBackend

    return MLXBackend()


@pytest.fixture(scope="module")
def data(be):
    x, y = adversarial()
    return x, y, be.upload(x), be.upload(y)


def compare(gpu, cpu):
    g, c = np.asarray(gpu, np.float64), np.asarray(cpu, np.float64)
    gf, cf = np.isfinite(g), np.isfinite(c)
    out = {"missing": int((gf != cf).sum()), "rel": 0.0, "differ": 0.0}
    both = gf & cf
    if both.any():
        d = np.abs(g[both] - c[both])
        scale = float(np.median(np.abs(c[both]))) or 1.0
        out["rel"] = float((d / np.maximum(np.abs(c[both]), scale)).max())
        out["differ"] = float((d > 1e-3 * max(scale, 1.0)).mean())
    return out


def _full(op, params):
    p = dict(params)
    if "window" in p and op != "ts_ema":
        p.setdefault("min_periods", p["window"])
    if op == "ts_ema":
        p.setdefault("alpha", 2 / (p["window"] + 1))
        p.setdefault("min_periods", p["window"])
    return p


UNARY = [
    ("ts_mean", {"window": 1}, MEAN_TOL), ("ts_mean", {"window": 5}, MEAN_TOL),
    ("ts_mean", {"window": 60}, MEAN_TOL), ("ts_sum", {"window": 10}, MEAN_TOL),
    ("ts_std", {"window": 2}, SPREAD_TOL), ("ts_std", {"window": 20}, SPREAD_TOL),
    ("ts_std", {"window": 5, "ddof": 0}, SPREAD_TOL),
    ("ts_std", {"window": 1}, SPREAD_TOL),  # count <= ddof：全缺失
    ("ts_zscore", {"window": 10}, SPREAD_TOL), ("ts_zscore", {"window": 20, "ddof": 0}, SPREAD_TOL),
    ("ts_max", {"window": 5}, MEAN_TOL), ("ts_min", {"window": 20}, MEAN_TOL),
    ("ts_decay_linear", {"window": 10}, MEAN_TOL),
    ("ts_skew", {"window": 10}, SPREAD_TOL), ("ts_skew", {"window": 2}, SPREAD_TOL),
    ("ts_slope", {"window": 10}, SPREAD_TOL), ("ts_slope", {"window": 1}, SPREAD_TOL),
    ("ts_ema", {"window": 10}, MEAN_TOL), ("ts_ema", {"window": 5, "min_periods": 2}, MEAN_TOL),
    ("ts_delay", {"periods": 1}, MEAN_TOL), ("ts_delay", {"periods": 0}, MEAN_TOL),
    ("ts_delay", {"periods": 200}, MEAN_TOL),
    ("ts_delta", {"periods": 5}, DELTA_TOL),
    ("cs_zscore", {}, SPREAD_TOL), ("cs_zscore", {"ddof": 1}, SPREAD_TOL),
    ("negate", {}, MEAN_TOL), ("abs", {}, MEAN_TOL), ("log", {}, MEAN_TOL),
    ("sign", {}, MEAN_TOL),
    ("ts_mean", {"window": 200}, MEAN_TOL),  # 窗口比面板长
]  # fmt: skip
RANKS = [
    ("ts_rank", {"window": 5}), ("ts_rank", {"window": 20}),
    ("ts_rank", {"window": 5, "normalize": True}), ("ts_rank", {"window": 1, "normalize": True}),
    ("ts_argmax", {"window": 10}), ("ts_argmin", {"window": 10}),
    ("ts_argmax", {"window": 10, "ties": "earliest"}),
    ("ts_argmin", {"window": 5, "ties": "earliest"}),
    ("cs_rank", {}), ("cs_rank", {"normalize": True}),
]  # fmt: skip
BINARY = [
    ("add", MEAN_TOL), ("subtract", DELTA_TOL), ("multiply", MEAN_TOL), ("divide", MEAN_TOL),
    ("maximum", MEAN_TOL), ("minimum", MEAN_TOL),
]  # fmt: skip
ELEM = {"negate", "abs", "log", "sign", "add", "subtract", "multiply", "divide", "maximum",
        "minimum"}  # fmt: skip


def _cpu(op, args, params):
    if op in ELEM:
        return panelops.elementwise(op, *args)
    return getattr(panelops, op)(*args, **params)


@pytest.mark.parametrize("which", ["x", "y"])
@pytest.mark.parametrize(("op", "params", "tol"), UNARY, ids=lambda v: str(v))
def test_unary_matches_panelops(be, data, op, params, tol, which):
    x, y, gx, gy = data
    a, ga = (x, gx) if which == "x" else (y, gy)
    got = be.to_host(be.compute(op, _full(op, params), [ga], (T, N)))
    r = compare(got, _cpu(op, [a], params))
    assert r["missing"] == 0, r
    assert r["rel"] <= tol, r


@pytest.mark.parametrize(("op", "params"), RANKS, ids=lambda v: str(v))
def test_ranks_match_panelops(be, data, op, params):
    x, y, gx, gy = data
    for a, ga in ((x, gx), (y, gy)):
        got = be.to_host(be.compute(op, _full(op, params), [ga], (T, N)))
        r = compare(got, _cpu(op, [a], params))
        assert r["missing"] == 0, r
        assert r["differ"] <= RANK_CELLS, r


@pytest.mark.parametrize(("op", "tol"), BINARY)
def test_binary_matches_panelops(be, data, op, tol):
    x, y, gx, gy = data
    for args, gargs in (((x, y), (gx, gy)), ((y, x), (gy, gx)), ((x, 2.5), (gx, 2.5))):
        got = be.to_host(be.compute(op, {}, list(gargs), (T, N)))
        r = compare(got, panelops.elementwise(op, *args))
        assert r["missing"] == 0, (args[1] if np.isscalar(args[1]) else "panel", r)
        assert r["rel"] <= tol, r


@pytest.mark.parametrize("window", [2, 10, 20])
def test_corr_matches_panelops(be, data, window):
    x, y, gx, gy = data
    p = {"window": window, "min_periods": window}
    for (a, b), (ga, gb) in (((x, y), (gx, gy)), ((x, x), (gx, gx))):
        r = compare(be.to_host(be.compute("ts_corr", p, [ga, gb], (T, N))),
                    panelops.ts_corr(a, b, window=window))  # fmt: skip
        assert r["missing"] == 0, r
        assert r["rel"] <= SPREAD_TOL, r


def _all(be, a):
    return be.upload(np.ones(np.shape(a), dtype=bool))


def _returns(x):
    r = np.vstack([x[5:] / x[:-5] - 1, np.full((5, x.shape[1]), np.nan)])
    return np.ascontiguousarray(r)


@pytest.mark.parametrize("case", ["plain", "ties", "sparse"])
def test_rank_ic_matches_panelops(be, data, case):
    x, y, _, _ = data
    ret = _returns(x)
    if case == "plain":
        score = y
    elif case == "ties":  # 时序排名只有 1..5 几个值，收益保留两位小数
        score, ret = panelops.ts_rank(x, window=5), np.round(ret, 2)
    else:  # 某些天只剩 0、1、2 个有效值，某天因子全相同（方差为 0）
        score = y.copy()
        score[10, 2:] = np.nan
        score[11, 1:] = np.nan
        score[12, :] = np.nan
        score[13, :] = 1.0
    score, ret = np.ascontiguousarray(score), np.ascontiguousarray(ret)
    got = be.to_host(be.rank_ic(be.upload(score), _all(be, score), be.upload(ret))[0])
    want = panelops.rank_ic(score, ret)
    assert np.array_equal(np.isfinite(got), np.isfinite(want))
    ok = np.isfinite(want)
    assert np.abs(got[ok] - want[ok]).max() <= RANK_IC_TOL


@pytest.mark.parametrize("group", [None, 256, 64])
@pytest.mark.parametrize("n", [1, 31, 33, 1025, 8192, 8193])
def test_rank_ic_widths_and_universe(be, n, group, monkeypatch):
    """截面宽度跨过线程组边界（32、1024）、单线程组上限 8192（更宽的走 argsort 写法）；
    股票池外的格子不参与。group：每天的线程数上限（None 为本平台默认；CUDA 默认 256，
    因为 1024 线程在 L4 上超出每块资源上限，2026-11-14 首次 CUDA 实测发现），在 Metal 上也
    覆盖小线程组、每线程多个元素的写法。"""
    if group is not None:
        monkeypatch.setattr(be, "rank_group", group)
    rng = np.random.default_rng(n)
    t = 12
    score = rng.normal(size=(t, n))
    ret = np.round(rng.normal(size=(t, n)), 1)
    score[rng.random((t, n)) < 0.05] = np.nan
    ret[rng.random((t, n)) < 0.05] = np.nan
    univ = rng.random((t, n)) < 0.9
    got = be.to_host(be.rank_ic(be.upload(score), be.upload(univ), be.upload(ret))[0])
    want = panelops.rank_ic(np.ascontiguousarray(np.where(univ, score, np.nan)), ret)
    assert np.array_equal(np.isfinite(got), np.isfinite(want))
    ok = np.isfinite(want)
    if ok.any():
        assert np.abs(got[ok] - want[ok]).max() <= RANK_IC_TOL


def test_returns_order_is_reused_per_panel(be, data):
    """收益排序按同一份设备数组缓存；换一份收益必须重排（缓存键是数组本身，不是形状）。"""
    x, y, _, _ = data
    r1, r2 = _returns(x), _returns(x[::-1].copy())
    s = be.upload(y)
    a = be.to_host(be.rank_ic(s, _all(be, y), be.upload(r1))[0])
    b = be.to_host(be.rank_ic(s, _all(be, y), be.upload(r2))[0])
    assert np.allclose(a, panelops.rank_ic(y, r1), atol=RANK_IC_TOL, equal_nan=True)
    assert np.allclose(b, panelops.rank_ic(y, r2), atol=RANK_IC_TOL, equal_nan=True)


def test_range_flag(be):
    ok = be.upload(np.array([[1.0, -3e14, np.nan, 0.0], [2e-15, np.inf, 5.0, -1.0]]))
    big = be.upload(np.array([[1.0, 2e15]]))
    tiny = be.upload(np.array([[1.0, -5e-16]]))
    flags = [bool(be.range_flag(a).item()) for a in (ok, big, tiny)]
    assert flags == [False, True, True]
    assert bool(be.any_flag([be.range_flag(ok), be.range_flag(big)]).item())


def test_fused_chain_matches_composition(be, data):
    """逐元素算子链融合成一个内核（后缀程序）：单个算子、带常量的链都与 panelops 逐步组合一致。"""
    from ashare.factor.mining.gpu.kernels import ELEM_OPS as OP

    x, y, gx, gy = data
    for op, tol in BINARY:
        got, _ = be.fuse(
            [(OP["load"], 0), (OP["load"], 1), (OP[op], 0)], [gx, gy], [], (T, N)
        )
        r = compare(be.to_host(got), panelops.elementwise(op, x, y))
        assert r["missing"] == 0 and r["rel"] <= tol, (op, r)
    for op in ("negate", "abs", "sign", "log"):
        got, _ = be.fuse([(OP["load"], 0), (OP[op], 0)], [gy], [], (T, N))
        r = compare(be.to_host(got), panelops.elementwise(op, y))
        assert r["missing"] == 0 and r["rel"] <= MEAN_TOL, (op, r)
    # log(abs(x / y) + 1.5) - max(y, -x)
    prog = [(OP["load"], 0), (OP["load"], 1), (OP["divide"], 0), (OP["abs"], 0),
            (OP["const"], 0), (OP["add"], 0), (OP["log"], 0), (OP["load"], 1),
            (OP["load"], 0), (OP["negate"], 0), (OP["maximum"], 0), (OP["subtract"], 0)]  # fmt: skip
    got, flag = be.fuse(prog, [gx, gy], [1.5], (T, N))
    e = panelops.elementwise
    want = e("subtract", e("log", e("add", e("abs", e("divide", x, y)), 1.5)),
             e("maximum", y, e("negate", x)))  # fmt: skip
    r = compare(be.to_host(got), want)
    assert r["missing"] == 0 and r["rel"] <= DELTA_TOL, r
    assert not bool(flag.item())


def test_fused_range_flag(be):
    """乘除结果超出 float32 安全范围、非零相乘下溢成 0 都要标记；除以 0 不标记（与 float64 同为缺失）。"""
    from ashare.factor.mining.gpu.kernels import ELEM_OPS as OP

    def run(op, a, b):
        ga, gb = be.upload(np.array([a])), be.upload(np.array([b]))
        _, f = be.fuse(
            [(OP["load"], 0), (OP["load"], 1), (OP[op], 0)], [ga, gb], [], (1, len(a))
        )
        return bool(f.item())

    assert not run("multiply", [3.0, 1e7], [4.0, 1e7])
    assert run("multiply", [3.0, 1e8], [4.0, 1e8])  # 1e16 > 1e15
    assert run("multiply", [1e-20, 1.0], [1e-20, 1.0])  # 1e-40：float32 下溢
    assert run("divide", [1.0, 2.0], [1e-16, 1.0])
    assert not run("divide", [1.0, 2.0], [0.0, 1.0])
    assert not run("add", [1e14, 0.0], [1e14, 0.0])


def test_long_windows_and_adversarial_cancellation(be):
    """长窗口（W=60/120）及对抗性相消/离群值退出/大偏移趋势序列与 panelops 差分对齐。"""
    rng = np.random.default_rng(42)
    t, n = 260, 73
    x = 30.0 * np.exp(np.cumsum(rng.normal(0.001, 0.02, (t, n)), axis=0))
    y = rng.normal(0.0, 1.0, (t, n))
    # 大偏移线性趋势（测试均值重锚抗漂移）
    x[:, 0] = 1e5 + np.linspace(0.0, 50.0, t)
    y[:, 0] = -1e5 + np.linspace(0.0, 25.0, t) + rng.normal(0.0, 0.5, t)
    # 单点极端离群值退出后无永久漂移（测试 peak_s2 / peak_xx / peak_yy 守卫）
    x[:, 1] = rng.normal(0.0, 1.0, t)
    y[:, 1] = 0.6 * x[:, 1] + rng.normal(0.0, 0.8, t)
    x[30, 1] = 1e5
    y[30, 1] = 1e5
    # 交替大幅震荡与长常数段、停牌缺失
    x[:, 2] = np.where(np.arange(t) % 2 == 0, 500.0, -500.0) + rng.normal(0.0, 1e-2, t)
    x[80:210, 3] = 42.5
    y[80:210, 3] = -7.25
    x[50:65, 4] = np.nan
    x[:, 5:10] = np.round(x[:, 5:10])
    x, y = np.ascontiguousarray(x), np.ascontiguousarray(y)
    gx, gy = be.upload(x), be.upload(y)

    for w in (60, 120):
        for op, extra, tol in [
            ("ts_mean", {}, MEAN_TOL),
            ("ts_sum", {}, MEAN_TOL),
            ("ts_std", {"ddof": 1}, SPREAD_TOL),
            ("ts_zscore", {"ddof": 1}, SPREAD_TOL),
            ("ts_decay_linear", {}, MEAN_TOL),
            ("ts_slope", {}, SPREAD_TOL),
            ("ts_max", {}, MEAN_TOL),
            ("ts_min", {}, MEAN_TOL),
            ("ts_skew", {}, SPREAD_TOL),
        ]:
            params = {"window": w, **extra}
            got = be.to_host(be.compute(op, _full(op, params), [gx], (t, n)))
            r = compare(got, _cpu(op, [x], params))
            assert r["missing"] == 0 and r["rel"] <= tol, (op, w, r)

        for op, extra in [
            ("ts_rank", {"normalize": False}),
            ("ts_rank", {"normalize": True}),
            ("ts_argmax", {}),
            ("ts_argmax", {"ties": "earliest"}),
            ("ts_argmin", {}),
            ("ts_argmin", {"ties": "earliest"}),
        ]:
            params = {"window": w, **extra}
            got = be.to_host(be.compute(op, _full(op, params), [gx], (t, n)))
            r = compare(got, _cpu(op, [x], params))
            assert r["missing"] == 0 and r["differ"] <= RANK_CELLS, (op, w, r)

        p_corr = {"window": w, "min_periods": w}
        got_c = be.to_host(be.compute("ts_corr", p_corr, [gx, gy], (t, n)))
        rc = compare(got_c, panelops.ts_corr(x, y, window=w))
        assert rc["missing"] == 0 and rc["rel"] <= SPREAD_TOL, ("ts_corr", w, rc)


def test_signed_zero_ties_in_rank_ic_and_cs_rank(be):
    """-0.0 与 +0.0 在 ash_sortable 中必须规一为同一并列键，不得拆成相邻假差或触发舍入噪声。"""
    t, n = 8, 64
    rng = np.random.default_rng(7)
    score = rng.normal(size=(t, n))
    ret = rng.normal(size=(t, n))
    score[:, :16] = 0.0
    score[:, 16:32] = -0.0
    ret[:, 8:24] = -0.0
    ret[:, 24:40] = 0.0
    assert np.signbit(score[:, 16:32]).all() and not np.signbit(score[:, :16]).any()

    gs, gr = be.upload(score), be.upload(ret)
    for norm, pct in ((False, False), (True, False), (False, True)):
        got = be.to_host(be.cs_rank(gs, normalize=norm, pct=pct))
        # -0.0 与 +0.0 对应的秩必须逐格相等
        assert np.array_equal(got[:, :16], got[:, 16:32])
        raw_cpu = panelops.cs_rank(score, normalize=False)
        want = (
            panelops.cs_rank(score, normalize=True)
            if norm
            else (raw_cpu / n if pct else raw_cpu)
        )
        assert np.allclose(got, want, atol=1e-5, equal_nan=True)

    ic, noise = be.rank_ic(gs, _all(be, score), gr)
    got_ic = be.to_host(ic)
    want_ic = panelops.rank_ic(score, ret)
    assert np.allclose(got_ic, want_ic, atol=RANK_IC_TOL, equal_nan=True)
    assert float(noise.item()) < 0.05


@pytest.mark.parametrize("group", [None, 256, 64])
@pytest.mark.parametrize("n", [1, 31, 33, 1025, 5461, 5462, 8192, 8193])
def test_cs_rank_modes_widths_and_groups(be, n, group, monkeypatch):
    """MLXBackend.cs_rank 三种模式（raw/normalize/pct）在线程组边界、kv_max=5461 边界与 8192/8193 均对齐。"""
    if group is not None:
        monkeypatch.setattr(be, "rank_group", group)
    rng = np.random.default_rng(1000 + n)
    t = 6
    x = rng.normal(size=(t, n))
    x[1] = np.round(x[1], 1)  # 大量并列
    x[2] = 3.25  # 全常数行
    x[3] = np.nan  # 全缺失行
    x[4, 1:] = np.nan  # 单有效值行
    x[rng.random((t, n)) < 0.05] = np.nan
    x = np.ascontiguousarray(x)
    gx = be.upload(x)

    with pytest.raises(ValueError):
        be.cs_rank(gx, normalize=True, pct=True)

    cnt = np.isfinite(x).sum(axis=-1, keepdims=True)
    raw_cpu = panelops.cs_rank(x, normalize=False)
    norm_cpu = panelops.cs_rank(x, normalize=True)
    pct_cpu = np.where(np.isfinite(x), raw_cpu / np.maximum(cnt, 1), np.nan)

    for (norm, pct), want in (
        ((False, False), raw_cpu),
        ((True, False), norm_cpu),
        ((False, True), pct_cpu),
    ):
        got = be.to_host(be.cs_rank(gx, normalize=norm, pct=pct))
        r = compare(got, want)
        assert r["missing"] == 0 and r["differ"] <= RANK_CELLS, (n, group, norm, pct, r)


def test_f64_upload_bit_exact_and_range_boundaries(be):
    """upload_panel / upload_panels 对 IEEE-754 RNE、次正规数、符号零、溢出与安全范围边界逐位精确。"""
    f32_max = np.float64(np.finfo(np.float32).max)
    # 构造精确就近偶舍入（tie-to-even）双精度数：尾数第 24 位恰为半步 2^-24
    tie_even = np.float64(1.0 + 2.0**-24)  # mant32 LSB=0 -> 向下舍入回 1.0
    tie_odd = np.float64(1.0 + 2.0**-23 + 2.0**-24)  # mant32 LSB=1 -> 向上进位
    sub_min = np.float64(2.0**-149)  # 最小 f32 次正规数
    sub_tie0 = np.float64(2.0**-150)  # 半步到 0 -> 偶舍入为 +0.0
    sub_up = np.float64(2.0**-150 * (1.0 + 2.0**-20))  # 略大于半步 -> 进位为 2^-149
    sub_to_norm = np.float64(
        2.0**-126 - 2.0**-150
    )  # 最大次正规数进位到最小正规数 2^-126

    in_range = np.array(
        [
            [0.0, -0.0, 1.0, -1.0, tie_even, tie_odd, 1e15, -1e15],
            [
                1e-15,
                -1e-15,
                np.nan,
                np.inf,
                -np.inf,
                3.141592653589793,
                -42.5,
                9999.125,
            ],
        ],
        dtype=np.float64,
    )
    arr, flag = be.upload_panel(in_range)
    be.evaluate(arr, flag)
    assert not bool(flag.item())
    got_f32 = np.array(arr, dtype=np.float32)
    want_f32 = np.where(
        np.isfinite(in_range), in_range.astype(np.float32), np.float32(np.nan)
    )
    fin = np.isfinite(want_f32)
    assert np.array_equal(np.isfinite(got_f32), fin)
    assert np.array_equal(got_f32[fin].view(np.uint32), want_f32[fin].view(np.uint32))

    # 越界值与次正规/溢出边界（逐个验证 flag=True 与 f32 位精确）
    oob_vals = [
        1.0000001e15,
        -1.0000001e15,
        0.9999999e-15,
        -0.9999999e-15,
        1e50,
        -1e50,
        1e-60,
        -1e-60,
        sub_min,
        -sub_min,
        sub_tie0,
        -sub_tie0,
        sub_up,
        sub_to_norm,
        f32_max * (1.0 + 1e-7),  # f32 进位成 +Inf -> 必须清洗成 NaN 且置 flag=True
    ]
    for v in oob_vals:
        a = np.array([[1.0, v]], dtype=np.float64)
        out, fl = be.upload_panel(a)
        be.evaluate(out, fl)
        assert bool(fl.item()), f"expected range_flag=True for {v!r}"
        g32 = np.array(out, dtype=np.float32)
        with np.errstate(over="ignore"):
            w32 = a.astype(np.float32)
        w32 = np.where(np.isfinite(w32), w32, np.float32(np.nan))
        assert np.array_equal(np.isfinite(g32), np.isfinite(w32)), v
        m = np.isfinite(w32)
        assert np.array_equal(g32[m].view(np.uint32), w32[m].view(np.uint32)), v

    # 非连续视图 + 批量 upload_panels + int64 越界检查
    strided = np.arange(64, dtype=np.float64).reshape(8, 8)[:, ::2]
    int_oob = np.array([[1, 10**16]], dtype=np.int64)
    res_batch = be.upload_panels([in_range, strided, int_oob])
    assert len(res_batch) == 3
    assert not bool(res_batch[0][1].item())
    assert not bool(res_batch[1][1].item())
    assert np.array_equal(
        np.array(res_batch[1][0], dtype=np.float32), strided.astype(np.float32)
    )
    assert bool(res_batch[2][1].item())


def test_cuda_and_metal_static_expansion_and_exports(be):
    """全部内核的 CUDA/Metal 宏展开无残留、无 Metal 专属符号泄漏、共享内存满足双平台上限。"""
    import re

    from ashare.factor.mining.gpu import kernels

    for sym in (
        "BODIES",
        "ELEM_OPS",
        "ELEM_INPUTS",
        "ELEM_STACK",
        "RANK_IC_MAX_N",
        "RANGE_HIGH",
        "RANGE_LOW",
        "CUDA_HEADER",
        "METAL_HEADER",
        "source",
        "_REPLACE",
        "KERNEL_ID",
    ):
        assert hasattr(kernels, sym), sym

    metal_only = (
        r"\bmetal::",
        r"\bsimd_[a-z_]+\b",
        r"\bthreadgroup\b",
        r"\bthreadgroup_barrier\b",
        r"\bas_type\b",
        r"\bthread_position_in_grid\b",
        r"\bthreadgroup_position_in_grid\b",
        r"\bthread_position_in_threadgroup\b",
        r"\bthread_index_in_simdgroup\b",
    )
    placeholders = tuple(kernels._REPLACE["cuda"].keys()) + (
        "GAP",
        "STACK",
        "HIGH",
        "LOW",
    )
    for pat in metal_only:
        assert not re.search(pat, kernels.CUDA_HEADER), pat

    for name, (body, _ins, _outs) in kernels.BODIES.items():
        cu = kernels.source(body, "cuda")
        mt = kernels.source(body, "metal")
        for pat in metal_only:
            assert not re.search(pat, cu), (name, pat)
        for tok in placeholders:
            assert not re.search(rf"\b{re.escape(tok)}\b", cu), (name, "cuda", tok)
            assert not re.search(rf"\b{re.escape(tok)}\b", mt), (name, "metal", tok)
        for m in re.finditer(r"__shared__\s+(?:unsigned\s+)?(\w+)\s+\w+\[(\d+)\]", cu):
            ty, cnt = m.group(1), int(m.group(2))
            sz = {
                "char": 1,
                "short": 2,
                "int": 4,
                "float": 4,
                "long": 8,
                "double": 8,
            }.get(ty, 4) * cnt
            assert sz <= 32768, (name, sz)

    saved_plat, saved_rg = be.platform, be.rank_group
    try:
        for plat, max_shm in (("metal", 32768), ("cuda", 48 * 1024)):
            be.platform = plat
            for rg in (50, 64, 100, 256, 300, 512, 1024):
                be.rank_group = rg
                for n in (1, 31, 33, 512, 1025, 5461, 5929, 8177, 8185, 8192):
                    sbuf_len, tg, e_max, nsg = be._radix_plan(n)
                    assert tg == 32 * nsg and tg >= 32
                    assert sbuf_len * 4 <= max_shm
                    assert sbuf_len >= max(n, nsg * 128 + 256 + 3 * nsg)
                    assert (n + 1) // 2 <= sbuf_len - 3 * nsg
                    assert (2 * sbuf_len) // 3 <= sbuf_len - (2 * tg + 2 * nsg)
                    assert e_max * tg >= n
    finally:
        be.platform, be.rank_group = saved_plat, saved_rg


def test_p0_s_c16_wide_n_and_p2_hardening(be, monkeypatch):
    """回归测试（#38）：N=8177/8185/8192 无 Phase-1 竞争、非 32 倍数 rank_group、空面板、混型零告警上传。"""
    import warnings

    # 1. N=8177 / 8185 / 8192 + 非 32 倍数 rank_group=100（覆盖原 N > SBUF_LEN - NSG 边界）
    for n, rg in ((8177, None), (8185, 256), (8192, 100)):
        if rg is not None:
            monkeypatch.setattr(be, "rank_group", rg)
        rng = np.random.default_rng(n)
        t = 4
        score = rng.normal(size=(t, n))
        ret = np.round(rng.normal(size=(t, n)), 1)
        univ = rng.random((t, n)) < 0.95
        got = be.to_host(
            be.rank_ic(be.upload(score), be.upload(univ), be.upload(ret))[0]
        )
        want = panelops.rank_ic(
            np.ascontiguousarray(np.where(univ, score, np.nan)), ret
        )
        assert np.array_equal(np.isfinite(got), np.isfinite(want))
        assert np.abs(got - want).max() <= RANK_IC_TOL
        monkeypatch.undo()

    # 2. t=0 / n=0 空面板安全返回 NaN + 0 噪声（不越界读 s_buf[-1]）
    for shape in ((0, 16), (4, 0), (0, 0)):
        empty_f = be.upload(np.empty(shape, dtype=np.float64))
        empty_u = be.upload(np.empty(shape, dtype=bool))
        ic, noise = be.rank_ic(empty_f, empty_u, empty_f)
        be.evaluate(ic, noise)
        assert ic.shape == (shape[0],)
        assert np.isnan(np.array(ic)).all()
        assert float(noise.item()) == 0.0

    # 3. CUDA / 混型 upload / upload_panel / upload_panels 对 1e50 零 RuntimeWarning
    big_f64 = np.array([[1.0, 1e50, -1e50, 2.5]], dtype=np.float64)
    ok_f32 = np.array([[1.0, -2.0, np.inf, np.nan]], dtype=np.float32)
    oob_i64 = np.array([[3, 10**16]], dtype=np.int64)
    empty_f64 = np.empty((0, 4), dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        # 强制走主机 f32 降精度分支（等价 CUDA 路径）验证无 overflow warning
        saved_plat = be.platform
        try:
            be.platform = "cuda"
            u = be.upload(big_f64)
            be.evaluate(u)
            assert np.isnan(np.array(u)[0, 1]) and np.isnan(np.array(u)[0, 2])
            p_arr, p_fl = be.upload_panel(big_f64)
            be.evaluate(p_arr, p_fl)
            assert bool(p_fl.item())
        finally:
            be.platform = saved_plat
        # Metal 混型 batch（含 float64 + float32 + int64 + empty）：逐数组分发且零告警
        res = be.upload_panels([big_f64, ok_f32, oob_i64, empty_f64])
        assert [bool(f.item()) for _, f in res] == [True, False, True, False]
        assert np.isnan(np.array(res[0][0])[0, 1])
        assert np.isnan(np.array(res[1][0])[0, 2])


def test_zero_mean_and_scale_collapse_ts_moments(be):
    """回归：零均值随机序列、1e5 阶跃回落与多量级离群退出下 ts_mean/ts_sum/ts_decay_linear 均精确对齐。"""
    rng = np.random.default_rng(20261216)
    t, n = 420, 48
    zm = np.ascontiguousarray(rng.normal(0.0, 1.0, (t, n)))
    step = rng.normal(0.0, 1.0, (t, n))
    step[:80, :] = 1e5
    step = np.ascontiguousarray(step)
    outl = rng.normal(0.0, 1.0, (t, n))
    outl[30, :16] = 1e5
    outl[30, 16:32] = 1e3
    outl[30, 32:] = 100.0
    outl = np.ascontiguousarray(outl)

    for label, arr in (("zero_mean", zm), ("step_1e5", step), ("outlier_exit", outl)):
        ga = be.upload(arr)
        for w in (60, 120):
            for op in ("ts_mean", "ts_sum", "ts_decay_linear"):
                params = {"window": w, "min_periods": w}
                got = be.to_host(be.compute(op, params, [ga], arr.shape))
                want = _cpu(op, [arr], params)
                r = compare(got, want)
                assert r["missing"] == 0 and r["rel"] <= MEAN_TOL, (label, op, w, r)
