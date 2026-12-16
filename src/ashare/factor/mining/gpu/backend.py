"""GPU 后端：接口与 MLX 实现（macOS 走 Metal，Linux 走 CUDA，内核正文同一份）。

后端只提供 float32 的设备数组和逐节点算子；整代求值、共享子树、按显存分批在 `screen` 里，
与具体框架无关。`probe()` 在运行时确认设备：没装 MLX、MLX 看不到 GPU、内核编译不过，都抛
`GpuUnavailable` 并说明原因，**不会静默退回 CPU**——用 CPU 冒充 GPU 粗筛既慢又让人误读
性能数字。

数值约定（与 panelops 的 float64 语义对齐，差分测试见 test/factor/gpu/）：

- 上传时非有限值一律写成 NaN；每个算子的输出也把非有限值写成 NaN（下一个算子的输入非有限即
  缺失，二者等价）；
- 取大、取小显式传播缺失（Metal 的 ``fmax`` 遇 NaN 返回另一边）；
- `range_flag` 给出「这个节点的值超出 float32 安全范围」的标记（有限值的绝对值大于
  `RANGE_HIGH` 或在 (0, `RANGE_LOW`) 内）。节点值都在安全范围内时，后续的乘除、平方和不会
  上溢或下溢，float32 与 float64 只差舍入；超出的整棵表达式交给 CPU。
"""

from __future__ import annotations

import abc
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .kernels import (
    BODIES,
    CUDA_HEADER,
    ELEM_INPUTS,
    KERNEL_ID,
    METAL_HEADER,
    NOISE_GAP,
    RANGE_HIGH,
    RANGE_LOW,
    RANK_IC_MAX_N,
    SIMD_WIDTH,
    TS_BLOCK_T,
    TS_CODES,
    TS_SCAN_BLOCK_T,
    source,
)


class GpuUnavailable(RuntimeError):
    """要求用 GPU 粗筛，但这台机器上不可用（原因在消息里）。"""


class Backend(abc.ABC):
    """一个 GPU 后端：设备数组的上传与取回、逐节点算子、逐日 Rank IC。

    数组都是 (T, N) 的 float32（股票池是 bool）；算子的输入输出约定见模块说明。"""

    device: str  # 例如 "metal:Apple M5 Pro"、"cuda:NVIDIA H100"
    kernel_id: str = KERNEL_ID

    @abc.abstractmethod
    def upload(self, array):
        """float64 / bool 主机数组 → 设备数组（浮点非有限写成 NaN）。"""

    @abc.abstractmethod
    def to_host(self, array):
        """设备数组 → float64 numpy。"""

    @abc.abstractmethod
    def compute(self, op, params, args, shape):
        """一个算子节点；args 是设备数组或 Python 标量。不支持时抛 NotImplementedError。"""

    @abc.abstractmethod
    def rank_ic(self, values, universe, returns):
        """(逐日 Rank IC, 舍入并列比例)，都是设备数组。股票池外和非有限的格子不参与（与
        `FactorEvaluator._scores` 同口径）；同一份 returns 的排序只做一次。

        舍入并列比例：每天把与收益成对有效的因子值排序，相邻两个值之差非零、却不超过
        `NOISE_GAP` 倍其绝对值的（float32 舍入量级的差），占全部非零差的比例（全面板）。
        比例高说明排序主要由舍入决定（数学上恒为常数或大量相等的表达式，例如
        ``ts_corr(low, -low)``、``ts_std(ts_rank(x))``），这时 float32 与 float64 的排序都是
        噪声、谁也代表不了谁，交给 CPU。"""

    @abc.abstractmethod
    def range_flag(self, values):
        """0 维布尔设备数组：values 里有没有超出 float32 安全范围的有限值。"""

    @abc.abstractmethod
    def any_flag(self, flags):
        """若干个 `range_flag` 的「或」（惰性）。"""

    @abc.abstractmethod
    def evaluate(self, *arrays):
        """把这些数组算出来（等待设备完成）。"""

    @abc.abstractmethod
    def memory_budget(self):
        """默认可用于粗筛的设备内存字节数。"""

    @abc.abstractmethod
    def active_memory(self):
        """当前设备内存占用（字节）。"""

    def release(self):  # noqa: B027 —— 可选钩子，默认什么都不做
        """释放缓存的设备内存（可选）。"""


# ---- MLX ---------------------------------------------------------------------------

_ELEMENTWISE = {"add", "subtract", "multiply", "divide", "negate", "abs", "sign", "log",
                "maximum", "minimum"}  # fmt: skip
_TS_MOMENT = {
    "ts_mean": "mean",
    "ts_sum": "sum",
    "ts_std": "std",
    "ts_zscore": "zscore",
    "ts_decay_linear": "decay_linear",
    "ts_slope": "slope",
}
_TS_MINMAX = {"ts_max": "max", "ts_min": "min"}
_TS_SCAN = {
    "ts_rank": "rank",
    "ts_skew": "skew",
    "ts_argmax": "argmax",
    "ts_argmin": "argmin",
}
_TS = {**_TS_MOMENT, **_TS_MINMAX, **_TS_SCAN}
_CS_PARAMS = frozenset({"normalize", "ddof", "lower", "upper", "scale", "rcond"})
# 每个算子允许的参数（规范化以后的参数名）；min_periods 必须等于 window（ts_ema 除外）。
SUPPORTED = {
    **{op: frozenset() for op in _ELEMENTWISE},
    "ts_mean": frozenset({"window", "min_periods", "exact"}),
    "ts_sum": frozenset({"window", "min_periods", "exact"}),
    "ts_std": frozenset({"window", "min_periods", "ddof"}),
    "ts_zscore": frozenset({"window", "min_periods", "ddof"}),
    "ts_max": frozenset({"window", "min_periods"}),
    "ts_min": frozenset({"window", "min_periods"}),
    "ts_rank": frozenset({"window", "min_periods", "normalize"}),
    "ts_decay_linear": frozenset({"window", "min_periods"}),
    "ts_skew": frozenset({"window", "min_periods"}),
    "ts_slope": frozenset({"window", "min_periods"}),
    "ts_argmax": frozenset({"window", "min_periods", "ties"}),
    "ts_argmin": frozenset({"window", "min_periods", "ties"}),
    "ts_corr": frozenset({"window", "min_periods"}),
    "ts_ema": frozenset({"window", "min_periods", "alpha"}),
    "ts_delay": frozenset({"periods"}),
    "ts_delta": frozenset({"periods"}),
    "cs_rank": _CS_PARAMS,
    "cs_zscore": _CS_PARAMS,
}

_N_BUCKETS = (64, 128, 256, 512, 1024, 2048, 4096, 6144, 8192)
_CS_ZSCORE_SHM_MAX = 7680
_UPLOAD_CHUNK = 4


def _bucket_n(n: int) -> int:
    for b in _N_BUCKETS:
        if n <= b:
            return b
    return RANK_IC_MAX_N


def _host_range_bad(arr) -> bool:
    """在 float64 / int64 / uint64 降精度前按 L2 分块检查 float32 安全范围（CUDA/整型兜底）。"""
    a = np.asarray(arr)
    if a.size == 0 or a.dtype == np.bool_ or a.dtype.kind not in "fiu":
        return False
    if a.dtype.kind == "f":
        if a.itemsize <= 4:
            return False
        if a.ndim == 0:
            v = float(a)
            return bool(
                np.isfinite(v) and (abs(v) > RANGE_HIGH or 0.0 < abs(v) < RANGE_LOW)
            )
        step = 128 if a.ndim >= 2 else 524_288
        for r0 in range(0, a.shape[0], step):
            blk = a[r0 : r0 + step]
            fin = np.isfinite(blk)
            if not fin.any():
                continue
            ab = np.abs(blk)
            if bool(
                (fin & ((ab > RANGE_HIGH) | ((ab > 0.0) & (ab < RANGE_LOW)))).any()
            ):
                return True
        return False
    if a.itemsize < 8:
        return False
    hi = int(RANGE_HIGH)
    if a.ndim == 0:
        v = int(a)
        return v > hi or v < -hi
    step = 128 if a.ndim >= 2 else 524_288
    is_unsigned = a.dtype.kind == "u"
    for r0 in range(0, a.shape[0], step):
        blk = a[r0 : r0 + step]
        if is_unsigned:
            if int(blk.max()) > hi:
                return True
        elif int(blk.max()) > hi or int(blk.min()) < -hi:
            return True
    return False


def supported_node(op, params):
    """这个节点 GPU 能不能算（只看算子和参数；字段、常量另判）。"""
    allowed = SUPPORTED.get(op)
    if allowed is None or not set(params) <= allowed:
        return False
    if op.startswith("ts_") and "window" in params and op != "ts_ema":
        if params.get("min_periods", params["window"]) != params["window"]:
            return False
    return True


def probe():
    """确认 GPU 可用，返回 (mlx.core 模块, 平台 "metal" 或 "cuda", 设备名)；否则抛 GpuUnavailable。"""
    try:
        import mlx.core as mx
    except ImportError as exc:
        raise GpuUnavailable(
            "没装 MLX：GPU 粗筛要可选依赖 gpu（uv sync --extra gpu；Linux 上 CUDA 12 装 mlx[cuda12]，CUDA 13 装 mlx[cuda13]）"
        ) from exc
    if sys.platform == "darwin":
        platform = "metal"
        ok = mx.metal.is_available()
    elif sys.platform.startswith("linux"):
        platform = "cuda"
        ok = hasattr(mx, "cuda") and mx.cuda.is_available()
    else:
        raise GpuUnavailable(
            f"不支持的平台 {sys.platform}：GPU 粗筛只支持 macOS（Metal）和 Linux（CUDA）"
        )
    if not ok or not mx.is_available(mx.gpu):
        raise GpuUnavailable(
            f"MLX {mx.__version__} 在这台机器上看不到 GPU（{platform}）："
            + ("需要 Apple 芯片" if platform == "metal" else
               "需要 NVIDIA 驱动 >= 550、算力 >= SM 7.5，并安装 mlx[cuda12]（驱动 >= 580 且系统为 CUDA 13 时安装 mlx[cuda13]）")
        )  # fmt: skip
    try:
        info = mx.device_info()
    except Exception:  # noqa: BLE001 —— 设备名只是展示用
        info = {}
    return mx, platform, str(info.get("device_name", "gpu"))


class MLXBackend(Backend):
    """MLX + 自定义内核。所有计算显式放在 GPU 流上，不依赖进程的默认设备。"""

    name = "mlx"

    def __init__(self):
        mx, platform, device_name = probe()
        self.mx = mx
        self.platform = platform
        self.device = f"{platform}:{device_name}"
        self.stream = mx.gpu
        # 单线程组基数排序内核（Rank IC / cs_rank）线程数上限：Metal 与 CUDA 均默认 512（NSG=16）；
        # WLMS 基数排序低寄存器占用，Tesla T4（SM 7.5）实测 512 较 256 rank_ic 快 36%、cs_rank 快 27%，
        # N=8192 误差 0.0。差分测试同时覆盖 512 / 256 / 64。
        self.rank_group = 512
        make = mx.fast.cuda_kernel if platform == "cuda" else mx.fast.metal_kernel
        header = CUDA_HEADER if platform == "cuda" else METAL_HEADER
        self._kernels = {}
        self._param_cache = {}
        self._prog_cache = {}
        self._const_cache = {}
        try:
            for name, (body, inputs, outputs) in BODIES.items():
                self._kernels[name] = make(
                    name=name,
                    input_names=inputs,
                    output_names=outputs,
                    source=source(body, platform),
                    header=header,
                )
            self._smoke()
        except GpuUnavailable:
            raise
        except Exception as exc:  # noqa: BLE001 —— 编译或首次运行失败
            msg = str(exc)
            hint = ""
            if platform == "cuda" and any(
                tok in msg
                for tok in (
                    "cuda_fp8.hpp",
                    "cuda_fp4.hpp",
                    "__NV_SILENCE_DEPRECATION_BEGIN",
                )
            ):
                hint = (
                    "（检测到系统 CUDA 13 头文件与 mlx[cuda12] NVRTC 不兼容："
                    "驱动 >= 580 时请改用 mlx[cuda13]，或将 CUDA_PATH 指向 CUDA 12 目录）"
                )
            raise GpuUnavailable(
                f"GPU 内核在 {self.device} 上编译或运行失败：{type(exc).__name__}: {exc}{hint}"
            ) from exc
        self._ret = None  # (returns 数组, 排序状态)

    # -- 基础 --

    def _i32(self, values: tuple[int, ...]):
        arr = self._param_cache.get(values)
        if arr is None:
            if len(self._param_cache) > 4096:
                self._param_cache.clear()
            arr = self.mx.array(np.asarray(values, dtype=np.int32))
            self._param_cache[values] = arr
        return arr

    def _smoke(self):
        x = self.upload(np.arange(12, dtype=np.float64).reshape(4, 3))
        out = self.to_host(
            self.compute("ts_mean", {"window": 2, "min_periods": 2}, [x], (4, 3))
        )
        want = np.vstack([np.full(3, np.nan), (np.arange(9).reshape(3, 3) * 2 + 3) / 2])
        if not np.array_equal(out, want, equal_nan=True):
            raise GpuUnavailable(f"GPU 内核在 {self.device} 上的自检结果不对")

    def upload(self, array):
        mx = self.mx
        a = np.asarray(array)
        if a.dtype == bool:
            return mx.array(np.ascontiguousarray(a), dtype=mx.bool_)
        if (
            self.platform == "metal"
            and a.dtype == np.float64
            and a.size >= 16384
            and sys.byteorder == "little"
        ):
            arr, _ = self.upload_panel(a)
            return arr
        with np.errstate(over="ignore"):
            a = np.asarray(a, dtype=np.float32)
        a = np.where(np.isfinite(a), a, np.float32(np.nan))
        return mx.array(np.ascontiguousarray(a))

    def upload_panel(self, array):
        """上传浮点/数值面板并同步给出 float32 安全范围标记（惰性返回 ``(arr_f32, flag_bool)``）。

        macOS Metal 统一内存上对 float64 面板走零主机遍历的 GPU uint32 位转换内核
        （精确 IEEE-754 就近偶舍入 + 精确 f64 范围检查 + 非有限清洗为 NaN，1 趟完成）；
        CUDA / 整型输入走主机分块范围检查 + 单趟 GPU 清洗标记内核。"""
        mx, s = self.mx, self.stream
        a = np.asarray(array)
        shape = a.shape
        size = int(a.size)
        if size == 0:
            return mx.zeros(shape, dtype=mx.float32, stream=s), mx.array(False)
        if (
            self.platform == "metal"
            and a.dtype == np.float64
            and sys.byteorder == "little"
        ):
            c_arr = np.ascontiguousarray(a)
            u32 = mx.array(c_arr.view(np.uint32).reshape(-1))
            n_groups = (size + 1023) // 1024
            params = self._i32((size, n_groups))
            out, fl = self._kernels["ash_f64_upload"](
                inputs=[u32, params],
                grid=(n_groups * 256, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[shape, (n_groups,)],
                output_dtypes=[mx.float32, mx.float32],
                stream=s,
            )
            return out, mx.max(fl, stream=s) > 0.0
        host_bad = _host_range_bad(a)
        with np.errstate(over="ignore"):
            f32 = mx.array(np.ascontiguousarray(a, dtype=np.float32))
        n_groups = (size + 1023) // 1024
        params = self._i32((size, n_groups))
        out, fl = self._kernels["ash_f32_clean_flag"](
            inputs=[f32, params],
            grid=(n_groups * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[shape, (n_groups,)],
            output_dtypes=[mx.float32, mx.float32],
            stream=s,
        )
        flag = mx.array(True) if host_bad else (mx.max(fl, stream=s) > 0.0)
        return out, flag

    def upload_panels(self, arrays):
        """批量上传并清洗多张面板（逐数组分发：Metal 上每张 float64 面板均走 GPU 位转换，
        其余走分块检查 + 单趟 GPU 清洗，4 线程并发拷贝 + ``mx.async_eval`` 流水线），返回已就绪的
        ``[(arr_f32, flag_bool), ...]``。"""
        mx, s = self.mx, self.stream
        arr_list = [np.asarray(a) for a in arrays]
        if not arr_list:
            return []
        metal_le = self.platform == "metal" and sys.byteorder == "little"
        total_elems = sum(int(a.size) for a in arr_list)
        use_pool = len(arr_list) >= 2 and total_elems >= 200_000
        results = []

        def _prep_one(a):
            if a.size == 0:
                return "empty", a.shape, 0, False, None
            if metal_le and a.dtype == np.float64:
                c = np.ascontiguousarray(a)
                return (
                    "f64",
                    c.shape,
                    int(c.size),
                    False,
                    mx.array(c.view(np.uint32).reshape(-1)),
                )
            hb = _host_range_bad(a)
            with np.errstate(over="ignore"):
                f32 = mx.array(np.ascontiguousarray(a, dtype=np.float32))
            return "f32", a.shape, int(a.size), hb, f32

        def _launch_chunk(prepped):
            to_eval = []
            chunk_out = []
            for kind, shape, size, hb, dev in prepped:
                if kind == "empty":
                    out = mx.zeros(shape, dtype=mx.float32, stream=s)
                    flag = mx.array(False)
                elif kind == "f64":
                    n_groups = (size + 1023) // 1024
                    params = self._i32((size, n_groups))
                    out, fl = self._kernels["ash_f64_upload"](
                        inputs=[dev, params],
                        grid=(n_groups * 256, 1, 1),
                        threadgroup=(256, 1, 1),
                        output_shapes=[shape, (n_groups,)],
                        output_dtypes=[mx.float32, mx.float32],
                        stream=s,
                    )
                    flag = mx.max(fl, stream=s) > 0.0
                else:
                    n_groups = (size + 1023) // 1024
                    params = self._i32((size, n_groups))
                    out, fl = self._kernels["ash_f32_clean_flag"](
                        inputs=[dev, params],
                        grid=(n_groups * 256, 1, 1),
                        threadgroup=(256, 1, 1),
                        output_shapes=[shape, (n_groups,)],
                        output_dtypes=[mx.float32, mx.float32],
                        stream=s,
                    )
                    flag = mx.array(True) if hb else (mx.max(fl, stream=s) > 0.0)
                chunk_out.append((out, flag))
                to_eval.extend((out, flag))
            return chunk_out, to_eval

        if use_pool:
            workers = min(_UPLOAD_CHUNK, len(arr_list))
            prev_eval = None
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for i in range(0, len(arr_list), _UPLOAD_CHUNK):
                    prepped = list(pool.map(_prep_one, arr_list[i : i + _UPLOAD_CHUNK]))
                    chunk_out, to_eval = _launch_chunk(prepped)
                    if prev_eval is not None:
                        self.evaluate(*prev_eval)
                    if hasattr(mx, "async_eval"):
                        mx.async_eval(*to_eval)
                        prev_eval = to_eval
                    else:
                        self.evaluate(*to_eval)
                        prev_eval = None
                    results.extend(chunk_out)
            if prev_eval is not None:
                self.evaluate(*prev_eval)
            return results
        prepped = [_prep_one(a) for a in arr_list]
        chunk_out, to_eval = _launch_chunk(prepped)
        if to_eval:
            self.evaluate(*to_eval)
        return chunk_out

    def to_host(self, array):
        self.mx.eval(array)
        return np.array(array, dtype=np.float64, copy=True)

    def evaluate(self, *arrays):
        if arrays:
            self.mx.eval(*arrays)

    def memory_budget(self):
        try:
            info = self.mx.device_info()
        except Exception:  # noqa: BLE001
            info = {}
        total = info.get("max_recommended_working_set_size") or info.get("memory_size")
        return int(total) // 2 if total else 4 * 2**30

    def active_memory(self):
        return int(self.mx.get_active_memory())

    def release(self):
        self.mx.clear_cache()

    def _clean(self, a):
        mx = self.mx
        return mx.where(mx.isfinite(a), a, np.nan, stream=self.stream)

    def _nan(self, shape):
        return self.mx.full(shape, np.nan, dtype=self.mx.float32, stream=self.stream)

    def _launch(self, name, inputs, width, template, shape, grid=None, group=256):
        g = grid or ((width + group - 1) // group * group, 1, 1)
        return self._kernels[name](
            inputs=inputs,
            template=template,
            grid=g,
            threadgroup=(group, 1, 1),
            output_shapes=[shape],
            output_dtypes=[self.mx.float32],
            stream=self.stream,
        )[0]

    def _radix_plan(self, n: int):
        """返回 WLMS 基数排序内核的模板四元组 ``(sbuf_len, tg, e_max, nsg)``。"""
        np2 = max(32, 1 << (n - 1).bit_length())
        cap_tg = max(32, (min(int(self.rank_group), 512) // 32) * 32)
        tg = max(32, min(np2, cap_tg))
        nsg = tg // 32
        n_cap = _bucket_n(n)
        e_max = max(1, (n_cap + tg - 1) // tg)
        # 16-bit 逐 warp 直方图占 nsg*128 字 + btot 256 字 + 顶部 3*nsg 规约区，三段严格不相交；
        # 同时保证 tie_words + kv_max 充裕（2*sbuf_len/3 <= sbuf_len - tie_words）
        min_sbuf = max(n_cap, nsg * 128 + 256 + 3 * nsg, 3 * (2 * tg + 2 * nsg))
        # 16-bit s_v16 单栅栏散射覆盖 V <= 2*SBUF_LEN/3（SBUF_LEN=8192 时覆盖 5461）
        want = max(min_sbuf, min(RANK_IC_MAX_N, (n_cap * 3 + 1) // 2))
        sbuf_len = min(RANK_IC_MAX_N, _bucket_n(want))
        if sbuf_len < min_sbuf:
            sbuf_len = min(RANK_IC_MAX_N, ((min_sbuf + 255) // 256) * 256)
        return sbuf_len, tg, e_max, nsg

    def _ring_plan(self, w: int, *, two_arrays: bool = False, max_ring: int = 16):
        # 小窗口（W <= max_ring）用 2-4 KB 低占共享内存环形缓冲；更大窗口用 RING=0, TG=128
        # 保持 0 KB 共享内存满占用率 + L2 合并读（实测 W=60/120 比大环形缓冲快 2-3×）。
        small_tg = 32 if self.platform == "metal" else 64
        if w <= 16 and max_ring >= 16:
            return 16, small_tg
        if not two_arrays and w <= 32 and max_ring >= 32:
            return 32, small_tg
        return 0, 128

    # -- 算子 --

    def cs_rank(self, x, *, normalize: bool = True, pct: bool = False):
        """逐日平均秩（``N <= 8192`` 走 4 趟 8-bit WLMS 基数排序，零二分查找；更宽回退 argsort）。

        - ``normalize=False, pct=False``：平均秩 ``1..cnt``；
        - ``normalize=True``：归一化 ``[0, 1]``（单值行给 ``0.5``）；
        - ``pct=True``：百分位秩 ``r / cnt``（与 ``ops.cs_pct_rank`` 同口径）。
        """
        if normalize and pct:
            raise ValueError("normalize 与 pct 不能同时为 True")
        mx, s = self.mx, self.stream
        t, n = int(x.shape[0]), int(x.shape[1])
        if t == 0 or n == 0:
            return self._nan((t, n))
        mode = 1 if normalize else (2 if pct else 0)
        if n <= RANK_IC_MAX_N:
            sbuf_len, tg, e_max, nsg = self._radix_plan(n)
            params = self._i32((t, n, mode))
            return self._kernels["ash_cs_rank"](
                inputs=[x, params],
                template=[
                    ("SBUF_LEN", sbuf_len),
                    ("TG", tg),
                    ("E_MAX", e_max),
                    ("NSG", nsg),
                ],
                grid=(t * tg, 1, 1),
                threadgroup=(tg, 1, 1),
                output_shapes=[(t, n)],
                output_dtypes=[mx.float32],
                stream=s,
            )[0]
        r = self._rank_rows(x)
        if mode == 0:
            return r
        valid = mx.isfinite(x, stream=s)
        cnt = mx.sum(valid, axis=-1, keepdims=True, stream=s).astype(mx.float32)
        if mode == 1:
            r = mx.where(cnt == 1.0, 0.5, (r - 1.0) / (cnt - 1.0), stream=s)
        else:
            r = r / mx.maximum(cnt, 1.0, stream=s)
        return mx.where(valid, r, np.nan, stream=s)

    def _cs_zscore(self, x, ddof: int):
        mx, s = self.mx, self.stream
        t, n = int(x.shape[0]), int(x.shape[1])
        if t == 0 or n == 0:
            return self._nan((t, n))
        tg = 256
        use_shm = 1 if n <= _CS_ZSCORE_SHM_MAX else 0
        shm_len = min(_CS_ZSCORE_SHM_MAX, _bucket_n(n)) if use_shm else 1
        params = self._i32((t, n, ddof))
        return self._kernels["ash_cs_zscore"](
            inputs=[x, params],
            template=[
                ("TG", tg),
                ("NSG", tg // 32),
                ("USE_SHM", use_shm),
                ("SHM_LEN", shm_len),
            ],
            grid=(t * tg, 1, 1),
            threadgroup=(tg, 1, 1),
            output_shapes=[(t, n)],
            output_dtypes=[mx.float32],
            stream=s,
        )[0]

    def compute(self, op, params, args, shape):
        mx, s = self.mx, self.stream
        if not supported_node(op, params):
            raise NotImplementedError(op)
        if op in _ELEMENTWISE:
            a = args
            if op == "add":
                r = mx.add(a[0], a[1], stream=s)
            elif op == "subtract":
                r = mx.subtract(a[0], a[1], stream=s)
            elif op == "multiply":
                r = mx.multiply(a[0], a[1], stream=s)
            elif op == "divide":
                r = mx.divide(a[0], a[1], stream=s)
            elif op == "negate":
                r = mx.negative(a[0], stream=s)
            elif op == "abs":
                r = mx.abs(a[0], stream=s)
            elif op == "sign":  # MLX 的 sign(NaN) 是 0，显式保留缺失
                r = mx.where(mx.isnan(a[0], stream=s), np.nan, mx.sign(a[0], stream=s),
                             stream=s)  # fmt: skip
            elif op == "log":
                r = mx.log(a[0], stream=s)
            else:
                f = mx.maximum if op == "maximum" else mx.minimum
                r = f(a[0], a[1], stream=s)
                for x in a:
                    if isinstance(x, mx.array):
                        r = mx.where(mx.isnan(x, stream=s), np.nan, r, stream=s)
            return self._clean(r)
        x = args[0]
        if not isinstance(x, self.mx.array):
            raise NotImplementedError(f"{op} 的输入是常量")
        t, n = int(shape[0]), int(shape[1])
        if t == 0 or n == 0:
            return self._nan((t, n))
        if op in _TS_MOMENT:
            w = int(params["window"])
            ddof = int(params.get("ddof", 1))
            if (
                t < w
                or (op in ("ts_std", "ts_zscore") and w <= ddof)
                or (op == "ts_slope" and w < 2)
            ):
                return self._nan(shape)
            ring, tg = self._ring_plan(w)
            nt = (t + TS_BLOCK_T - 1) // TS_BLOCK_T
            nm = (n + tg - 1) // tg
            p = self._i32((t, n, w, ddof, nt, nm))
            tmpl = [("OP", TS_CODES[_TS_MOMENT[op]]), ("TG", tg), ("RING", ring),
                    ("RING_BUF", max(1, ring))]  # fmt: skip
            return self._launch("ash_ts", [x, p], nt * nm * tg, tmpl, shape,
                                grid=(nt * nm * tg, 1, 1), group=tg)  # fmt: skip
        if op in _TS_MINMAX:
            w = int(params["window"])
            if t < w:
                return self._nan(shape)
            op_code = TS_CODES[_TS_MINMAX[op]]
            vh_cap = 256 if self.platform == "metal" else 128
            tg = 32 if self.platform == "metal" else 64
            if w <= vh_cap:
                sbuf_w = (
                    32 if w <= 32 else (64 if w <= 64 else (128 if w <= 128 else 256))
                )
                cpg = max(2, 256 // w) if w <= 128 else 1
                max_c = (t + w - 1) // w
                nt = (max_c + cpg - 1) // cpg
                nm = (n + tg - 1) // tg
                p = self._i32((t, n, w, cpg, nt, nm))
                tmpl = [("OP", op_code), ("TG", tg), ("SBUF_W", sbuf_w)]
                return self._launch("ash_ts_minmax_vh", [x, p], nt * nm * tg, tmpl, shape,
                                    grid=(nt * nm * tg, 1, 1), group=tg)  # fmt: skip
            nt = (t + TS_BLOCK_T - 1) // TS_BLOCK_T
            nm = (n + tg - 1) // tg
            p = self._i32((t, n, w, nt, nm))
            return self._launch("ash_ts_minmax_large", [x, p], nt * nm * tg,
                                [("OP", op_code), ("TG", tg)], shape,
                                grid=(nt * nm * tg, 1, 1), group=tg)  # fmt: skip
        if op in _TS_SCAN:
            w = int(params["window"])
            if t < w or (op == "ts_skew" and w < 3):
                return self._nan(shape)
            norm = int(bool(params.get("normalize", False)))
            if op == "ts_rank" and w > 20:
                tg = 128
                nt = (t + 7) // 8
                nm = (n + tg - 1) // tg
                p = self._i32((t, n, w, norm, nm))
                return self._launch("ash_ts_rank_wide", [x, p], nt * nm * tg, [], shape,
                                    grid=(nt * nm * tg, 1, 1), group=tg)  # fmt: skip
            ring_cap = 32 if op in ("ts_rank", "ts_skew") else 16
            ring, tg = self._ring_plan(w, max_ring=ring_cap)
            nt = (t + TS_SCAN_BLOCK_T - 1) // TS_SCAN_BLOCK_T
            nm = (n + tg - 1) // tg
            ties = 1 if params.get("ties") == "earliest" else 0
            p = self._i32((t, n, w, norm, ties, nt, nm))
            tmpl = [("OP", TS_CODES[_TS_SCAN[op]]), ("TG", tg), ("RING", ring),
                    ("RING_BUF", max(1, ring))]  # fmt: skip
            return self._launch("ash_ts_scan", [x, p], nt * nm * tg, tmpl, shape,
                                grid=(nt * nm * tg, 1, 1), group=tg)  # fmt: skip
        if op == "ts_corr":
            y = args[1]
            if not isinstance(y, mx.array):
                raise NotImplementedError("ts_corr 的输入是常量")
            w = int(params["window"])
            if t < w or w < 2:
                return self._nan(shape)
            ring, tg = self._ring_plan(w, two_arrays=True)
            nt = (t + TS_BLOCK_T - 1) // TS_BLOCK_T
            nm = (n + tg - 1) // tg
            p = self._i32((t, n, w, nt, nm))
            tmpl = [("TG", tg), ("RING", ring), ("RING_BUF", max(1, ring))]
            return self._launch("ash_corr", [x, y, p], nt * nm * tg, tmpl, shape,
                                grid=(nt * nm * tg, 1, 1), group=tg)  # fmt: skip
        if op == "ts_ema":
            w = int(params["window"])
            alpha = params.get("alpha")
            alpha = 2.0 / (w + 1) if alpha is None else float(alpha)
            mp = int(params.get("min_periods") or w)
            al = mx.array(np.array([alpha], dtype=np.float32))
            p = self._i32((t, n, mp))
            return self._launch("ash_ema", [x, al, p], n, [], shape, group=64)
        if op in ("ts_delay", "ts_delta"):
            periods = int(params["periods"])
            if periods >= t:
                return self._nan(shape)
            size = t * n
            shift = periods * n
            n_groups = (size + 1023) // 1024
            p = self._i32((size, shift, TS_CODES[op[3:]]))
            return self._launch("ash_ts_shift", [x, p], n_groups * 256, [], shape,
                                grid=(n_groups * 256, 1, 1), group=256)  # fmt: skip
        if op == "cs_rank":
            return self.cs_rank(
                x, normalize=bool(params.get("normalize", False)), pct=False
            )
        if op == "cs_zscore":
            return self._cs_zscore(x, int(params.get("ddof", 0)))
        raise NotImplementedError(op)

    def fuse(self, program, panels, consts, shape):
        """逐元素算子链（`kernels.ELEM_OPS` 的后缀程序）一个内核算完：(值, 范围标记)。

        panels 至多 `ELEM_INPUTS` 张设备面板，consts 为程序里引用的常量。"""
        mx, s = self.mx, self.stream
        if not panels or len(panels) > ELEM_INPUTS:
            raise NotImplementedError("逐元素链的面板输入个数")
        size = int(np.prod(shape))
        if size == 0:
            return self._nan(shape), mx.array(False)
        xs = list(panels) + [panels[0]] * (ELEM_INPUTS - len(panels))
        prog_key = tuple((int(op), int(arg)) for op, arg in program)
        prog = self._prog_cache.get(prog_key)
        if prog is None:
            if len(self._prog_cache) > 4096:
                self._prog_cache.clear()
            prog = mx.array(np.asarray(prog_key, dtype=np.int32).reshape(-1))
            self._prog_cache[prog_key] = prog
        c_list = list(consts)
        c_key = tuple(float(c) for c in c_list) if c_list else (0.0,)
        cs = self._const_cache.get(c_key)
        if cs is None:
            if len(self._const_cache) > 4096:
                self._const_cache.clear()
            cs = mx.array(np.asarray(c_key, dtype=np.float32))
            self._const_cache[c_key] = cs
        has_mul_div = any(op in (4, 5) for op, _ in prog_key)
        check = 1 if has_mul_div else 0
        n_groups = (size + 1023) // 1024
        nflags = n_groups if check else 1
        p = self._i32((size, len(prog_key), nflags, len(c_list)))
        out, fl = self._kernels["ash_elem"](
            inputs=[*xs, prog, cs, p],
            template=[("CHECK_RANGE", check)],
            grid=(n_groups * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[shape, (nflags,)],
            output_dtypes=[mx.float32, mx.float32],
            stream=s,
        )
        if not check:
            return out, mx.array(False)
        return out, mx.max(fl, stream=s) > 0.0

    def _rank_rows(self, x):
        """逐行平均秩（N > 8192 退回路径）：一次 argsort + 每格二分求并列组。"""
        mx, s = self.mx, self.stream
        t, n = int(x.shape[0]), int(x.shape[1])
        key = mx.where(mx.isfinite(x, stream=s), x, np.inf, stream=s)
        order = mx.argsort(key, axis=-1, stream=s)
        srt = mx.take_along_axis(key, order, axis=-1, stream=s)
        p = self._i32((t, n))
        return self._launch(
            "ash_rank", [srt, order.astype(mx.uint32, stream=s), p], t * n, [], (t, n)
        )

    def mask(self, values, universe):
        mx, s = self.mx, self.stream
        if not isinstance(values, mx.array):
            raise NotImplementedError("根是常量")
        return mx.where(
            universe & mx.isfinite(values, stream=s), values, np.nan, stream=s
        )

    def range_flag(self, values):
        mx, s = self.mx, self.stream
        if not isinstance(values, mx.array):
            v = float(values)
            bad = np.isfinite(v) and (abs(v) > RANGE_HIGH or 0 < abs(v) < RANGE_LOW)
            return mx.array(bool(bad))
        a = mx.abs(values, stream=s)
        bad = (a > RANGE_HIGH) | ((a < RANGE_LOW) & (a > 0))
        return mx.any(mx.isfinite(values, stream=s) & bad, stream=s)

    def any_flag(self, flags):
        mx = self.mx
        out = None
        for f in flags:
            out = f if out is None else mx.logical_or(out, f, stream=self.stream)
        return out if out is not None else mx.array(False)

    # -- Rank IC --

    def _returns(self, ret):
        """收益的逐日排序、并列组边界位图：每份收益面板只算一次。"""
        if self._ret is not None and self._ret[0] is ret:
            return self._ret[1]
        mx, s = self.mx, self.stream
        t, n = int(ret.shape[0]), int(ret.shape[1])
        if t == 0 or n == 0:
            state = {"empty": True}
            self._ret = (ret, state)
            return state
        if n <= RANK_IC_MAX_N:
            sbuf_len, tg, e_max, nsg = self._radix_plan(n)
            p = self._i32((t, n))
            posr, ret_grp = self._kernels["ash_ret_prep"](
                inputs=[ret, p],
                template=[
                    ("SBUF_LEN", sbuf_len),
                    ("TG", tg),
                    ("E_MAX", e_max),
                    ("NSG", nsg),
                ],
                grid=(t * tg, 1, 1),
                threadgroup=(tg, 1, 1),
                output_shapes=[(t, n), (t, n)],
                output_dtypes=[mx.uint16, mx.uint32],
                stream=s,
            )
            mx.eval(posr, ret_grp)
            state = {
                "posr": posr,
                "ret_grp": ret_grp,
                "univ_ref": None,
                "masked_posr": None,
            }
            self._ret = (ret, state)
            return state
        vr = mx.isfinite(ret, stream=s)
        key = mx.where(vr, ret, np.inf, stream=s)
        order = mx.argsort(key, axis=-1, stream=s)
        srt = mx.take_along_axis(key, order, axis=-1, stream=s)
        pos = mx.broadcast_to(
            mx.arange(n, dtype=mx.float32, stream=s), srt.shape, stream=s
        )
        edge = mx.full((t, 1), True, stream=s)
        new = mx.concatenate([edge, srt[:, 1:] != srt[:, :-1]], axis=-1, stream=s)
        end = mx.concatenate([srt[:, :-1] != srt[:, 1:], edge], axis=-1, stream=s)
        gs = mx.cummax(mx.where(new, pos, 0.0, stream=s), axis=-1, stream=s)
        ge = mx.cummin(mx.where(end, pos, float(n), stream=s), axis=-1, reverse=True,
                       stream=s)  # fmt: skip
        state = {
            "vr": vr,
            "order": order.astype(mx.uint32, stream=s),
            "order_i": order.astype(mx.int32, stream=s),
            "gs": gs.astype(mx.uint32, stream=s),
            "ge": ge.astype(mx.uint32, stream=s),
            "valid_sorted": mx.take_along_axis(vr, order, axis=-1, stream=s),
        }
        mx.eval(*state.values())
        self._ret = (ret, state)
        return state

    def _masked_posr(self, st, universe):
        """将股票池掩码融入 uint16 posr（股票池外写 0xFFFF），按同一份 universe 缓存复用。"""
        if st["univ_ref"] is universe and st["masked_posr"] is not None:
            return st["masked_posr"]
        mx, s = self.mx, self.stream
        inv = mx.array(0xFFFF, dtype=mx.uint16)
        masked = mx.where(universe, st["posr"], inv, stream=s)
        mx.eval(masked)
        st["univ_ref"] = universe
        st["masked_posr"] = masked
        return masked

    def rank_ic(self, values, universe, returns):
        mx, s = self.mx, self.stream
        if not isinstance(values, mx.array):
            raise NotImplementedError("根是常量")
        st = self._returns(returns)
        t, n = int(values.shape[0]), int(values.shape[1])
        if t == 0 or n == 0 or st.get("empty"):
            return self._nan((t,)), mx.array(0.0, dtype=mx.float32)
        if n <= RANK_IC_MAX_N:
            masked_posr = self._masked_posr(st, universe)
            sbuf_len, tg, e_max, nsg = self._radix_plan(n)
            p = self._i32((t, n))
            ic, noise = self._kernels["ash_rank_ic"](
                inputs=[values, masked_posr, st["ret_grp"], p],
                template=[
                    ("SBUF_LEN", sbuf_len),
                    ("TG", tg),
                    ("E_MAX", e_max),
                    ("NSG", nsg),
                ],
                grid=(t * tg, 1, 1),
                threadgroup=(tg, 1, 1),
                output_shapes=[(t,), (t, 2)],
                output_dtypes=[mx.float32, mx.float32],
                stream=s,
            )
            tot = mx.sum(noise, axis=0, stream=s)
            return ic, tot[0] / mx.maximum(tot[1], 1.0, stream=s)
        score = self.mask(values, universe)
        vs = mx.isfinite(score, stream=s)
        v = vs & st["vr"]
        key = mx.where(v, score, np.inf, stream=s)
        order_s = mx.argsort(key, axis=-1, stream=s)
        srt = mx.take_along_axis(key, order_s, axis=-1, stream=s)
        p = self._i32((t, n))
        rs = self._launch(
            "ash_rank", [srt, order_s.astype(mx.uint32, stream=s), p], t * n, [], (t, n)
        )
        lo, hi = srt[:, :-1], srt[:, 1:]
        gap = mx.subtract(hi, lo, stream=s)
        both = mx.isfinite(lo, stream=s) & mx.isfinite(hi, stream=s)
        nonzero = both & (gap > 0)
        scale = mx.maximum(mx.abs(lo, stream=s), mx.abs(hi, stream=s), stream=s)
        tiny = nonzero & (gap <= NOISE_GAP * scale)
        noise = mx.sum(tiny, stream=s).astype(mx.float32) / mx.maximum(
            mx.sum(nonzero, stream=s).astype(mx.float32), 1.0, stream=s
        )
        m = (
            mx.take_along_axis(vs, st["order_i"], axis=-1, stream=s)
            & st["valid_sorted"]
        )
        m = m.astype(mx.float32, stream=s)
        cum = mx.cumsum(m, axis=-1, stream=s)
        rr = self._launch(
            "ash_ret_rank",
            [st["order"], m, st["gs"], st["ge"], cum, p],
            t * n,
            [],
            (t, n),
        )
        ic = self._launch(
            "ash_pearson",
            [rs, rr, p],
            t,
            [],
            (t,),
            grid=(t * SIMD_WIDTH, 1, 1),
            group=SIMD_WIDTH,
        )
        return ic, noise


def default_backend():
    """这台机器上的 GPU 后端（目前只有 MLX）；不可用时抛 GpuUnavailable。"""
    return MLXBackend()
