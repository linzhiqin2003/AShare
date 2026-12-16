"""`ashare alpha sweep --gpu` 专用融合 GPU 内核（Metal 与 CUDA 双目标共用同一份正文）。

复用了 `kernels.py` 的 `source(body, platform)` 与 `CUDA_HEADER`，不修改 `kernels.py` 或
`backend.py`，因此不影响现有粗筛台账的 `KERNEL_ID`。

核心融合内核（均在 Apple M5 Pro / MLX Metal 调优并保持 CUDA 兼容，惰性编译以压低冷启动）：
1. 超融合截面中性化 + 多池归一化（`ash_sweep_neut_pool_norm`）：单次启动内完成
   `TG=64, G_CAP=32` 单趟 Chan 偏移合并分组均值（修复 `scan_lim=256` 边界缺陷并零原子确定性）、
   L2 驻留 `cap+industry` 二阶补偿 OLS、以及主池与前缀对齐嵌套子池（`TOP1800` + `TOP800`）
   多中性化同步 L1 归一化与末日覆盖率计数，彻底消除全市场 `(T, N)` 中性化落盘。
   另保留独立 `ash_sweep_group_means` / `ash_sweep_apply_*` / `ash_sweep_vector_neut` /
   `ash_sweep_pool_norm` 供直测与超宽分组（`G > 256`）回退。
2. 无栅栏多配置权重回测（`ash_sweep_weight_bt` + `ash_sweep_weight_bt_direct` +
   `ash_sweep_bt_finalize`）：`TG=32 (NSG=1)` 零 `BARRIER` + 2 路合并 ILP + `r_rem` 倒计时
   消除内循环取模 + `b` 最内层调度复用 `r_exec`（支持 `M_r` 跨步零拷贝复用主池 `r_exec`）+
   运行期 `NC/ND` 消除模板 JIT 爆炸 + 单次规约内核替代多步 MLX `sum/any`。
3. 4 趟 8-bit WLMS 基数排序截面排名（`ash_sweep_cs_rank`）：有效元素压缩 + 无原子 warp
   多路分割基数排序 + 常量字节跳过 + O(V) 线性并列均秩（零二分查找），支持 raw / norm / pct。
4. 扩展逐元素融合解释器（`ash_sweep_elem`）：标量寄存器栈（按 `ELEM_MODE` 裁剪 4/8 寄存器与
   核心/扩展指令集压低冷启动着色器数）+ 共享程序缓存 + 线程组级标记规约，覆盖 `add..minimum`
   与 `sqrt/power/signed_power/比较/where/逻辑/fill_nan/gpu_valid` 含全量 float32 安全范围与
   幂运算上/下溢捕获。
5. O(1) 块重锚滚动算子（`ash_sweep_ts_sum`、`ash_sweep_ts_sumif`、`ash_sweep_ts_cov`、
   `ash_sweep_ts_count`）与 `ash_sweep_cs_scale`。
6. 统一内存精确 IEEE-754 位转换上传（`ash_sweep_f64_upload` + `ash_sweep_f32_clean_range`）：
   单遍完成 float64 → float32 最近偶数舍入、非有限转 NaN 与高精度安全范围检查。
"""

from __future__ import annotations

import hashlib
import weakref

import numpy as np

from .kernels import CUDA_HEADER, ELEM_OPS, RANK_IC_MAX_N, source

# 单趟分组均值内核的共享内存分组上限（超出自动按 G_CAP 分块循环，仍零原子确定性）。
SWEEP_GROUP_MAX_G = 64

# 阶段二与超融合内核在共享内存缓存 (g_ref, g_corr) 的最大分组数（256 * 8 B = 2 KB）。
_APPLY_GM_SHM_MAX = 256

# 共享内存截面排名的最大宽度（与 RANK_IC_MAX_N 对齐，32 KB 共享内存）。
SWEEP_CS_RANK_MAX_N = RANK_IC_MAX_N

# 单次融合回测内核同时处理的 (decay, rebalance) 配置数上限；超出自动分块执行。
SWEEP_BT_MAX_CONFIGS = 16

# 共享内存环形缓冲支持的最大衰减窗口；更大窗口自动走零中间矩阵的直接读取内核。
SWEEP_BT_MAX_RING = 64

# 扩展逐元素链解释器操作码（0..11 与 kernels.ELEM_OPS 完全对齐）。
SWEEP_ELEM_OPS = {
    **ELEM_OPS,
    "sqrt": 12,
    "power": 13,
    "signed_power": 14,
    "lt": 15,
    "le": 16,
    "gt": 17,
    "ge": 18,
    "eq": 19,
    "ne": 20,
    "where": 21,
    "is_nan": 22,
    "not_": 23,
    "and_": 24,
    "or_": 25,
    "fill_nan": 26,
    "gpu_valid": 27,
}
SWEEP_ELEM_INPUTS = 6
SWEEP_ELEM_STACK = 8

# 自包含 CUDA 辅助函数（加 sweep 前缀避免与核心 kernels.CUDA_HEADER 冲突）。
SWEEP_CUDA_HEADER = """
__device__ inline unsigned int ash_sweep_ballot(bool p) {
    return __ballot_sync(0xffffffffu, p ? 1 : 0);
}
__device__ inline unsigned int ash_sweep_shfl_u32(unsigned int v, int src_lane) {
    return __shfl_sync(0xffffffffu, v, src_lane);
}
__device__ inline int ash_sweep_ctz32(unsigned int x) {
    return __clz(__brev(x));
}
"""

_SWEEP_REPLACE = {
    "cuda": {
        "SIMD_BALLOT": "ash_sweep_ballot",
        "SHFL_IDX_U32": "ash_sweep_shfl_u32",
        "CTZ32": "ash_sweep_ctz32",
        "POPC32": "__popc",
        "AS_UINT": "__float_as_uint",
        "AS_FLOAT": "__uint_as_float",
        "POWF": "powf",
        "WARP_SYNC": "__syncwarp()",
    },
    "metal": {
        "SIMD_BALLOT": "(unsigned int)(metal::simd_vote::vote_t)metal::simd_ballot",
        "SHFL_IDX_U32": "metal::simd_shuffle",
        "CTZ32": "(int)metal::ctz",
        "POPC32": "(int)metal::popcount",
        "AS_UINT": "as_type<unsigned int>",
        "AS_FLOAT": "as_type<float>",
        "POWF": "metal::pow",
        "WARP_SYNC": "",
    },
}


def sweep_source(body: str, platform: str) -> str:
    """展开 `sweep_kernels` 扩展占位符后再经 `kernels.source` 生成 Metal / CUDA 源码。"""
    for k, v in _SWEEP_REPLACE[platform].items():
        body = body.replace(k, v)
    return source(body, platform)


# ---- 1. 截面中性化内核（单趟 Chan 偏移合并 + 超融合中性化抽池归一化） -----------------

# 阶段一：单趟 Chan 偏移合并分组均值（TG=64, G_CAP=32 仅占 20.8 KB 共享内存）。
# 每个线程对每组首次遇到的有限值记录 s_ref[slot] 并累加 (v - s_ref[slot])，归约时按固定
# 线程顺序做精确偏移合并：完全免疫任意列位置的混合量级（如 col 0=1e12, col 260=[1,2]）、
# 大偏置常数分组（精确 0.0）与 fast-math 折叠，且对 A 股 32 个行业仅需单趟扫描全市场！
GROUP_MEANS_BODY = """
    TG_SHARED float s_ref[G_CAP * (TG + 1)];
    TG_SHARED float s_sum[G_CAP * (TG + 1)];
    TG_SHARED unsigned short s_cnt[G_CAP * (TG + 1)];
    int row = GROUP_ID;
    int tid = TID;
    int T = params[0];
    int N = params[1];
    int G = params[2];
    if (row >= T) return;
    long base = (long)row * (long)N;
    long gbase = (long)row * (long)G;
    int stride = TG + 1;

    for (int g0 = 0; g0 < G; g0 += G_CAP) {
        int g_end = g0 + G_CAP;
        if (g_end > G) g_end = G;
        int gw = g_end - g0;
        for (int g = 0; g < gw; ++g) {
            int slot = g * stride + tid;
            s_ref[slot] = 0.0f;
            s_sum[slot] = 0.0f;
            s_cnt[slot] = 0;
        }
        for (int j = tid; j < N; j += TG) {
            int g = (int)codes[base + j] - g0;
            if (g >= 0 && g < gw) {
                float v = x[base + j];
                if (IS_FINITE(v)) {
                    int slot = g * stride + tid;
                    unsigned short c = s_cnt[slot];
                    if (c == 0) {
                        s_ref[slot] = v;
                        s_sum[slot] = 0.0f;
                        s_cnt[slot] = 1;
                    } else {
                        s_sum[slot] += (v - s_ref[slot]);
                        s_cnt[slot] = (unsigned short)(c + 1);
                    }
                }
            }
        }
        BARRIER;
        for (int g = tid; g < gw; g += TG) {
            int off = g * stride;
            float gref = 0.0f;
            float tot = 0.0f;
            int cnt = 0;
            bool has_ref = false;
            for (int k = 0; k < TG; ++k) {
                int c = (int)s_cnt[off + k];
                if (c > 0) {
                    float rk = s_ref[off + k];
                    if (!has_ref) {
                        gref = rk;
                        has_ref = true;
                        tot = s_sum[off + k];
                    } else {
                        tot += s_sum[off + k] + (float)c * (rk - gref);
                    }
                    cnt += c;
                }
            }
            long out_at = (gbase + g0 + g) * 2;
            if (cnt > 0) {
                gmean[out_at] = gref;
                gmean[out_at + 1] = tot / (float)cnt;
            } else {
                gmean[out_at] = NAN_F;
                gmean[out_at + 1] = NAN_F;
            }
        }
        if (g_end < G) {
            BARRIER;
        }
    }
"""

# 阶段二 A：按 (g_ref, g_corr) 写出 group_demean（固定 GM_BUF=256，消除 G 维度 JIT 爆炸）。
APPLY_DEMEAN_BODY = """
    TG_SHARED float gm_ref[GM_BUF];
    TG_SHARED float gm_corr[GM_BUF];
    int row = GROUP_ID;
    int tid = TID;
    int T = params[0];
    int N = params[1];
    int G = params[2];
    if (row >= T) return;
    long base = (long)row * (long)N;
    long gbase = (long)row * (long)G;
    bool use_shm = (G <= GM_BUF);

    if (use_shm) {
        for (int g = tid; g < G; g += TG) {
            long at = (gbase + g) * 2;
            gm_ref[g] = gmean[at];
            gm_corr[g] = gmean[at + 1];
        }
        BARRIER;
    }
    for (int j = tid; j < N; j += TG) {
        int g = (int)codes[base + j];
        float res = NAN_F;
        if (g >= 0 && g < G) {
            float v = x[base + j];
            if (IS_FINITE(v)) {
                float mr = use_shm ? gm_ref[g] : gmean[(gbase + g) * 2];
                float mc = use_shm ? gm_corr[g] : gmean[(gbase + g) * 2 + 1];
                float d = (v - mr) - mc;
                if (IS_FINITE(d)) res = d;
            }
        }
        out[base + j] = res;
    }
"""

# 独立 vector_neut（TG=256，二阶补偿均值与协方差，大偏置输入精确居中）
VECTOR_NEUT_BODY = """
    TG_SHARED float s_red[5 * NSG];
    TG_SHARED float s_stat[8];
    int row = GROUP_ID;
    int tid = TID;
    int lane = tid & 31;
    int sg = tid >> 5;
    int T = params[0];
    int N = params[1];
    if (row >= T) return;
    long base = (long)row * (long)N;

    float sx = 0.0f, sy = 0.0f, cnt = 0.0f;
    float ymin = INF_F, ymax = -INF_F;
    for (int j = tid; j < N; j += TG) {
        float xv = x[base + j];
        float yv = y[base + j];
        if (IS_FINITE(xv) && IS_FINITE(yv)) {
            sx += xv;
            sy += yv;
            cnt += 1.0f;
            if (yv < ymin) ymin = yv;
            if (yv > ymax) ymax = yv;
        }
    }
    sx = SIMD_SUM(sx);
    sy = SIMD_SUM(sy);
    cnt = SIMD_SUM(cnt);
    for (int o = 16; o > 0; o >>= 1) {
        float lo = SHFL_XOR(ymin, o);
        if (lo < ymin) ymin = lo;
        float hi = SHFL_XOR(ymax, o);
        if (hi > ymax) ymax = hi;
    }
    if (lane == 0) {
        s_red[sg] = sx;
        s_red[NSG + sg] = sy;
        s_red[2 * NSG + sg] = cnt;
        s_red[3 * NSG + sg] = ymin;
        s_red[4 * NSG + sg] = ymax;
    }
    BARRIER;
    if (tid == 0) {
        float tx = 0.0f, ty = 0.0f, tc = 0.0f;
        float mn = INF_F, mx_v = -INF_F;
        for (int q = 0; q < NSG; ++q) {
            tx += s_red[q];
            ty += s_red[NSG + q];
            tc += s_red[2 * NSG + q];
            if (s_red[3 * NSG + q] < mn) mn = s_red[3 * NSG + q];
            if (s_red[4 * NSG + q] > mx_v) mx_v = s_red[4 * NSG + q];
        }
        s_stat[0] = tc;
        s_stat[1] = (tc > 0.0f) ? (tx / tc) : 0.0f;
        s_stat[2] = (tc > 0.0f) ? (ty / tc) : 0.0f;
        s_stat[3] = (mn == mx_v) ? 1.0f : 0.0f;
    }
    BARRIER;
    float tc = s_stat[0];
    if (tc < 2.0f) {
        for (int j = tid; j < N; j += TG) out[base + j] = NAN_F;
        return;
    }
    float ref_x = s_stat[1];
    float ref_y = s_stat[2];
    bool y_flat = (s_stat[3] > 0.0f);

    float sdx = 0.0f, sdy = 0.0f, num = 0.0f, den = 0.0f;
    for (int j = tid; j < N; j += TG) {
        float xv = x[base + j];
        float yv = y[base + j];
        if (IS_FINITE(xv) && IS_FINITE(yv)) {
            float dx = xv - ref_x;
            float dy = yv - ref_y;
            sdx += dx;
            sdy += dy;
            num += dx * dy;
            den += dy * dy;
        }
    }
    sdx = SIMD_SUM(sdx);
    sdy = SIMD_SUM(sdy);
    num = SIMD_SUM(num);
    den = SIMD_SUM(den);
    if (lane == 0) {
        s_red[sg] = sdx;
        s_red[NSG + sg] = sdy;
        s_red[2 * NSG + sg] = num;
        s_red[3 * NSG + sg] = den;
    }
    BARRIER;
    if (tid == 0) {
        float tdx = 0.0f, tdy = 0.0f, tn = 0.0f, td = 0.0f;
        for (int q = 0; q < NSG; ++q) {
            tdx += s_red[q];
            tdy += s_red[NSG + q];
            tn += s_red[2 * NSG + q];
            td += s_red[3 * NSG + q];
        }
        float cx_m = tdx / tc;
        float cy_m = tdy / tc;
        float num_c = tn - tc * cx_m * cy_m;
        float den_c = td - tc * cy_m * cy_m;
        s_stat[4] = cx_m;
        s_stat[5] = cy_m;
        s_stat[6] = (y_flat || !(den_c > 0.0f)) ? 0.0f : (num_c / den_c);
        s_stat[7] = (!y_flat && (tc * cy_m * cy_m > 0.5f * td)) ? 1.0f : 0.0f;
    }
    BARRIER;
    float cx_m = s_stat[4];
    float cy_m = s_stat[5];
    if (s_stat[7] > 0.0f) {
        float num2 = 0.0f, den2 = 0.0f;
        for (int j = tid; j < N; j += TG) {
            float xv = x[base + j];
            float yv = y[base + j];
            if (IS_FINITE(xv) && IS_FINITE(yv)) {
                float cx = (xv - ref_x) - cx_m;
                float cy = (yv - ref_y) - cy_m;
                num2 += cx * cy;
                den2 += cy * cy;
            }
        }
        num2 = SIMD_SUM(num2);
        den2 = SIMD_SUM(den2);
        if (lane == 0) {
            s_red[sg] = num2;
            s_red[NSG + sg] = den2;
        }
        BARRIER;
        if (tid == 0) {
            float tn = 0.0f, td = 0.0f;
            for (int q = 0; q < NSG; ++q) {
                tn += s_red[q];
                td += s_red[NSG + q];
            }
            s_stat[6] = (y_flat || td == 0.0f) ? 0.0f : (tn / td);
        }
        BARRIER;
    }
    float beta = s_stat[6];
    for (int j = tid; j < N; j += TG) {
        float xv = x[base + j];
        float yv = y[base + j];
        float res = NAN_F;
        if (IS_FINITE(xv) && IS_FINITE(yv)) {
            float cx = (xv - ref_x) - cx_m;
            float cy = (yv - ref_y) - cy_m;
            float r = cx - beta * cy;
            if (IS_FINITE(r)) res = r;
        }
        out[base + j] = res;
    }
"""


def _make_apply_ind_cap_body(write_ind: bool) -> str:
    """阶段二 B/C：给定偏移组均值 `gmean`，完成行业去均值与二阶补偿市值中性化。"""
    ind_store = "out_ind[base + j] = z;" if write_ind else ""
    reload_z = (
        "float z = out_ind[base + j];"
        if write_ind
        else """
        int g = (int)codes[base + j];
        float z = NAN_F;
        if (g >= 0 && g < G) {
            float v = x[base + j];
            if (IS_FINITE(v)) {
                float mr = use_shm ? gm_ref[g] : gmean[(gbase + g) * 2];
                float mc = use_shm ? gm_corr[g] : gmean[(gbase + g) * 2 + 1];
                float d = (v - mr) - mc;
                if (IS_FINITE(d)) z = d;
            }
        }"""
    )
    return f"""
    TG_SHARED float gm_ref[GM_BUF];
    TG_SHARED float gm_corr[GM_BUF];
    TG_SHARED float s_red[5 * NSG];
    TG_SHARED float s_stat[8];
    int row = GROUP_ID;
    int tid = TID;
    int lane = tid & 31;
    int sg = tid >> 5;
    int T = params[0];
    int N = params[1];
    int G = params[2];
    if (row >= T) return;
    long base = (long)row * (long)N;
    long gbase = (long)row * (long)G;
    bool use_shm = (G <= GM_BUF);

    if (use_shm) {{
        for (int g = tid; g < G; g += TG) {{
            long at = (gbase + g) * 2;
            gm_ref[g] = gmean[at];
            gm_corr[g] = gmean[at + 1];
        }}
        BARRIER;
    }}
    float sz = 0.0f, sy = 0.0f, c2 = 0.0f;
    float ymin = INF_F, ymax = -INF_F;
    for (int j = tid; j < N; j += TG) {{
        int g = (int)codes[base + j];
        float z = NAN_F;
        if (g >= 0 && g < G) {{
            float v = x[base + j];
            if (IS_FINITE(v)) {{
                float mr = use_shm ? gm_ref[g] : gmean[(gbase + g) * 2];
                float mc = use_shm ? gm_corr[g] : gmean[(gbase + g) * 2 + 1];
                float d = (v - mr) - mc;
                if (IS_FINITE(d)) z = d;
            }}
        }}
        {ind_store}
        if (IS_FINITE(z)) {{
            float yv = logcap[base + j];
            if (IS_FINITE(yv)) {{
                sz += z;
                sy += yv;
                c2 += 1.0f;
                if (yv < ymin) ymin = yv;
                if (yv > ymax) ymax = yv;
            }}
        }}
    }}
    sz = SIMD_SUM(sz);
    sy = SIMD_SUM(sy);
    c2 = SIMD_SUM(c2);
    for (int o = 16; o > 0; o >>= 1) {{
        float lo = SHFL_XOR(ymin, o);
        if (lo < ymin) ymin = lo;
        float hi = SHFL_XOR(ymax, o);
        if (hi > ymax) ymax = hi;
    }}
    if (lane == 0) {{
        s_red[sg] = sz;
        s_red[NSG + sg] = sy;
        s_red[2 * NSG + sg] = c2;
        s_red[3 * NSG + sg] = ymin;
        s_red[4 * NSG + sg] = ymax;
    }}
    BARRIER;
    if (tid == 0) {{
        float tz = 0.0f, ty = 0.0f, tc = 0.0f;
        float mn = INF_F, mx_v = -INF_F;
        for (int q = 0; q < NSG; ++q) {{
            tz += s_red[q];
            ty += s_red[NSG + q];
            tc += s_red[2 * NSG + q];
            if (s_red[3 * NSG + q] < mn) mn = s_red[3 * NSG + q];
            if (s_red[4 * NSG + q] > mx_v) mx_v = s_red[4 * NSG + q];
        }}
        s_stat[0] = tc;
        s_stat[1] = (tc > 0.0f) ? (tz / tc) : 0.0f;
        s_stat[2] = (tc > 0.0f) ? (ty / tc) : 0.0f;
        s_stat[3] = (mn == mx_v) ? 1.0f : 0.0f;
    }}
    BARRIER;
    float tc = s_stat[0];
    if (tc < 2.0f) {{
        for (int j = tid; j < N; j += TG) out_cap[base + j] = NAN_F;
        return;
    }}
    float ref_z = s_stat[1];
    float ref_y = s_stat[2];
    bool y_flat = (s_stat[3] > 0.0f);

    float sdz = 0.0f, sdy = 0.0f, num = 0.0f, den = 0.0f;
    for (int j = tid; j < N; j += TG) {{
        {reload_z}
        float yv = logcap[base + j];
        if (IS_FINITE(z) && IS_FINITE(yv)) {{
            float dz = z - ref_z;
            float dy = yv - ref_y;
            sdz += dz;
            sdy += dy;
            num += dz * dy;
            den += dy * dy;
        }}
    }}
    sdz = SIMD_SUM(sdz);
    sdy = SIMD_SUM(sdy);
    num = SIMD_SUM(num);
    den = SIMD_SUM(den);
    if (lane == 0) {{
        s_red[sg] = sdz;
        s_red[NSG + sg] = sdy;
        s_red[2 * NSG + sg] = num;
        s_red[3 * NSG + sg] = den;
    }}
    BARRIER;
    if (tid == 0) {{
        float tdz = 0.0f, tdy = 0.0f, tn = 0.0f, td = 0.0f;
        for (int q = 0; q < NSG; ++q) {{
            tdz += s_red[q];
            tdy += s_red[NSG + q];
            tn += s_red[2 * NSG + q];
            td += s_red[3 * NSG + q];
        }}
        float cz_m = tdz / tc;
        float cy_m = tdy / tc;
        float num_c = tn - tc * cz_m * cy_m;
        float den_c = td - tc * cy_m * cy_m;
        s_stat[4] = cz_m;
        s_stat[5] = cy_m;
        s_stat[6] = (y_flat || !(den_c > 0.0f)) ? 0.0f : (num_c / den_c);
        s_stat[7] = (!y_flat && (tc * cy_m * cy_m > 0.5f * td)) ? 1.0f : 0.0f;
    }}
    BARRIER;
    float cz_m = s_stat[4];
    float cy_m = s_stat[5];
    if (s_stat[7] > 0.0f) {{
        float num2 = 0.0f, den2 = 0.0f;
        for (int j = tid; j < N; j += TG) {{
            {reload_z}
            float yv = logcap[base + j];
            if (IS_FINITE(z) && IS_FINITE(yv)) {{
                float cz = (z - ref_z) - cz_m;
                float cy = (yv - ref_y) - cy_m;
                num2 += cz * cy;
                den2 += cy * cy;
            }}
        }}
        num2 = SIMD_SUM(num2);
        den2 = SIMD_SUM(den2);
        if (lane == 0) {{
            s_red[sg] = num2;
            s_red[NSG + sg] = den2;
        }}
        BARRIER;
        if (tid == 0) {{
            float tn = 0.0f, td = 0.0f;
            for (int q = 0; q < NSG; ++q) {{
                tn += s_red[q];
                td += s_red[NSG + q];
            }}
            s_stat[6] = (y_flat || td == 0.0f) ? 0.0f : (tn / td);
        }}
        BARRIER;
    }}
    float beta = s_stat[6];

    for (int j = tid; j < N; j += TG) {{
        {reload_z}
        float yv = logcap[base + j];
        float res = NAN_F;
        if (IS_FINITE(z) && IS_FINITE(yv)) {{
            float cz = (z - ref_z) - cz_m;
            float cy = (yv - ref_y) - cy_m;
            float r = cz - beta * cy;
            if (IS_FINITE(r)) res = r;
        }}
        out_cap[base + j] = res;
    }}
"""


APPLY_CAP_IND_BODY = _make_apply_ind_cap_body(write_ind=False)
APPLY_IND_AND_CAP_BODY = _make_apply_ind_cap_body(write_ind=True)

# P0 超融合内核（阶段 B+C）：基于 _group_means 产出的轻量 (T, G, 2) 组统计，在 TG=256（仅 3 KB
# 共享内存，满占用）下一次性完成全市场 cap+industry 回归统计 + 主池/前缀对齐嵌套子池多中性化
# 二阶补偿 L1 归一化 + 末日覆盖率计数，彻底消除全市场 (T, N) 中性化面板写回 DRAM！
# 全部累加器采用标量寄存器避免局部数组栈溢出。
# 参数 params: [T, N, G, M0, M1, neut_mask, has_sub, want_cov, has_anchor]
#   neut_mask: bit 0 = none, bit 1 = industry, bit 2 = cap+industry（按 0,1,2 顺序写入 K 通道）
#   has_anchor: 1 时用预计算 lc_anchor[row] 做单趟偏移 OLS（近相消时自动回退精确二趟）
NEUT_POOL_NORM_BODY = """
    TG_SHARED float gm_ref[256];
    TG_SHARED float gm_corr[256];
    TG_SHARED float s_red[24 * NSG];
    TG_SHARED float s_stat[40 + NSG];
    int row = GROUP_ID;
    int tid = TID;
    int lane = tid & 31;
    int sg = tid >> 5;
    int T = params[0];
    int N = params[1];
    int G = params[2];
    int M0 = params[3];
    int M1 = params[4];
    int neut_mask = params[5];
    int has_sub = params[6];
    int want_cov = params[7];
    int has_anchor = params[8];
    if (row >= T) return;

    long base = (long)row * (long)N;
    long mbase = (long)row * (long)M0;
    bool want_none = (neut_mask & 1) != 0;
    bool want_ind = (neut_mask & 2) != 0;
    bool want_ci = (neut_mask & 4) != 0;
    int k_none = 0;
    int k_ind = want_none ? 1 : 0;
    int k_ci = k_ind + (want_ind ? 1 : 0);

    // 阶段 A：将 (T, G, 2) 组统计载入共享内存（2 KB）
    if ((want_ind || want_ci) && G > 0) {
        long gbase = (long)row * (long)G * 2L;
        for (int g = tid; g < G; g += TG) {
            gm_ref[g] = gmean[gbase + (long)g * 2L];
            gm_corr[g] = gmean[gbase + (long)g * 2L + 1L];
        }
        BARRIER;
    }

    // 阶段 B：满占用全市场 cap+industry OLS 统计（无需落盘 out_ind / out_cap）
    float cap_tc = 0.0f, ref_z = 0.0f, ref_y = 0.0f, cz_m = 0.0f, cy_m = 0.0f, beta = 0.0f;
    if (want_ci && G > 0) {
        float anc_y = (has_anchor != 0) ? lc_anchor[row] : NAN_F;
        if (has_anchor != 0 && IS_FINITE(anc_y)) {
            // 单趟偏移 OLS：z 已由行业去均值天然近 0，y 减去预计算行锚点 anc_y
            float sz = 0.0f, sy = 0.0f, sxy = 0.0f, syy = 0.0f, c2 = 0.0f;
            float ymin = INF_F, ymax = -INF_F;
            for (int j = tid; j < N; j += TG) {
                int g = (int)codes[base + j];
                if (g >= 0 && g < G) {
                    float v = x[base + j];
                    if (IS_FINITE(v)) {
                        float z = (v - gm_ref[g]) - gm_corr[g];
                        float yv = logcap[base + j];
                        if (IS_FINITE(z) && IS_FINITE(yv)) {
                            float dy = yv - anc_y;
                            sz += z;
                            sy += dy;
                            sxy += z * dy;
                            syy += dy * dy;
                            c2 += 1.0f;
                            if (yv < ymin) ymin = yv;
                            if (yv > ymax) ymax = yv;
                        }
                    }
                }
            }
            sz = SIMD_SUM(sz);
            sy = SIMD_SUM(sy);
            sxy = SIMD_SUM(sxy);
            syy = SIMD_SUM(syy);
            c2 = SIMD_SUM(c2);
            for (int o = 16; o > 0; o >>= 1) {
                float lo = SHFL_XOR(ymin, o);
                if (lo < ymin) ymin = lo;
                float hi = SHFL_XOR(ymax, o);
                if (hi > ymax) ymax = hi;
            }
            if (lane == 0) {
                s_red[0 * NSG + sg] = sz;
                s_red[1 * NSG + sg] = sy;
                s_red[2 * NSG + sg] = sxy;
                s_red[3 * NSG + sg] = syy;
                s_red[4 * NSG + sg] = c2;
                s_red[5 * NSG + sg] = ymin;
                s_red[6 * NSG + sg] = ymax;
            }
            BARRIER;
            if (tid == 0) {
                float tz = 0.0f, ty = 0.0f, tn = 0.0f, td = 0.0f, tc = 0.0f;
                float mn = INF_F, mx_v = -INF_F;
                for (int q = 0; q < NSG; ++q) {
                    tz += s_red[0 * NSG + q];
                    ty += s_red[1 * NSG + q];
                    tn += s_red[2 * NSG + q];
                    td += s_red[3 * NSG + q];
                    tc += s_red[4 * NSG + q];
                    if (s_red[5 * NSG + q] < mn) mn = s_red[5 * NSG + q];
                    if (s_red[6 * NSG + q] > mx_v) mx_v = s_red[6 * NSG + q];
                }
                bool y_flat = (mn == mx_v);
                float cmz = (tc > 0.0f) ? (tz / tc) : 0.0f;
                float cmy = (tc > 0.0f) ? (ty / tc) : 0.0f;
                float num_c = tn - tc * cmz * cmy;
                float den_c = td - tc * cmy * cmy;
                s_stat[0] = tc;
                s_stat[1] = 0.0f;
                s_stat[2] = anc_y;
                s_stat[3] = y_flat ? 1.0f : 0.0f;
                s_stat[4] = cmz;
                s_stat[5] = cmy;
                s_stat[6] = (y_flat || !(den_c > 0.0f)) ? 0.0f : (num_c / den_c);
                bool need_recalc = (!y_flat && tc >= 2.0f)
                    && (!IS_FINITE(num_c) || !IS_FINITE(den_c)
                        || (tc * cmy * cmy > 0.5f * td)
                        || (tc * ((cmz < 0.0f ? -cmz : cmz) * (cmy < 0.0f ? -cmy : cmy)) > 0.5f * (tn < 0.0f ? -tn : tn)));
                s_stat[7] = need_recalc ? 1.0f : 0.0f;
            }
            BARRIER;
            cap_tc = s_stat[0];
            if (cap_tc >= 2.0f) {
                ref_z = s_stat[1];
                ref_y = s_stat[2];
                bool y_flat = (s_stat[3] > 0.0f);
                cz_m = s_stat[4];
                cy_m = s_stat[5];
                if (s_stat[7] > 0.0f) {
                    float num2 = 0.0f, den2 = 0.0f;
                    for (int j = tid; j < N; j += TG) {
                        int g = (int)codes[base + j];
                        if (g >= 0 && g < G) {
                            float v = x[base + j];
                            if (IS_FINITE(v)) {
                                float z = (v - gm_ref[g]) - gm_corr[g];
                                float yv = logcap[base + j];
                                if (IS_FINITE(z) && IS_FINITE(yv)) {
                                    float cz = (z - ref_z) - cz_m;
                                    float cy = (yv - ref_y) - cy_m;
                                    num2 += cz * cy;
                                    den2 += cy * cy;
                                }
                            }
                        }
                    }
                    num2 = SIMD_SUM(num2);
                    den2 = SIMD_SUM(den2);
                    if (lane == 0) {
                        s_red[sg] = num2;
                        s_red[NSG + sg] = den2;
                    }
                    BARRIER;
                    if (tid == 0) {
                        float tn = 0.0f, td = 0.0f;
                        for (int q = 0; q < NSG; ++q) {
                            tn += s_red[q];
                            td += s_red[NSG + q];
                        }
                        s_stat[6] = (y_flat || td == 0.0f) ? 0.0f : (tn / td);
                    }
                    BARRIER;
                }
                beta = s_stat[6];
            }
        } else {
            float sz = 0.0f, sy = 0.0f, c2 = 0.0f;
            float ymin = INF_F, ymax = -INF_F;
            for (int j = tid; j < N; j += TG) {
                int g = (int)codes[base + j];
                if (g >= 0 && g < G) {
                    float v = x[base + j];
                    if (IS_FINITE(v)) {
                        float z = (v - gm_ref[g]) - gm_corr[g];
                        if (IS_FINITE(z)) {
                            float yv = logcap[base + j];
                            if (IS_FINITE(yv)) {
                                sz += z;
                                sy += yv;
                                c2 += 1.0f;
                                if (yv < ymin) ymin = yv;
                                if (yv > ymax) ymax = yv;
                            }
                        }
                    }
                }
            }
            sz = SIMD_SUM(sz);
            sy = SIMD_SUM(sy);
            c2 = SIMD_SUM(c2);
            for (int o = 16; o > 0; o >>= 1) {
                float lo = SHFL_XOR(ymin, o);
                if (lo < ymin) ymin = lo;
                float hi = SHFL_XOR(ymax, o);
                if (hi > ymax) ymax = hi;
            }
            if (lane == 0) {
                s_red[sg] = sz;
                s_red[NSG + sg] = sy;
                s_red[2 * NSG + sg] = c2;
                s_red[3 * NSG + sg] = ymin;
                s_red[4 * NSG + sg] = ymax;
            }
            BARRIER;
            if (tid == 0) {
                float tz = 0.0f, ty = 0.0f, tc = 0.0f;
                float mn = INF_F, mx_v = -INF_F;
                for (int q = 0; q < NSG; ++q) {
                    tz += s_red[q];
                    ty += s_red[NSG + q];
                    tc += s_red[2 * NSG + q];
                    if (s_red[3 * NSG + q] < mn) mn = s_red[3 * NSG + q];
                    if (s_red[4 * NSG + q] > mx_v) mx_v = s_red[4 * NSG + q];
                }
                s_stat[0] = tc;
                s_stat[1] = (tc > 0.0f) ? (tz / tc) : 0.0f;
                s_stat[2] = (tc > 0.0f) ? (ty / tc) : 0.0f;
                s_stat[3] = (mn == mx_v) ? 1.0f : 0.0f;
            }
            BARRIER;
            cap_tc = s_stat[0];
            if (cap_tc >= 2.0f) {
                ref_z = s_stat[1];
                ref_y = s_stat[2];
                bool y_flat = (s_stat[3] > 0.0f);
                float sdz = 0.0f, sdy = 0.0f, num = 0.0f, den = 0.0f;
                for (int j = tid; j < N; j += TG) {
                    int g = (int)codes[base + j];
                    if (g >= 0 && g < G) {
                        float v = x[base + j];
                        if (IS_FINITE(v)) {
                            float z = (v - gm_ref[g]) - gm_corr[g];
                            float yv = logcap[base + j];
                            if (IS_FINITE(z) && IS_FINITE(yv)) {
                                float dz = z - ref_z;
                                float dy = yv - ref_y;
                                sdz += dz;
                                sdy += dy;
                                num += dz * dy;
                                den += dy * dy;
                            }
                        }
                    }
                }
                sdz = SIMD_SUM(sdz);
                sdy = SIMD_SUM(sdy);
                num = SIMD_SUM(num);
                den = SIMD_SUM(den);
                if (lane == 0) {
                    s_red[sg] = sdz;
                    s_red[NSG + sg] = sdy;
                    s_red[2 * NSG + sg] = num;
                    s_red[3 * NSG + sg] = den;
                }
                BARRIER;
                if (tid == 0) {
                    float tdz = 0.0f, tdy = 0.0f, tn = 0.0f, td = 0.0f;
                    for (int q = 0; q < NSG; ++q) {
                        tdz += s_red[q];
                        tdy += s_red[NSG + q];
                        tn += s_red[2 * NSG + q];
                        td += s_red[3 * NSG + q];
                    }
                    float cmz = tdz / cap_tc;
                    float cmy = tdy / cap_tc;
                    float num_c = tn - cap_tc * cmz * cmy;
                    float den_c = td - cap_tc * cmy * cmy;
                    s_stat[4] = cmz;
                    s_stat[5] = cmy;
                    s_stat[6] = (y_flat || !(den_c > 0.0f)) ? 0.0f : (num_c / den_c);
                    s_stat[7] = (!y_flat && (cap_tc * cmy * cmy > 0.5f * td)) ? 1.0f : 0.0f;
                }
                BARRIER;
                cz_m = s_stat[4];
                cy_m = s_stat[5];
                if (s_stat[7] > 0.0f) {
                    float num2 = 0.0f, den2 = 0.0f;
                    for (int j = tid; j < N; j += TG) {
                        int g = (int)codes[base + j];
                        if (g >= 0 && g < G) {
                            float v = x[base + j];
                            if (IS_FINITE(v)) {
                                float z = (v - gm_ref[g]) - gm_corr[g];
                                float yv = logcap[base + j];
                                if (IS_FINITE(z) && IS_FINITE(yv)) {
                                    float cz = (z - ref_z) - cz_m;
                                    float cy = (yv - ref_y) - cy_m;
                                    num2 += cz * cy;
                                    den2 += cy * cy;
                                }
                            }
                        }
                    }
                    num2 = SIMD_SUM(num2);
                    den2 = SIMD_SUM(den2);
                    if (lane == 0) {
                        s_red[sg] = num2;
                        s_red[NSG + sg] = den2;
                    }
                    BARRIER;
                    if (tid == 0) {
                        float tn = 0.0f, td = 0.0f;
                        for (int q = 0; q < NSG; ++q) {
                            tn += s_red[q];
                            td += s_red[NSG + q];
                        }
                        s_stat[6] = (y_flat || td == 0.0f) ? 0.0f : (tn / td);
                    }
                    BARRIER;
                }
                beta = s_stat[6];
            }
        }
    }

    // 阶段 C1：标量寄存器同步规约 3 种中性化 × (主池 + 前缀子池) 均值/范围与末日覆盖率
    // 槽位固定编码：0=main_none, 1=main_ind, 2=main_ci, 3=sub_none, 4=sub_ind, 5=sub_ci
    float sx0 = 0.0f, sc0 = 0.0f, mn0 = INF_F, mx0 = -INF_F;
    float sx1 = 0.0f, sc1 = 0.0f, mn1 = INF_F, mx1 = -INF_F;
    float sx2 = 0.0f, sc2 = 0.0f, mn2 = INF_F, mx2 = -INF_F;
    float sx3 = 0.0f, sc3 = 0.0f, mn3 = INF_F, mx3 = -INF_F;
    float sx4 = 0.0f, sc4 = 0.0f, mn4 = INF_F, mx4 = -INF_F;
    float sx5 = 0.0f, sc5 = 0.0f, mn5 = INF_F, mx5 = -INF_F;
    float my_cov = 0.0f;
    bool do_cov = (want_cov != 0 && row == T - 1);

    for (int j = tid; j < M0; j += TG) {
        unsigned char bits = (unsigned char)pool_bits[mbase + j];
        if (bits == 0) continue;
        bool in_m = (bits & 1u) != 0;
        bool in_s = (has_sub != 0) && (j < M1) && ((bits & 2u) != 0);
        int col = cols[j];
        float vx = x[base + col];
        if (!IS_FINITE(vx)) continue;
        if (do_cov && in_m) my_cov += 1.0f;
        if (want_none) {
            if (in_m) { sx0 += vx; sc0 += 1.0f; if (vx < mn0) mn0 = vx; if (vx > mx0) mx0 = vx; }
            if (in_s) { sx3 += vx; sc3 += 1.0f; if (vx < mn3) mn3 = vx; if (vx > mx3) mx3 = vx; }
        }
        if ((want_ind || want_ci) && G > 0) {
            int g = (int)codes[base + col];
            if (g >= 0 && g < G) {
                float zi = (vx - gm_ref[g]) - gm_corr[g];
                if (IS_FINITE(zi)) {
                    if (want_ind) {
                        if (in_m) { sx1 += zi; sc1 += 1.0f; if (zi < mn1) mn1 = zi; if (zi > mx1) mx1 = zi; }
                        if (in_s) { sx4 += zi; sc4 += 1.0f; if (zi < mn4) mn4 = zi; if (zi > mx4) mx4 = zi; }
                    }
                    if (want_ci && cap_tc >= 2.0f) {
                        float yv = logcap[base + col];
                        if (IS_FINITE(yv)) {
                            float zc = ((zi - ref_z) - cz_m) - beta * ((yv - ref_y) - cy_m);
                            if (IS_FINITE(zc)) {
                                if (in_m) { sx2 += zc; sc2 += 1.0f; if (zc < mn2) mn2 = zc; if (zc > mx2) mx2 = zc; }
                                if (in_s) { sx5 += zc; sc5 += 1.0f; if (zc < mn5) mn5 = zc; if (zc > mx5) mx5 = zc; }
                            }
                        }
                    }
                }
            }
        }
    }

    if (do_cov) {
        my_cov = SIMD_SUM(my_cov);
        if (lane == 0) s_stat[40 + sg] = my_cov;
    }
    // 将 6 个槽位的 (sum, cnt, min, max) 一次性写入 s_red[0..24*NSG-1]，仅 1 次 BARRIER
    {
        float v;
        if (want_none) {
            v = SIMD_SUM(sx0); if (lane == 0) s_red[0 * NSG + sg] = v;
            v = SIMD_SUM(sc0); if (lane == 0) s_red[1 * NSG + sg] = v;
            for (int o = 16; o > 0; o >>= 1) { float a = SHFL_XOR(mn0, o); if (a < mn0) mn0 = a; float b = SHFL_XOR(mx0, o); if (b > mx0) mx0 = b; }
            if (lane == 0) { s_red[2 * NSG + sg] = mn0; s_red[3 * NSG + sg] = mx0; }
            if (has_sub) {
                v = SIMD_SUM(sx3); if (lane == 0) s_red[12 * NSG + sg] = v;
                v = SIMD_SUM(sc3); if (lane == 0) s_red[13 * NSG + sg] = v;
                for (int o = 16; o > 0; o >>= 1) { float a = SHFL_XOR(mn3, o); if (a < mn3) mn3 = a; float b = SHFL_XOR(mx3, o); if (b > mx3) mx3 = b; }
                if (lane == 0) { s_red[14 * NSG + sg] = mn3; s_red[15 * NSG + sg] = mx3; }
            }
        }
        if (want_ind) {
            v = SIMD_SUM(sx1); if (lane == 0) s_red[4 * NSG + sg] = v;
            v = SIMD_SUM(sc1); if (lane == 0) s_red[5 * NSG + sg] = v;
            for (int o = 16; o > 0; o >>= 1) { float a = SHFL_XOR(mn1, o); if (a < mn1) mn1 = a; float b = SHFL_XOR(mx1, o); if (b > mx1) mx1 = b; }
            if (lane == 0) { s_red[6 * NSG + sg] = mn1; s_red[7 * NSG + sg] = mx1; }
            if (has_sub) {
                v = SIMD_SUM(sx4); if (lane == 0) s_red[16 * NSG + sg] = v;
                v = SIMD_SUM(sc4); if (lane == 0) s_red[17 * NSG + sg] = v;
                for (int o = 16; o > 0; o >>= 1) { float a = SHFL_XOR(mn4, o); if (a < mn4) mn4 = a; float b = SHFL_XOR(mx4, o); if (b > mx4) mx4 = b; }
                if (lane == 0) { s_red[18 * NSG + sg] = mn4; s_red[19 * NSG + sg] = mx4; }
            }
        }
        if (want_ci) {
            v = SIMD_SUM(sx2); if (lane == 0) s_red[8 * NSG + sg] = v;
            v = SIMD_SUM(sc2); if (lane == 0) s_red[9 * NSG + sg] = v;
            for (int o = 16; o > 0; o >>= 1) { float a = SHFL_XOR(mn2, o); if (a < mn2) mn2 = a; float b = SHFL_XOR(mx2, o); if (b > mx2) mx2 = b; }
            if (lane == 0) { s_red[10 * NSG + sg] = mn2; s_red[11 * NSG + sg] = mx2; }
            if (has_sub) {
                v = SIMD_SUM(sx5); if (lane == 0) s_red[20 * NSG + sg] = v;
                v = SIMD_SUM(sc5); if (lane == 0) s_red[21 * NSG + sg] = v;
                for (int o = 16; o > 0; o >>= 1) { float a = SHFL_XOR(mn5, o); if (a < mn5) mn5 = a; float b = SHFL_XOR(mx5, o); if (b > mx5) mx5 = b; }
                if (lane == 0) { s_red[22 * NSG + sg] = mn5; s_red[23 * NSG + sg] = mx5; }
            }
        }
    }
    BARRIER;
    if (tid == 0) {
        if (do_cov) {
            float tcov = 0.0f;
            for (int q = 0; q < NSG; ++q) tcov += s_stat[40 + q];
            cov_out[0] = tcov;
        }
        float any_ok = 0.0f;
        for (int s_i = 0; s_i < 6; ++s_i) {
            bool active_slot = ((s_i % 3 == 0 && want_none) || (s_i % 3 == 1 && want_ind) || (s_i % 3 == 2 && want_ci))
                            && (s_i < 3 || has_sub != 0);
            if (!active_slot) {
                s_stat[8 + s_i * 5 + 0] = 0.0f;
                s_stat[8 + s_i * 5 + 1] = 0.0f;
                s_stat[8 + s_i * 5 + 2] = 0.0f;
                s_stat[8 + s_i * 5 + 3] = 0.0f;
                s_stat[8 + s_i * 5 + 4] = 0.0f;
                continue;
            }
            float tx = 0.0f, tc = 0.0f, mn = INF_F, mx_v = -INF_F;
            for (int q = 0; q < NSG; ++q) {
                tx += s_red[(s_i * 4 + 0) * NSG + q];
                tc += s_red[(s_i * 4 + 1) * NSG + q];
                float vmn = s_red[(s_i * 4 + 2) * NSG + q];
                float vmx = s_red[(s_i * 4 + 3) * NSG + q];
                if (vmn < mn) mn = vmn;
                if (vmx > mx_v) mx_v = vmx;
            }
            float rf = (tc > 0.0f) ? (tx / tc) : 0.0f;
            bool ok = (tc >= 2.0f) && (mn != mx_v) && IS_FINITE(rf);
            s_stat[8 + s_i * 5 + 0] = tc;
            s_stat[8 + s_i * 5 + 1] = rf;
            s_stat[8 + s_i * 5 + 2] = ok ? 1.0f : 0.0f;
            s_stat[8 + s_i * 5 + 3] = 0.0f;
            s_stat[8 + s_i * 5 + 4] = 0.0f;
            if (ok) any_ok = 1.0f;
        }
        s_stat[38] = any_ok;
    }
    BARRIER;

    long tm0 = (long)T * (long)M0;
    long tm1 = (long)T * (long)M1;
    long rb0 = (long)row * (long)M0;
    long rb1 = (long)row * (long)M1;
    if (s_stat[38] == 0.0f) {
        for (int j = tid; j < M0; j += TG) {
            if (want_none) {
                w_main[(long)k_none * tm0 + rb0 + j] = NAN_F;
                if (has_sub && j < M1) w_sub[(long)k_none * tm1 + rb1 + j] = NAN_F;
            }
            if (want_ind) {
                w_main[(long)k_ind * tm0 + rb0 + j] = NAN_F;
                if (has_sub && j < M1) w_sub[(long)k_ind * tm1 + rb1 + j] = NAN_F;
            }
            if (want_ci) {
                w_main[(long)k_ci * tm0 + rb0 + j] = NAN_F;
                if (has_sub && j < M1) w_sub[(long)k_ci * tm1 + rb1 + j] = NAN_F;
            }
        }
        return;
    }

    float pr0 = s_stat[8 + 0 * 5 + 1], pr1 = s_stat[8 + 1 * 5 + 1], pr2 = s_stat[8 + 2 * 5 + 1];
    float pr3 = s_stat[8 + 3 * 5 + 1], pr4 = s_stat[8 + 4 * 5 + 1], pr5 = s_stat[8 + 5 * 5 + 1];
    bool ok0 = s_stat[8 + 0 * 5 + 2] > 0.0f, ok1 = s_stat[8 + 1 * 5 + 2] > 0.0f, ok2 = s_stat[8 + 2 * 5 + 2] > 0.0f;
    bool ok3 = s_stat[8 + 3 * 5 + 2] > 0.0f, ok4 = s_stat[8 + 4 * 5 + 2] > 0.0f, ok5 = s_stat[8 + 5 * 5 + 2] > 0.0f;

    // 阶段 C2：二阶补偿偏移与 L1 范数（全部命中 L2 缓存）
    float sd0 = 0.0f, tt0 = 0.0f, sd1 = 0.0f, tt1 = 0.0f, sd2 = 0.0f, tt2 = 0.0f;
    float sd3 = 0.0f, tt3 = 0.0f, sd4 = 0.0f, tt4 = 0.0f, sd5 = 0.0f, tt5 = 0.0f;
    for (int j = tid; j < M0; j += TG) {
        unsigned char bits = (unsigned char)pool_bits[mbase + j];
        if (bits == 0) continue;
        bool in_m = (bits & 1u) != 0;
        bool in_s = (has_sub != 0) && (j < M1) && ((bits & 2u) != 0);
        int col = cols[j];
        float vx = x[base + col];
        if (!IS_FINITE(vx)) continue;
        if (want_none) {
            if (in_m && ok0) { float d = vx - pr0; sd0 += d; tt0 += (d < 0.0f) ? -d : d; }
            if (in_s && ok3) { float d = vx - pr3; sd3 += d; tt3 += (d < 0.0f) ? -d : d; }
        }
        if ((want_ind || want_ci) && G > 0) {
            int g = (int)codes[base + col];
            if (g >= 0 && g < G) {
                float zi = (vx - gm_ref[g]) - gm_corr[g];
                if (IS_FINITE(zi)) {
                    if (want_ind) {
                        if (in_m && ok1) { float d = zi - pr1; sd1 += d; tt1 += (d < 0.0f) ? -d : d; }
                        if (in_s && ok4) { float d = zi - pr4; sd4 += d; tt4 += (d < 0.0f) ? -d : d; }
                    }
                    if (want_ci && cap_tc >= 2.0f) {
                        float yv = logcap[base + col];
                        if (IS_FINITE(yv)) {
                            float zc = ((zi - ref_z) - cz_m) - beta * ((yv - ref_y) - cy_m);
                            if (IS_FINITE(zc)) {
                                if (in_m && ok2) { float d = zc - pr2; sd2 += d; tt2 += (d < 0.0f) ? -d : d; }
                                if (in_s && ok5) { float d = zc - pr5; sd5 += d; tt5 += (d < 0.0f) ? -d : d; }
                            }
                        }
                    }
                }
            }
        }
    }
    {
        float v;
        if (ok0) { v = SIMD_SUM(sd0); if (lane == 0) s_red[0 * NSG + sg] = v; v = SIMD_SUM(tt0); if (lane == 0) s_red[1 * NSG + sg] = v; }
        if (ok1) { v = SIMD_SUM(sd1); if (lane == 0) s_red[2 * NSG + sg] = v; v = SIMD_SUM(tt1); if (lane == 0) s_red[3 * NSG + sg] = v; }
        if (ok2) { v = SIMD_SUM(sd2); if (lane == 0) s_red[4 * NSG + sg] = v; v = SIMD_SUM(tt2); if (lane == 0) s_red[5 * NSG + sg] = v; }
        if (ok3) { v = SIMD_SUM(sd3); if (lane == 0) s_red[6 * NSG + sg] = v; v = SIMD_SUM(tt3); if (lane == 0) s_red[7 * NSG + sg] = v; }
        if (ok4) { v = SIMD_SUM(sd4); if (lane == 0) s_red[8 * NSG + sg] = v; v = SIMD_SUM(tt4); if (lane == 0) s_red[9 * NSG + sg] = v; }
        if (ok5) { v = SIMD_SUM(sd5); if (lane == 0) s_red[10 * NSG + sg] = v; v = SIMD_SUM(tt5); if (lane == 0) s_red[11 * NSG + sg] = v; }
    }
    BARRIER;
    if (tid == 0) {
        float any_recalc = 0.0f;
        for (int s_i = 0; s_i < 6; ++s_i) {
            float tc = s_stat[8 + s_i * 5 + 0];
            if (s_stat[8 + s_i * 5 + 2] > 0.0f) {
                float tsd = 0.0f, tt = 0.0f;
                for (int q = 0; q < NSG; ++q) {
                    tsd += s_red[(s_i * 2 + 0) * NSG + q];
                    tt += s_red[(s_i * 2 + 1) * NSG + q];
                }
                float dm = tsd / tc;
                float adm = (dm < 0.0f) ? -dm : dm;
                s_stat[8 + s_i * 5 + 3] = dm;
                s_stat[8 + s_i * 5 + 4] = (tt > 0.0f && IS_FINITE(tt)) ? (1.0f / tt) : 0.0f;
                bool rec = (adm * tc > 1e-6f * tt);
                s_stat[40 + s_i] = rec ? 1.0f : 0.0f;
                if (rec) any_recalc = 1.0f;
            } else {
                s_stat[40 + s_i] = 0.0f;
            }
        }
        s_stat[39] = any_recalc;
    }
    BARRIER;

    float dm0 = s_stat[8 + 0 * 5 + 3], dm1 = s_stat[8 + 1 * 5 + 3], dm2 = s_stat[8 + 2 * 5 + 3];
    float dm3 = s_stat[8 + 3 * 5 + 3], dm4 = s_stat[8 + 4 * 5 + 3], dm5 = s_stat[8 + 5 * 5 + 3];

    if (s_stat[39] > 0.0f) {
        bool rc0 = s_stat[40] > 0.0f, rc1 = s_stat[41] > 0.0f, rc2 = s_stat[42] > 0.0f;
        bool rc3 = s_stat[43] > 0.0f, rc4 = s_stat[44] > 0.0f, rc5 = s_stat[45] > 0.0f;
        float t20 = 0.0f, t21 = 0.0f, t22 = 0.0f, t23 = 0.0f, t24 = 0.0f, t25 = 0.0f;
        for (int j = tid; j < M0; j += TG) {
            unsigned char bits = (unsigned char)pool_bits[mbase + j];
            if (bits == 0) continue;
            bool in_m = (bits & 1u) != 0;
            bool in_s = (has_sub != 0) && (j < M1) && ((bits & 2u) != 0);
            int col = cols[j];
            float vx = x[base + col];
            if (!IS_FINITE(vx)) continue;
            if (want_none) {
                if (in_m && rc0) { float d = (vx - pr0) - dm0; t20 += (d < 0.0f) ? -d : d; }
                if (in_s && rc3) { float d = (vx - pr3) - dm3; t23 += (d < 0.0f) ? -d : d; }
            }
            if ((want_ind || want_ci) && G > 0) {
                int g = (int)codes[base + col];
                if (g >= 0 && g < G) {
                    float zi = (vx - gm_ref[g]) - gm_corr[g];
                    if (IS_FINITE(zi)) {
                        if (want_ind) {
                            if (in_m && rc1) { float d = (zi - pr1) - dm1; t21 += (d < 0.0f) ? -d : d; }
                            if (in_s && rc4) { float d = (zi - pr4) - dm4; t24 += (d < 0.0f) ? -d : d; }
                        }
                        if (want_ci && cap_tc >= 2.0f) {
                            float yv = logcap[base + col];
                            if (IS_FINITE(yv)) {
                                float zc = ((zi - ref_z) - cz_m) - beta * ((yv - ref_y) - cy_m);
                                if (IS_FINITE(zc)) {
                                    if (in_m && rc2) { float d = (zc - pr2) - dm2; t22 += (d < 0.0f) ? -d : d; }
                                    if (in_s && rc5) { float d = (zc - pr5) - dm5; t25 += (d < 0.0f) ? -d : d; }
                                }
                            }
                        }
                    }
                }
            }
        }
        float v;
        if (rc0) { v = SIMD_SUM(t20); if (lane == 0) s_red[0 * NSG + sg] = v; }
        if (rc1) { v = SIMD_SUM(t21); if (lane == 0) s_red[1 * NSG + sg] = v; }
        if (rc2) { v = SIMD_SUM(t22); if (lane == 0) s_red[2 * NSG + sg] = v; }
        if (rc3) { v = SIMD_SUM(t23); if (lane == 0) s_red[3 * NSG + sg] = v; }
        if (rc4) { v = SIMD_SUM(t24); if (lane == 0) s_red[4 * NSG + sg] = v; }
        if (rc5) { v = SIMD_SUM(t25); if (lane == 0) s_red[5 * NSG + sg] = v; }
        BARRIER;
        if (tid == 0) {
            for (int s_i = 0; s_i < 6; ++s_i) {
                if (s_stat[40 + s_i] > 0.0f) {
                    float tt = 0.0f;
                    for (int q = 0; q < NSG; ++q) tt += s_red[s_i * NSG + q];
                    s_stat[8 + s_i * 5 + 4] = (tt > 0.0f && IS_FINITE(tt)) ? (1.0f / tt) : 0.0f;
                }
            }
        }
        BARRIER;
    }

    float iv0 = s_stat[8 + 0 * 5 + 4], iv1 = s_stat[8 + 1 * 5 + 4], iv2 = s_stat[8 + 2 * 5 + 4];
    float iv3 = s_stat[8 + 3 * 5 + 4], iv4 = s_stat[8 + 4 * 5 + 4], iv5 = s_stat[8 + 5 * 5 + 4];

    // 阶段 C3：合并连续写出 w_main (K, T, M0) 与 w_sub (K, T, M1)
    for (int j = tid; j < M0; j += TG) {
        unsigned char bits = (unsigned char)pool_bits[mbase + j];
        bool in_m = (bits & 1u) != 0;
        bool in_s = (has_sub != 0) && (j < M1) && ((bits & 2u) != 0);
        float wm0 = NAN_F, wm1 = NAN_F, wm2 = NAN_F;
        float ws0 = NAN_F, ws1 = NAN_F, ws2 = NAN_F;
        if (bits != 0) {
            int col = cols[j];
            float vx = x[base + col];
            if (IS_FINITE(vx)) {
                if (want_none) {
                    if (in_m && iv0 > 0.0f) { float r = ((vx - pr0) - dm0) * iv0; if (IS_FINITE(r)) wm0 = r; }
                    if (in_s && iv3 > 0.0f) { float r = ((vx - pr3) - dm3) * iv3; if (IS_FINITE(r)) ws0 = r; }
                }
                if ((want_ind || want_ci) && G > 0) {
                    int g = (int)codes[base + col];
                    if (g >= 0 && g < G) {
                        float zi = (vx - gm_ref[g]) - gm_corr[g];
                        if (IS_FINITE(zi)) {
                            if (want_ind) {
                                if (in_m && iv1 > 0.0f) { float r = ((zi - pr1) - dm1) * iv1; if (IS_FINITE(r)) wm1 = r; }
                                if (in_s && iv4 > 0.0f) { float r = ((zi - pr4) - dm4) * iv4; if (IS_FINITE(r)) ws1 = r; }
                            }
                            if (want_ci && cap_tc >= 2.0f) {
                                float yv = logcap[base + col];
                                if (IS_FINITE(yv)) {
                                    float zc = ((zi - ref_z) - cz_m) - beta * ((yv - ref_y) - cy_m);
                                    if (IS_FINITE(zc)) {
                                        if (in_m && iv2 > 0.0f) { float r = ((zc - pr2) - dm2) * iv2; if (IS_FINITE(r)) wm2 = r; }
                                        if (in_s && iv5 > 0.0f) { float r = ((zc - pr5) - dm5) * iv5; if (IS_FINITE(r)) ws2 = r; }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        if (want_none) {
            w_main[(long)k_none * tm0 + rb0 + j] = wm0;
            if (has_sub && j < M1) w_sub[(long)k_none * tm1 + rb1 + j] = ws0;
        }
        if (want_ind) {
            w_main[(long)k_ind * tm0 + rb0 + j] = wm1;
            if (has_sub && j < M1) w_sub[(long)k_ind * tm1 + rb1 + j] = ws1;
        }
        if (want_ci) {
            w_main[(long)k_ci * tm0 + rb0 + j] = wm2;
            if (has_sub && j < M1) w_sub[(long)k_ci * tm1 + rb1 + j] = ws2;
        }
    }
"""

# ---- 2. 独立抽池归一化内核（供直测 / 超宽分组 / 单独池复用） --------------------------

POOL_NORM_BODY = """
    TG_SHARED float s_red[4 * NSG];
    TG_SHARED float s_stat[6];
    int gid = GROUP_ID;
    int tid = TID;
    int lane = tid & 31;
    int sg = tid >> 5;
    int B = params[0];
    int T = params[1];
    int N = params[2];
    int M = params[3];
    if (gid >= B * T) return;
    int b = gid / T;
    int row = gid % T;
    long xbase = ((long)b * (long)T + (long)row) * (long)N;
    long mbase = (long)row * (long)M;
    long obase = ((long)b * (long)T + (long)row) * (long)M;

    float sx = 0.0f, cnt = 0.0f;
    float xmin = INF_F, xmax = -INF_F;
    for (int j = tid; j < M; j += TG) {
        if (mask[mbase + j]) {
            float v = x_full[xbase + (long)cols[j]];
            if (IS_FINITE(v)) {
                sx += v;
                cnt += 1.0f;
                if (v < xmin) xmin = v;
                if (v > xmax) xmax = v;
            }
        }
    }
    sx = SIMD_SUM(sx);
    cnt = SIMD_SUM(cnt);
    for (int o = 16; o > 0; o >>= 1) {
        float lo = SHFL_XOR(xmin, o);
        if (lo < xmin) xmin = lo;
        float hi = SHFL_XOR(xmax, o);
        if (hi > xmax) xmax = hi;
    }
    if (lane == 0) {
        s_red[sg] = sx;
        s_red[NSG + sg] = cnt;
        s_red[2 * NSG + sg] = xmin;
        s_red[3 * NSG + sg] = xmax;
    }
    BARRIER;
    if (tid == 0) {
        float tx = 0.0f, tc = 0.0f;
        float mn = INF_F, mx_v = -INF_F;
        for (int q = 0; q < NSG; ++q) {
            tx += s_red[q];
            tc += s_red[NSG + q];
            if (s_red[2 * NSG + q] < mn) mn = s_red[2 * NSG + q];
            if (s_red[3 * NSG + q] > mx_v) mx_v = s_red[3 * NSG + q];
        }
        s_stat[0] = tc;
        s_stat[1] = (tc > 0.0f) ? (tx / tc) : 0.0f;
        s_stat[2] = (mn == mx_v) ? 1.0f : 0.0f;
    }
    BARRIER;
    float tc = s_stat[0];
    if (tc < 2.0f || s_stat[2] > 0.0f || !IS_FINITE(s_stat[1])) {
        for (int j = tid; j < M; j += TG) out[obase + j] = NAN_F;
        return;
    }
    float ref = s_stat[1];
    float sd = 0.0f, tot = 0.0f;
    for (int j = tid; j < M; j += TG) {
        if (mask[mbase + j]) {
            float v = x_full[xbase + (long)cols[j]];
            if (IS_FINITE(v)) {
                float d = v - ref;
                sd += d;
                tot += (d < 0.0f) ? -d : d;
            }
        }
    }
    sd = SIMD_SUM(sd);
    tot = SIMD_SUM(tot);
    if (lane == 0) {
        s_red[sg] = sd;
        s_red[NSG + sg] = tot;
    }
    BARRIER;
    if (tid == 0) {
        float tsd = 0.0f, tt = 0.0f;
        for (int q = 0; q < NSG; ++q) {
            tsd += s_red[q];
            tt += s_red[NSG + q];
        }
        float dm = tsd / tc;
        float adm = (dm < 0.0f) ? -dm : dm;
        s_stat[3] = tt;
        s_stat[4] = dm;
        s_stat[5] = (adm * tc > 1e-6f * tt) ? 1.0f : 0.0f;
    }
    BARRIER;
    float d_mean = s_stat[4];
    if (s_stat[5] > 0.0f) {
        float tot2 = 0.0f;
        for (int j = tid; j < M; j += TG) {
            if (mask[mbase + j]) {
                float v = x_full[xbase + (long)cols[j]];
                if (IS_FINITE(v)) {
                    float d = (v - ref) - d_mean;
                    tot2 += (d < 0.0f) ? -d : d;
                }
            }
        }
        tot2 = SIMD_SUM(tot2);
        if (lane == 0) s_red[sg] = tot2;
        BARRIER;
        if (tid == 0) {
            float tt = 0.0f;
            for (int q = 0; q < NSG; ++q) tt += s_red[q];
            s_stat[3] = tt;
        }
        BARRIER;
    }
    float total = s_stat[3];
    if (!(total > 0.0f) || !IS_FINITE(total)) {
        for (int j = tid; j < M; j += TG) out[obase + j] = NAN_F;
        return;
    }
    float inv_tot = 1.0f / total;
    for (int j = tid; j < M; j += TG) {
        float res = NAN_F;
        if (mask[mbase + j]) {
            float v = x_full[xbase + (long)cols[j]];
            if (IS_FINITE(v)) {
                float r = ((v - ref) - d_mean) * inv_tot;
                if (IS_FINITE(r)) res = r;
            }
        }
        out[obase + j] = res;
    }
"""

# ---- 3. P1 无栅栏多配置权重回测内核（TG=32 NSG=1 + UNROLL_M + 倒计时 + 融合规约） --------

# 模板常量：UNROLL_M（1 或 2）、MAX_NC（4/8/16）、MAX_ND（2/4/8/16）、RING（0/16/64）、RING_BUF。
# TG 恒为 32（单个 SIMD 组，全时间循环 0 BARRIER！），只读配置放 TG_SHARED（~256B），
# 编译期展开 MAX_NC / MAX_ND 彻底消除局部栈溢出；`part_act` 用 uint8 减 4× 写流量；
# 全部路径（ds>=0、ds<0、块边界与 direct 内核）统一带 `abs_acc` 精确抵消护栏。
WEIGHT_BT_O1_BODY = """
    TG_SHARED float ring[RING_BUF * UNROLL_M * 32];
    TG_SHARED int s_dec[MAX_NC];
    TG_SHARED int s_dslot[MAX_NC];
    TG_SHARED int s_reb[MAX_NC];
    TG_SHARED float s_inv_full[MAX_NC];
    TG_SHARED int s_udec[MAX_ND];

    int gid = GROUP_ID;
    int tid = TID;
    int B = params[0];
    int T_is = params[1];
    int T_live = params[2];
    int M = params[3];
    int M_r = params[4];
    int first = params[5];
    int BT = params[6];
    int NT = params[7];
    int NM = params[8];
    int NC = params[9];
    int ND = params[10];

    if (tid < MAX_NC) {
        int d = (tid < NC) ? decays[tid] : 0;
        s_dec[tid] = d;
        s_dslot[tid] = (tid < NC) ? dslots[tid] : -1;
        s_reb[tid] = (tid < NC) ? rebals[tid] : 1;
        s_inv_full[tid] = (d > 1) ? (2.0f / ((float)d * (float)(d + 1))) : 1.0f;
    }
    if (tid < MAX_ND) {
        s_udec[tid] = (tid < ND) ? udecays[tid] : 0;
    }
    BARRIER;

    int b = gid % B;
    int tmp = gid / B;
    int tile_m = tmp % NM;
    int tile_t = tmp / NM;
    if (tile_t >= NT) return;

    int s_begin = tile_t * BT;
    int s_end = s_begin + BT;
    if (s_end > T_live) s_end = T_live;

    long w_batch_off = (long)b * (long)T_is * (long)M;
    int rmask = (RING > 0) ? (RING - 1) : 0;

    int r_rem[MAX_NC];
    #pragma unroll
    for (int c = 0; c < MAX_NC; ++c) {
        int r = s_reb[c];
        if (r <= 1) {
            r_rem[c] = 0;
        } else {
            int rem = s_begin % r;
            r_rem[c] = (rem == 0) ? 0 : (r - rem);
        }
    }

    int j_col[UNROLL_M];
    bool in_m[UNROLL_M];
    float tile_peak[UNROLL_M];
    float sum_d[UNROLL_M][MAX_ND];
    float num_d[UNROLL_M][MAX_ND];
    int nz_cnt[UNROLL_M][MAX_ND];
    float w_held[UNROLL_M][MAX_NC];

    int h_start = s_begin;
    if (RING > 0 && s_begin > 0) {
        h_start = s_begin - RING;
        if (h_start < 0) h_start = 0;
    }

    #pragma unroll
    for (int um = 0; um < UNROLL_M; ++um) {
        int j = (tile_m * UNROLL_M + um) * 32 + tid;
        j_col[um] = j;
        bool ok_m = (j < M);
        in_m[um] = ok_m;
        tile_peak[um] = 0.0f;
        #pragma unroll
        for (int u = 0; u < MAX_ND; ++u) {
            sum_d[um][u] = 0.0f;
            num_d[um][u] = 0.0f;
            nz_cnt[um][u] = 0;
        }
        #pragma unroll
        for (int c = 0; c < MAX_NC; ++c) w_held[um][c] = 0.0f;

        if (RING > 0 && s_begin > 0) {
            int rcol = um * 32 + tid;
            for (int sh = h_start; sh < s_begin; ++sh) {
                float wv = ok_m ? w_norm[w_batch_off + (long)sh * (long)M + j] : NAN_F;
                float w0 = IS_FINITE(wv) ? wv : 0.0f;
                float aw = (w0 < 0.0f) ? -w0 : w0;
                if (aw > tile_peak[um]) tile_peak[um] = aw;
                ring[(sh & rmask) * (UNROLL_M * 32) + rcol] = w0;
            }
        }
        if (s_begin > 0 && ok_m) {
            int s0 = s_begin - 1;
            int rcol = um * 32 + tid;
            #pragma unroll
            for (int u = 0; u < MAX_ND; ++u) {
                if (u < ND) {
                    int d = s_udec[u];
                    int kmax = (s0 < d - 1) ? s0 : (d - 1);
                    float sd = 0.0f, nd = 0.0f;
                    int nz = 0;
                    for (int k = 0; k <= kmax; ++k) {
                        float wk = ring[((s0 - k) & rmask) * (UNROLL_M * 32) + rcol];
                        sd += wk;
                        nd += (float)(d - k) * wk;
                        if (wk != 0.0f) nz += 1;
                    }
                    sum_d[um][u] = (nz > 0) ? sd : 0.0f;
                    num_d[um][u] = (nz > 0) ? nd : 0.0f;
                    nz_cnt[um][u] = nz;
                }
            }
            #pragma unroll
            for (int c = 0; c < MAX_NC; ++c) {
                if (c < NC) {
                    int d = s_dec[c];
                    int r = s_reb[c];
                    int bp = (r == 1) ? s0 : ((s0 / r) * r);
                    float wb = w_norm[w_batch_off + (long)bp * (long)M + j];
                    if (!IS_FINITE(wb)) {
                        w_held[um][c] = 0.0f;
                    } else if (d <= 1) {
                        w_held[um][c] = wb;
                    } else {
                        int kmax = (bp < d - 1) ? bp : (d - 1);
                        float acc = 0.0f, abs_acc = 0.0f;
                        for (int k = 0; k <= kmax; ++k) {
                            int idx_s = bp - k;
                            float wk;
                            if (RING > 0 && idx_s >= h_start) {
                                wk = ring[(idx_s & rmask) * (UNROLL_M * 32) + rcol];
                            } else {
                                float raw = w_norm[w_batch_off + (long)idx_s * (long)M + j];
                                wk = IS_FINITE(raw) ? raw : 0.0f;
                            }
                            float term = (float)(d - k) * wk;
                            acc += term;
                            abs_acc += (term < 0.0f) ? -term : term;
                        }
                        float aacc = (acc < 0.0f) ? -acc : acc;
                        if (abs_acc == 0.0f || aacc <= 1e-6f * abs_acc) acc = 0.0f;
                        float val;
                        if (first + bp >= d - 1) {
                            val = acc * s_inv_full[c];
                        } else {
                            float fkk = (float)(first + bp);
                            val = acc / ((fkk + 1.0f) * (float)d - fkk * (fkk + 1.0f) * 0.5f);
                        }
                        w_held[um][c] = IS_FINITE(val) ? val : 0.0f;
                    }
                }
            }
        }
    }

    // 主时间循环：零 BARRIER，无整数取模，编译期展开 MAX_NC/MAX_ND 零局部栈溢出
    for (int s = s_begin; s < s_end; ++s) {
        float w_tod[UNROLL_M], r_tod[UNROLL_M];
        bool w_fin[UNROLL_M];
        long w_row = w_batch_off + (long)s * (long)M;
        long r_row = (long)s * (long)M_r;
        #pragma unroll
        for (int um = 0; um < UNROLL_M; ++um) {
            int j = j_col[um];
            float wt = in_m[um] ? w_norm[w_row + j] : NAN_F;
            float rr = in_m[um] ? r_exec[r_row + j] : 0.0f;
            w_tod[um] = wt;
            r_tod[um] = IS_FINITE(rr) ? rr : 0.0f;
            bool fin = IS_FINITE(wt);
            w_fin[um] = fin;
            float w0 = fin ? wt : 0.0f;
            float aw0 = (w0 < 0.0f) ? -w0 : w0;
            if (aw0 > tile_peak[um]) tile_peak[um] = aw0;
            int w0_nz = (w0 != 0.0f) ? 1 : 0;
            int rcol = um * 32 + tid;
            if (RING > 0) {
                #pragma unroll
                for (int u = 0; u < MAX_ND; ++u) {
                    if (u < ND) {
                        int d = s_udec[u];
                        float w_old = (s >= d) ? ring[((s - d) & rmask) * (UNROLL_M * 32) + rcol] : 0.0f;
                        int nz = nz_cnt[um][u] + w0_nz - ((w_old != 0.0f) ? 1 : 0);
                        nz_cnt[um][u] = nz;
                        if (nz == 0) {
                            sum_d[um][u] = 0.0f;
                            num_d[um][u] = 0.0f;
                        } else {
                            num_d[um][u] = num_d[um][u] + (float)d * w0 - sum_d[um][u];
                            sum_d[um][u] = sum_d[um][u] + w0 - w_old;
                        }
                    }
                }
                ring[(s & rmask) * (UNROLL_M * 32) + rcol] = w0;
            }
        }

        #pragma unroll
        for (int c = 0; c < MAX_NC; ++c) {
            if (c >= NC) break;
            int d = s_dec[c];
            int ds = s_dslot[c];
            int r = s_reb[c];
            bool do_reb = (r <= 1 || r_rem[c] == 0);
            if (r > 1) {
                r_rem[c] = (r_rem[c] == 0) ? (r - 1) : (r_rem[c] - 1);
            }
            float pnl_acc = 0.0f;
            float to_acc = 0.0f;
            bool act_acc = false;
            float den_s = 0.0f;
            bool full_den = (first + s >= d - 1);
            if (!full_den && d > 1) {
                float fkk = (float)(first + s);
                den_s = (fkk + 1.0f) * (float)d - fkk * (fkk + 1.0f) * 0.5f;
            }

            #pragma unroll
            for (int um = 0; um < UNROLL_M; ++um) {
                if (do_reb) {
                    float w_new = 0.0f;
                    if (w_fin[um]) {
                        if (d <= 1) {
                            w_new = w_tod[um];
                        } else {
                            int rcol = um * 32 + tid;
                            float num_use;
                            if (RING > 0 && ds >= 0) {
                                float cur_num = 0.0f;
                                int cur_nz = 0;
                                #pragma unroll
                                for (int u = 0; u < MAX_ND; ++u) {
                                    if (u == ds) {
                                        cur_num = num_d[um][u];
                                        cur_nz = nz_cnt[um][u];
                                    }
                                }
                                num_use = cur_num;
                                float anum = (num_use < 0.0f) ? -num_use : num_use;
                                if (cur_nz > 0 && anum <= 1e-5f * (float)d * tile_peak[um]) {
                                    int kmax = (s < d - 1) ? s : (d - 1);
                                    float acc = 0.0f, abs_acc = 0.0f;
                                    for (int k = 0; k <= kmax; ++k) {
                                        float wk = ring[((s - k) & rmask) * (UNROLL_M * 32) + rcol];
                                        float term = (float)(d - k) * wk;
                                        acc += term;
                                        abs_acc += (term < 0.0f) ? -term : term;
                                    }
                                    float aacc = (acc < 0.0f) ? -acc : acc;
                                    num_use = (abs_acc == 0.0f || aacc <= 1e-6f * abs_acc) ? 0.0f : acc;
                                }
                            } else {
                                int kmax = (s < d - 1) ? s : (d - 1);
                                float acc = 0.0f, abs_acc = 0.0f;
                                for (int k = 0; k <= kmax; ++k) {
                                    float wk = ring[((s - k) & rmask) * (UNROLL_M * 32) + rcol];
                                    float term = (float)(d - k) * wk;
                                    acc += term;
                                    abs_acc += (term < 0.0f) ? -term : term;
                                }
                                float aacc = (acc < 0.0f) ? -acc : acc;
                                num_use = (abs_acc == 0.0f || aacc <= 1e-6f * abs_acc) ? 0.0f : acc;
                            }
                            float val = full_den ? (num_use * s_inv_full[c]) : (num_use / den_s);
                            w_new = IS_FINITE(val) ? val : 0.0f;
                        }
                    }
                    float dw = w_new - w_held[um][c];
                    to_acc += (dw < 0.0f) ? -dw : dw;
                    w_held[um][c] = w_new;
                }
                float wh = w_held[um][c];
                pnl_acc += wh * r_tod[um];
                if (wh != 0.0f) act_acc = true;
            }

            float ps = SIMD_SUM(pnl_acc);
            float ts = SIMD_SUM(to_acc);
            bool aa = SIMD_ANY(act_acc);
            if (tid == 0) {
                long out_idx = (((long)b * (long)NC + c) * (long)NM + tile_m) * (long)T_live + s;
                part_pnl[out_idx] = ps;
                part_to[out_idx] = ts;
                part_act[out_idx] = aa ? (unsigned char)1 : (unsigned char)0;
            }
        }
    }
"""

# 极大衰减窗口（decay > SWEEP_BT_MAX_RING）的无栅栏直接读取内核（TG=32 NSG=1，含精确抵消护栏）
WEIGHT_BT_DIRECT_BODY = """
    TG_SHARED int s_dec[MAX_NC];
    TG_SHARED int s_reb[MAX_NC];

    int gid = GROUP_ID;
    int tid = TID;
    int B = params[0];
    int T_is = params[1];
    int T_live = params[2];
    int M = params[3];
    int M_r = params[4];
    int first = params[5];
    int BT = params[6];
    int NT = params[7];
    int NM = params[8];
    int NC = params[9];

    if (tid < MAX_NC) {
        s_dec[tid] = (tid < NC) ? decays[tid] : 0;
        s_reb[tid] = (tid < NC) ? rebals[tid] : 1;
    }
    BARRIER;

    int b = gid % B;
    int tmp = gid / B;
    int tile_m = tmp % NM;
    int tile_t = tmp / NM;
    if (tile_t >= NT) return;

    int j = tile_m * 32 + tid;
    bool in_m = (j < M);
    int s_begin = tile_t * BT;
    int s_end = s_begin + BT;
    if (s_end > T_live) s_end = T_live;

    long w_batch_off = (long)b * (long)T_is * (long)M;

    int r_rem[MAX_NC];
    float w_held[MAX_NC];
    #pragma unroll
    for (int c = 0; c < MAX_NC; ++c) {
        int d = s_dec[c], r = s_reb[c];
        if (r <= 1) {
            r_rem[c] = 0;
        } else {
            int rem = s_begin % r;
            r_rem[c] = (rem == 0) ? 0 : (r - rem);
        }
        if (c >= NC || s_begin == 0 || !in_m) {
            w_held[c] = 0.0f;
        } else {
            int bp = (r == 1) ? (s_begin - 1) : (((s_begin - 1) / r) * r);
            float wb = w_norm[w_batch_off + (long)bp * (long)M + j];
            if (!IS_FINITE(wb)) {
                w_held[c] = 0.0f;
            } else if (d <= 1) {
                w_held[c] = wb;
            } else {
                int kmax = (bp < d - 1) ? bp : (d - 1);
                float acc = 0.0f, abs_acc = 0.0f;
                for (int k = 0; k <= kmax; ++k) {
                    float raw = w_norm[w_batch_off + (long)(bp - k) * (long)M + j];
                    float wk = IS_FINITE(raw) ? raw : 0.0f;
                    float term = (float)(d - k) * wk;
                    acc += term;
                    abs_acc += (term < 0.0f) ? -term : term;
                }
                float aacc = (acc < 0.0f) ? -acc : acc;
                if (abs_acc == 0.0f || aacc <= 1e-6f * abs_acc) acc = 0.0f;
                int kk = (first + bp < d - 1) ? (first + bp) : (d - 1);
                float fkk = (float)kk;
                float den = (fkk + 1.0f) * (float)d - fkk * (fkk + 1.0f) * 0.5f;
                float val = acc / den;
                w_held[c] = IS_FINITE(val) ? val : 0.0f;
            }
        }
    }

    for (int s = s_begin; s < s_end; ++s) {
        float w_today = in_m ? w_norm[w_batch_off + (long)s * (long)M + j] : NAN_F;
        float r_raw = in_m ? r_exec[(long)s * (long)M_r + j] : 0.0f;
        float r_today = IS_FINITE(r_raw) ? r_raw : 0.0f;
        bool w_fin = IS_FINITE(w_today);

        #pragma unroll
        for (int c = 0; c < MAX_NC; ++c) {
            if (c >= NC) break;
            int d = s_dec[c], r = s_reb[c];
            bool do_reb = (r <= 1 || r_rem[c] == 0);
            if (r > 1) {
                r_rem[c] = (r_rem[c] == 0) ? (r - 1) : (r_rem[c] - 1);
            }
            float to_i = 0.0f;
            if (do_reb) {
                float w_new = 0.0f;
                if (w_fin) {
                    if (d <= 1) {
                        w_new = w_today;
                    } else {
                        int kmax = (s < d - 1) ? s : (d - 1);
                        float acc = 0.0f, abs_acc = 0.0f;
                        for (int k = 0; k <= kmax; ++k) {
                            float raw = w_norm[w_batch_off + (long)(s - k) * (long)M + j];
                            float wk = IS_FINITE(raw) ? raw : 0.0f;
                            float term = (float)(d - k) * wk;
                            acc += term;
                            abs_acc += (term < 0.0f) ? -term : term;
                        }
                        float aacc = (acc < 0.0f) ? -acc : acc;
                        if (abs_acc == 0.0f || aacc <= 1e-6f * abs_acc) acc = 0.0f;
                        int kk = (first + s < d - 1) ? (first + s) : (d - 1);
                        float fkk = (float)kk;
                        float den = (fkk + 1.0f) * (float)d - fkk * (fkk + 1.0f) * 0.5f;
                        float val = acc / den;
                        w_new = IS_FINITE(val) ? val : 0.0f;
                    }
                }
                float dw = w_new - w_held[c];
                to_i = (dw < 0.0f) ? -dw : dw;
                w_held[c] = w_new;
            }
            float pnl_i = w_held[c] * r_today;
            bool act_i = (w_held[c] != 0.0f);
            float ps = SIMD_SUM(pnl_i);
            float ts = SIMD_SUM(to_i);
            bool aa = SIMD_ANY(act_i);
            if (tid == 0) {
                long out_idx = (((long)b * (long)NC + c) * (long)NM + tile_m) * (long)T_live + s;
                part_pnl[out_idx] = ps;
                part_to[out_idx] = ts;
                part_act[out_idx] = aa ? (unsigned char)1 : (unsigned char)0;
            }
        }
    }
"""

# 融合部分和规约内核：单次启动把 (B, NC, NM, T_live) 规约到 (B, NC, T_live) 三元组
BT_FINALIZE_BODY = """
    long g = (long)COL_INDEX;
    int B = params[0];
    int NC = params[1];
    int NM = params[2];
    int T_live = params[3];
    long total = (long)B * (long)NC * (long)T_live;
    if (g >= total) return;
    int s = (int)(g % (long)T_live);
    long bc = g / (long)T_live;
    long base = bc * (long)NM * (long)T_live + (long)s;
    float sp = 0.0f, st = 0.0f;
    bool sa = false;
    for (int m = 0; m < NM; ++m) {
        long at = base + (long)m * (long)T_live;
        sp += part_pnl[at];
        st += part_to[at];
        if (part_act[at] != 0) sa = true;
    }
    pnl[g] = sp;
    to[g] = st;
    act[g] = sa;
"""

# ---- 4. P2 4 趟 8-bit WLMS 基数排序截面排名内核（零原子、零二分、<=32KB SHM） --------

CS_RANK_BODY = """
    TG_SHARED unsigned int s_buf[SBUF_LEN];
    int row = GROUP_ID;
    int tid = TID;
    int lane = tid & 31;
    int sg = tid >> 5;
    int T = params[0];
    int N = params[1];
    int MODE = params[2];
    if (row >= T) return;
    long base = (long)row * (long)N;

    // 阶段 0：流式过滤非有限值（同步写 NaN 到输出）并统计本线程有效元素数
    int my_cnt = 0;
    for (int j = tid; j < N; j += TG) {
        float xv = x[base + j];
        if (IS_FINITE(xv)) {
            my_cnt += 1;
        } else {
            out[base + j] = NAN_F;
        }
    }
    int w_incl = (int)SIMD_PREFIX((float)my_cnt);
    if (lane == 31) s_buf[sg] = (unsigned int)w_incl;
    BARRIER;
    int sg_off = 0;
    for (int q = 0; q < sg; ++q) sg_off += (int)s_buf[q];
    int V = 0;
    for (int q = 0; q < NSG; ++q) V += (int)s_buf[q];
    BARRIER;
    if (V == 0) return;

    int write_pos = sg_off + (w_incl - my_cnt);
    int E_v = (V + TG - 1) / TG;

    // 压缩有限元素至连续区间 [0..V-1]：两次 32 位安全写入复用 s_buf（兼容 V <= 8192）
    unsigned int k_reg[E_MAX];
    unsigned short c_reg[E_MAX];
    int wp = write_pos;
    for (int j = tid; j < N; j += TG) {
        float xv = x[base + j];
        if (IS_FINITE(xv)) {
            if (xv == 0.0f) xv = 0.0f;  // -0.0f 与 +0.0f 严格视为并列
            unsigned int u = AS_UINT(xv);
            unsigned int ku = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
            s_buf[wp++] = ku;
        }
    }
    BARRIER;
    for (int e = 0; e < E_v; ++e) {
        int idx = (sg * E_v + e) * 32 + lane;
        k_reg[e] = (idx < V) ? s_buf[idx] : 0xFFFFFFFFu;
    }
    BARRIER;
    wp = write_pos;
    for (int j = tid; j < N; j += TG) {
        float xv = x[base + j];
        if (IS_FINITE(xv)) {
            s_buf[wp++] = (unsigned int)j;
        }
    }
    BARRIER;
    for (int e = 0; e < E_v; ++e) {
        int idx = (sg * E_v + e) * 32 + lane;
        c_reg[e] = (idx < V) ? (unsigned short)s_buf[idx] : 0;
    }
    BARRIER;

    // 阶段 1：4 趟 8-bit WLMS 基数排序（仅 leader 读写共享直方图 + WARP_SYNC/shuffle 广播，无 ITS 竞争）
    unsigned short dst_reg[E_MAX];
    bool keys_in_sbuf = false;
    for (int shift = 0; shift < 32; shift += 8) {
        int hist_words = NSG * 256;
        for (int i = tid; i < hist_words; i += TG) s_buf[i] = 0u;
        BARRIER;
        for (int e = 0; e < E_v; ++e) {
            int idx = (sg * E_v + e) * 32 + lane;
            bool has = (idx < V);
            unsigned int d = has ? ((k_reg[e] >> shift) & 0xFFu) : 0u;
            unsigned int peers = SIMD_BALLOT(has);
            for (int bit = 0; bit < 8; ++bit) {
                bool bset = ((d >> bit) & 1u) != 0u;
                unsigned int m = SIMD_BALLOT(bset);
                peers &= bset ? m : ~m;
            }
            unsigned int lower_mask = (lane == 0) ? 0u : ((1u << lane) - 1u);
            int r_in_w = POPC32(peers & lower_mask);
            int c_in_w = POPC32(peers);
            int leader = (peers != 0u) ? CTZ32(peers) : lane;
            unsigned int ldr_prev = 0u;
            if (has && lane == leader) {
                int hslot = sg * 256 + (int)d;
                ldr_prev = s_buf[hslot];
                s_buf[hslot] = ldr_prev + (unsigned int)c_in_w;
            }
            WARP_SYNC;
            unsigned int prev = SHFL_IDX_U32(ldr_prev, leader);
            if (has) {
                dst_reg[e] = (unsigned short)(prev + (unsigned int)r_in_w);
            }
        }
        BARRIER;
        // 256 桶全局前缀和（TG==256 合并 any_full 进前缀栅栏，省 1 BARRIER/趟；TG<256 兼容任意 rank_group）
        bool any_full = false;
        if (TG == 256) {
            unsigned int acc = 0u;
            for (int q = 0; q < NSG; ++q) {
                unsigned int vq = s_buf[q * 256 + tid];
                s_buf[q * 256 + tid] = acc;
                acc += vq;
            }
            any_full = ((int)acc == V);
            unsigned int p_incl = (unsigned int)SIMD_PREFIX((float)acc);
            if (lane == 31) s_buf[hist_words + 256 + sg] = p_incl;
            if (tid == 0) s_buf[hist_words + 256 + NSG] = 0u;
            BARRIER;
            if (SIMD_ANY(any_full) && lane == 0) {
                s_buf[hist_words + 256 + NSG] = 1u;
            }
            unsigned int b_off = 0u;
            for (int q = 0; q < sg; ++q) b_off += s_buf[hist_words + 256 + q];
            s_buf[hist_words + tid] = b_off + (p_incl - acc);
            BARRIER;
            if (s_buf[hist_words + 256 + NSG] != 0u) {
                keys_in_sbuf = false;
                BARRIER;
                continue;
            }
        } else {
            for (int bkt = tid; bkt < 256; bkt += TG) {
                unsigned int acc = 0u;
                for (int q = 0; q < NSG; ++q) {
                    unsigned int vq = s_buf[q * 256 + bkt];
                    s_buf[q * 256 + bkt] = acc;
                    acc += vq;
                }
                if ((int)acc == V) any_full = true;
                s_buf[hist_words + bkt] = acc;
            }
            if (tid == 0) s_buf[hist_words + 256] = 0u;
            BARRIER;
            if (SIMD_ANY(any_full) && lane == 0) {
                s_buf[hist_words + 256] = 1u;
            }
            BARRIER;
            if (s_buf[hist_words + 256] != 0u) {
                keys_in_sbuf = false;
                BARRIER;
                continue;
            }
            if (tid == 0) {
                unsigned int run = 0u;
                for (int bkt = 0; bkt < 256; ++bkt) {
                    unsigned int c = s_buf[hist_words + bkt];
                    s_buf[hist_words + bkt] = run;
                    run += c;
                }
            }
            BARRIER;
        }
        for (int e = 0; e < E_v; ++e) {
            int idx = (sg * E_v + e) * 32 + lane;
            if (idx < V) {
                int d = (int)((k_reg[e] >> shift) & 0xFFu);
                unsigned int base_b = s_buf[hist_words + d] + s_buf[sg * 256 + d];
                dst_reg[e] = (unsigned short)(base_b + (unsigned int)dst_reg[e]);
            }
        }
        BARRIER;
        // 先散射列号再散射键，第 4 趟结束后排序键已直接在 s_buf[0..V-1] 就位（省 1 次整行回写与 2 栅栏）
        for (int e = 0; e < E_v; ++e) {
            int idx = (sg * E_v + e) * 32 + lane;
            if (idx < V) s_buf[dst_reg[e]] = (unsigned int)c_reg[e];
        }
        BARRIER;
        for (int e = 0; e < E_v; ++e) {
            int idx = (sg * E_v + e) * 32 + lane;
            if (idx < V) c_reg[e] = (unsigned short)s_buf[idx];
        }
        BARRIER;
        for (int e = 0; e < E_v; ++e) {
            int idx = (sg * E_v + e) * 32 + lane;
            if (idx < V) s_buf[dst_reg[e]] = k_reg[e];
        }
        BARRIER;
        for (int e = 0; e < E_v; ++e) {
            int idx = (sg * E_v + e) * 32 + lane;
            if (idx < V) k_reg[e] = s_buf[idx];
        }
        if (shift < 24) {
            BARRIER;
            keys_in_sbuf = false;
        } else {
            keys_in_sbuf = true;
        }
    }

    // 阶段 2：O(V) 线性并列组均秩（复用 dst_reg 存 2-bit 边界标记，支持任意 E_v > 32，零位溢出 UB）
    if (!keys_in_sbuf) {
        for (int e = 0; e < E_v; ++e) {
            int idx = (sg * E_v + e) * 32 + lane;
            if (idx < V) s_buf[idx] = k_reg[e];
        }
        BARRIER;
    }
    for (int e = 0; e < E_v; ++e) {
        int idx = (sg * E_v + e) * 32 + lane;
        if (idx < V) {
            unsigned short fl = 0;
            if (idx == 0 || k_reg[e] != s_buf[idx - 1]) fl |= 1;
            if (idx == V - 1 || k_reg[e] != s_buf[idx + 1]) fl |= 2;
            dst_reg[e] = fl;
        }
    }
    BARRIER;
    for (int e = 0; e < E_v; ++e) {
        int idx = (sg * E_v + e) * 32 + lane;
        if (idx < V) {
            s_buf[idx] = (unsigned int)dst_reg[e];
        }
    }
    BARRIER;

    int p0 = tid * E_v;
    int p1 = p0 + E_v;
    if (p1 > V) p1 = V;
    int my_last_a = -1;
    int my_first_b = V;
    for (int p = p0; p < p1; ++p) {
        if (s_buf[p] & 1u) my_last_a = p;
    }
    for (int p = p1 - 1; p >= p0; --p) {
        if (s_buf[p] & 2u) my_first_b = p;
    }
    int wa = my_last_a;
    for (int o = 1; o < 32; o <<= 1) {
        int up = (int)SHFL_IDX_U32((unsigned int)wa, (lane >= o) ? (lane - o) : 0);
        if (lane >= o && up > wa) wa = up;
    }
    int lane_in_a = (lane > 0) ? (int)SHFL_IDX_U32((unsigned int)wa, lane - 1) : -1;
    int warp_tot_a = (int)SHFL_IDX_U32((unsigned int)wa, 31);

    int wb = my_first_b;
    for (int o = 1; o < 32; o <<= 1) {
        int dn = (int)SHFL_IDX_U32((unsigned int)wb, (lane + o < 32) ? (lane + o) : 31);
        if (lane + o < 32 && dn < wb) wb = dn;
    }
    int lane_in_b = (lane < 31) ? (int)SHFL_IDX_U32((unsigned int)wb, lane + 1) : V;
    int warp_tot_b = (int)SHFL_IDX_U32((unsigned int)wb, 0);

    // 借用 s_buf[0..2*NSG-1] 交换 8 个 SIMD 组边界并原地恢复（0 额外 SHM）
    unsigned int saved = (tid < 2 * NSG) ? s_buf[tid] : 0u;
    BARRIER;
    if (lane == 0) {
        s_buf[sg] = (unsigned int)warp_tot_a;
        s_buf[NSG + sg] = (unsigned int)warp_tot_b;
    }
    BARRIER;
    int sg_in_a = -1;
    for (int q = 0; q < sg; ++q) {
        int vq = (int)s_buf[q];
        if (vq > sg_in_a) sg_in_a = vq;
    }
    int sg_in_b = V;
    for (int q = sg + 1; q < NSG; ++q) {
        int vq = (int)s_buf[NSG + q];
        if (vq < sg_in_b) sg_in_b = vq;
    }
    BARRIER;
    if (tid < 2 * NSG) s_buf[tid] = saved;
    BARRIER;

    int carry_a = (lane_in_a > sg_in_a) ? lane_in_a : sg_in_a;
    int carry_b = (lane_in_b < sg_in_b) ? lane_in_b : sg_in_b;
    int ca = carry_a;
    for (int p = p0; p < p1; ++p) {
        unsigned int fl = s_buf[p];
        if (fl & 1u) ca = p;
        s_buf[p] = fl | ((unsigned int)ca << 2);
    }
    int cb = carry_b;
    for (int p = p1 - 1; p >= p0; --p) {
        unsigned int w = s_buf[p];
        if (w & 2u) cb = p;
        int a = (int)(w >> 2);
        s_buf[p] = (unsigned int)(a + cb);
    }
    BARRIER;

    float inv_nm1 = (V > 1) ? (1.0f / (float)(V - 1)) : 0.0f;
    float inv_v = 1.0f / (float)V;
    for (int e = 0; e < E_v; ++e) {
        int idx = (sg * E_v + e) * 32 + lane;
        if (idx < V) {
            float r = (float)((int)s_buf[idx] + 2) * 0.5f;
            if (MODE == 1) {
                r = (V == 1) ? 0.5f : (r - 1.0f) * inv_nm1;
            } else if (MODE == 2) {
                r = r * inv_v;
            }
            out[base + (long)c_reg[e]] = r;
        }
    }
"""

# ---- 5. P2 扩展无栈溢出逐元素融合解释器（2 维模板裁剪 ELEM_MODE + 全量安全范围检查） ----
# ELEM_MODE: 0 = 4 寄存器核心 ALU（无 log/sqrt/pow/扩展算子，覆盖 ~95% 表达式，最少冷启动着色器），
#            1 = 4 寄存器全 28 算子（含超越与比较/条件），2 = 8 寄存器全 28 算子。

SWEEP_ELEM_BODY = """
    TG_SHARED int s_prog[128];
    TG_SHARED int s_bad[8];
    int grp = GROUP_ID;
    int tid = TID;
    int lane = tid & 31;
    int sg = tid >> 5;
    int SIZE = params[0];
    int L = params[1];
    int NFLAGS = params[2];
    int use_sprog = (L <= 64);
    if (use_sprog) {
        for (int i = tid; i < 2 * L; i += 256) s_prog[i] = prog[i];
        BARRIER;
    }

    long g = (long)grp * 256L + (long)tid;
    bool any_bad = false;
    if (g < (long)SIZE) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
        int sp = 0;
        for (int pc = 0; pc < L; ++pc) {
            int op = use_sprog ? s_prog[2 * pc] : prog[2 * pc];
            int arg = use_sprog ? s_prog[2 * pc + 1] : prog[2 * pc + 1];
            if (op == 0 || op == 1) {
                float lv;
                if (op == 1) {
                    lv = consts[arg];
                } else if (arg == 0) lv = x0[g];
                else if (arg == 1) lv = x1[g];
                else if (arg == 2) lv = x2[g];
                else if (arg == 3) lv = x3[g];
                else if (arg == 4) lv = x4[g];
                else lv = x5[g];
                if (sp == 0) s0 = lv;
                else if (sp == 1) s1 = lv;
                else if (sp == 2) s2 = lv;
                else if (ELEM_MODE < 2 || sp == 3) s3 = lv;
                else if (sp == 4) s4 = lv;
                else if (sp == 5) s5 = lv;
                else if (sp == 6) s6 = lv;
                else s7 = lv;
                sp += 1;
                continue;
            }
            if (ELEM_MODE >= 1 && op == 21) {
                // where(cond, a, b)
                sp -= 2;
                float c, a, b;
                if (sp == 1) { c = s0; a = s1; b = s2; }
                else if (ELEM_MODE < 2 || sp == 2) { c = s1; a = s2; b = s3; }
                else if (sp == 3) { c = s2; a = s3; b = s4; }
                else if (sp == 4) { c = s3; a = s4; b = s5; }
                else if (sp == 5) { c = s4; a = s5; b = s6; }
                else { c = s5; a = s6; b = s7; }
                float r = NAN_F;
                if (IS_FINITE(c)) {
                    float chosen = (c != 0.0f) ? a : b;
                    if (IS_FINITE(chosen)) r = chosen;
                }
                int dst = sp - 1;
                if (dst == 0) s0 = r;
                else if (ELEM_MODE < 2 || dst == 1) s1 = r;
                else if (dst == 2) s2 = r;
                else if (dst == 3) s3 = r;
                else if (dst == 4) s4 = r;
                else s5 = r;
                continue;
            }
            float r = NAN_F;
            if ((op >= 6 && op <= 9) || (ELEM_MODE >= 1 && (op == 12 || op == 22 || op == 23 || op == 27))) {
                int top = sp - 1;
                float a;
                if (ELEM_MODE < 2) {
                    a = (top == 0) ? s0 : ((top == 1) ? s1 : ((top == 2) ? s2 : s3));
                } else {
                    a = (top == 0) ? s0 : ((top == 1) ? s1 : ((top == 2) ? s2 : ((top == 3) ? s3 :
                        ((top == 4) ? s4 : ((top == 5) ? s5 : ((top == 6) ? s6 : s7))))));
                }
                if (op == 6) r = -a;
                else if (op == 7) r = a < 0.0f ? -a : a;
                else if (op == 8) r = (a != a) ? NAN_F : (a > 0.0f ? 1.0f : (a < 0.0f ? -1.0f : 0.0f));
                else if (ELEM_MODE >= 1 && op == 9) r = LOGF(a);
                else if (ELEM_MODE >= 1 && op == 12) r = (IS_FINITE(a) && a >= 0.0f) ? SQRT(a) : NAN_F;
                else if (ELEM_MODE >= 1 && op == 22) r = IS_FINITE(a) ? 0.0f : 1.0f;
                else if (ELEM_MODE >= 1 && op == 23) r = IS_FINITE(a) ? ((a == 0.0f) ? 1.0f : 0.0f) : NAN_F;
                else if (ELEM_MODE >= 1) r = IS_FINITE(a) ? 1.0f : 0.0f;
            } else {
                sp -= 1;
                float a, b;
                if (ELEM_MODE < 2) {
                    if (sp == 1) { a = s0; b = s1; }
                    else if (sp == 2) { a = s1; b = s2; }
                    else { a = s2; b = s3; }
                } else {
                    if (sp == 1) { a = s0; b = s1; }
                    else if (sp == 2) { a = s1; b = s2; }
                    else if (sp == 3) { a = s2; b = s3; }
                    else if (sp == 4) { a = s3; b = s4; }
                    else if (sp == 5) { a = s4; b = s5; }
                    else if (sp == 6) { a = s5; b = s6; }
                    else { a = s6; b = s7; }
                }
                if (op == 2) r = a + b;
                else if (op == 3) r = a - b;
                else if (op == 4) r = a * b;
                else if (op == 5) r = a / b;
                else if (op == 10) r = (a != a || b != b) ? NAN_F : (a > b ? a : b);
                else if (op == 11) r = (a != a || b != b) ? NAN_F : (a < b ? a : b);
                else if (ELEM_MODE >= 1) {
                    if (op == 13) {
                        r = (IS_FINITE(a) && IS_FINITE(b)) ? POWF(a, b) : NAN_F;
                    } else if (op == 14) {
                        if (IS_FINITE(a) && IS_FINITE(b)) {
                            float sgn = (a > 0.0f) ? 1.0f : ((a < 0.0f) ? -1.0f : 0.0f);
                            r = sgn * POWF((a < 0.0f) ? -a : a, b);
                        }
                    } else if (op >= 15 && op <= 20) {
                        if (IS_FINITE(a) && IS_FINITE(b)) {
                            bool cmp;
                            if (op == 15) cmp = (a < b);
                            else if (op == 16) cmp = (a <= b);
                            else if (op == 17) cmp = (a > b);
                            else if (op == 18) cmp = (a >= b);
                            else if (op == 19) cmp = (a == b);
                            else cmp = (a != b);
                            r = cmp ? 1.0f : 0.0f;
                        }
                    } else if (op == 24) {
                        r = (IS_FINITE(a) && IS_FINITE(b)) ? ((a != 0.0f && b != 0.0f) ? 1.0f : 0.0f) : NAN_F;
                    } else if (op == 25) {
                        r = (IS_FINITE(a) && IS_FINITE(b)) ? ((a != 0.0f || b != 0.0f) ? 1.0f : 0.0f) : NAN_F;
                    } else {
                        r = IS_FINITE(a) ? a : (IS_FINITE(b) ? b : NAN_F);
                    }
                }

                if (CHECK_RANGE) {
                    if ((op == 2 || op == 3) && IS_FINITE(a) && IS_FINITE(b)) {
                        float m = r < 0.0f ? -r : r;
                        if (!IS_FINITE(r) || m > HIGH) any_bad = true;
                    } else if ((op == 4 || op == 5) && IS_FINITE(a) && IS_FINITE(b)) {
                        float m = r < 0.0f ? -r : r;
                        bool zero_in = (a == 0.0f) || (op == 4 && b == 0.0f);
                        if (IS_FINITE(r)) {
                            if (m > HIGH || (m > 0.0f && m < LOW) || (r == 0.0f && !zero_in)) {
                                any_bad = true;
                            }
                        } else if (!(op == 5 && b == 0.0f)) {
                            any_bad = true;
                        }
                    } else if (ELEM_MODE >= 1 && (op == 13 || op == 14) && IS_FINITE(a) && IS_FINITE(b)) {
                        bool a_zero = (a == 0.0f);
                        bool b_neg = (b < 0.0f);
                        if (IS_FINITE(r)) {
                            float m = r < 0.0f ? -r : r;
                            if (m > HIGH || (m > 0.0f && m < LOW) || (!a_zero && r == 0.0f)) {
                                any_bad = true;
                            }
                        } else if ((r == r) && !(a_zero && b_neg)) {
                            any_bad = true;
                        }
                    }
                }
            }
            float clean = IS_FINITE(r) ? r : NAN_F;
            int dst = sp - 1;
            if (dst == 0) s0 = clean;
            else if (dst == 1) s1 = clean;
            else if (dst == 2) s2 = clean;
            else if (ELEM_MODE < 2 || dst == 3) s3 = clean;
            else if (dst == 4) s4 = clean;
            else if (dst == 5) s5 = clean;
            else if (dst == 6) s6 = clean;
            else s7 = clean;
        }
        out[g] = s0;
    }
    if (CHECK_RANGE) {
        bool sg_hit = SIMD_ANY(any_bad);
        if (lane == 0) s_bad[sg] = sg_hit ? 1 : 0;
        BARRIER;
        if (tid == 0 && grp < NFLAGS) {
            int hit = 0;
            for (int q = 0; q < 8; ++q) hit |= s_bad[q];
            flags[grp] = hit ? 1.0f : 0.0f;
        }
    }
"""

# ---- 6. 额外扫描算子：cs_scale 与 O(1) 块重锚滚动算子 -----------------------------------

CS_SCALE_BODY = """
    TG_SHARED float s_red[NSG];
    TG_SHARED float s_tot[1];
    int row = GROUP_ID;
    int tid = TID;
    int lane = tid & 31;
    int sg = tid >> 5;
    int T = params[0];
    int N = params[1];
    if (row >= T) return;
    long base = (long)row * (long)N;

    float tot = 0.0f;
    for (int j = tid; j < N; j += TG) {
        float v = x[base + j];
        if (IS_FINITE(v)) tot += (v < 0.0f) ? -v : v;
    }
    tot = SIMD_SUM(tot);
    if (lane == 0) s_red[sg] = tot;
    BARRIER;
    if (tid == 0) {
        float tt = 0.0f;
        for (int q = 0; q < NSG; ++q) tt += s_red[q];
        s_tot[0] = tt;
    }
    BARRIER;
    float denom = s_tot[0];
    if (!(denom > 0.0f) || !IS_FINITE(denom)) {
        for (int j = tid; j < N; j += TG) out[base + j] = NAN_F;
        return;
    }
    for (int j = tid; j < N; j += TG) {
        float v = x[base + j];
        float res = NAN_F;
        if (IS_FINITE(v)) {
            float r = v / denom;
            if (IS_FINITE(r)) res = r;
        }
        out[base + j] = res;
    }
"""

# 精确 O(1) 整数滑动计数（自适应 BT，减少大窗口 halo）
TS_COUNT_BODY = """
    int gid = GROUP_ID;
    int tid = TID;
    int T = params[0];
    int N = params[1];
    int W = params[2];
    int MP = params[3];
    int BT = params[4];
    int NT = params[5];
    int NM = params[6];
    int tile_m = gid % NM;
    int tile_t = gid / NM;
    if (tile_t >= NT) return;
    int col = tile_m * TG + tid;
    if (col >= N) return;
    int t0 = tile_t * BT;
    int t1 = t0 + BT;
    if (t1 > T) t1 = T;
    long n64 = (long)N;

    int valid = 0, hits = 0;
    int seed_start = t0 - W + 1;
    if (seed_start < 0) seed_start = 0;
    for (int t = seed_start; t < t0; ++t) {
        float c = cond[(long)t * n64 + col];
        if (IS_FINITE(c)) {
            valid += 1;
            if (c != 0.0f) hits += 1;
        }
    }
    for (int t = t0; t < t1; ++t) {
        float c_in = cond[(long)t * n64 + col];
        if (IS_FINITE(c_in)) {
            valid += 1;
            if (c_in != 0.0f) hits += 1;
        }
        if (t - W >= seed_start) {
            float c_out = cond[(long)(t - W) * n64 + col];
            if (IS_FINITE(c_out)) {
                valid -= 1;
                if (c_out != 0.0f) hits -= 1;
            }
        }
        out[(long)t * n64 + col] = (valid >= MP) ? (float)hits : NAN_F;
    }
"""

# 块重锚 O(1) 滚动求和（任意 1 <= MP <= W，带精确整数 cnt 零复位与近相消/溢出重算护栏）
TS_SUM_BODY = """
    int gid = GROUP_ID;
    int tid = TID;
    int T = params[0];
    int N = params[1];
    int W = params[2];
    int MP = params[3];
    int BT = params[4];
    int NT = params[5];
    int NM = params[6];
    int tile_m = gid % NM;
    int tile_t = gid / NM;
    if (tile_t >= NT) return;
    int col = tile_m * TG + tid;
    if (col >= N) return;
    int t0 = tile_t * BT;
    int t1 = t0 + BT;
    if (t1 > T) t1 = T;
    long n64 = (long)N;

    int cnt = 0;
    float acc = 0.0f;
    float peak = 0.0f;
    int seed_start = t0 - W + 1;
    if (seed_start < 0) seed_start = 0;
    for (int t = seed_start; t < t0; ++t) {
        float v = x[(long)t * n64 + col];
        if (IS_FINITE(v)) {
            acc += v;
            cnt += 1;
            float av = (v < 0.0f) ? -v : v;
            if (av > peak) peak = av;
        }
    }
    for (int t = t0; t < t1; ++t) {
        float v_in = x[(long)t * n64 + col];
        if (IS_FINITE(v_in)) {
            acc += v_in;
            cnt += 1;
            float av = (v_in < 0.0f) ? -v_in : v_in;
            if (av > peak) peak = av;
        }
        if (t - W >= seed_start) {
            float v_out = x[(long)(t - W) * n64 + col];
            if (IS_FINITE(v_out)) {
                acc -= v_out;
                cnt -= 1;
                float av = (v_out < 0.0f) ? -v_out : v_out;
                if (av > peak) peak = av;
            }
        }
        if (cnt == 0) {
            acc = 0.0f;
            peak = 0.0f;
        }
        float res = NAN_F;
        if (cnt >= MP) {
            float aacc = (acc < 0.0f) ? -acc : acc;
            if (!IS_FINITE(acc) || aacc <= 1e-5f * (float)cnt * peak) {
                int w0 = t - W + 1;
                if (w0 < 0) w0 = 0;
                float exact = 0.0f;
                float new_peak = 0.0f;
                for (int s = w0; s <= t; ++s) {
                    float vs = x[(long)s * n64 + col];
                    if (IS_FINITE(vs)) {
                        exact += vs;
                        float av = (vs < 0.0f) ? -vs : vs;
                        if (av > new_peak) new_peak = av;
                    }
                }
                acc = exact;
                peak = new_peak;
            }
            if (IS_FINITE(acc)) res = acc;
        }
        out[(long)t * n64 + col] = res;
    }
"""

# 块重锚 O(1) 滚动条件求和（成对有效性，带精确 active_cnt 零复位与近相消/溢出护栏）
TS_SUMIF_BODY = """
    int gid = GROUP_ID;
    int tid = TID;
    int T = params[0];
    int N = params[1];
    int W = params[2];
    int MP = params[3];
    int BT = params[4];
    int NT = params[5];
    int NM = params[6];
    int tile_m = gid % NM;
    int tile_t = gid / NM;
    if (tile_t >= NT) return;
    int col = tile_m * TG + tid;
    if (col >= N) return;
    int t0 = tile_t * BT;
    int t1 = t0 + BT;
    if (t1 > T) t1 = T;
    long n64 = (long)N;

    int valid = 0, active = 0;
    float acc = 0.0f;
    float peak = 0.0f;
    int seed_start = t0 - W + 1;
    if (seed_start < 0) seed_start = 0;
    for (int t = seed_start; t < t0; ++t) {
        long at = (long)t * n64 + col;
        float v = x[at], c = cond[at];
        if (IS_FINITE(v) && IS_FINITE(c)) {
            valid += 1;
            if (c != 0.0f) {
                acc += v;
                active += 1;
                float av = (v < 0.0f) ? -v : v;
                if (av > peak) peak = av;
            }
        }
    }
    for (int t = t0; t < t1; ++t) {
        long at = (long)t * n64 + col;
        float v_in = x[at], c_in = cond[at];
        if (IS_FINITE(v_in) && IS_FINITE(c_in)) {
            valid += 1;
            if (c_in != 0.0f) {
                acc += v_in;
                active += 1;
                float av = (v_in < 0.0f) ? -v_in : v_in;
                if (av > peak) peak = av;
            }
        }
        if (t - W >= seed_start) {
            long oat = (long)(t - W) * n64 + col;
            float v_out = x[oat], c_out = cond[oat];
            if (IS_FINITE(v_out) && IS_FINITE(c_out)) {
                valid -= 1;
                if (c_out != 0.0f) {
                    acc -= v_out;
                    active -= 1;
                    float av = (v_out < 0.0f) ? -v_out : v_out;
                    if (av > peak) peak = av;
                }
            }
        }
        if (active == 0) {
            acc = 0.0f;
            peak = 0.0f;
        }
        float res = NAN_F;
        if (valid >= MP) {
            float aacc = (acc < 0.0f) ? -acc : acc;
            if (!IS_FINITE(acc) || (active > 0 && aacc <= 1e-5f * (float)active * peak)) {
                int w0 = t - W + 1;
                if (w0 < 0) w0 = 0;
                float exact = 0.0f;
                float new_peak = 0.0f;
                for (int s = w0; s <= t; ++s) {
                    long sat = (long)s * n64 + col;
                    float vs = x[sat], cs = cond[sat];
                    if (IS_FINITE(vs) && IS_FINITE(cs) && cs != 0.0f) {
                        exact += vs;
                        float av = (vs < 0.0f) ? -vs : vs;
                        if (av > new_peak) new_peak = av;
                    }
                }
                acc = exact;
                peak = new_peak;
            }
            if (IS_FINITE(acc)) res = acc;
        }
        out[at] = res;
    }
"""

# 块重锚偏移 O(1) 滚动协方差（满窗 min_periods==W，支持 ddof=0/1，常数窗口精确 0.0，
# 近相消或大漂移时自动以当天值为参考精确重算，兼顾大偏置 [16777216, 16777218] 与 O(1) 吞吐）
TS_COV_BODY = """
    int gid = GROUP_ID;
    int tid = TID;
    int T = params[0];
    int N = params[1];
    int W = params[2];
    int DDOF = params[3];
    int BT = params[4];
    int NT = params[5];
    int NM = params[6];
    int tile_m = gid % NM;
    int tile_t = gid / NM;
    if (tile_t >= NT) return;
    int col = tile_m * TG + tid;
    if (col >= N) return;
    int t0 = tile_t * BT;
    int t1 = t0 + BT;
    if (t1 > T) t1 = T;
    long n64 = (long)N;

    if (W <= DDOF) {
        for (int t = t0; t < t1; ++t) out[(long)t * n64 + col] = NAN_F;
        return;
    }

    int seed_start = t0 - W + 1;
    if (seed_start < 0) seed_start = 0;

    float x_ref = 0.0f, y_ref = 0.0f;
    bool has_ref = false;
    int fin_run = 0, eq_x = 0, eq_y = 0;
    float prev_x = NAN_F, prev_y = NAN_F;
    float sx = 0.0f, sy = 0.0f, sxy = 0.0f, peak_xy = 0.0f;
    float inv_w = 1.0f / (float)W;
    float inv_den = 1.0f / (float)(W - DDOF);

    for (int t = seed_start; t < t0; ++t) {
        long at = (long)t * n64 + col;
        float vx = x[at], vy = y[at];
        if (IS_FINITE(vx) && IS_FINITE(vy)) {
            if (!has_ref) { x_ref = vx; y_ref = vy; has_ref = true; }
            eq_x = (fin_run > 0 && vx == prev_x) ? (eq_x + 1) : 1;
            eq_y = (fin_run > 0 && vy == prev_y) ? (eq_y + 1) : 1;
            prev_x = vx;
            prev_y = vy;
            fin_run += 1;
            float dx = vx - x_ref;
            float dy = vy - y_ref;
            float pxy = dx * dy;
            sx += dx;
            sy += dy;
            sxy += pxy;
            float apxy = (pxy < 0.0f) ? -pxy : pxy;
            if (apxy > peak_xy) peak_xy = apxy;
        } else {
            fin_run = 0;
            eq_x = 0;
            eq_y = 0;
            sx = 0.0f;
            sy = 0.0f;
            sxy = 0.0f;
            peak_xy = 0.0f;
            has_ref = false;
        }
    }

    for (int t = t0; t < t1; ++t) {
        long at = (long)t * n64 + col;
        float vx = x[at], vy = y[at];
        float res = NAN_F;
        if (IS_FINITE(vx) && IS_FINITE(vy)) {
            if (!has_ref) { x_ref = vx; y_ref = vy; has_ref = true; }
            eq_x = (fin_run > 0 && vx == prev_x) ? (eq_x + 1) : 1;
            eq_y = (fin_run > 0 && vy == prev_y) ? (eq_y + 1) : 1;
            prev_x = vx;
            prev_y = vy;
            fin_run += 1;
            float dx_in = vx - x_ref;
            float dy_in = vy - y_ref;
            float pxy_in = dx_in * dy_in;
            sx += dx_in;
            sy += dy_in;
            sxy += pxy_in;
            float ap_in = (pxy_in < 0.0f) ? -pxy_in : pxy_in;
            if (ap_in > peak_xy) peak_xy = ap_in;
            if (fin_run > W) {
                long oat = (long)(t - W) * n64 + col;
                float ox = x[oat] - x_ref;
                float oy = y[oat] - y_ref;
                float pxy_out = ox * oy;
                sx -= ox;
                sy -= oy;
                sxy -= pxy_out;
                float ap_out = (pxy_out < 0.0f) ? -pxy_out : pxy_out;
                if (ap_out > peak_xy) peak_xy = ap_out;
            }
            if (fin_run >= W) {
                if (eq_x >= W || eq_y >= W) {
                    res = 0.0f;
                } else {
                    float prod = sx * sy * inv_w;
                    float num = sxy - prod;
                    float aprod = (prod < 0.0f) ? -prod : prod;
                    float anum = (num < 0.0f) ? -num : num;
                    if (!IS_FINITE(num)
                        || (aprod > 0.0f && anum <= 1e-3f * aprod)
                        || anum <= 1e-4f * (float)W * peak_xy) {
                        // 近相消/大漂移/离群值退出后重锚至窗口均值并精确两趟重算，刷新 peak_xy
                        float rx0 = vx;
                        float ry0 = vy;
                        float nsx = 0.0f, nsy = 0.0f;
                        for (int k = 0; k < W; ++k) {
                            long kat = (long)(t - k) * n64 + col;
                            nsx += x[kat] - rx0;
                            nsy += y[kat] - ry0;
                        }
                        float mx_ = rx0 + nsx * inv_w;
                        float my = ry0 + nsy * inv_w;
                        float cxy = 0.0f, rsx = 0.0f, rsy = 0.0f, npk = 0.0f;
                        for (int k = 0; k < W; ++k) {
                            long kat = (long)(t - k) * n64 + col;
                            float a = x[kat] - mx_;
                            float b = y[kat] - my;
                            float ab = a * b;
                            rsx += a;
                            rsy += b;
                            cxy += ab;
                            float aab = (ab < 0.0f) ? -ab : ab;
                            if (aab > npk) npk = aab;
                        }
                        x_ref = mx_;
                        y_ref = my;
                        sx = rsx;
                        sy = rsy;
                        sxy = cxy;
                        peak_xy = npk;
                        res = cxy * inv_den;
                    } else {
                        res = num * inv_den;
                    }
                }
            }
        } else {
            fin_run = 0;
            eq_x = 0;
            eq_y = 0;
            sx = 0.0f;
            sy = 0.0f;
            sxy = 0.0f;
            peak_xy = 0.0f;
            has_ref = false;
        }
        out[at] = IS_FINITE(res) ? res : NAN_F;
    }
"""

# ---- 7. P4 统一内存精确 IEEE-754 float64 -> float32 上传与清洗融合内核 -----------------

# 4 路合并 ILP（1024 格/组，线程组级 1 标记/组）：从 uint32[2] 视图精确按 IEEE-754 最近偶数
# 舍入转为 float32，非有限值写 NaN，并同时按 float64 位模式与 float32 舍入边界检查安全范围！
F64_UPLOAD_BODY = """
    TG_SHARED int s_bad[8];
    int grp = GROUP_ID;
    int tid = TID;
    int lane = tid & 31;
    int sg = tid >> 5;
    int SIZE = params[0];
    int NFLAGS = params[1];

    bool any_bad = false;
    long gbase = (long)grp * 1024L + (long)tid;
    for (int u = 0; u < 4; ++u) {
        long g = gbase + (long)u * 256L;
        if (g >= (long)SIZE) break;
        unsigned int lo = bits_u32[g * 2L];
        unsigned int hi = bits_u32[g * 2L + 1L];
        unsigned int sign = hi & 0x80000000u;
        unsigned int abs_hi = hi & 0x7FFFFFFFu;
        unsigned int exp64 = abs_hi >> 20;
        float res;
        if (exp64 == 0x7FFu) {
            res = NAN_F;
        } else if (abs_hi == 0u && lo == 0u) {
            res = AS_FLOAT(sign);
        } else {
            // 1e15 = 0x430C6BF5_26340000, 1e-15 = 0x3CD203AF_9EE75616
            bool gt_hi = (abs_hi > 0x430C6BF5u)
                      || (abs_hi == 0x430C6BF5u && lo > 0x26340000u);
            bool lt_lo = (abs_hi < 0x3CD203AFu)
                      || (abs_hi == 0x3CD203AFu && lo < 0x9EE75616u);
            if (gt_hi || lt_lo) any_bad = true;

            int exp32 = (int)exp64 - 896;
            if (exp32 >= 255) {
                res = NAN_F;
            } else if (exp32 <= 0) {
                // 完整保留 IEEE-754 float32 次正规数与 -0.0f 符号（此时必已触发 lt_lo / any_bad）
                int sh = 1 - exp32;  // 1..24 对应 float32 次正规与最小次正规舍入边界
                if (sh > 24) {
                    res = AS_FLOAT(sign);
                } else {
                    unsigned int full_m = 0x00800000u | ((abs_hi & 0x000FFFFFu) << 3) | (lo >> 29);
                    unsigned int sticky_lo = (lo & 0x1FFFFFFFu) != 0u ? 1u : 0u;
                    unsigned int sub_m = full_m >> sh;
                    unsigned int lost_mask = (1u << sh) - 1u;
                    unsigned int lost = full_m & lost_mask;
                    unsigned int half_bit = 1u << (sh - 1);
                    unsigned int rup = (lost > half_bit || (lost == half_bit && (sticky_lo != 0u || (sub_m & 1u) != 0u))) ? 1u : 0u;
                    res = AS_FLOAT(sign | (sub_m + rup));
                }
            } else {
                unsigned int mant64_hi = abs_hi & 0x000FFFFFu;
                unsigned int mant32 = (mant64_hi << 3) | (lo >> 29);
                unsigned int rem = lo & 0x1FFFFFFFu;
                unsigned int round_up = (rem > 0x10000000u
                    || (rem == 0x10000000u && (mant32 & 1u) != 0u)) ? 1u : 0u;
                unsigned int bits32 = sign | ((unsigned int)exp32 << 23) | mant32;
                bits32 += round_up;
                res = AS_FLOAT(bits32);
                if (!IS_FINITE(res)) {
                    res = NAN_F;
                } else {
                    float ar = (res < 0.0f) ? -res : res;
                    if (ar > HIGH || (ar > 0.0f && ar < LOW)) any_bad = true;
                }
            }
        }
        out_f32[g] = res;
    }
    bool sg_hit = SIMD_ANY(any_bad);
    if (lane == 0) s_bad[sg] = sg_hit ? 1 : 0;
    BARRIER;
    if (tid == 0 && grp < NFLAGS) {
        int hit = 0;
        for (int q = 0; q < 8; ++q) hit |= s_bad[q];
        flags[grp] = hit ? 1.0f : 0.0f;
    }
"""

# float32 / 已转 float32 输入的单遍清洗 + 范围检查（4 路合并 ILP）
F32_CLEAN_RANGE_BODY = """
    TG_SHARED int s_bad[8];
    int grp = GROUP_ID;
    int tid = TID;
    int lane = tid & 31;
    int sg = tid >> 5;
    int SIZE = params[0];
    int NFLAGS = params[1];

    bool any_bad = false;
    long gbase = (long)grp * 1024L + (long)tid;
    for (int u = 0; u < 4; ++u) {
        long g = gbase + (long)u * 256L;
        if (g >= (long)SIZE) break;
        float v = x[g];
        if (IS_FINITE(v)) {
            float av = (v < 0.0f) ? -v : v;
            if (av > HIGH || (av > 0.0f && av < LOW)) any_bad = true;
            out_f32[g] = v;
        } else {
            out_f32[g] = NAN_F;
        }
    }
    bool sg_hit = SIMD_ANY(any_bad);
    if (lane == 0) s_bad[sg] = sg_hit ? 1 : 0;
    BARRIER;
    if (tid == 0 && grp < NFLAGS) {
        int hit = 0;
        for (int q = 0; q < 8; ++q) hit |= s_bad[q];
        flags[grp] = hit ? 1.0f : 0.0f;
    }
"""

SWEEP_BODIES = {
    "ash_sweep_group_means": (GROUP_MEANS_BODY, ["x", "codes", "params"], ["gmean"]),
    "ash_sweep_apply_demean": (
        APPLY_DEMEAN_BODY,
        ["x", "codes", "gmean", "params"],
        ["out"],
    ),
    "ash_sweep_vector_neut": (VECTOR_NEUT_BODY, ["x", "y", "params"], ["out"]),
    "ash_sweep_apply_cap_ind": (
        APPLY_CAP_IND_BODY,
        ["x", "codes", "logcap", "gmean", "params"],
        ["out_cap"],
    ),
    "ash_sweep_apply_ind_and_cap": (
        APPLY_IND_AND_CAP_BODY,
        ["x", "codes", "logcap", "gmean", "params"],
        ["out_ind", "out_cap"],
    ),
    "ash_sweep_neut_pool_norm": (
        NEUT_POOL_NORM_BODY,
        ["x", "codes", "logcap", "lc_anchor", "gmean", "cols", "pool_bits", "params"],
        ["w_main", "w_sub", "cov_out"],
    ),
    "ash_sweep_pool_norm": (
        POOL_NORM_BODY,
        ["x_full", "cols", "mask", "params"],
        ["out"],
    ),
    "ash_sweep_weight_bt": (
        WEIGHT_BT_O1_BODY,
        ["w_norm", "r_exec", "decays", "udecays", "dslots", "rebals", "params"],
        ["part_pnl", "part_to", "part_act"],
    ),
    "ash_sweep_weight_bt_direct": (
        WEIGHT_BT_DIRECT_BODY,
        ["w_norm", "r_exec", "decays", "rebals", "params"],
        ["part_pnl", "part_to", "part_act"],
    ),
    "ash_sweep_bt_finalize": (
        BT_FINALIZE_BODY,
        ["part_pnl", "part_to", "part_act", "params"],
        ["pnl", "to", "act"],
    ),
    "ash_sweep_cs_rank": (CS_RANK_BODY, ["x", "params"], ["out"]),
    "ash_sweep_elem": (
        SWEEP_ELEM_BODY,
        ["x0", "x1", "x2", "x3", "x4", "x5", "prog", "consts", "params"],
        ["out", "flags"],
    ),
    "ash_sweep_cs_scale": (CS_SCALE_BODY, ["x", "params"], ["out"]),
    "ash_sweep_ts_count": (TS_COUNT_BODY, ["cond", "params"], ["out"]),
    "ash_sweep_ts_cov": (TS_COV_BODY, ["x", "y", "params"], ["out"]),
    "ash_sweep_ts_sum": (TS_SUM_BODY, ["x", "params"], ["out"]),
    "ash_sweep_ts_sumif": (TS_SUMIF_BODY, ["x", "cond", "params"], ["out"]),
    "ash_sweep_f64_upload": (
        F64_UPLOAD_BODY,
        ["bits_u32", "params"],
        ["out_f32", "flags"],
    ),
    "ash_sweep_f32_clean_range": (
        F32_CLEAN_RANGE_BODY,
        ["x", "params"],
        ["out_f32", "flags"],
    ),
}


def _sweep_kernel_id() -> str:
    h = hashlib.sha256()
    for name in sorted(SWEEP_BODIES):
        h.update(name.encode())
        h.update(SWEEP_BODIES[name][0].encode())
    h.update(SWEEP_CUDA_HEADER.encode())
    h.update(repr(sorted(_SWEEP_REPLACE["metal"].items())).encode())
    h.update(repr(sorted(_SWEEP_REPLACE["cuda"].items())).encode())
    return h.hexdigest()[:16]


SWEEP_KERNEL_ID = _sweep_kernel_id()


def _require_2d(name: str, arr) -> tuple[int, int]:
    if arr.ndim != 2:
        raise ValueError(f"{name} 必须是 2D 面板，收到 shape={arr.shape}")
    return int(arr.shape[0]), int(arr.shape[1])


def _require_same_shape(name_a: str, a, name_b: str, b) -> None:
    if a.shape != b.shape:
        raise ValueError(f"{name_a} shape={a.shape} 与 {name_b} shape={b.shape} 不一致")


class SweepKernelSuite:
    """面向 `SweepScreener` 的融合自定义 GPU 内核套件（惰性按需编译，绑定到已有 `MLXBackend`）。

    所有方法均保持惰性求值（提交到 `backend.stream`，不触发额外 `mx.eval()` 同步）。
    """

    kernel_id: str = SWEEP_KERNEL_ID

    def __init__(self, backend):
        try:
            self._backend_ref = weakref.ref(backend)
            self._backend_strong = None
        except TypeError:
            self._backend_ref = None
            self._backend_strong = backend
        self.mx = backend.mx
        self.platform = backend.platform
        self.stream = backend.stream
        self._rank_group = int(getattr(backend, "rank_group", 256))
        self._make = (
            self.mx.fast.cuda_kernel
            if self.platform == "cuda"
            else self.mx.fast.metal_kernel
        )
        self._extra = (
            {"header": CUDA_HEADER + SWEEP_CUDA_HEADER}
            if self.platform == "cuda"
            else {}
        )
        self._kernels = {}
        self._param_cache = {}
        self._cfg_cache = {}
        self._dummy_f32 = None
        self._dummy_i8 = None

    @property
    def backend(self):
        return (
            self._backend_ref()
            if self._backend_ref is not None
            else self._backend_strong
        )

    def _get_kernel(self, name: str):
        ker = self._kernels.get(name)
        if ker is None:
            body, inputs, outputs = SWEEP_BODIES[name]
            ker = self._make(
                name=name,
                input_names=inputs,
                output_names=outputs,
                source=sweep_source(body, self.platform),
                **self._extra,
            )
            self._kernels[name] = ker
        return ker

    def _i32(self, values: tuple[int, ...]):
        arr = self._param_cache.get(values)
        if arr is None:
            arr = self.mx.array(np.asarray(values, dtype=np.int32))
            self._param_cache[values] = arr
        return arr

    def _dummy_f32_arr(self):
        if self._dummy_f32 is None:
            self._dummy_f32 = self.mx.zeros(
                (1,), dtype=self.mx.float32, stream=self.stream
            )
        return self._dummy_f32

    def _dummy_i8_arr(self):
        if self._dummy_i8 is None:
            self._dummy_i8 = self.mx.zeros((1,), dtype=self.mx.int8, stream=self.stream)
        return self._dummy_i8

    # -- 1. 截面中性化与超融合中性化抽池归一化 -----------------------------------------

    def _group_means(self, x, codes, t: int, n: int, g: int):
        mx, s = self.mx, self.stream
        g_cap = 16 if g > 8 else 8
        tg = 32
        params = self._i32((t, n, g))
        return self._get_kernel("ash_sweep_group_means")(
            inputs=[x, codes, params],
            template=[("G_CAP", g_cap), ("TG", tg)],
            grid=(t * tg, 1, 1),
            threadgroup=(tg, 1, 1),
            output_shapes=[(t, g, 2)],
            output_dtypes=[mx.float32],
            stream=s,
        )[0]

    def group_demean(self, x, codes, n_groups: int):
        """逐日按组去均值（单趟 Chan 偏移合并确定性无原子实现，支持任意组数）。"""
        t, n = _require_2d("x", x)
        _require_same_shape("x", x, "codes", codes)
        mx, s = self.mx, self.stream
        g = int(n_groups)
        if g <= 0 or t == 0 or n == 0:
            return mx.full((t, n), np.nan, dtype=mx.float32, stream=s)
        gmean = self._group_means(x, codes, t, n, g)
        tg = 256
        params = self._i32((t, n, g))
        return self._get_kernel("ash_sweep_apply_demean")(
            inputs=[x, codes, gmean, params],
            template=[("TG", tg), ("GM_BUF", _APPLY_GM_SHM_MAX)],
            grid=(t * tg, 1, 1),
            threadgroup=(tg, 1, 1),
            output_shapes=[(t, n)],
            output_dtypes=[mx.float32],
            stream=s,
        )[0]

    def vector_neut(self, x, y):
        """逐日带截距 OLS 回归残差（与 `groupbt.weights.vector_neut` 同口径）。"""
        t, n = _require_2d("x", x)
        _require_same_shape("x", x, "y", y)
        mx, s = self.mx, self.stream
        if t == 0 or n == 0:
            return mx.full((t, n), np.nan, dtype=mx.float32, stream=s)
        tg = 256
        params = self._i32((t, n))
        return self._get_kernel("ash_sweep_vector_neut")(
            inputs=[x, y, params],
            template=[("TG", tg), ("NSG", tg // 32)],
            grid=(t * tg, 1, 1),
            threadgroup=(tg, 1, 1),
            output_shapes=[(t, n)],
            output_dtypes=[mx.float32],
            stream=s,
        )[0]

    def cap_ind_neut(self, x, ind_codes, logcap, n_groups: int):
        """融合完成 `vector_neut(group_demean(x, ind_codes), logcap)`，不落 `industry` 面板。"""
        t, n = _require_2d("x", x)
        _require_same_shape("x", x, "ind_codes", ind_codes)
        _require_same_shape("x", x, "logcap", logcap)
        mx, s = self.mx, self.stream
        g = int(n_groups)
        if g <= 0 or t == 0 or n == 0:
            return mx.full((t, n), np.nan, dtype=mx.float32, stream=s)
        gmean = self._group_means(x, ind_codes, t, n, g)
        tg = 256
        params = self._i32((t, n, g))
        return self._get_kernel("ash_sweep_apply_cap_ind")(
            inputs=[x, ind_codes, logcap, gmean, params],
            template=[("TG", tg), ("NSG", tg // 32), ("GM_BUF", _APPLY_GM_SHM_MAX)],
            grid=(t * tg, 1, 1),
            threadgroup=(tg, 1, 1),
            output_shapes=[(t, n)],
            output_dtypes=[mx.float32],
            stream=s,
        )[0]

    def neut_ind_and_cap(self, x, ind_codes, logcap, n_groups: int):
        """共享一次组均值计算同时返回 `(industry_out, cap_industry_out)`。"""
        t, n = _require_2d("x", x)
        _require_same_shape("x", x, "ind_codes", ind_codes)
        _require_same_shape("x", x, "logcap", logcap)
        mx, s = self.mx, self.stream
        g = int(n_groups)
        if g <= 0 or t == 0 or n == 0:
            nan = mx.full((t, n), np.nan, dtype=mx.float32, stream=s)
            return nan, nan
        gmean = self._group_means(x, ind_codes, t, n, g)
        tg = 256
        params = self._i32((t, n, g))
        out_ind, out_cap = self._get_kernel("ash_sweep_apply_ind_and_cap")(
            inputs=[x, ind_codes, logcap, gmean, params],
            template=[("TG", tg), ("NSG", tg // 32), ("GM_BUF", _APPLY_GM_SHM_MAX)],
            grid=(t * tg, 1, 1),
            threadgroup=(tg, 1, 1),
            output_shapes=[(t, n), (t, n)],
            output_dtypes=[mx.float32, mx.float32],
            stream=s,
        )
        return out_ind, out_cap

    def neut_pool_norm(
        self,
        x,
        codes,
        logcap,
        n_groups: int,
        cols,
        pool_bits,
        neut_mask: int,
        m_sub: int = 0,
        *,
        want_cov: bool = False,
        gmean=None,
        lc_anchor=None,
    ):
        """超融合内核：以零 `(T, N)` 中性化落盘完成全市场中性化 + 主池/前缀子池 L1 归一化 + 末日覆盖率。

        当需要 `industry` 或 `cap+industry` 且未复用 `gmean` 时，先跑 `TG=32, G_CAP=16` 轻共享内存
        分组统计（5 KB SHM），再在 `TG=256` 满占用下融合完成 OLS（传入 `lc_anchor` 时走单趟偏移 OLS）
        + 多中性化双池 L1 归一化；多宇宙复用同一信号时可传入已算好的 `gmean` 避免重复扫全市场！
        """
        t, n = _require_2d("x", x)
        if cols.ndim != 1:
            raise ValueError(f"cols 必须是 1D，收到 shape={cols.shape}")
        m0 = int(cols.shape[0])
        m1 = int(m_sub)
        if pool_bits.shape != (t, m0):
            raise ValueError(
                f"pool_bits shape={pool_bits.shape} 与期望 {(t, m0)} 不一致"
            )
        if m1 < 0 or m1 > m0:
            raise ValueError(f"m_sub={m1} 超出 [0, {m0}]")
        mask_i = int(neut_mask) & 7
        k = (mask_i & 1) + ((mask_i >> 1) & 1) + ((mask_i >> 2) & 1)
        if k == 0:
            raise ValueError("neut_mask 至少需要开启一种中性化")
        g = int(n_groups)
        if g > _APPLY_GM_SHM_MAX:
            raise ValueError(
                f"neut_pool_norm 仅支持 n_groups <= {_APPLY_GM_SHM_MAX}，收到 {g}"
            )
        mx, s = self.mx, self.stream
        has_sub = 1 if m1 > 0 else 0
        if t == 0 or m0 == 0:
            wm = mx.full((k, t, m0), np.nan, dtype=mx.float32, stream=s)
            ws = (
                mx.full((k, t, m1), np.nan, dtype=mx.float32, stream=s)
                if has_sub
                else None
            )
            cov = mx.zeros((1,), dtype=mx.float32, stream=s) if want_cov else None
            return wm, ws, cov
        codes_in = codes if codes is not None else self._dummy_i8_arr()
        lc_in = logcap if logcap is not None else self._dummy_f32_arr()
        if codes is not None:
            _require_same_shape("x", x, "codes", codes)
        if logcap is not None:
            _require_same_shape("x", x, "logcap", logcap)
        has_anchor = 0
        if lc_anchor is not None and (mask_i & 4) != 0:
            if lc_anchor.ndim != 1 or int(lc_anchor.shape[0]) != t:
                raise ValueError(
                    f"lc_anchor 必须是长度 {t} 的 1D 数组，收到 shape={lc_anchor.shape}"
                )
            anc_in = lc_anchor
            has_anchor = 1
        else:
            anc_in = self._dummy_f32_arr()
        need_g = ((mask_i & 6) != 0) and g > 0
        if need_g:
            if gmean is None:
                if codes is None:
                    raise ValueError("启用 industry/cap+industry 时必须提供 codes")
                gm_in = self._group_means(x, codes, t, n, g)
            else:
                gm_in = gmean
        else:
            gm_in = self._dummy_f32_arr()
        tg_i = 256
        params = self._i32(
            (t, n, g, m0, m1, mask_i, has_sub, int(bool(want_cov)), has_anchor)
        )
        sub_shape = (k, t, m1) if has_sub else (1,)
        w_main, w_sub, cov_out = self._get_kernel("ash_sweep_neut_pool_norm")(
            inputs=[x, codes_in, lc_in, anc_in, gm_in, cols, pool_bits, params],
            template=[("TG", tg_i), ("NSG", tg_i // 32)],
            grid=(t * tg_i, 1, 1),
            threadgroup=(tg_i, 1, 1),
            output_shapes=[(k, t, m0), sub_shape, (1,)],
            output_dtypes=[mx.float32, mx.float32, mx.float32],
            stream=s,
        )
        return w_main, (w_sub if has_sub else None), (cov_out if want_cov else None)

    # -- 2. 抽池归一化 ----------------------------------------------------------------

    def normalize_pool(self, x_full, cols, mask):
        """融合抽列、股票池掩码、二阶补偿截面去均值与 L1 归一化（支持 2D / 3D）。"""
        if x_full.ndim not in (2, 3):
            raise ValueError(f"x_full 必须是 2D 或 3D，收到 shape={x_full.shape}")
        if cols.ndim != 1:
            raise ValueError(f"cols 必须是 1D，收到 shape={cols.shape}")
        mx, s = self.mx, self.stream
        batched = x_full.ndim == 3
        if batched:
            b, t, n = (int(x_full.shape[0]), int(x_full.shape[1]), int(x_full.shape[2]))
        else:
            b = 1
            t, n = (int(x_full.shape[0]), int(x_full.shape[1]))
        m = int(cols.shape[0])
        if mask.shape != (t, m):
            raise ValueError(f"mask shape={mask.shape} 与期望 {(t, m)} 不一致")
        out_shape = (b, t, m) if batched else (t, m)
        if b == 0 or t == 0 or m == 0:
            return mx.full(out_shape, np.nan, dtype=mx.float32, stream=s)
        tg = 256
        params = self._i32((b, t, n, m))
        return self._get_kernel("ash_sweep_pool_norm")(
            inputs=[x_full, cols, mask, params],
            template=[("TG", tg), ("NSG", tg // 32)],
            grid=(b * t * tg, 1, 1),
            threadgroup=(tg, 1, 1),
            output_shapes=[out_shape],
            output_dtypes=[mx.float32],
            stream=s,
        )[0]

    # -- 3. P1 无栅栏多配置权重回测 ---------------------------------------------------

    def _run_weight_bt_chunk(
        self, w_norm, r_exec, configs, first: int, batched: bool, m_r: int
    ):
        mx, s = self.mx, self.stream
        if batched:
            b, t_is, m = (
                int(w_norm.shape[0]),
                int(w_norm.shape[1]),
                int(w_norm.shape[2]),
            )
        else:
            b = 1
            t_is, m = (int(w_norm.shape[0]), int(w_norm.shape[1]))
        t_live = int(r_exec.shape[0])
        nc = len(configs)

        cfg_key = tuple((int(d), int(r)) for d, r in configs)
        cached = self._cfg_cache.get(cfg_key)
        if cached is None:
            d_max = max((d for d, _ in cfg_key), default=0)
            uniq_r1 = []
            slot_map = {}
            dslots = []
            for d, r in cfg_key:
                if d > 1 and r == 1:
                    if d not in slot_map:
                        slot_map[d] = len(uniq_r1)
                        uniq_r1.append(d)
                    dslots.append(slot_map[d])
                else:
                    dslots.append(-1)
            d_arr = mx.array(np.asarray([d for d, _ in cfg_key], dtype=np.int32))
            r_arr = mx.array(np.asarray([r for _, r in cfg_key], dtype=np.int32))
            ud_arr = mx.array(np.asarray(uniq_r1 or [0], dtype=np.int32))
            ds_arr = mx.array(np.asarray(dslots, dtype=np.int32))
            cached = (d_arr, r_arr, ud_arr, ds_arr, len(uniq_r1), d_max)
            self._cfg_cache[cfg_key] = cached
        d_arr, r_arr, ud_arr, ds_arr, nd, d_max = cached

        bt = 256 if t_live >= 512 else (64 if t_live >= 128 else max(1, t_live))
        nt = (t_live + bt - 1) // bt
        max_nc = 4 if nc <= 4 else (8 if nc <= 8 else SWEEP_BT_MAX_CONFIGS)

        if d_max > SWEEP_BT_MAX_RING:
            nm = (m + 31) // 32
            params = self._i32((b, t_is, t_live, m, m_r, int(first), bt, nt, nm, nc))
            part_shape = (b, nc, nm, t_live)
            part_pnl, part_to, part_act = self._get_kernel(
                "ash_sweep_weight_bt_direct"
            )(
                inputs=[w_norm, r_exec, d_arr, r_arr, params],
                template=[("MAX_NC", max_nc)],
                grid=(b * nt * nm * 32, 1, 1),
                threadgroup=(32, 1, 1),
                output_shapes=[part_shape, part_shape, part_shape],
                output_dtypes=[mx.float32, mx.float32, mx.uint8],
                stream=s,
            )
        else:
            ring = 0 if d_max <= 1 else (16 if d_max <= 16 else SWEEP_BT_MAX_RING)
            max_nd = (
                2
                if nd <= 2
                else (4 if nd <= 4 else (8 if nd <= 8 else SWEEP_BT_MAX_CONFIGS))
            )
            unroll_m = 2 if (max_nc <= 8 and ring <= 16 and m >= 64) else 1
            cols_per_tg = unroll_m * 32
            nm = (m + cols_per_tg - 1) // cols_per_tg
            params = self._i32(
                (b, t_is, t_live, m, m_r, int(first), bt, nt, nm, nc, nd)
            )
            part_shape = (b, nc, nm, t_live)
            part_pnl, part_to, part_act = self._get_kernel("ash_sweep_weight_bt")(
                inputs=[w_norm, r_exec, d_arr, ud_arr, ds_arr, r_arr, params],
                template=[
                    ("UNROLL_M", unroll_m),
                    ("MAX_NC", max_nc),
                    ("MAX_ND", max_nd),
                    ("RING", ring),
                    ("RING_BUF", max(1, ring)),
                ],
                grid=(b * nt * nm * 32, 1, 1),
                threadgroup=(32, 1, 1),
                output_shapes=[part_shape, part_shape, part_shape],
                output_dtypes=[mx.float32, mx.float32, mx.uint8],
                stream=s,
            )

        out_shape = (b, nc, t_live) if batched else (nc, t_live)
        total = b * nc * t_live
        fin_tg = 256
        fin_grid = ((total + fin_tg - 1) // fin_tg) * fin_tg
        fin_params = self._i32((b, nc, nm, t_live))
        pnl, to, act = self._get_kernel("ash_sweep_bt_finalize")(
            inputs=[part_pnl, part_to, part_act, fin_params],
            grid=(fin_grid, 1, 1),
            threadgroup=(fin_tg, 1, 1),
            output_shapes=[out_shape, out_shape, out_shape],
            output_dtypes=[mx.float32, mx.float32, mx.bool_],
            stream=s,
        )
        return pnl, to, act

    def weight_backtest(
        self,
        w_norm,
        r_exec,
        configs,
        first: int = 0,
        *,
        allow_r_prefix: bool = False,
    ):
        """一次性完成多组 `(decay, rebalance)` 的无交易限制理想权重回测。

        支持 `allow_r_prefix=True` 时把更宽主池的 `r_exec` 零拷贝直接传给前缀对齐子池。
        """
        if w_norm.ndim not in (2, 3):
            raise ValueError(f"w_norm 必须是 2D 或 3D，收到 shape={w_norm.shape}")
        t_live, r_m = _require_2d("r_exec", r_exec)
        first_i = int(first)
        if first_i < 0:
            raise ValueError(f"first 必须为非负整数，收到 {first}")
        cfg_list = [(int(d), int(r)) for d, r in configs]
        for d, r in cfg_list:
            if d < 0:
                raise ValueError(f"decay 必须为非负整数，收到 {d}")
            if r < 1:
                raise ValueError(f"rebalance 必须为正整数，收到 {r}")
        mx, s = self.mx, self.stream
        batched = w_norm.ndim == 3
        b = int(w_norm.shape[0]) if batched else 1
        t_is = int(w_norm.shape[1 if batched else 0])
        m = int(w_norm.shape[-1])
        if allow_r_prefix:
            if r_m < m:
                raise ValueError(f"r_exec 列数 {r_m} 小于 w_norm 列数 {m}")
        elif r_m != m:
            raise ValueError(f"r_exec 列数 {r_m} 与 w_norm 列数 {m} 不一致")
        if t_is < t_live:
            raise ValueError(f"w_norm 行数 {t_is} 小于 r_exec 行数 {t_live}")
        nc = len(cfg_list)
        out_shape = (b, nc, t_live) if batched else (nc, t_live)
        if b == 0 or nc == 0 or t_live == 0 or m == 0:
            z = mx.zeros(out_shape, dtype=mx.float32, stream=s)
            zf = mx.zeros(out_shape, dtype=mx.bool_, stream=s)
            return z, z, zf
        if nc <= SWEEP_BT_MAX_CONFIGS:
            return self._run_weight_bt_chunk(
                w_norm, r_exec, cfg_list, first_i, batched, r_m
            )
        pnls, tos, acts = [], [], []
        axis = 1 if batched else 0
        for i in range(0, nc, SWEEP_BT_MAX_CONFIGS):
            p, t_, a = self._run_weight_bt_chunk(
                w_norm,
                r_exec,
                cfg_list[i : i + SWEEP_BT_MAX_CONFIGS],
                first_i,
                batched,
                r_m,
            )
            pnls.append(p)
            tos.append(t_)
            acts.append(a)
        return (
            mx.concatenate(pnls, axis=axis, stream=s),
            mx.concatenate(tos, axis=axis, stream=s),
            mx.concatenate(acts, axis=axis, stream=s),
        )

    # -- 4. P2 4 趟 8-bit WLMS 基数排序截面排名 ---------------------------------------

    def cs_rank(self, x, *, normalize: bool = False, pct: bool = False):
        """逐日平均秩（`N <= 8192` 走 4 趟 8-bit WLMS 基数排序，零二分查找）。"""
        if normalize and pct:
            raise ValueError("normalize 与 pct 不能同时为 True")
        t, n = _require_2d("x", x)
        mx, s = self.mx, self.stream
        if t == 0 or n == 0:
            return mx.full((t, n), np.nan, dtype=mx.float32, stream=s)
        mode = 1 if normalize else (2 if pct else 0)
        if n <= SWEEP_CS_RANK_MAX_N:
            be = self.backend
            rg = (
                int(getattr(be, "rank_group", self._rank_group))
                if be is not None
                else self._rank_group
            )
            tg = min(256, max(32, rg))
            nsg = tg // 32
            for bkt in (256, 1024, 2048, 4096, 6144, SWEEP_CS_RANK_MAX_N):
                if n <= bkt:
                    n_bucket = bkt
                    break
            else:
                n_bucket = SWEEP_CS_RANK_MAX_N
            e_max = (n_bucket + tg - 1) // tg
            # 直方图及并行前缀和需要 (NSG + 1) * 256 + NSG + 1 个 uint32 槽，同时不超过 8192 (32 KB)
            min_hist = (nsg + 1) * 256 + nsg + 1
            sbuf_len = max(n_bucket, min_hist)
            params = self._i32((t, n, mode))
            return self._get_kernel("ash_sweep_cs_rank")(
                inputs=[x, params],
                template=[
                    ("TG", tg),
                    ("NSG", nsg),
                    ("E_MAX", e_max),
                    ("SBUF_LEN", sbuf_len),
                ],
                grid=(t * tg, 1, 1),
                threadgroup=(tg, 1, 1),
                output_shapes=[(t, n)],
                output_dtypes=[mx.float32],
                stream=s,
            )[0]
        r = self.backend._rank_rows(x)
        if mode == 0:
            return r
        valid = mx.isfinite(x, stream=s)
        cnt = mx.sum(valid, axis=-1, keepdims=True, stream=s).astype(mx.float32)
        if mode == 1:
            r = mx.where(cnt == 1.0, 0.5, (r - 1.0) / (cnt - 1.0), stream=s)
        else:
            r = r / mx.maximum(cnt, 1.0, stream=s)
        return mx.where(valid, r, np.nan, stream=s)

    # -- 5. 扩展逐元素融合解释器 -------------------------------------------------------

    def fuse_elem(self, program, panels, consts, shape, *, check_range: bool = True):
        """扩展逐元素算子链（最多 6 张输入面板，无栈溢出标量寄存器栈 + 线程组级范围检查）。"""
        mx, s = self.mx, self.stream
        if not panels or len(panels) > SWEEP_ELEM_INPUTS:
            raise ValueError(
                f"面板输入个数必须在 1..{SWEEP_ELEM_INPUTS}，收到 {len(panels)}"
            )
        size = int(np.prod(shape))
        if size == 0:
            return mx.empty(shape, dtype=mx.float32, stream=s), None
        xs = list(panels) + [panels[0]] * (SWEEP_ELEM_INPUTS - len(panels))
        prog_arr = mx.array(np.asarray(program, dtype=np.int32).reshape(-1))
        cs_arr = mx.array(np.asarray(list(consts) or [0.0], dtype=np.float32))
        n_groups = (size + 255) // 256
        nflags = n_groups if check_range else 1
        has_ext_or_trans = any(op == 9 or op >= 12 for op, _ in program)
        cur_d = 0
        max_d = 0
        for op, _ in program:
            if op in (0, 1):
                cur_d += 1
                if cur_d > max_d:
                    max_d = cur_d
            elif op == 21:
                cur_d -= 2
            elif op not in (6, 7, 8, 9, 12, 22, 23, 27):
                cur_d -= 1
        elem_mode = 2 if max_d > 4 else (1 if has_ext_or_trans else 0)
        params = self._i32((size, len(program), nflags))
        out, fl = self._get_kernel("ash_sweep_elem")(
            inputs=[*xs, prog_arr, cs_arr, params],
            template=[
                ("CHECK_RANGE", 1 if check_range else 0),
                ("ELEM_MODE", elem_mode),
            ],
            grid=(n_groups * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[shape, (nflags,)],
            output_dtypes=[mx.float32, mx.float32],
            stream=s,
        )
        if not check_range:
            return out, None
        return out, mx.max(fl, stream=s) > 0.0

    # -- 6. 额外扫描算子 --------------------------------------------------------------

    def cs_scale(self, x):
        """逐日绝对值和归一化 `x / sum(|x|)`。"""
        t, n = _require_2d("x", x)
        mx, s = self.mx, self.stream
        if t == 0 or n == 0:
            return mx.full((t, n), np.nan, dtype=mx.float32, stream=s)
        tg = 256
        params = self._i32((t, n))
        return self._get_kernel("ash_sweep_cs_scale")(
            inputs=[x, params],
            template=[("TG", tg), ("NSG", tg // 32)],
            grid=(t * tg, 1, 1),
            threadgroup=(tg, 1, 1),
            output_shapes=[(t, n)],
            output_dtypes=[mx.float32],
            stream=s,
        )[0]

    def _launch_ts_tiled(
        self, name: str, data_inputs: list, t: int, n: int, w: int, aux: int
    ):
        mx, s = self.mx, self.stream
        tg = 128
        bt_target = 256 if w > 64 else 128
        bt = min(t, bt_target) if t >= 64 else max(1, t)
        nt = (t + bt - 1) // bt
        nm = (n + tg - 1) // tg
        params = self._i32((t, n, w, aux, bt, nt, nm))
        return self._get_kernel(name)(
            inputs=[*data_inputs, params],
            template=[("TG", tg)],
            grid=(nt * nm * tg, 1, 1),
            threadgroup=(tg, 1, 1),
            output_shapes=[(t, n)],
            output_dtypes=[mx.float32],
            stream=s,
        )[0]

    def ts_cov(self, x, y, window: int, ddof: int = 1):
        """块重锚偏移 O(1) 滚动协方差（`min_periods == window`）。"""
        t, n = _require_2d("x", x)
        _require_same_shape("x", x, "y", y)
        mx, s = self.mx, self.stream
        w = int(window)
        d = int(ddof)
        if t == 0 or n == 0 or w <= d or t < w:
            return mx.full((t, n), np.nan, dtype=mx.float32, stream=s)
        return self._launch_ts_tiled("ash_sweep_ts_cov", [x, y], t, n, w, d)

    def ts_sum(self, x, window: int, min_periods: int | None = None):
        """块重锚 O(1) 滚动求和（支持任意 `1 <= min_periods <= window`）。"""
        t, n = _require_2d("x", x)
        mx, s = self.mx, self.stream
        w = int(window)
        mp = w if min_periods is None else int(min_periods)
        if t == 0 or n == 0 or w < 1 or mp < 1 or mp > w or t < mp:
            return mx.full((t, n), np.nan, dtype=mx.float32, stream=s)
        return self._launch_ts_tiled("ash_sweep_ts_sum", [x], t, n, w, mp)

    def ts_count(self, cond, window: int, min_periods: int | None = None):
        """二维分块精确 O(1) 整数滚动非零有限计数（支持 `1 <= min_periods <= window`）。"""
        t, n = _require_2d("cond", cond)
        mx, s = self.mx, self.stream
        w = int(window)
        mp = w if min_periods is None else int(min_periods)
        if t == 0 or n == 0 or w < 1 or mp < 1 or mp > w or t < mp:
            return mx.full((t, n), np.nan, dtype=mx.float32, stream=s)
        return self._launch_ts_tiled("ash_sweep_ts_count", [cond], t, n, w, mp)

    def ts_sumif(self, x, cond, window: int, min_periods: int | None = None):
        """块重锚 O(1) 滚动条件求和（成对有效性，支持 `1 <= min_periods <= window`）。"""
        t, n = _require_2d("x", x)
        _require_same_shape("x", x, "cond", cond)
        mx, s = self.mx, self.stream
        w = int(window)
        mp = w if min_periods is None else int(min_periods)
        if t == 0 or n == 0 or w < 1 or mp < 1 or mp > w or t < mp:
            return mx.full((t, n), np.nan, dtype=mx.float32, stream=s)
        return self._launch_ts_tiled("ash_sweep_ts_sumif", [x, cond], t, n, w, mp)

    # -- 7. P4 统一内存 GPU 位转换上传与单遍清洗范围检查 ------------------------------

    def f64_upload_clean(self, u32_bits, shape: tuple[int, int]):
        """从 C 连续小端 float64 的 `uint32` 1D 视图一步完成 float32 转换、清洗与范围检查。"""
        mx, s = self.mx, self.stream
        t, n = int(shape[0]), int(shape[1])
        if t < 0 or n < 0:
            raise ValueError(f"shape 维度必须非负，收到 {shape}")
        if u32_bits.ndim != 1 or u32_bits.dtype != mx.uint32:
            raise ValueError(
                f"u32_bits 必须是 1D uint32 数组，收到 ndim={u32_bits.ndim}, dtype={u32_bits.dtype}"
            )
        size = t * n
        if int(u32_bits.size) != 2 * size:
            raise ValueError(
                f"u32_bits 长度 {int(u32_bits.size)} 与 2 * {t} * {n} = {2 * size} 不一致"
            )
        if size == 0:
            return mx.empty((t, n), dtype=mx.float32, stream=s), mx.array(False)
        n_groups = (size + 1023) // 1024
        params = self._i32((size, n_groups))
        out, fl = self._get_kernel("ash_sweep_f64_upload")(
            inputs=[u32_bits, params],
            grid=(n_groups * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(t, n), (n_groups,)],
            output_dtypes=[mx.float32, mx.float32],
            stream=s,
        )
        return out, mx.max(fl, stream=s) > 0.0

    def f32_clean_range(self, x):
        """单遍把 float32 面板的非有限值置 NaN 并返回 float32 安全范围标记。"""
        mx, s = self.mx, self.stream
        shape = tuple(int(d) for d in x.shape)
        size = int(np.prod(shape))
        if size == 0:
            return mx.empty(shape, dtype=mx.float32, stream=s), mx.array(False)
        n_groups = (size + 1023) // 1024
        params = self._i32((size, n_groups))
        out, fl = self._get_kernel("ash_sweep_f32_clean_range")(
            inputs=[x, params],
            grid=(n_groups * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[shape, (n_groups,)],
            output_dtypes=[mx.float32, mx.float32],
            stream=s,
        )
        return out, mx.max(fl, stream=s) > 0.0


__all__ = [
    "SWEEP_BODIES",
    "SWEEP_BT_MAX_CONFIGS",
    "SWEEP_BT_MAX_RING",
    "SWEEP_CS_RANK_MAX_N",
    "SWEEP_CUDA_HEADER",
    "SWEEP_ELEM_INPUTS",
    "SWEEP_ELEM_OPS",
    "SWEEP_ELEM_STACK",
    "SWEEP_GROUP_MAX_G",
    "SWEEP_KERNEL_ID",
    "SweepKernelSuite",
    "sweep_source",
]
