"""GPU 粗筛的自定义内核：正文只有一份，Metal 与 CUDA 共用。

内核覆盖：
- P0：寄存器完全展开（零栈溢出）压缩 4 趟 8-bit WLMS（Warp-Level Multi-Split）基数排序 Rank IC
  （``ash_rank_ic``）与单趟收益排序预计算（``ash_ret_prep``，含无并列行快路径），零二分查找、
  零原子操作、确定性固定规约顺序，并保留 ``N > 8192`` 的 argsort 退回路径；
- P1：固定时间块 ``BT = 128`` 的二维列分块均值重锚 O(1) 滑动窗口内核（``ash_ts``、``ash_corr``、
  ``ash_ts_minmax_vh`` Van Herk 无分支 O(1) 极值、``ash_ts_minmax_large``、``ash_ts_scan``、
  ``ash_ts_shift`` 4 路合并 ILP、``ash_ema``），``T/N/W/DDOF/NORM/TIES/MP`` 全部走运行时 ``params``；
- P2：复用全展开 WLMS 基数排序的共享内存截面排名（``ash_cs_rank``，支持 raw / normalize / pct）
  与单趟共享内存融合截面标准化（``ash_cs_zscore``）；
- P3：4 路合并 ILP 逐元素算子链解释器（``ash_elem``，共享内存程序缓存、无乘除零标记快路径）与
  精确 IEEE-754 float64→float32 位转换加安全范围预检内核（``ash_f64_upload``、``ash_f32_clean_flag``）。

语义以 panelops（packages/panelops/SPEC.md）为准，限于 ``min_periods == window`` 的情形
（``ts_ema`` 除外；别的取值整棵表达式交给 CPU）：
- 非有限即缺失；窗口含今天，窗口内任何一格缺失结果就缺失；
- 常数窗口按「窗口内每个值与今天的值逐位相等」判定：标准差恰为 0，z 分、相关、偏度为缺失；
- 秩为平均秩（并列取平均）；Rank IC 在因子与收益都有效的交集上分别求秩再算 Pearson；
- 固定 ``BT = 128``（与总行数 ``T`` 无关），确保 ``rows=k`` 前缀求值与整段逐位一致。

`KERNEL_ID` 是全部内核正文与头文件的摘要，进台账，换内核就换编号。
"""

from __future__ import annotations

import hashlib

# ts 内核的算子编号（模板常量 OP）
TS_CODES = {
    "mean": 0, "sum": 1, "std": 2, "zscore": 3, "max": 4, "min": 5, "rank": 6,
    "decay_linear": 7, "skew": 8, "slope": 9, "argmax": 10, "argmin": 11, "delay": 12,
    "delta": 13,
}  # fmt: skip

# 窗口内核的固定时间分块高度（与总行数 T 无关，保证 rows=k 前缀与整段逐位一致）
TS_BLOCK_T = 128
TS_SCAN_BLOCK_T = 64

# ---- P1: 窗口算子内核（2D 列分块固定 BT=128 + 均值重锚 O(1) 滑动 + 运行时 params） ---

# 1D 4 路合并 ILP：延迟 (OP=12) 与差分 (OP=13)，消除 g/N、g%N 整除。
# params = [SIZE, SHIFT, OP]（SHIFT = periods * N）。
TS_SHIFT_BODY = """
    int gid = GROUP_ID;
    int tid = TID;
    long size = (long)params[0];
    long shift = (long)params[1];
    int op = params[2];
    long base = (long)gid * 1024L + (long)tid;
    for (int u = 0; u < 4; ++u) {
        long g = base + (long)u * 256L;
        if (g < size) {
            float res = NAN_F;
            if (g >= shift) {
                float lag = x[g - shift];
                res = (op == 12) ? lag : (x[g] - lag);
            }
            out[g] = IS_FINITE(res) ? res : NAN_F;
        }
    }
"""

# 2D 列分块固定 BT=128 的均值重锚守卫 O(1) 滑动矩算子：
#   OP=0 mean, OP=1 sum, OP=2 std, OP=3 zscore, OP=7 decay_linear, OP=9 slope。
# 模板常量：OP、TG（128）、RING（0 / 32）、RING_BUF（max(1, RING)）。
# params = [T, N, W, DDOF, NT, NM]。
# std/zscore/slope 重锚时以精确窗口均值 ref=mean 为基准（消除趋势序列端点偏移导致的频繁重算），
# mean/sum/decay_linear 直接使用带相消守卫的非偏移 O(1) 递推，单趟即可达到 O(1) 吞吐。
TS_MOMENT_BODY = """
    TG_SHARED float ring[RING_BUF * TG];
    int gid = GROUP_ID;
    int tid = TID;
    int T = params[0];
    int N = params[1];
    int W = params[2];
    int DDOF = params[3];
    int NT = params[4];
    int NM = params[5];
    int tile_m = gid % NM;
    int tile_t = gid / NM;
    if (tile_t >= NT) return;
    int col = tile_m * TG + tid;
    if (col >= N) return;
    long n64 = (long)N;
    int t0 = tile_t * 128;
    int t1 = t0 + 128;
    if (t1 > T) t1 = T;
    int rmask = (RING > 0) ? (RING - 1) : 0;

    int fin_run = 0;
    int eq_run = 0;
    float prev_v = 0.0f;
    int h_start = t0 - W + 1;
    if (h_start < 0) h_start = 0;
    for (int t = h_start; t < t0; ++t) {
        float v = x[(long)t * n64 + col];
        if (IS_FINITE(v)) {
            if (fin_run > 0 && v == prev_v) eq_run += 1;
            else eq_run = 1;
            fin_run += 1;
            prev_v = v;
        } else {
            fin_run = 0;
            eq_run = 0;
        }
        if (RING > 0) ring[(t & rmask) * TG + tid] = v;
    }

    bool anchored = false;
    int steps = 0;
    float ref = 0.0f;
    float s1 = 0.0f, s2 = 0.0f, dw = 0.0f;
    float abs_s = 0.0f, abs_dw = 0.0f, peak_abs = 0.0f, peak_adw = 0.0f, peak_s2 = 0.0f;
    float fW = (float)W;
    float invW = 1.0f / fW;

    for (int t = t0; t < t1; ++t) {
        float v = x[(long)t * n64 + col];
        float v_out = 0.0f;
        if (fin_run >= W && anchored) {
            v_out = (RING > 0) ? ring[((t - W) & rmask) * TG + tid]
                               : x[(long)(t - W) * n64 + col];
        }
        if (RING > 0) ring[(t & rmask) * TG + tid] = v;

        if (IS_FINITE(v)) {
            if (fin_run > 0 && v == prev_v) eq_run += 1;
            else eq_run = 1;
            fin_run += 1;
            prev_v = v;
        } else {
            fin_run = 0;
            eq_run = 0;
            anchored = false;
            out[(long)t * n64 + col] = NAN_F;
            continue;
        }

        if (fin_run < W) {
            anchored = false;
            out[(long)t * n64 + col] = NAN_F;
            continue;
        }

        if (eq_run >= W) {
            anchored = false;
            float res = NAN_F;
            if (OP == 0 || OP == 7) res = v;
            else if (OP == 1) res = v * fW;
            else if (OP == 2) res = (W > DDOF) ? 0.0f : NAN_F;
            else if (OP == 9) res = (W >= 2) ? 0.0f : NAN_F;
            out[(long)t * n64 + col] = IS_FINITE(res) ? res : NAN_F;
            continue;
        }

        bool need_reanchor = (!anchored || steps >= 128);
        if (!need_reanchor) {
            if (OP == 0 || OP == 1) {
                float av = v < 0.0f ? -v : v;
                float av_out = v_out < 0.0f ? -v_out : v_out;
                abs_s = abs_s + (av - av_out);
                if (abs_s > peak_abs) peak_abs = abs_s;
                s1 = s1 + (v - v_out);
                float a1 = s1 < 0.0f ? -s1 : s1;
                if (!IS_FINITE(s1) || !IS_FINITE(abs_s) || !(abs_s >= 0.0f)
                    || (abs_s < 0.125f * peak_abs)
                    || (peak_abs > 0.0f && a1 < 1e-5f * peak_abs)) {
                    need_reanchor = true;
                }
            } else if (OP == 7) {
                float av = v < 0.0f ? -v : v;
                float av_out = v_out < 0.0f ? -v_out : v_out;
                abs_dw = abs_dw + (fW * av - abs_s);
                abs_s = abs_s + (av - av_out);
                if (abs_s > peak_abs) peak_abs = abs_s;
                if (abs_dw > peak_adw) peak_adw = abs_dw;
                dw = dw + (fW * v - s1);
                s1 = s1 + (v - v_out);
                float adw = dw < 0.0f ? -dw : dw;
                if (!IS_FINITE(dw) || !IS_FINITE(s1) || !IS_FINITE(abs_s)
                    || !IS_FINITE(abs_dw) || !(abs_s >= 0.0f) || !(abs_dw >= 0.0f)
                    || (abs_s < 0.125f * peak_abs)
                    || (abs_dw < 0.125f * peak_adw)
                    || (peak_adw > 0.0f && adw < 1e-5f * peak_adw)) {
                    need_reanchor = true;
                }
            } else if (OP == 2 || OP == 3) {
                float d_in = v - ref;
                float d_out = v_out - ref;
                float dd = d_in - d_out;
                s1 = s1 + dd;
                s2 = s2 + dd * (d_in + d_out);
                if (s2 > peak_s2) peak_s2 = s2;
                float ss_est = s2 - (s1 * s1) * invW;
                if (!IS_FINITE(s2) || !(ss_est > 0.0f)
                    || (s1 * s1 > 0.995f * fW * s2)
                    || (s2 < 0.004f * peak_s2)) {
                    need_reanchor = true;
                }
            } else {
                float d_in = v - ref;
                float d_out = v_out - ref;
                float dd = d_in - d_out;
                dw = dw + (fW * d_in - s1);
                s1 = s1 + dd;
                s2 = s2 + dd * (d_in + d_out);
                if (s2 > peak_s2) peak_s2 = s2;
                if (!IS_FINITE(dw) || !IS_FINITE(s1) || !IS_FINITE(s2)
                    || (s1 * s1 > 0.995f * fW * s2)
                    || (s2 < 0.004f * peak_s2)) {
                    need_reanchor = true;
                }
            }
            steps += 1;
        }

        if (need_reanchor) {
            s1 = 0.0f; s2 = 0.0f; dw = 0.0f;
            abs_s = 0.0f; abs_dw = 0.0f;
            if (OP == 0 || OP == 1) {
                for (int k = 0; k < W; ++k) {
                    float vk = (RING > 0) ? ring[((t - k) & rmask) * TG + tid]
                                          : x[(long)(t - k) * n64 + col];
                    float av = vk < 0.0f ? -vk : vk;
                    abs_s += av;
                    s1 += vk;
                }
            } else if (OP == 7) {
                for (int k = 0; k < W; ++k) {
                    float vk = (RING > 0) ? ring[((t - k) & rmask) * TG + tid]
                                          : x[(long)(t - k) * n64 + col];
                    float av = vk < 0.0f ? -vk : vk;
                    float wt = (float)(W - k);
                    abs_s += av;
                    abs_dw += wt * av;
                    s1 += vk;
                    dw += wt * vk;
                }
            } else {
                // 以精确窗口均值作锚点 ref，使重锚后 s1 ≈ 0，杜绝趋势序列上的频繁相消重算
                float sum0 = 0.0f;
                for (int k = 0; k < W; ++k) {
                    float vk = (RING > 0) ? ring[((t - k) & rmask) * TG + tid]
                                          : x[(long)(t - k) * n64 + col];
                    sum0 += (vk - v);
                }
                ref = v + sum0 * invW;
                for (int k = 0; k < W; ++k) {
                    float vk = (RING > 0) ? ring[((t - k) & rmask) * TG + tid]
                                          : x[(long)(t - k) * n64 + col];
                    float dk = vk - ref;
                    s1 += dk;
                    s2 += dk * dk;
                    if (OP == 9) dw += (float)(W - k) * dk;
                }
            }
            peak_abs = abs_s;
            peak_adw = abs_dw;
            peak_s2 = s2;
            steps = 0;
            anchored = true;
        }

        float res = NAN_F;
        if (OP == 0 || OP == 1) {
            res = (OP == 0) ? (s1 * invW) : s1;
        } else if (OP == 7) {
            res = dw / (fW * (fW + 1.0f) * 0.5f);
        } else if (OP == 2 || OP == 3) {
            float ss = s2 - (s1 * s1) * invW;
            if (!(ss > 0.0f)) {
                float m_off = s1 * invW;
                ss = 0.0f;
                for (int k = 0; k < W; ++k) {
                    float vk = (RING > 0) ? ring[((t - k) & rmask) * TG + tid]
                                          : x[(long)(t - k) * n64 + col];
                    float d = (vk - ref) - m_off;
                    ss += d * d;
                }
            }
            float sd = (W > DDOF) ? SQRT(ss / (float)(W - DDOF)) : NAN_F;
            if (OP == 2) res = sd;
            else res = ((v - ref) - s1 * invW) / sd;
        } else if (OP == 9) {
            float cross = dw - 0.5f * (fW + 1.0f) * s1;
            float pv = fW * (fW * fW - 1.0f) / 12.0f;
            res = (W >= 2) ? (cross / pv) : NAN_F;
        }
        out[(long)t * n64 + col] = IS_FINITE(res) ? res : NAN_F;
    }
"""

# 2D 列分块固定 BT=128 的均值重锚守卫 O(1) 滚动相关（ts_corr）。
# 模板常量：TG（128）、RING（0 / 16）、RING_BUF（max(1, RING)）。
# params = [T, N, W, NT, NM]。
# W <= 16 使用 16 KB 环形缓冲；W > 16 走 RING=0 零共享内存满占用率 + L2 合并双读（t 与 t-W）。
CORR_BODY = """
    TG_SHARED float ring_x[RING_BUF * TG];
    TG_SHARED float ring_y[RING_BUF * TG];
    int gid = GROUP_ID;
    int tid = TID;
    int T = params[0];
    int N = params[1];
    int W = params[2];
    int NT = params[3];
    int NM = params[4];
    int tile_m = gid % NM;
    int tile_t = gid / NM;
    if (tile_t >= NT) return;
    int col = tile_m * TG + tid;
    if (col >= N) return;
    long n64 = (long)N;
    int t0 = tile_t * 128;
    int t1 = t0 + 128;
    if (t1 > T) t1 = T;
    int rmask = (RING > 0) ? (RING - 1) : 0;

    int fin_run = 0;
    int eq_x = 0, eq_y = 0;
    float px = 0.0f, py = 0.0f;
    int h_start = t0 - W + 1;
    if (h_start < 0) h_start = 0;
    for (int t = h_start; t < t0; ++t) {
        long idx = (long)t * n64 + col;
        float vx = x[idx], vy = y[idx];
        if (IS_FINITE(vx) && IS_FINITE(vy)) {
            if (fin_run > 0 && vx == px) eq_x += 1; else eq_x = 1;
            if (fin_run > 0 && vy == py) eq_y += 1; else eq_y = 1;
            fin_run += 1;
            px = vx; py = vy;
        } else {
            fin_run = 0; eq_x = 0; eq_y = 0;
        }
        if (RING > 0) {
            int slot = (t & rmask) * TG + tid;
            ring_x[slot] = vx;
            ring_y[slot] = vy;
        }
    }

    bool anchored = false;
    int steps = 0;
    float rx = 0.0f, ry = 0.0f;
    float sx = 0.0f, sy = 0.0f, sxx = 0.0f, syy = 0.0f, sxy = 0.0f;
    float peak_xx = 0.0f, peak_yy = 0.0f;
    float fW = (float)W;
    float invW = 1.0f / fW;

    for (int t = t0; t < t1; ++t) {
        long idx = (long)t * n64 + col;
        float vx = x[idx], vy = y[idx];
        float ox = 0.0f, oy = 0.0f;
        if (fin_run >= W && anchored) {
            if (RING > 0) {
                int oslot = ((t - W) & rmask) * TG + tid;
                ox = ring_x[oslot];
                oy = ring_y[oslot];
            } else {
                long oidx = (long)(t - W) * n64 + col;
                ox = x[oidx];
                oy = y[oidx];
            }
        }
        if (RING > 0) {
            int slot = (t & rmask) * TG + tid;
            ring_x[slot] = vx;
            ring_y[slot] = vy;
        }

        if (IS_FINITE(vx) && IS_FINITE(vy)) {
            if (fin_run > 0 && vx == px) eq_x += 1; else eq_x = 1;
            if (fin_run > 0 && vy == py) eq_y += 1; else eq_y = 1;
            fin_run += 1;
            px = vx; py = vy;
        } else {
            fin_run = 0; eq_x = 0; eq_y = 0;
            anchored = false;
            out[idx] = NAN_F;
            continue;
        }

        if (fin_run < W || W < 2 || eq_x >= W || eq_y >= W) {
            anchored = false;
            out[idx] = NAN_F;
            continue;
        }

        bool need_reanchor = (!anchored || steps >= 128);
        if (!need_reanchor) {
            float dx_in = vx - rx, dy_in = vy - ry;
            float dx_out = ox - rx, dy_out = oy - ry;
            sx = sx - dx_out + dx_in;
            sy = sy - dy_out + dy_in;
            sxx = sxx - dx_out * dx_out + dx_in * dx_in;
            syy = syy - dy_out * dy_out + dy_in * dy_in;
            sxy = sxy - dx_out * dy_out + dx_in * dy_in;
            if (sxx > peak_xx) peak_xx = sxx;
            if (syy > peak_yy) peak_yy = syy;
            float cxx = sxx - sx * sx * invW;
            float cyy = syy - sy * sy * invW;
            if (!IS_FINITE(sxy) || !IS_FINITE(cxx) || !IS_FINITE(cyy)
                || !(cxx > 0.0f) || !(cyy > 0.0f)
                || (sx * sx > 0.995f * fW * sxx) || (sy * sy > 0.995f * fW * syy)
                || (sxx < 0.004f * peak_xx) || (syy < 0.004f * peak_yy)) {
                need_reanchor = true;
            }
            steps += 1;
        }

        if (need_reanchor) {
            // 均值重锚：rx = mean(x), ry = mean(y)，消除趋势窗口的端点偏差
            float mx0 = 0.0f, my0 = 0.0f;
            for (int k = 0; k < W; ++k) {
                float ax, ay;
                if (RING > 0) {
                    int kslot = ((t - k) & rmask) * TG + tid;
                    ax = ring_x[kslot]; ay = ring_y[kslot];
                } else {
                    long kidx = (long)(t - k) * n64 + col;
                    ax = x[kidx]; ay = y[kidx];
                }
                mx0 += (ax - vx);
                my0 += (ay - vy);
            }
            rx = vx + mx0 * invW;
            ry = vy + my0 * invW;
            sx = 0.0f; sy = 0.0f; sxx = 0.0f; syy = 0.0f; sxy = 0.0f;
            for (int k = 0; k < W; ++k) {
                float ax, ay;
                if (RING > 0) {
                    int kslot = ((t - k) & rmask) * TG + tid;
                    ax = ring_x[kslot]; ay = ring_y[kslot];
                } else {
                    long kidx = (long)(t - k) * n64 + col;
                    ax = x[kidx]; ay = y[kidx];
                }
                float dx = ax - rx, dy = ay - ry;
                sx += dx; sy += dy;
                sxx += dx * dx; syy += dy * dy; sxy += dx * dy;
            }
            peak_xx = sxx;
            peak_yy = syy;
            steps = 0;
            anchored = true;
        }

        float cxx = sxx - sx * sx * invW;
        float cyy = syy - sy * sy * invW;
        float cxy = sxy - sx * sy * invW;
        if (!(cxx > 0.0f) || !(cyy > 0.0f)) {
            float mx_ = sx * invW, my = sy * invW;
            cxy = 0.0f; cxx = 0.0f; cyy = 0.0f;
            for (int k = 0; k < W; ++k) {
                float ax, ay;
                if (RING > 0) {
                    int kslot = ((t - k) & rmask) * TG + tid;
                    ax = ring_x[kslot]; ay = ring_y[kslot];
                } else {
                    long kidx = (long)(t - k) * n64 + col;
                    ax = x[kidx]; ay = y[kidx];
                }
                float dx = (ax - rx) - mx_;
                float dy = (ay - ry) - my;
                cxy += dx * dy; cxx += dx * dx; cyy += dy * dy;
            }
        }
        float res = cxy / SQRT(cxx) / SQRT(cyy);
        out[idx] = IS_FINITE(res) ? res : NAN_F;
    }
"""

# Van Herk / Gil-Werman 无分支 O(1) 滑动极值（ts_max OP=4, ts_min OP=5，W <= 64）：
# 块边界按 W 的整数倍划分（chunks_per_tg = max(1, 128 / W) 仅取决于 W，与总行数 T 无关），
# 原地复用 s_buf（1.0× 全局内存读、每格 3 次比较、零分支发散、0-ULP 精确）。
TS_MINMAX_VH_BODY = """
    TG_SHARED float s_buf[SBUF_W * TG];
    int gid = GROUP_ID;
    int tid = TID;
    int T = params[0];
    int N = params[1];
    int W = params[2];
    int CPG = params[3];
    int NT = params[4];
    int NM = params[5];
    int tile_m = gid % NM;
    int tile_t = gid / NM;
    if (tile_t >= NT) return;
    int col = tile_m * TG + tid;
    if (col >= N) return;
    long n64 = (long)N;

    int c_start = tile_t * CPG;
    int c_end = c_start + CPG;
    int max_c = (T + W - 1) / W;
    if (c_start >= max_c) return;
    if (c_end > max_c) c_end = max_c;

    if (c_start > 0) {
        int prev_base = (c_start - 1) * W;
        for (int r = 0; r < W; ++r) {
            float v = x[(long)(prev_base + r) * n64 + col];
            s_buf[r * TG + tid] = IS_FINITE(v) ? v : NAN_F;
        }
    }

    for (int c = c_start; c < c_end; ++c) {
        int t_base = c * W;
        if (c == 0) {
            float pre = 0.0f;
            bool ok = true;
            int lim = (W < T) ? W : T;
            for (int r = 0; r < lim; ++r) {
                float v = x[(long)r * n64 + col];
                bool fin = IS_FINITE(v);
                s_buf[r * TG + tid] = fin ? v : NAN_F;
                if (!fin) {
                    ok = false;
                } else if (r == 0) {
                    pre = v;
                } else {
                    pre = (OP == 4) ? (v > pre ? v : pre) : (v < pre ? v : pre);
                }
                if (r < W - 1) {
                    out[(long)r * n64 + col] = NAN_F;
                } else {
                    out[(long)r * n64 + col] = ok ? pre : NAN_F;
                }
            }
        } else {
            float suf = s_buf[(W - 1) * TG + tid];
            bool suf_ok = IS_FINITE(suf);
            for (int r = W - 2; r >= 1; --r) {
                float vr = s_buf[r * TG + tid];
                if (suf_ok && IS_FINITE(vr)) {
                    suf = (OP == 4) ? (vr > suf ? vr : suf) : (vr < suf ? vr : suf);
                    s_buf[r * TG + tid] = suf;
                } else {
                    suf_ok = false;
                    s_buf[r * TG + tid] = NAN_F;
                }
            }
            float pre = 0.0f;
            bool pre_ok = true;
            int lim = T - t_base;
            if (lim > W) lim = W;
            for (int r = 0; r < lim; ++r) {
                int t = t_base + r;
                float v = x[(long)t * n64 + col];
                bool fin = IS_FINITE(v);
                if (!fin) {
                    pre_ok = false;
                } else if (r == 0) {
                    pre = v;
                } else {
                    pre = (OP == 4) ? (v > pre ? v : pre) : (v < pre ? v : pre);
                }
                float res = NAN_F;
                if (r < W - 1) {
                    float sv = s_buf[(r + 1) * TG + tid];
                    if (pre_ok && IS_FINITE(sv)) {
                        res = (OP == 4) ? (pre > sv ? pre : sv) : (pre < sv ? pre : sv);
                    }
                } else if (pre_ok) {
                    res = pre;
                }
                s_buf[r * TG + tid] = fin ? v : NAN_F;
                out[(long)t * n64 + col] = res;
            }
        }
    }
"""

# 大窗口 (W > 64) 极值：2D 列分块固定 BT=128 + 惰性重扫追踪极值。
TS_MINMAX_LARGE_BODY = """
    int gid = GROUP_ID;
    int tid = TID;
    int T = params[0];
    int N = params[1];
    int W = params[2];
    int NT = params[3];
    int NM = params[4];
    int tile_m = gid % NM;
    int tile_t = gid / NM;
    if (tile_t >= NT) return;
    int col = tile_m * TG + tid;
    if (col >= N) return;
    long n64 = (long)N;
    int t0 = tile_t * 128;
    int t1 = t0 + 128;
    if (t1 > T) t1 = T;

    int fin_run = 0;
    float cur_ext = 0.0f;
    int cur_pos = -1;
    int h_start = t0 - W + 1;
    if (h_start < 0) h_start = 0;
    for (int t = h_start; t < t0; ++t) {
        float v = x[(long)t * n64 + col];
        if (IS_FINITE(v)) {
            if (fin_run == 0 || ((OP == 4) ? (v >= cur_ext) : (v <= cur_ext))) {
                cur_ext = v;
                cur_pos = t;
            }
            fin_run += 1;
        } else {
            fin_run = 0;
            cur_pos = -1;
        }
    }
    for (int t = t0; t < t1; ++t) {
        float v = x[(long)t * n64 + col];
        if (!IS_FINITE(v)) {
            fin_run = 0;
            cur_pos = -1;
            out[(long)t * n64 + col] = NAN_F;
            continue;
        }
        fin_run += 1;
        if (fin_run < W) {
            if (fin_run == 1 || ((OP == 4) ? (v >= cur_ext) : (v <= cur_ext))) {
                cur_ext = v;
                cur_pos = t;
            }
            out[(long)t * n64 + col] = NAN_F;
            continue;
        }
        if (cur_pos <= t - W || cur_pos < 0) {
            float e = v;
            int p = t;
            for (int k = 1; k < W; ++k) {
                float vk = x[(long)(t - k) * n64 + col];
                if ((OP == 4) ? (vk > e) : (vk < e)) {
                    e = vk;
                    p = t - k;
                }
            }
            cur_ext = e;
            cur_pos = p;
        } else if ((OP == 4) ? (v >= cur_ext) : (v <= cur_ext)) {
            cur_ext = v;
            cur_pos = t;
        }
        out[(long)t * n64 + col] = cur_ext;
    }
"""

# 2D 列分块固定 BT=64 + 共享内存环形缓冲的扫描型窗口算子：
#   OP=6 ts_rank, OP=8 ts_skew（2 趟融合 ss/m3 + 溢出安全回退）,
#   OP=10 ts_argmax, OP=11 ts_argmin（O(1) 惰性极值位置追踪，支持 latest/earliest 并列语义）。
TS_SCAN_BODY = """
    TG_SHARED float ring[RING_BUF * TG];
    int gid = GROUP_ID;
    int tid = TID;
    int T = params[0];
    int N = params[1];
    int W = params[2];
    int NORM = params[3];
    int TIES = params[4];
    int NT = params[5];
    int NM = params[6];
    int tile_m = gid % NM;
    int tile_t = gid / NM;
    if (tile_t >= NT) return;
    int col = tile_m * TG + tid;
    if (col >= N) return;
    long n64 = (long)N;
    int t0 = tile_t * 64;
    int t1 = t0 + 64;
    if (t1 > T) t1 = T;
    int rmask = (RING > 0) ? (RING - 1) : 0;

    int fin_run = 0;
    int eq_run = 0;
    float prev_v = 0.0f;
    float cur_ext = 0.0f;
    int cur_pos = -1;
    int h_start = t0 - W + 1;
    if (h_start < 0) h_start = 0;
    for (int t = h_start; t < t0; ++t) {
        float v = x[(long)t * n64 + col];
        if (IS_FINITE(v)) {
            if (fin_run > 0 && v == prev_v) eq_run += 1; else eq_run = 1;
            if (OP == 10 || OP == 11) {
                if (fin_run == 0) {
                    cur_ext = v; cur_pos = t;
                } else {
                    bool better = (OP == 10)
                        ? ((TIES == 0) ? (v >= cur_ext) : (v > cur_ext))
                        : ((TIES == 0) ? (v <= cur_ext) : (v < cur_ext));
                    if (better) { cur_ext = v; cur_pos = t; }
                }
            }
            fin_run += 1;
            prev_v = v;
        } else {
            fin_run = 0; eq_run = 0; cur_pos = -1;
        }
        if (RING > 0) ring[(t & rmask) * TG + tid] = v;
    }

    for (int t = t0; t < t1; ++t) {
        float v0 = x[(long)t * n64 + col];
        if (RING > 0) ring[(t & rmask) * TG + tid] = v0;
        if (IS_FINITE(v0)) {
            if (fin_run > 0 && v0 == prev_v) eq_run += 1; else eq_run = 1;
            fin_run += 1;
            prev_v = v0;
        } else {
            fin_run = 0; eq_run = 0; cur_pos = -1;
            out[(long)t * n64 + col] = NAN_F;
            continue;
        }
        if (fin_run < W) {
            if (OP == 10 || OP == 11) {
                if (cur_pos < 0 || cur_pos < t - W + 1) {
                    cur_ext = v0; cur_pos = t;
                } else {
                    bool better = (OP == 10)
                        ? ((TIES == 0) ? (v0 >= cur_ext) : (v0 > cur_ext))
                        : ((TIES == 0) ? (v0 <= cur_ext) : (v0 < cur_ext));
                    if (better) { cur_ext = v0; cur_pos = t; }
                }
            }
            out[(long)t * n64 + col] = NAN_F;
            continue;
        }
        float res = NAN_F;
        if (OP == 6) {
            float less = 0.0f, eq = 1.0f;
            for (int k = 1; k < W; ++k) {
                float vk = (RING > 0) ? ring[((t - k) & rmask) * TG + tid]
                                      : x[(long)(t - k) * n64 + col];
                less += (vk < v0) ? 1.0f : 0.0f;
                eq += (vk == v0) ? 1.0f : 0.0f;
            }
            res = 1.0f + less + (eq - 1.0f) * 0.5f;
            if (NORM) res = (W == 1) ? 0.5f : (res - 1.0f) / (float)(W - 1);
        } else if (OP == 8) {
            if (eq_run < W && W >= 3) {
                float fW = (float)W;
                float s1 = 0.0f;
                for (int k = 0; k < W; ++k) {
                    float vk = (RING > 0) ? ring[((t - k) & rmask) * TG + tid]
                                          : x[(long)(t - k) * n64 + col];
                    s1 += (vk - v0);
                }
                float m_off = s1 / fW;
                float ss = 0.0f, m3 = 0.0f;
                for (int k = 0; k < W; ++k) {
                    float vk = (RING > 0) ? ring[((t - k) & rmask) * TG + tid]
                                          : x[(long)(t - k) * n64 + col];
                    float d = (vk - v0) - m_off;
                    float d2 = d * d;
                    ss += d2;
                    m3 += d2 * d;
                }
                float sd = SQRT(ss / fW);
                float sd3 = sd * sd * sd;
                if (IS_FINITE(m3) && IS_FINITE(sd3) && sd3 > 0.0f) {
                    res = (m3 / fW) / sd3;
                } else if (sd > 0.0f && IS_FINITE(sd)) {
                    float s3 = 0.0f;
                    for (int k = 0; k < W; ++k) {
                        float vk = (RING > 0) ? ring[((t - k) & rmask) * TG + tid]
                                              : x[(long)(t - k) * n64 + col];
                        float z = ((vk - v0) - m_off) / sd;
                        s3 += z * z * z;
                    }
                    res = s3 / fW;
                }
            }
        } else {
            if (cur_pos >= 0 && cur_pos >= t - W + 1) {
                bool better = (OP == 10)
                    ? ((TIES == 0) ? (v0 >= cur_ext) : (v0 > cur_ext))
                    : ((TIES == 0) ? (v0 <= cur_ext) : (v0 < cur_ext));
                if (better) { cur_ext = v0; cur_pos = t; }
            } else {
                float e = v0;
                int at = 0;
                for (int k = 1; k < W; ++k) {
                    float vk = (RING > 0) ? ring[((t - k) & rmask) * TG + tid]
                                          : x[(long)(t - k) * n64 + col];
                    bool better = (OP == 10) ? (vk > e) : (vk < e);
                    if (better || (TIES == 1 && vk == e)) { e = vk; at = k; }
                }
                cur_ext = e;
                cur_pos = t - at;
            }
            res = (float)(t - cur_pos);
        }
        out[(long)t * n64 + col] = IS_FINITE(res) ? res : NAN_F;
    }
"""

# 8 行寄存器复用、零共享内存 2D 滚动秩（ts_rank，W > 20）：
# 合并 lt/eq 为单寄存器 r2[i] = 2*lt + eq（res = 0.5*(r2 + 1)），仅占 16 寄存器（v[8]+r2[8]），
# 每列每 8 行（固定 BT=8，与总行数 T 无关）共享中心 W-7 行零分支核心，0 KB 共享内存满占用率，逐位一致。
TS_RANK_WIDE_BODY = """
    int gid = GROUP_ID;
    int tid = TID;
    int T = params[0];
    int N = params[1];
    int W = params[2];
    int NORM = params[3];
    int NM = params[4];
    int tile_m = gid % NM;
    int tile_t = gid / NM;
    int col = tile_m * 128 + tid;
    int t0 = tile_t * 8;
    if (t0 >= T || col >= N) return;
    long n64 = (long)N;
    int n_out = T - t0;
    if (n_out > 8) n_out = 8;

    float v[8];
    int r2[8];
    unsigned int ok_mask = 0u;
    long p0 = (long)t0 * n64 + col;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        r2[i] = 0;
        if (i < n_out) {
            float vi = x[p0 + (long)i * n64];
            v[i] = vi;
            if (t0 + i >= W - 1 && IS_FINITE(vi)) ok_mask |= (1u << i);
        } else {
            v[i] = NAN_F;
        }
    }
    if (ok_mask == 0u) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (i < n_out) out[p0 + (long)i * n64] = NAN_F;
        }
        return;
    }

    int s_lo = t0 - W + 1;
    if (W >= 8 && s_lo >= 0 && n_out == 8) {
        long ptr = (long)s_lo * n64 + col;
        #pragma unroll
        for (int j = 0; j < 7; ++j) {
            float vk = x[ptr];
            ptr += n64;
            bool fin = IS_FINITE(vk);
            #pragma unroll
            for (int i = 0; i <= j; ++i) {
                if (!fin) ok_mask &= ~(1u << i);
                else r2[i] += ((vk < v[i]) ? 1 : 0) + ((vk <= v[i]) ? 1 : 0);
            }
        }
        int core_len = W - 7;
        for (int c = 0; c < core_len; ++c) {
            float vk = x[ptr];
            ptr += n64;
            if (!IS_FINITE(vk)) {
                ok_mask = 0u;
                break;
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                r2[i] += ((vk < v[i]) ? 1 : 0) + ((vk <= v[i]) ? 1 : 0);
            }
        }
        #pragma unroll
        for (int j = 1; j < 8; ++j) {
            float vk = v[j];
            bool fin = IS_FINITE(vk);
            #pragma unroll
            for (int i = j; i < 8; ++i) {
                if (!fin) ok_mask &= ~(1u << i);
                else r2[i] += ((vk < v[i]) ? 1 : 0) + ((vk <= v[i]) ? 1 : 0);
            }
        }
    } else {
        int r_start = s_lo < 0 ? 0 : s_lo;
        int r_end = t0 + n_out;
        long ptr = (long)r_start * n64 + col;
        for (int r = r_start; r < r_end; ++r) {
            float vk = x[ptr];
            ptr += n64;
            bool fin = IS_FINITE(vk);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                if ((ok_mask & (1u << i)) != 0u && r >= t0 + i - W + 1 && r <= t0 + i) {
                    if (!fin) ok_mask &= ~(1u << i);
                    else r2[i] += ((vk < v[i]) ? 1 : 0) + ((vk <= v[i]) ? 1 : 0);
                }
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (i < n_out) {
            float res = NAN_F;
            if ((ok_mask & (1u << i)) != 0u) {
                res = 0.5f * (float)(r2[i] + 1);
                if (NORM) res = (W == 1) ? 0.5f : (res - 1.0f) / (float)(W - 1);
            }
            out[p0 + (long)i * n64] = res;
        }
    }
"""

TS_BODY = TS_MOMENT_BODY

# EMA（adjust=False）：每列一个线程，运行时 params = [T, N, MP]，64 位扁平下标。
EMA_BODY = """
    int col = COL_INDEX;
    int T = params[0];
    int N = params[1];
    int MP = params[2];
    if (col >= N) return;
    long n64 = (long)N;
    float al = alpha[0];
    float one_m_al = 1.0f - al;
    float state = 0.0f;
    int seen = 0;
    for (int t = 0; t < T; ++t) {
        long idx = (long)t * n64 + col;
        float v = x[idx];
        if (IS_FINITE(v)) {
            state = (seen == 0) ? v : (al * v + one_m_al * state);
            seen += 1;
        }
        float res = (seen >= MP) ? state : NAN_F;
        out[idx] = IS_FINITE(res) ? res : NAN_F;
    }
"""

# ---- P0 & P2: 全寄存器展开 4 趟 8-bit WLMS 基数排序公共片段与内核 ---------------------

# 重要：全部 `k_reg[e]`、`v_reg[e]`、`dst[e]` 下标均在 `#pragma unroll for (int e = 0; e < E_MAX; ++e)`
# 中以编译期常量展开，杜绝 Metal/CUDA 把局部数组溢出到线程私有栈内存。
# 加载阶段用 `k_or ^ k_and` 顺带规约 `vary_bits`（与 `my_off` 共享 1 次栅栏，零额外栅栏），
# 随后把有效元素压缩为密集 `e < e_v`（使 Pass 0 也只做 `e_v` 轮 ballot 而非 `E_MAX` 轮）；
# 16-bit `s_h16` 逐 warp 直方图 + 16-bit `s_v16` 单栅栏散射覆盖 V <= 5461 + 满 warp 免 ballot +
# `last_pass` 保留 `s_buf[0..V-1]` 直通阶段三，零二分查找、零原子操作、CUDA SM>=7.5 ITS `WARP_SYNC` 安全。
_WLMS_COMPACT = """
    int e_v = (V + TG - 1) / TG;
    const int kv_max = (SBUF_LEN * 2) / 3;
    if (V <= kv_max) {
        int v_woff = SBUF_LEN - ((V + 1) >> 1);
        TG_PTR unsigned short* s_v16 = (TG_PTR unsigned short*)(s_buf + v_woff);
        unsigned int c = my_off;
        #pragma unroll
        for (int e = 0; e < E_MAX; ++e) {
            if (v_reg[e] != 0xFFFFu) {
                s_buf[c] = k_reg[e];
                s_v16[c] = v_reg[e];
                c += 1u;
            }
        }
        BARRIER;
        #pragma unroll
        for (int e = 0; e < E_MAX; ++e) {
            if (e < e_v) {
                int idx = (sg * e_v + e) * 32 + lane;
                if (idx < V) {
                    k_reg[e] = s_buf[idx];
                    v_reg[e] = s_v16[idx];
                }
            }
        }
        BARRIER;
    } else {
        unsigned int c = my_off;
        #pragma unroll
        for (int e = 0; e < E_MAX; ++e) {
            if (v_reg[e] != 0xFFFFu) { s_buf[c] = k_reg[e]; c += 1u; }
        }
        BARRIER;
        #pragma unroll
        for (int e = 0; e < E_MAX; ++e) {
            if (e < e_v) {
                int idx = (sg * e_v + e) * 32 + lane;
                if (idx < V) k_reg[e] = s_buf[idx];
            }
        }
        BARRIER;
        c = my_off;
        #pragma unroll
        for (int e = 0; e < E_MAX; ++e) {
            if (v_reg[e] != 0xFFFFu) { s_buf[c] = (unsigned int)v_reg[e]; c += 1u; }
        }
        BARRIER;
        #pragma unroll
        for (int e = 0; e < E_MAX; ++e) {
            if (e < e_v) {
                int idx = (sg * e_v + e) * 32 + lane;
                if (idx < V) v_reg[e] = (unsigned short)s_buf[idx];
            }
        }
        BARRIER;
    }
"""

_WLMS_RADIX_SORT = """
    // 16-bit 逐 warp 直方图：V <= 8192 <= 65535，直方图减半（NSG*128 字），清零与竖向扫描双倍提速
    const int hist_words = NSG * 128;
    const int btot_off = hist_words;
    TG_PTR unsigned short* s_h16 = (TG_PTR unsigned short*)s_buf;
    for (int pass = 0; pass <= last_pass; ++pass) {
        int shift = pass * 8;
        if (((vary_bits >> shift) & 255u) == 0u) continue;
        for (int i = tid; i < hist_words; i += TG) s_buf[i] = 0u;
        BARRIER;
        #pragma unroll
        for (int e = 0; e < E_MAX; ++e) {
            if (e < e_v) {
                int idx = (sg * e_v + e) * 32 + lane;
                bool active = (idx < V);
                unsigned int active_mask = ((sg * e_v + e + 1) * 32 <= V)
                                           ? 0xFFFFFFFFu : ash_warp_ballot(active);
                unsigned int d = active ? ((k_reg[e] >> shift) & 255u) : 0u;
                unsigned int peers = active_mask;
                #pragma unroll
                for (int bit = 0; bit < 8; ++bit) {
                    bool b = ((d >> bit) & 1u) != 0u;
                    unsigned int m = ash_warp_ballot(b);
                    peers &= b ? m : ~m;
                }
                unsigned int lower = (1u << lane) - 1u;
                int leader = active ? ash_ctz(peers) : 0;
                unsigned int r_in_w = active ? (unsigned int)ash_popc(peers & lower) : 0u;
                unsigned int c_in_w = active ? (unsigned int)ash_popc(peers) : 0u;
                unsigned int prev = 0u;
                if (active && lane == leader) {
                    int slot = sg * 256 + (int)d;
                    prev = (unsigned int)s_h16[slot];
                    s_h16[slot] = (unsigned short)(prev + c_in_w);
                }
                WARP_SYNC
                prev = ash_shfl_idx(prev, leader);
                dst[e] = (unsigned short)(prev + r_in_w);
            }
        }
        BARRIER;
        for (int b = tid; b < 256; b += TG) {
            unsigned int run = 0u;
            for (int s = 0; s < NSG; ++s) {
                unsigned int c = (unsigned int)s_h16[s * 256 + b];
                s_h16[s * 256 + b] = (unsigned short)run;
                run += c;
            }
            s_buf[btot_off + b] = run;
        }
        BARRIER;
        if (tid < 32) {
            unsigned int loc[8];
            unsigned int s = 0u;
            int base_b = tid * 8;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                unsigned int c = s_buf[btot_off + base_b + k];
                loc[k] = s;
                s += c;
            }
            unsigned int pref = SIMD_UPREFIX(s) - s;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                s_buf[btot_off + base_b + k] = pref + loc[k];
            }
        }
        BARRIER;
        #pragma unroll
        for (int e = 0; e < E_MAX; ++e) {
            if (e < e_v) {
                int idx = (sg * e_v + e) * 32 + lane;
                if (idx < V) {
                    unsigned int d = (k_reg[e] >> shift) & 255u;
                    unsigned int off = s_buf[btot_off + (int)d]
                                     + (unsigned int)s_h16[sg * 256 + (int)d];
                    dst[e] = (unsigned short)(off + (unsigned int)dst[e]);
                }
            }
        }
        BARRIER;
        if (V <= kv_max) {
            int v_woff = SBUF_LEN - ((V + 1) >> 1);
            TG_PTR unsigned short* s_v16 = (TG_PTR unsigned short*)(s_buf + v_woff);
            #pragma unroll
            for (int e = 0; e < E_MAX; ++e) {
                if (e < e_v) {
                    int idx = (sg * e_v + e) * 32 + lane;
                    if (idx < V) {
                        int p = (int)dst[e];
                        s_buf[p] = k_reg[e];
                        s_v16[p] = v_reg[e];
                    }
                }
            }
            BARRIER;
            if (pass < last_pass) {
                #pragma unroll
                for (int e = 0; e < E_MAX; ++e) {
                    if (e < e_v) {
                        int idx = (sg * e_v + e) * 32 + lane;
                        if (idx < V) {
                            k_reg[e] = s_buf[idx];
                            v_reg[e] = s_v16[idx];
                        }
                    }
                }
            } else {
                #pragma unroll
                for (int e = 0; e < E_MAX; ++e) {
                    if (e < e_v) {
                        int idx = (sg * e_v + e) * 32 + lane;
                        if (idx < V) v_reg[e] = s_v16[idx];
                    }
                }
            }
            BARRIER;
        } else {
            #pragma unroll
            for (int e = 0; e < E_MAX; ++e) {
                if (e < e_v) {
                    int idx = (sg * e_v + e) * 32 + lane;
                    if (idx < V) s_buf[(int)dst[e]] = k_reg[e];
                }
            }
            BARRIER;
            #pragma unroll
            for (int e = 0; e < E_MAX; ++e) {
                if (e < e_v) {
                    int idx = (sg * e_v + e) * 32 + lane;
                    if (idx < V) k_reg[e] = s_buf[idx];
                }
            }
            BARRIER;
            #pragma unroll
            for (int e = 0; e < E_MAX; ++e) {
                if (e < e_v) {
                    int idx = (sg * e_v + e) * 32 + lane;
                    if (idx < V) s_buf[(int)dst[e]] = (unsigned int)v_reg[e];
                }
            }
            BARRIER;
            #pragma unroll
            for (int e = 0; e < E_MAX; ++e) {
                if (e < e_v) {
                    int idx = (sg * e_v + e) * 32 + lane;
                    if (idx < V) v_reg[e] = (unsigned short)s_buf[idx];
                }
            }
            BARRIER;
        }
    }
"""


# 共享原地线性并列组扫描（在 s_buf[0..V-1] 上把排序键原地替换成 rs2 = a+b+2 或 (a | b<<16)）：
# 零二分查找、零局部数组动态下标；V <= kv_max 时直接复用 last_pass 留在 s_buf 的有序键，零额外回填。
def _make_inplace_tie(out_mode: str, count_noise: bool) -> str:
    noise_decl = "float tiny = 0.0f, nz = 0.0f;" if count_noise else ""
    noise_step = (
        """
            if (i + 1 < V) {
                unsigned int kb = (i + 1 < i1) ? s_buf[i + 1] : k_next;
                if (kb > kv) {
                    nz += 1.0f;
                    float fa = ash_unsortable(kv);
                    float fb = ash_unsortable(kb);
                    float aa = fa < 0.0f ? -fa : fa;
                    float bb = fb < 0.0f ? -fb : fb;
                    if (fb - fa <= GAP * (aa > bb ? aa : bb)) tiny += 1.0f;
                }
            }"""
        if count_noise
        else ""
    )
    val_expr = (
        "(unsigned int)(a + b + 2)"
        if out_mode == "rs2"
        else "((unsigned int)a | ((unsigned int)b << 16))"
    )
    return f"""
    if (V > kv_max) {{
        #pragma unroll
        for (int e = 0; e < E_MAX; ++e) {{
            if (e < e_v) {{
                int idx = (sg * e_v + e) * 32 + lane;
                if (idx < V) s_buf[idx] = k_reg[e];
            }}
        }}
        BARRIER;
    }}
    int i0 = tid * e_v;
    int i1 = i0 + e_v;
    if (i0 > V) i0 = V;
    if (i1 > V) i1 = V;
    int len = i1 - i0;
    unsigned int k_prev = (len > 0 && i0 > 0) ? s_buf[i0 - 1] : 0u;
    unsigned int k_next = (len > 0 && i1 < V) ? s_buf[i1] : 0u;
    unsigned int k_first = (len > 0) ? s_buf[i0] : 0u;
    unsigned int k_last = (len > 0) ? s_buf[i1 - 1] : 0u;
    {noise_decl}
    int cur_a = -1;
    int cur_b = V;
    if (len > 0) {{
        unsigned int prev_k = k_prev;
        for (int i = i0; i < i1; ++i) {{
            unsigned int kv = s_buf[i];
            if (i == 0 || kv != prev_k) cur_a = i;
            prev_k = kv;
            {noise_step}
        }}
        unsigned int next_k = k_next;
        for (int i = i1 - 1; i >= i0; --i) {{
            unsigned int kv = s_buf[i];
            if (i == V - 1 || kv != next_k) cur_b = i;
            next_k = kv;
        }}
    }}
    const int tie_words = 2 * TG + 2 * NSG;
    const int tie_off = SBUF_LEN - tie_words;
    bool top_fits = (V <= tie_off);
    int toff = top_fits ? tie_off : 0;
    if (!top_fits) BARRIER;
    s_buf[toff + tid] = (unsigned int)(cur_a + 1);
    s_buf[toff + TG + tid] = (unsigned int)cur_b;
    int sg_a = SIMD_IMAX(cur_a);
    int sg_b = SIMD_IMIN(cur_b);
    if (lane == 0) {{
        s_buf[toff + 2 * TG + sg] = (unsigned int)(sg_a + 1);
        s_buf[toff + 2 * TG + NSG + sg] = (unsigned int)sg_b;
    }}
    BARRIER;
    int prev_a = 0;
    if (len > 0 && i0 > 0 && k_first == k_prev) {{
        bool found = false;
        for (int q = lane - 1; q >= 0; --q) {{
            unsigned int val = s_buf[toff + sg * 32 + q];
            if (val != 0u) {{ prev_a = (int)val - 1; found = true; break; }}
        }}
        if (!found) {{
            for (int s = sg - 1; s >= 0; --s) {{
                unsigned int val = s_buf[toff + 2 * TG + s];
                if (val != 0u) {{ prev_a = (int)val - 1; break; }}
            }}
        }}
    }}
    int next_b = V - 1;
    if (len > 0 && i1 < V && k_last == k_next) {{
        bool found = false;
        for (int q = lane + 1; q < 32; ++q) {{
            int val = (int)s_buf[toff + TG + sg * 32 + q];
            if (val < V) {{ next_b = val; found = true; break; }}
        }}
        if (!found) {{
            for (int s = sg + 1; s < NSG; ++s) {{
                int val = (int)s_buf[toff + 2 * TG + NSG + s];
                if (val < V) {{ next_b = val; break; }}
            }}
        }}
    }}
    BARRIER;
    if (!top_fits) {{
        #pragma unroll
        for (int e = 0; e < E_MAX; ++e) {{
            if (e < e_v) {{
                int idx = (sg * e_v + e) * 32 + lane;
                if (idx < V) s_buf[idx] = k_reg[e];
            }}
        }}
        BARRIER;
    }}
    int p_i = i0;
    while (p_i < i1) {{
        unsigned int kv = s_buf[p_i];
        int p_end = p_i + 1;
        while (p_end < i1 && s_buf[p_end] == kv) ++p_end;
        int a = (p_i == i0 && i0 > 0 && kv == k_prev) ? prev_a : p_i;
        int b = (p_end == i1 && i1 < V && kv == k_next) ? next_b : (p_end - 1);
        unsigned int out_v = {val_expr};
        for (int m = p_i; m < p_end; ++m) s_buf[m] = out_v;
        p_i = p_end;
    }}
    BARRIER;
"""


# 单趟收益排序预计算（N <= 8192）：产出 uint16 posr (T, N)（0xFFFF 无效；bit14=1 表示该股处于并列组）
# 与按列索引的 uint32 ret_grp (T, N)（低 16 位 gs，高 16 位 ge），使 Rank IC 阶段一零并列扫描、95% 股票零读 ret_grp。
RET_PREP_BODY = (
    """
    TG_SHARED unsigned int s_buf[SBUF_LEN];
    int row = GROUP_ID;
    int tid = TID;
    int lane = tid & 31;
    int sg = tid >> 5;
    int T = params[0];
    int N = params[1];
    if (row >= T) return;
    long base = (long)row * (long)N;

    unsigned int k_reg[E_MAX];
    unsigned short v_reg[E_MAX];
    unsigned short dst[E_MAX];
    unsigned int my_cnt = 0u;
    unsigned int k_or = 0u, k_and = 0xFFFFFFFFu;
    #pragma unroll
    for (int e = 0; e < E_MAX; ++e) {
        int j = tid + e * TG;
        if (j < N) {
            float rv = ret[base + j];
            if (IS_FINITE(rv)) {
                unsigned int kv = ash_sortable(rv);
                k_reg[e] = kv;
                v_reg[e] = (unsigned short)j;
                k_or |= kv;
                k_and &= kv;
                my_cnt += 1u;
            } else {
                v_reg[e] = 0xFFFFu;
                posr[base + j] = (unsigned short)0xFFFFu;
            }
        } else {
            v_reg[e] = 0xFFFFu;
        }
    }
    unsigned int w_incl = SIMD_UPREFIX(my_cnt);
    unsigned int w_or = ash_warp_or(k_or);
    unsigned int w_and = ash_warp_and(k_and);
    const int top_off = SBUF_LEN - 3 * NSG;
    if (lane == 31) s_buf[top_off + sg] = w_incl;
    if (lane == 0) {
        s_buf[top_off + NSG + sg] = w_or;
        s_buf[top_off + 2 * NSG + sg] = w_and;
    }
    BARRIER;
    unsigned int my_off = w_incl - my_cnt;
    for (int q = 0; q < sg; ++q) my_off += s_buf[top_off + q];
    unsigned int tot_v = 0u, g_or = 0u, g_and = 0xFFFFFFFFu;
    for (int q = 0; q < NSG; ++q) {
        tot_v += s_buf[top_off + q];
        g_or |= s_buf[top_off + NSG + q];
        g_and &= s_buf[top_off + 2 * NSG + q];
    }
    int V = (int)tot_v;
    if (V == 0) return;
    unsigned int vary_bits = g_or ^ g_and;
    int last_pass = (vary_bits >> 24) ? 3
                  : ((vary_bits >> 16) ? 2
                  : ((vary_bits >> 8) ? 1
                  : (vary_bits ? 0 : -1)));
    if (last_pass < 0) {
        unsigned int grp = ((unsigned int)(V - 1) << 16);
        unsigned short tie_bit = (V > 1) ? (unsigned short)0x4000u : (unsigned short)0u;
        unsigned int c = my_off;
        #pragma unroll
        for (int e = 0; e < E_MAX; ++e) {
            if (v_reg[e] != 0xFFFFu) {
                long j = (long)v_reg[e];
                posr[base + j] = (unsigned short)c | tie_bit;
                ret_grp[base + j] = grp;
                c += 1u;
            }
        }
        return;
    }
    BARRIER;
"""
    + _WLMS_COMPACT
    + _WLMS_RADIX_SORT
    + _make_inplace_tie(out_mode="grp", count_noise=False)
    + """
    #pragma unroll
    for (int e = 0; e < E_MAX; ++e) {
        if (e < e_v) {
            int idx = (sg * e_v + e) * 32 + lane;
            if (idx < V) {
                unsigned int g = s_buf[idx];
                unsigned short gs = (unsigned short)(g & 0xFFFFu);
                unsigned short ge = (unsigned short)(g >> 16);
                unsigned short tie_bit = (gs != ge) ? (unsigned short)0x4000u : (unsigned short)0u;
                long j = (long)v_reg[e];
                posr[base + j] = (unsigned short)idx | tie_bit;
                ret_grp[base + j] = g;
            }
        }
    }
"""
)

# P0：全展开 4 趟 8-bit WLMS 基数排序 + uint16 阶段一前缀和 + O(1) 收益秩查表 + 零二分线性并列求秩 Rank IC（N <= 8192）。
RANK_IC_BODY = (
    """
    TG_SHARED unsigned int s_buf[SBUF_LEN];
    int row = GROUP_ID;
    int tid = TID;
    int lane = tid & 31;
    int sg = tid >> 5;
    int T = params[0];
    int N = params[1];
    if (row >= T) return;
    long base = (long)row * (long)N;

    // 阶段一 cum[0..N-1] 用 uint16（V <= 8192 <= 65535），至多占 s_buf[0..4095]，
    // 与顶部 s_buf[SBUF_LEN - 2*NSG..] 永不重叠（零竞争、清零与前缀流量减半）。
    TG_PTR unsigned short* s_c16 = (TG_PTR unsigned short*)s_buf;
    int z_words = (N + 1) >> 1;
    for (int p = tid; p < z_words; p += TG) s_buf[p] = 0u;
    BARRIER;
    unsigned int k_reg[E_MAX];
    unsigned short v_reg[E_MAX];
    unsigned short dst[E_MAX];
    unsigned int k_or = 0u, k_and = 0xFFFFFFFFu;
    #pragma unroll
    for (int e = 0; e < E_MAX; ++e) {
        int j = tid + e * TG;
        unsigned short p = 0xFFFFu;
        if (j < N) {
            unsigned short pr = posr[base + j];
            if (pr != 0xFFFFu) {
                float sc = score[base + j];
                if (IS_FINITE(sc)) {
                    p = pr;
                    unsigned int kv = ash_sortable(sc);
                    k_reg[e] = kv;
                    k_or |= kv;
                    k_and &= kv;
                    s_c16[(int)(pr & 0x3FFFu)] = (unsigned short)1u;
                }
            }
        }
        v_reg[e] = p;
    }
    BARRIER;
    int p_blk = (N + TG - 1) / TG;
    int p0 = tid * p_blk;
    int p1 = p0 + p_blk;
    if (p0 > N) p0 = N;
    if (p1 > N) p1 = N;
    unsigned int run = 0u;
    for (int p = p0; p < p1; ++p) run += (unsigned int)s_c16[p];
    unsigned int w_incl = SIMD_UPREFIX(run);
    const int sg_off = SBUF_LEN - NSG;
    if (lane == 31) s_buf[sg_off + sg] = w_incl;
    BARRIER;
    unsigned int p_off = w_incl - run;
    for (int q = 0; q < sg; ++q) p_off += s_buf[sg_off + q];
    unsigned int cur_c = p_off;
    for (int p = p0; p < p1; ++p) {
        cur_c += (unsigned int)s_c16[p];
        s_c16[p] = (unsigned short)cur_c;
    }
    BARRIER;
    int V = (int)s_c16[N - 1];
    if (V < 2) {
        if (tid == 0) {
            ic[row] = NAN_F;
            noise[2 * row] = 0.0f;
            noise[2 * row + 1] = 0.0f;
        }
        return;
    }

    // O(1) 精确收益平均秩 rr2（bit14==0 零 DRAM 读；仅并列股读按列合并的 ret_grp）
    unsigned int my_cnt = 0u;
    #pragma unroll
    for (int e = 0; e < E_MAX; ++e) {
        unsigned short pr = v_reg[e];
        if (pr != 0xFFFFu) {
            if ((pr & 0x4000u) == 0u) {
                v_reg[e] = (unsigned short)((unsigned int)s_c16[(int)pr] << 1);
            } else {
                int j = tid + e * TG;
                unsigned int g = ret_grp[base + j];
                int gs = (int)(g & 0xFFFFu);
                int ge = (int)(g >> 16);
                unsigned int bef = (gs > 0) ? (unsigned int)s_c16[gs - 1] : 0u;
                unsigned int end = (unsigned int)s_c16[ge];
                v_reg[e] = (unsigned short)(bef + end + 1u);
            }
            my_cnt += 1u;
        }
    }
    // 顶部三段 NSG 字与 s_c16 严格不相交，1 次栅栏同时保护 s_c16 读完、my_off 规约与 vary_bits 规约
    unsigned int cw_incl = SIMD_UPREFIX(my_cnt);
    unsigned int w_or = ash_warp_or(k_or);
    unsigned int w_and = ash_warp_and(k_and);
    const int top_off = SBUF_LEN - 3 * NSG;
    if (lane == 31) s_buf[top_off + sg] = cw_incl;
    if (lane == 0) {
        s_buf[top_off + NSG + sg] = w_or;
        s_buf[top_off + 2 * NSG + sg] = w_and;
    }
    BARRIER;
    unsigned int my_off = cw_incl - my_cnt;
    for (int q = 0; q < sg; ++q) my_off += s_buf[top_off + q];
    unsigned int g_or = 0u, g_and = 0xFFFFFFFFu;
    for (int q = 0; q < NSG; ++q) {
        g_or |= s_buf[top_off + NSG + q];
        g_and &= s_buf[top_off + 2 * NSG + q];
    }
    unsigned int vary_bits = g_or ^ g_and;
    int last_pass = (vary_bits >> 24) ? 3
                  : ((vary_bits >> 16) ? 2
                  : ((vary_bits >> 8) ? 1
                  : (vary_bits ? 0 : -1)));
    if (last_pass < 0) {
        if (tid == 0) {
            ic[row] = NAN_F;
            noise[2 * row] = 0.0f;
            noise[2 * row + 1] = 0.0f;
        }
        return;
    }
    BARRIER;
"""
    + _WLMS_COMPACT
    + _WLMS_RADIX_SORT
    + _make_inplace_tie(out_mode="rs2", count_noise=True)
    + """
    // s_buf[0..V-1] 已是精确 rs2 = a + b + 2，直接按 (sg, e, lane) 全展开规约 Pearson
    float cc = (float)(V + 1) * 0.5f;
    float sxy = 0.0f, sxx = 0.0f, syy = 0.0f;
    #pragma unroll
    for (int e = 0; e < E_MAX; ++e) {
        if (e < e_v) {
            int idx = (sg * e_v + e) * 32 + lane;
            if (idx < V) {
                float dx = (float)s_buf[idx] * 0.5f - cc;
                float dy = (float)v_reg[e] * 0.5f - cc;
                sxy += dx * dy;
                sxx += dx * dx;
                syy += dy * dy;
            }
        }
    }
    BARRIER;
    sxy = SIMD_SUM(sxy); sxx = SIMD_SUM(sxx); syy = SIMD_SUM(syy);
    tiny = SIMD_SUM(tiny); nz = SIMD_SUM(nz);
    if (lane == 0) {
        s_buf[sg] = ash_f2u(sxy);
        s_buf[NSG + sg] = ash_f2u(sxx);
        s_buf[2 * NSG + sg] = ash_f2u(syy);
        s_buf[3 * NSG + sg] = ash_f2u(tiny);
        s_buf[4 * NSG + sg] = ash_f2u(nz);
    }
    BARRIER;
    if (tid == 0) {
        float a = 0.0f, b = 0.0f, d = 0.0f, tt = 0.0f, zz = 0.0f;
        for (int q = 0; q < NSG; ++q) {
            a += ash_u2f(s_buf[q]);
            b += ash_u2f(s_buf[NSG + q]);
            d += ash_u2f(s_buf[2 * NSG + q]);
            tt += ash_u2f(s_buf[3 * NSG + q]);
            zz += ash_u2f(s_buf[4 * NSG + q]);
        }
        float res = a / SQRT(b) / SQRT(d);
        ic[row] = IS_FINITE(res) ? res : NAN_F;
        noise[2 * row] = tt;
        noise[2 * row + 1] = zz;
    }
"""
)

# P2：全展开共享内存 4 趟 8-bit WLMS 基数排序截面排名（N <= 8192，支持 raw / normalize / pct）。
CS_RANK_BODY = (
    """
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

    unsigned int k_reg[E_MAX];
    unsigned short v_reg[E_MAX];
    unsigned short dst[E_MAX];
    unsigned int my_cnt = 0u;
    unsigned int k_or = 0u, k_and = 0xFFFFFFFFu;
    #pragma unroll
    for (int e = 0; e < E_MAX; ++e) {
        int j = tid + e * TG;
        if (j < N) {
            float xv = x[base + j];
            if (IS_FINITE(xv)) {
                unsigned int kv = ash_sortable(xv);
                k_reg[e] = kv;
                v_reg[e] = (unsigned short)j;
                k_or |= kv;
                k_and &= kv;
                my_cnt += 1u;
            } else {
                v_reg[e] = 0xFFFFu;
                out[base + j] = NAN_F;
            }
        } else {
            v_reg[e] = 0xFFFFu;
        }
    }
    unsigned int w_incl = SIMD_UPREFIX(my_cnt);
    unsigned int w_or = ash_warp_or(k_or);
    unsigned int w_and = ash_warp_and(k_and);
    const int top_off = SBUF_LEN - 3 * NSG;
    if (lane == 31) s_buf[top_off + sg] = w_incl;
    if (lane == 0) {
        s_buf[top_off + NSG + sg] = w_or;
        s_buf[top_off + 2 * NSG + sg] = w_and;
    }
    BARRIER;
    unsigned int my_off = w_incl - my_cnt;
    for (int q = 0; q < sg; ++q) my_off += s_buf[top_off + q];
    unsigned int tot_v = 0u, g_or = 0u, g_and = 0xFFFFFFFFu;
    for (int q = 0; q < NSG; ++q) {
        tot_v += s_buf[top_off + q];
        g_or |= s_buf[top_off + NSG + q];
        g_and &= s_buf[top_off + 2 * NSG + q];
    }
    int V = (int)tot_v;
    if (V == 0) return;
    unsigned int vary_bits = g_or ^ g_and;
    int last_pass = (vary_bits >> 24) ? 3
                  : ((vary_bits >> 16) ? 2
                  : ((vary_bits >> 8) ? 1
                  : (vary_bits ? 0 : -1)));
    if (last_pass < 0) {
        float r = (float)(V + 1) * 0.5f;
        if (MODE == 1) r = 0.5f;
        else if (MODE == 2) r = r / (float)V;
        #pragma unroll
        for (int e = 0; e < E_MAX; ++e) {
            if (v_reg[e] != 0xFFFFu) out[base + (long)v_reg[e]] = r;
        }
        return;
    }
    BARRIER;
"""
    + _WLMS_COMPACT
    + _WLMS_RADIX_SORT
    + _make_inplace_tie(out_mode="rs2", count_noise=False)
    + """
    float inv_vm1 = (V > 1) ? (1.0f / (float)(V - 1)) : 0.0f;
    float inv_v = 1.0f / (float)V;
    #pragma unroll
    for (int e = 0; e < E_MAX; ++e) {
        if (e < e_v) {
            int idx = (sg * e_v + e) * 32 + lane;
            if (idx < V) {
                float r = (float)s_buf[idx] * 0.5f;
                if (MODE == 1) r = (V == 1) ? 0.5f : (r - 1.0f) * inv_vm1;
                else if (MODE == 2) r = r * inv_v;
                out[base + (long)v_reg[e]] = r;
            }
        }
    }
"""
)

# P2：单趟融合截面标准化（N <= 7680 缓存在共享内存，仅 1 读 1 写全局内存；更宽截面自动 2 趟全局读）。
CS_ZSCORE_BODY = """
    TG_SHARED float s_x[SHM_LEN];
    TG_SHARED float s_red[4 * NSG];
    TG_SHARED float s_stat[8];
    int row = GROUP_ID;
    int tid = TID;
    int lane = tid & 31;
    int sg = tid >> 5;
    int T = params[0];
    int N = params[1];
    int DDOF = params[2];
    if (row >= T) return;
    long base = (long)row * (long)N;

    float sx = 0.0f, cnt = 0.0f;
    float xmin = INF_F, xmax = -INF_F;
    for (int j = tid; j < N; j += TG) {
        float v = x[base + j];
        if (IS_FINITE(v)) {
            if (USE_SHM) s_x[j] = v;
            sx += v;
            cnt += 1.0f;
            if (v < xmin) xmin = v;
            if (v > xmax) xmax = v;
        } else if (USE_SHM) {
            s_x[j] = NAN_F;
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
        float tx = 0.0f, tc = 0.0f, mn = INF_F, mx_v = -INF_F;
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
    if (tc <= (float)DDOF || s_stat[2] > 0.0f || !IS_FINITE(s_stat[1])) {
        for (int j = tid; j < N; j += TG) out[base + j] = NAN_F;
        return;
    }
    float ref = s_stat[1];
    float sd = 0.0f, s2 = 0.0f;
    for (int j = tid; j < N; j += TG) {
        float v = USE_SHM ? s_x[j] : x[base + j];
        if (IS_FINITE(v)) {
            float d = v - ref;
            sd += d;
            s2 += d * d;
        }
    }
    sd = SIMD_SUM(sd);
    s2 = SIMD_SUM(s2);
    if (lane == 0) {
        s_red[sg] = sd;
        s_red[NSG + sg] = s2;
    }
    BARRIER;
    if (tid == 0) {
        float tsd = 0.0f, ts2 = 0.0f;
        for (int q = 0; q < NSG; ++q) {
            tsd += s_red[q];
            ts2 += s_red[NSG + q];
        }
        float dm = tsd / tc;
        float ss = ts2 - tc * dm * dm;
        s_stat[3] = dm;
        s_stat[4] = ss;
        s_stat[5] = (!(ss > 0.0f) || tc * dm * dm > 0.5f * ts2) ? 1.0f : 0.0f;
    }
    BARRIER;
    float dm = s_stat[3];
    if (s_stat[5] > 0.0f) {
        float ss2 = 0.0f;
        for (int j = tid; j < N; j += TG) {
            float v = USE_SHM ? s_x[j] : x[base + j];
            if (IS_FINITE(v)) {
                float d = (v - ref) - dm;
                ss2 += d * d;
            }
        }
        ss2 = SIMD_SUM(ss2);
        if (lane == 0) s_red[sg] = ss2;
        BARRIER;
        if (tid == 0) {
            float tss = 0.0f;
            for (int q = 0; q < NSG; ++q) tss += s_red[q];
            s_stat[4] = tss;
        }
        BARRIER;
    }
    float ss = s_stat[4];
    float inv_sd = (ss > 0.0f && IS_FINITE(ss)) ? (1.0f / SQRT(ss / (tc - (float)DDOF))) : NAN_F;
    for (int j = tid; j < N; j += TG) {
        float v = USE_SHM ? s_x[j] : x[base + j];
        float res = NAN_F;
        if (IS_FINITE(v) && IS_FINITE(inv_sd)) {
            float r = ((v - ref) - dm) * inv_sd;
            if (IS_FINITE(r)) res = r;
        }
        out[base + j] = res;
    }
"""

# ---- N > 8192 退回路径（运行时 params = [T, N]） ------------------------------------

RANK_BODY = """
    long g = (long)COL_INDEX;
    int T = params[0];
    int N = params[1];
    long n64 = (long)N;
    if (g >= (long)T * n64) return;
    long row = (g / n64) * n64;
    int j = (int)order[g];
    float key = srt[g];
    if (!IS_FINITE(key)) { out[row + j] = NAN_F; return; }
    int lo = 0, hi = N;
    while (lo < hi) {
        int m = (lo + hi) / 2;
        if (srt[row + m] < key) lo = m + 1; else hi = m;
    }
    int a = lo;
    hi = N;
    while (lo < hi) {
        int m = (lo + hi) / 2;
        if (srt[row + m] <= key) lo = m + 1; else hi = m;
    }
    out[row + j] = (float)(a + lo + 1) / 2.0f;
"""

RET_RANK_BODY = """
    long g = (long)COL_INDEX;
    int T = params[0];
    int N = params[1];
    long n64 = (long)N;
    if (g >= (long)T * n64) return;
    long row = (g / n64) * n64;
    int j = (int)order[g];
    if (m[g] == 0.0f) { out[row + j] = NAN_F; return; }
    int a = (int)gs[g], b = (int)ge[g];
    float before = (a > 0) ? cum[row + a - 1] : 0.0f;
    float inside = cum[row + b] - before;
    out[row + j] = before + (inside + 1.0f) / 2.0f;
"""

PEARSON_BODY = """
    int t = ROW_ID;
    int lane = LANE_ID;
    int T = params[0];
    int N = params[1];
    if (t >= T) return;
    long row = (long)t * (long)N;
    float cnt = 0.0f;
    for (int j = lane; j < N; j += 32)
        cnt += (IS_FINITE(rs[row + j]) && IS_FINITE(rr[row + j])) ? 1.0f : 0.0f;
    cnt = SIMD_SUM(cnt);
    float c = (cnt + 1.0f) / 2.0f;
    float sxy = 0.0f, sxx = 0.0f, syy = 0.0f;
    for (int j = lane; j < N; j += 32) {
        float a = rs[row + j], b = rr[row + j];
        if (IS_FINITE(a) && IS_FINITE(b)) {
            float dx = a - c, dy = b - c;
            sxy += dx * dy; sxx += dx * dx; syy += dy * dy;
        }
    }
    sxy = SIMD_SUM(sxy); sxx = SIMD_SUM(sxx); syy = SIMD_SUM(syy);
    if (lane == 0) {
        float res = (cnt >= 2.0f) ? sxy / SQRT(sxx) / SQRT(syy) : NAN_F;
        ic[t] = IS_FINITE(res) ? res : NAN_F;
    }
"""

# ---- P3: 4 路合并 ILP 逐元素算子链解释器 + GPU float64 位转换上传 --------------------

ELEM_OPS = {"load": 0, "const": 1, "add": 2, "subtract": 3, "multiply": 4, "divide": 5,
            "negate": 6, "abs": 7, "sign": 8, "log": 9, "maximum": 10, "minimum": 11}  # fmt: skip
ELEM_INPUTS = 4
ELEM_STACK = 8
ELEM_BODY = """
    TG_SHARED int s_prog[128];
    TG_SHARED float s_consts[32];
    TG_SHARED int s_bad[8];
    int gid = GROUP_ID;
    int tid = TID;
    int lane = tid & 31;
    int sg = tid >> 5;
    long size = (long)params[0];
    int L = params[1];
    int nflags = params[2];
    int nconst = params[3];

    int p_lim = (L <= 64) ? (2 * L) : 0;
    for (int i = tid; i < p_lim; i += 256) s_prog[i] = prog[i];
    int c_lim = (nconst <= 32) ? nconst : 0;
    for (int i = tid; i < c_lim; i += 256) s_consts[i] = consts[i];
    BARRIER;

    long base = (long)gid * 1024L + (long)tid;
    bool bad = false;
    for (int u = 0; u < 4; ++u) {
        long g = base + (long)u * 256L;
        if (g < size) {
            float st[STACK];
            int sp = 0;
            for (int pc = 0; pc < L; ++pc) {
                int op = (L <= 64) ? s_prog[2 * pc] : prog[2 * pc];
                int arg = (L <= 64) ? s_prog[2 * pc + 1] : prog[2 * pc + 1];
                if (op == 0) {
                    st[sp++] = (arg == 0) ? x0[g] : (arg == 1) ? x1[g] : (arg == 2) ? x2[g] : x3[g];
                    continue;
                }
                if (op == 1) {
                    st[sp++] = (nconst <= 32) ? s_consts[arg] : consts[arg];
                    continue;
                }
                float r;
                if (op >= 6 && op <= 9) {
                    float a = st[sp - 1];
                    if (op == 6) r = -a;
                    else if (op == 7) r = a < 0.0f ? -a : a;
                    else if (op == 8) r = (a != a) ? NAN_F : (a > 0.0f ? 1.0f : (a < 0.0f ? -1.0f : 0.0f));
                    else r = LOGF(a);
                } else {
                    float b = st[--sp];
                    float a = st[sp - 1];
                    if (op == 2) r = a + b;
                    else if (op == 3) r = a - b;
                    else if (op == 4) r = a * b;
                    else if (op == 5) r = a / b;
                    else if (op == 10) r = (a != a || b != b) ? NAN_F : (a > b ? a : b);
                    else r = (a != a || b != b) ? NAN_F : (a < b ? a : b);
                    if (CHECK_RANGE && (op == 4 || op == 5) && IS_FINITE(a) && IS_FINITE(b)) {
                        float m = r < 0.0f ? -r : r;
                        bool zero_in = (a == 0.0f) || (op == 4 && b == 0.0f);
                        if (IS_FINITE(r)) {
                            if (m > HIGH || (m > 0.0f && m < LOW) || (r == 0.0f && !zero_in)) bad = true;
                        } else if (!(op == 5 && b == 0.0f)) {
                            bad = true;
                        }
                    }
                }
                st[sp - 1] = IS_FINITE(r) ? r : NAN_F;
            }
            out[g] = st[0];
        }
    }
    if (CHECK_RANGE) {
        bool hit = SIMD_ANY(bad);
        if (lane == 0) s_bad[sg] = hit ? 1 : 0;
        BARRIER;
        if (tid == 0 && gid < nflags) {
            int any = 0;
            for (int q = 0; q < 8; ++q) any |= s_bad[q];
            flags[gid] = any ? 1.0f : 0.0f;
        }
    }
"""

# 精确 IEEE-754 float64 (uint32[2] 小端视图) -> float32 就近偶舍入 + 清洗非有限为 NaN + 精确 f64 范围检查。
F64_UPLOAD_BODY = """
    TG_SHARED int s_bad[8];
    int gid = GROUP_ID;
    int tid = TID;
    int lane = tid & 31;
    int sg = tid >> 5;
    long size = (long)params[0];
    int nflags = params[1];
    long base = (long)gid * 1024L + (long)tid;
    bool bad = false;
    for (int u = 0; u < 4; ++u) {
        long g = base + (long)u * 256L;
        if (g < size) {
            unsigned int lo = bits_u32[g * 2L];
            unsigned int hi = bits_u32[g * 2L + 1L];
            unsigned int sign = hi & 0x80000000u;
            unsigned int abs_hi = hi & 0x7FFFFFFFu;
            unsigned int exp64 = abs_hi >> 20;
            float res;
            if (exp64 == 0x7FFu) {
                res = NAN_F;
            } else if (abs_hi == 0u && lo == 0u) {
                res = ash_u2f(sign);
            } else {
                if (abs_hi > 0x430c6bf5u
                    || (abs_hi == 0x430c6bf5u && lo > 0x26340000u)
                    || abs_hi < 0x3cd203afu
                    || (abs_hi == 0x3cd203afu && lo < 0x9ee75616u)) {
                    bad = true;
                }
                int exp32 = (int)exp64 - 896;
                if (exp32 >= 255) {
                    res = NAN_F;
                } else if (exp32 <= 0) {
                    int shift = 1 - exp32;
                    if (shift > 24) {
                        res = ash_u2f(sign);
                    } else {
                        unsigned int m24 = 0x00800000u | ((abs_hi & 0x000FFFFFu) << 3) | (lo >> 29);
                        unsigned int rem_lo = lo & 0x1FFFFFFFu;
                        unsigned int sub = m24 >> shift;
                        unsigned int half_bit = 1u << (shift - 1);
                        unsigned int lost = m24 & ((1u << shift) - 1u);
                        unsigned int round_up = (lost > half_bit
                                                 || (lost == half_bit
                                                     && (rem_lo != 0u || (sub & 1u) != 0u)))
                                                ? 1u : 0u;
                        res = ash_u2f(sign | (sub + round_up));
                    }
                } else {
                    unsigned int mant64_hi = abs_hi & 0x000FFFFFu;
                    unsigned int mant32 = (mant64_hi << 3) | (lo >> 29);
                    unsigned int rem = lo & 0x1FFFFFFFu;
                    unsigned int round_up = (rem > 0x10000000u
                                             || (rem == 0x10000000u && (mant32 & 1u) != 0u))
                                            ? 1u : 0u;
                    unsigned int bits32 = sign | ((unsigned int)exp32 << 23) | mant32;
                    bits32 += round_up;
                    res = ((bits32 & 0x7F800000u) == 0x7F800000u) ? NAN_F : ash_u2f(bits32);
                }
            }
            out_f32[g] = res;
        }
    }
    bool hit = SIMD_ANY(bad);
    if (lane == 0) s_bad[sg] = hit ? 1 : 0;
    BARRIER;
    if (tid == 0 && gid < nflags) {
        int any = 0;
        for (int q = 0; q < 8; ++q) any |= s_bad[q];
        flags[gid] = any ? 1.0f : 0.0f;
    }
"""

F32_CLEAN_FLAG_BODY = """
    TG_SHARED int s_bad[8];
    int gid = GROUP_ID;
    int tid = TID;
    int lane = tid & 31;
    int sg = tid >> 5;
    long size = (long)params[0];
    int nflags = params[1];
    long base = (long)gid * 1024L + (long)tid;
    bool bad = false;
    for (int u = 0; u < 4; ++u) {
        long g = base + (long)u * 256L;
        if (g < size) {
            float v = x[g];
            if (IS_FINITE(v)) {
                float m = v < 0.0f ? -v : v;
                if (m > HIGH || (m > 0.0f && m < LOW)) bad = true;
                out_f32[g] = v;
            } else {
                out_f32[g] = NAN_F;
            }
        }
    }
    bool hit = SIMD_ANY(bad);
    if (lane == 0) s_bad[sg] = hit ? 1 : 0;
    BARRIER;
    if (tid == 0 && gid < nflags) {
        int any = 0;
        for (int q = 0; q < 8; ++q) any |= s_bad[q];
        flags[gid] = any ? 1.0f : 0.0f;
    }
"""

CUDA_HEADER = """
__device__ inline float ash_warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return __shfl_sync(0xffffffffu, v, 0);
}
__device__ inline float ash_warp_prefix(float v) {
    int lane = threadIdx.x & 31;
    for (int o = 1; o < 32; o <<= 1) {
        float u = __shfl_up_sync(0xffffffffu, v, o);
        if (lane >= o) v += u;
    }
    return v;
}
__device__ inline unsigned int ash_warp_prefix_u(unsigned int v) {
    int lane = threadIdx.x & 31;
    for (int o = 1; o < 32; o <<= 1) {
        unsigned int u = __shfl_up_sync(0xffffffffu, v, o);
        if (lane >= o) v += u;
    }
    return v;
}
__device__ inline int ash_warp_max_i(int v) {
    for (int o = 16; o > 0; o >>= 1) {
        int u = __shfl_xor_sync(0xffffffffu, v, o);
        if (u > v) v = u;
    }
    return v;
}
__device__ inline int ash_warp_min_i(int v) {
    for (int o = 16; o > 0; o >>= 1) {
        int u = __shfl_xor_sync(0xffffffffu, v, o);
        if (u < v) v = u;
    }
    return v;
}
__device__ inline bool ash_warp_any(bool v) {
    return __any_sync(0xffffffffu, v);
}
__device__ inline float ash_shfl_xor(float v, int m) {
    return __shfl_xor_sync(0xffffffffu, v, m);
}
__device__ inline unsigned int ash_warp_or(unsigned int v) {
    for (int o = 16; o > 0; o >>= 1) v |= __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ inline unsigned int ash_warp_and(unsigned int v) {
    for (int o = 16; o > 0; o >>= 1) v &= __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ inline unsigned int ash_warp_ballot(bool v) {
    return __ballot_sync(0xffffffffu, v);
}
__device__ inline unsigned int ash_shfl_idx(unsigned int v, int l) {
    return __shfl_sync(0xffffffffu, v, l);
}
__device__ inline int ash_ctz(unsigned int v) {
    return __ffs((int)v) - 1;
}
__device__ inline int ash_popc(unsigned int v) {
    return __popc(v);
}
__device__ inline unsigned int ash_f2u(float v) {
    return __float_as_uint(v);
}
__device__ inline float ash_u2f(unsigned int v) {
    return __uint_as_float(v);
}
__device__ inline unsigned int ash_sortable(float f) {
    unsigned int u = __float_as_uint(f);
    if (u == 0x80000000u) u = 0u;
    return u ^ ((u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u);
}
__device__ inline float ash_unsortable(unsigned int k) {
    unsigned int m = (k & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
    return __uint_as_float(k ^ m);
}
"""

METAL_HEADER = """
inline unsigned int ash_warp_or(unsigned int v) {
    for (int o = 16; o > 0; o >>= 1) v |= metal::simd_shuffle_xor(v, (unsigned short)o);
    return v;
}
inline unsigned int ash_warp_and(unsigned int v) {
    for (int o = 16; o > 0; o >>= 1) v &= metal::simd_shuffle_xor(v, (unsigned short)o);
    return v;
}
inline unsigned int ash_warp_ballot(bool v) {
    return (unsigned int)(static_cast<metal::simd_vote::vote_t>(metal::simd_ballot(v)));
}
inline unsigned int ash_shfl_idx(unsigned int v, int l) {
    return metal::simd_shuffle(v, (unsigned short)l);
}
inline int ash_ctz(unsigned int v) {
    return (int)metal::ctz(v);
}
inline int ash_popc(unsigned int v) {
    return (int)metal::popcount(v);
}
inline unsigned int ash_f2u(float v) {
    return as_type<unsigned int>(v);
}
inline float ash_u2f(unsigned int v) {
    return as_type<float>(v);
}
inline unsigned int ash_sortable(float f) {
    unsigned int u = as_type<unsigned int>(f);
    if (u == 0x80000000u) u = 0u;
    return u ^ ((u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u);
}
inline float ash_unsortable(unsigned int k) {
    unsigned int m = (k & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
    return as_type<float>(k ^ m);
}
"""

_REPLACE = {
    "cuda": {
        "COL_INDEX": "(int)(blockIdx.x * blockDim.x + threadIdx.x)",
        "ROW_ID": "(int)blockIdx.x",
        "LANE_ID": "(int)threadIdx.x",
        "SIMD_SUM": "ash_warp_sum",
        "SIMD_PREFIX": "ash_warp_prefix",
        "SIMD_UPREFIX": "ash_warp_prefix_u",
        "SIMD_IMAX": "ash_warp_max_i",
        "SIMD_IMIN": "ash_warp_min_i",
        "SHFL_XOR": "ash_shfl_xor",
        "SIMD_ANY": "ash_warp_any",
        "LOGF": "logf",
        "IS_FINITE": "isfinite",
        "SQRT": "sqrtf",
        "NAN_F": "__int_as_float(0x7fc00000)",
        "INF_F": "__int_as_float(0x7f800000)",
        "TG_SHARED": "__shared__",
        "TG_PTR": "",
        "WARP_SYNC": "__syncwarp();",
        "BARRIER": "__syncthreads()",
        "GROUP_ID": "(int)blockIdx.x",
        "TID": "(int)threadIdx.x",
    },
    "metal": {
        "COL_INDEX": "(int)thread_position_in_grid.x",
        "ROW_ID": "(int)threadgroup_position_in_grid.x",
        "LANE_ID": "(int)thread_index_in_simdgroup",
        "SIMD_SUM": "metal::simd_sum",
        "SIMD_PREFIX": "metal::simd_prefix_inclusive_sum",
        "SIMD_UPREFIX": "metal::simd_prefix_inclusive_sum",
        "SIMD_IMAX": "metal::simd_max",
        "SIMD_IMIN": "metal::simd_min",
        "SHFL_XOR": "metal::simd_shuffle_xor",
        "SIMD_ANY": "metal::simd_any",
        "LOGF": "metal::log",
        "IS_FINITE": "metal::isfinite",
        "SQRT": "metal::sqrt",
        "NAN_F": "NAN",
        "INF_F": "INFINITY",
        "TG_SHARED": "threadgroup",
        "TG_PTR": "threadgroup",
        "WARP_SYNC": "",
        "BARRIER": "threadgroup_barrier(metal::mem_flags::mem_threadgroup)",
        "GROUP_ID": "(int)threadgroup_position_in_grid.x",
        "TID": "(int)thread_position_in_threadgroup.x",
    },
}

BODIES = {
    "ash_ts": (TS_MOMENT_BODY, ["x", "params"], ["out"]),
    "ash_ts_shift": (TS_SHIFT_BODY, ["x", "params"], ["out"]),
    "ash_ts_minmax_vh": (TS_MINMAX_VH_BODY, ["x", "params"], ["out"]),
    "ash_ts_minmax_large": (TS_MINMAX_LARGE_BODY, ["x", "params"], ["out"]),
    "ash_ts_scan": (TS_SCAN_BODY, ["x", "params"], ["out"]),
    "ash_ts_rank_wide": (TS_RANK_WIDE_BODY, ["x", "params"], ["out"]),
    "ash_corr": (CORR_BODY, ["x", "y", "params"], ["out"]),
    "ash_ema": (EMA_BODY, ["x", "alpha", "params"], ["out"]),
    "ash_ret_prep": (RET_PREP_BODY, ["ret", "params"], ["posr", "ret_grp"]),
    "ash_rank_ic": (
        RANK_IC_BODY,
        ["score", "posr", "ret_grp", "params"],
        ["ic", "noise"],
    ),
    "ash_cs_rank": (CS_RANK_BODY, ["x", "params"], ["out"]),
    "ash_cs_zscore": (CS_ZSCORE_BODY, ["x", "params"], ["out"]),
    "ash_rank": (RANK_BODY, ["srt", "order", "params"], ["out"]),
    "ash_ret_rank": (
        RET_RANK_BODY,
        ["order", "m", "gs", "ge", "cum", "params"],
        ["out"],
    ),
    "ash_pearson": (PEARSON_BODY, ["rs", "rr", "params"], ["ic"]),
    "ash_elem": (
        ELEM_BODY,
        ["x0", "x1", "x2", "x3", "prog", "consts", "params"],
        ["out", "flags"],
    ),
    "ash_f64_upload": (F64_UPLOAD_BODY, ["bits_u32", "params"], ["out_f32", "flags"]),
    "ash_f32_clean_flag": (F32_CLEAN_FLAG_BODY, ["x", "params"], ["out_f32", "flags"]),
}

RANK_IC_MAX_N = 8192
RANGE_HIGH = 1e15
RANGE_LOW = 1e-15
NOISE_GAP = 1e-6
SIMD_WIDTH = 32


def source(body, platform):
    """把正文里的占位符换成 ``platform``（"metal" 或 "cuda"）的写法。"""
    for k, v in sorted(_REPLACE[platform].items(), key=lambda kv: -len(kv[0])):
        body = body.replace(k, v)
    body = body.replace("GAP", f"{NOISE_GAP!r}f").replace("STACK", str(ELEM_STACK))
    return body.replace("HIGH", f"{RANGE_HIGH!r}f").replace("LOW", f"{RANGE_LOW!r}f")


def _kernel_id():
    h = hashlib.sha256()
    for name in sorted(BODIES):
        h.update(name.encode())
        h.update(BODIES[name][0].encode())
    h.update(CUDA_HEADER.encode())
    h.update(METAL_HEADER.encode())
    h.update(
        repr(
            (NOISE_GAP, RANGE_HIGH, RANGE_LOW, ELEM_STACK, TS_BLOCK_T, TS_SCAN_BLOCK_T)
        ).encode()
    )
    h.update(repr(sorted(_REPLACE["metal"].items())).encode())
    h.update(repr(sorted(_REPLACE["cuda"].items())).encode())
    return h.hexdigest()[:16]


KERNEL_ID = _kernel_id()
