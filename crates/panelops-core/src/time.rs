//! Row-streaming kernels. Output column blocks are disjoint safe borrows.
use super::{Options, Panel, Sum};
use rayon::prelude::*;

#[derive(Clone, Copy, Debug)]
#[repr(usize)]
pub enum Op {
    Delay = 0,
    Delta = 1,
    Sum = 2,
    Mean = 3,
    Std = 4,
    Min = 5,
    Max = 6,
    Rank = 7,
    Quantile = 8,
    Argmin = 9,
    Argmax = 10,
    Product = 11,
    Corr = 12,
    Cov = 13,
    DecayLinear = 14,
    Ema = 15,
    Skew = 16,
    Kurt = 17,
    Slope = 18,
    Residual = 19,
    RegressionSlope = 20,
    RegressionResidual = 21,
    Var = 22,
    Zscore = 23,
    Rsquare = 24,
    Median = 25,
    Mad = 26,
    Count = 27,
    Sumif = 28,
    Ffill = 29,
    Idxmin = 30,
    Idxmax = 31,
}
impl Op {
    pub fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "delay" => Self::Delay,
            "delta" => Self::Delta,
            "sum" => Self::Sum,
            "mean" => Self::Mean,
            "std" => Self::Std,
            "min" => Self::Min,
            "max" => Self::Max,
            "rank" => Self::Rank,
            "quantile" => Self::Quantile,
            "argmin" => Self::Argmin,
            "argmax" => Self::Argmax,
            "product" => Self::Product,
            "corr" => Self::Corr,
            "cov" => Self::Cov,
            "decay_linear" => Self::DecayLinear,
            "ema" => Self::Ema,
            "skew" => Self::Skew,
            "kurt" => Self::Kurt,
            "slope" => Self::Slope,
            "residual" => Self::Residual,
            "regression_slope" => Self::RegressionSlope,
            "regression_residual" => Self::RegressionResidual,
            "var" => Self::Var,
            "zscore" => Self::Zscore,
            "rsquare" => Self::Rsquare,
            "median" => Self::Median,
            "mad" => Self::Mad,
            "count" => Self::Count,
            "sumif" => Self::Sumif,
            "ffill" => Self::Ffill,
            "idxmin" => Self::Idxmin,
            "idxmax" => Self::Idxmax,
            _ => return None,
        })
    }
}
const DELAY: usize = 0;
const DELTA: usize = 1;
const SUM: usize = 2;
const MEAN: usize = 3;
const STD: usize = 4;
const MIN: usize = 5;
const MAX: usize = 6;
const RANK: usize = 7;
const QUANTILE: usize = 8;
const ARGMIN: usize = 9;
const ARGMAX: usize = 10;
const PRODUCT: usize = 11;
const CORR: usize = 12;
const COV: usize = 13;
const DECAY_LINEAR: usize = 14;
const EMA: usize = 15;
const SKEW: usize = 16;
const KURT: usize = 17;
const SLOPE: usize = 18;
const RESIDUAL: usize = 19;
const REGRESSION_SLOPE: usize = 20;
const REGRESSION_RESIDUAL: usize = 21;
const VAR: usize = 22;
const ZSCORE: usize = 23;
const RSQUARE: usize = 24;
const MEDIAN: usize = 25;
const MAD: usize = 26;
const COUNT: usize = 27;
const SUMIF: usize = 28;
const FFILL: usize = 29;
const IDXMIN: usize = 30;
const IDXMAX: usize = 31;

pub fn run(pan: Panel<'_>, op: Op, p: Options) -> Vec<f64> {
    match op {
        Op::Delay => dispatch::<DELAY>(pan, p),
        Op::Delta => dispatch::<DELTA>(pan, p),
        Op::Sum => dispatch::<SUM>(pan, p),
        Op::Mean => dispatch::<MEAN>(pan, p),
        Op::Std => dispatch::<STD>(pan, p),
        Op::Min => dispatch::<MIN>(pan, p),
        Op::Max => dispatch::<MAX>(pan, p),
        Op::Rank => dispatch::<RANK>(pan, p),
        Op::Quantile => dispatch::<QUANTILE>(pan, p),
        Op::Argmin => dispatch::<ARGMIN>(pan, p),
        Op::Argmax => dispatch::<ARGMAX>(pan, p),
        Op::Product if p.window == 1 => dispatch::<DELAY>(pan, Options { periods: 0, ..p }),
        Op::Product => dispatch::<PRODUCT>(pan, p),
        Op::Corr => dispatch::<CORR>(pan, p),
        Op::Cov => dispatch::<COV>(pan, p),
        Op::DecayLinear => dispatch::<DECAY_LINEAR>(pan, p),
        Op::Ema => dispatch::<EMA>(pan, p),
        Op::Skew => dispatch::<SKEW>(pan, p),
        Op::Kurt => dispatch::<KURT>(pan, p),
        Op::Slope => dispatch::<SLOPE>(pan, p),
        Op::Residual => dispatch::<RESIDUAL>(pan, p),
        Op::RegressionSlope => dispatch::<REGRESSION_SLOPE>(pan, p),
        Op::RegressionResidual => dispatch::<REGRESSION_RESIDUAL>(pan, p),
        Op::Var => dispatch::<VAR>(pan, p),
        Op::Zscore => dispatch::<ZSCORE>(pan, p),
        Op::Rsquare => dispatch::<RSQUARE>(pan, p),
        Op::Median => dispatch::<MEDIAN>(pan, p),
        Op::Mad => dispatch::<MAD>(pan, p),
        Op::Count => dispatch::<COUNT>(pan, p),
        Op::Sumif => dispatch::<SUMIF>(pan, p),
        Op::Ffill => dispatch::<FFILL>(pan, p),
        Op::Idxmin => dispatch::<IDXMIN>(pan, p),
        Op::Idxmax => dispatch::<IDXMAX>(pan, p),
    }
}

enum RowSlice<'a> {
    Contiguous { buf: &'a mut [f64], n: usize },
    Strided(Vec<&'a mut [f64]>),
}

impl<'a> RowSlice<'a> {
    #[inline]
    fn width(&self) -> usize {
        match self {
            Self::Contiguous { n, .. } => *n,
            Self::Strided(rows) => rows[0].len(),
        }
    }

    #[inline]
    fn for_each(self, t_start: usize, mut f: impl FnMut(usize, &mut [f64])) {
        match self {
            Self::Contiguous { buf, n } => {
                for (offset, row) in buf.chunks_exact_mut(n).enumerate() {
                    f(t_start + offset, row);
                }
            }
            Self::Strided(rows) => {
                for (offset, row) in rows.into_iter().enumerate() {
                    f(t_start + offset, row);
                }
            }
        }
    }
}

fn dispatch<const O: usize>(pan: Panel<'_>, p: Options) -> Vec<f64> {
    let mut out = vec![0.; pan.t * pan.n];
    if out.is_empty() {
        return out;
    }
    if O == DELAY || O == DELTA {
        let lag = p.periods.saturating_mul(pan.n);
        if lag >= out.len() {
            out.fill(f64::NAN);
            return out;
        }
        out[..lag].fill(f64::NAN);
        out[lag..]
            .par_chunks_mut(pan.n)
            .enumerate()
            .for_each(|(t, row)| {
                let old = &pan.x[t * pan.n..(t + 1) * pan.n];
                let now = &pan.x[lag + t * pan.n..lag + (t + 1) * pan.n];
                if pan.mask.is_empty() {
                    if O == DELAY {
                        for (dest, &old) in row.iter_mut().zip(old) {
                            *dest = if old.is_finite() { old } else { f64::NAN };
                        }
                    } else {
                        for ((dest, &old), &now) in row.iter_mut().zip(old).zip(now) {
                            *dest = if old.is_finite() && now.is_finite() {
                                now - old
                            } else {
                                f64::NAN
                            };
                        }
                    }
                } else {
                    for (j, v) in row.iter_mut().enumerate() {
                        *v = f64::NAN;
                        let i = t * pan.n + j;
                        if pan.valid(i) && pan.valid(i + lag) && old[j].is_finite() {
                            *v = if O == DELAY {
                                old[j]
                            } else if now[j].is_finite() {
                                now[j] - old[j]
                            } else {
                                f64::NAN
                            };
                        }
                    }
                }
            });
        return out;
    }
    let total_workers = rayon::current_num_threads();
    let workers = total_workers.min(pan.n);
    let width = (pan.n.div_ceil(workers).div_ceil(64) * 64).min(1024);
    // Single-block / tall-skinny panels avoid allocating a T-length Vec<&mut [f64]>,
    // and split along the time axis for operators with bit-exact chunk boundaries.
    if pan.n <= width {
        let dense = pan.mask.is_empty()
            && pan
                .x
                .par_chunks(65_536)
                .all(|chunk| chunk.iter().all(|v| v.is_finite()))
            && (pan.y.is_empty()
                || pan
                    .y
                    .par_chunks(65_536)
                    .all(|chunk| chunk.iter().all(|v| v.is_finite())));
        let time_split = if total_workers > 1 && pan.n < total_workers && pan.t >= 4096 {
            if O == MIN || O == MAX || O == ARGMIN || O == ARGMAX || O == IDXMIN || O == IDXMAX {
                let align = p.window.max(1);
                Some((align, (align * 2).max(2048)))
            } else if O == RANK || O == QUANTILE || O == MEDIAN || O == MAD || O == PRODUCT {
                Some((1, (p.window * 4).max(1024)))
            } else if O == SUM || O == MEAN || O == COUNT || O == SUMIF {
                if p.exact || p.window <= SHORT_SUM_WINDOW {
                    Some((1, (p.window * 4).max(1024)))
                } else {
                    Some((512, (p.window * 4).max(2048)))
                }
            } else if O == DECAY_LINEAR {
                Some((128, (p.window * 4).max(2048)))
            } else if (O == STD || O == VAR || O == ZSCORE)
                && dense
                && p.window >= p.min_periods
                && p.window > p.ddof
            {
                Some((512, (p.window * 4).max(2048)))
            } else if O == CORR
                || O == COV
                || O == SKEW
                || O == KURT
                || O == SLOPE
                || O == RESIDUAL
                || O == RSQUARE
                || O == REGRESSION_SLOPE
                || O == REGRESSION_RESIDUAL
            {
                Some((128, (p.window * 4).max(2048)))
            } else {
                None
            }
        } else {
            None
        };
        if let Some((align, min_chunk)) = time_split {
            let chunk_rows = pan.t.div_ceil(total_workers).max(min_chunk).div_ceil(align) * align;
            if chunk_rows < pan.t {
                out.par_chunks_mut(chunk_rows * pan.n)
                    .enumerate()
                    .for_each(|(c, buf)| {
                        let t_start = c * chunk_rows;
                        let rows = RowSlice::Contiguous { buf, n: pan.n };
                        if dense {
                            block::<O, true>(pan, p, 0, t_start, rows);
                        } else {
                            block::<O, false>(pan, p, 0, t_start, rows);
                        }
                    });
                return out;
            }
        }
        let rows = RowSlice::Contiguous {
            buf: &mut out,
            n: pan.n,
        };
        if dense {
            block::<O, true>(pan, p, 0, 0, rows);
        } else {
            block::<O, false>(pan, p, 0, 0, rows);
        }
        return out;
    }
    // A block owns one slice per output row, never a second output panel.
    // Its width affects scheduling only; each column keeps the same arithmetic.
    let mut blocks: Vec<Vec<&mut [f64]>> = (0..pan.n.div_ceil(width))
        .map(|_| Vec::with_capacity(pan.t))
        .collect();
    for row in out.chunks_mut(pan.n) {
        for (b, slice) in row.chunks_mut(width).enumerate() {
            blocks[b].push(slice);
        }
    }
    blocks.into_par_iter().enumerate().for_each(|(b, rows)| {
        let first = b * width;
        // The fast path changes validity branches only, never arithmetic order.
        let dense = pan.mask.is_empty()
            && (0..pan.t).all(|t| {
                pan.x[t * pan.n + first..t * pan.n + first + rows[0].len()]
                    .iter()
                    .all(|v| v.is_finite())
                    && (pan.y.is_empty()
                        || pan.y[t * pan.n + first..t * pan.n + first + rows[0].len()]
                            .iter()
                            .all(|v| v.is_finite()))
            });
        let rows = RowSlice::Strided(rows);
        if dense {
            block::<O, true>(pan, p, first, 0, rows);
        } else {
            block::<O, false>(pan, p, first, 0, rows);
        }
    });
    out
}

#[inline(always)]
fn values<const O: usize, const D: bool>(pan: Panel<'_>, t: usize, j: usize) -> (f64, f64, bool) {
    let i = t * pan.n + j;
    let x = pan.x[i];
    let paired =
        O == CORR || O == COV || O == REGRESSION_SLOPE || O == REGRESSION_RESIDUAL || O == SUMIF;
    let y = if paired {
        pan.y[i]
    } else if O == SLOPE || O == RESIDUAL || O == RSQUARE {
        t as f64
    } else {
        0.
    };
    (
        x,
        y,
        D || (pan.valid(i) && x.is_finite() && (!paired || y.is_finite())),
    )
}

fn block<const O: usize, const D: bool>(
    pan: Panel<'_>,
    p: Options,
    first: usize,
    t_start: usize,
    rows: RowSlice<'_>,
) {
    if O == SUM || O == MEAN || O == COUNT || O == SUMIF {
        sum_rows::<O, D>(pan, p, first, t_start, rows);
        return;
    }
    if O == STD || O == VAR || O == ZSCORE {
        std_rows::<O, D>(pan, p, first, t_start, rows);
        return;
    }
    if O == DECAY_LINEAR {
        sums::<O, D>(pan, p, first, t_start, rows);
        return;
    }
    if O == EMA || O == FFILL {
        let n = rows.width();
        let mut state = vec![f64::NAN; n];
        let mut counts = vec![0usize; n];
        let mut last = vec![0; n];
        rows.for_each(t_start, |t, row| {
            for (k, dest) in row.iter_mut().enumerate() {
                *dest = f64::NAN;
                let (x, _, ok) = values::<O, D>(pan, t, first + k);
                // Missing values are selected around, not branched on.
                let next = if O == FFILL || counts[k] == 0 {
                    x
                } else {
                    p.alpha * x + (1. - p.alpha) * state[k]
                };
                state[k] = choose(next, state[k], ok);
                counts[k] += usize::from(ok);
                last[k] = choose_index(t, last[k], ok);
                *dest = or_nan(
                    state[k],
                    (D || pan.valid(t * pan.n + first + k))
                        & (counts[k] >= if O == EMA { p.min_periods } else { 1 })
                        & (O != FFILL || p.periods == 0 || t - last[k] <= p.periods),
                );
            }
        });
        return;
    }
    if O == MIN || O == MAX || O == ARGMIN || O == ARGMAX || O == IDXMIN || O == IDXMAX {
        extrema::<O, D>(pan, p, first, t_start, rows);
        return;
    }
    if O == RANK || O == QUANTILE || O == MEDIAN || O == MAD || O == PRODUCT {
        ordered::<O, D>(pan, p, first, t_start, rows);
        return;
    }
    moments::<O, D>(pan, p, first, t_start, rows);
}

fn sums<const O: usize, const D: bool>(
    pan: Panel<'_>,
    p: Options,
    first: usize,
    t_start: usize,
    rows: RowSlice<'_>,
) {
    let n = rows.width();
    let mut total = vec![Sum::default(); n];
    let mut weighted = vec![Sum::default(); n];
    let mut count = vec![0usize; n];
    let mut denom = vec![0.; n];
    let mut peak = vec![0f64; n];
    let mut weighted_error = vec![0f64; n];
    rows.for_each(t_start, |t, row| {
        let start = (t + 1).saturating_sub(p.window);
        for (k, dest) in row.iter_mut().enumerate() {
            *dest = f64::NAN;
            let j = first + k;
            if O == DECAY_LINEAR {
                weighted[k].add(-total[k].main);
                weighted[k].add(-total[k].correction);
                denom[k] -= count[k] as f64;
            }
            if t >= p.window {
                let (x, y, ok) = values::<O, D>(pan, t - p.window, j);
                if ok {
                    count[k] -= 1;
                    total[k].add(-if O == COUNT {
                        f64::from(x != 0.)
                    } else if O == SUMIF && y == 0. {
                        0.
                    } else {
                        x
                    });
                }
            }
            let (x, y, ok) = values::<O, D>(pan, t, j);
            if ok {
                count[k] += 1;
                let v = if O == COUNT {
                    f64::from(x != 0.)
                } else if O == SUMIF && y == 0. {
                    0.
                } else {
                    x
                };
                total[k].add(v);
                if O == DECAY_LINEAR {
                    weighted[k].add(x * p.window as f64);
                    weighted_error[k] += 8. * f64::EPSILON * (x * p.window as f64).abs();
                    denom[k] += p.window as f64;
                }
            }
            peak[k] = peak[k].max(total[k].main.abs());
            // Double-compensation can retain errors after a large observation exits.
            weighted_error[k] += 8. * f64::EPSILON.powi(2) * peak[k] * p.window as f64;
            let event = peak[k] * f64::EPSILON * 8. > total[k].value().abs() + 1e-300
                || (O == DECAY_LINEAR
                    && weighted_error[k] > 1e-11 * (weighted[k].value().abs() + denom[k]));
            if t % 128 == 0
                || event
                || !total[k].value().is_finite()
                || (O == DECAY_LINEAR && !weighted[k].value().is_finite())
            {
                total[k] = Sum::default();
                weighted[k] = Sum::default();
                count[k] = 0;
                denom[k] = 0.;
                peak[k] = 0.;
                weighted_error[k] = 0.;
                let mut magnitude = 0f64;
                let mut weighted_magnitude = 0f64;
                for r in start..=t {
                    let (x, y, ok) = values::<O, D>(pan, r, j);
                    if ok {
                        count[k] += 1;
                        let v = if O == COUNT {
                            f64::from(x != 0.)
                        } else if O == SUMIF && y == 0. {
                            0.
                        } else {
                            x
                        };
                        total[k].add(v);
                        magnitude = magnitude.max(v.abs());
                        if O == DECAY_LINEAR {
                            let w = (p.window - (t - r)) as f64;
                            weighted[k].add(x * w);
                            weighted_magnitude = weighted_magnitude.max((x * w).abs());
                            denom[k] += w;
                        }
                    }
                }
                if 8. * f64::EPSILON * magnitude > 1e-11 * (total[k].value().abs() + 1.) {
                    total[k] = Sum {
                        main: accurate_sum((start..=t).filter_map(|r| {
                            let (x, _, ok) = values::<O, D>(pan, r, j);
                            ok.then_some(x)
                        })),
                        correction: 0.,
                    };
                }
                if 8. * f64::EPSILON * weighted_magnitude
                    > 1e-11 * (weighted[k].value().abs() + denom[k])
                {
                    weighted[k] = Sum {
                        main: accurate_sum((start..=t).filter_map(|r| {
                            let (x, _, ok) = values::<O, D>(pan, r, j);
                            ok.then_some(x * (p.window - (t - r)) as f64)
                        })),
                        correction: 0.,
                    };
                }
                peak[k] = total[k].main.abs().max(magnitude);
            }
            if count[k] >= p.min_periods && (D || pan.valid(t * pan.n + j)) {
                *dest = if O == MEAN {
                    total[k].value() / count[k] as f64
                } else if O == DECAY_LINEAR {
                    weighted[k].value() / denom[k]
                } else {
                    total[k].value()
                };
            }
        }
    });
}

#[derive(Clone)]
struct Moments<const M: usize> {
    sums: [Sum; M],
    error: [f64; M],
    ox: f64,
    oy: f64,
    count: usize,
    last_x: f64,
    last_y: f64,
    run_x: usize,
    run_y: usize,
}
impl<const M: usize> Default for Moments<M> {
    fn default() -> Self {
        Self {
            sums: [Sum::default(); M],
            error: [0.; M],
            ox: 0.,
            oy: 0.,
            count: 0,
            last_x: f64::NAN,
            last_y: f64::NAN,
            run_x: 0,
            run_y: 0,
        }
    }
}
impl<const M: usize> Moments<M> {
    #[inline(always)]
    fn update<const O: usize>(&mut self, x: f64, y: f64, positive: bool) {
        if positive {
            if self.count == 0 {
                self.ox = x;
                self.oy = y;
                self.sums = [Sum::default(); M];
                self.error = [0.; M];
            }
            self.count += 1;
            self.run_x = if x == self.last_x { self.run_x + 1 } else { 1 };
            self.last_x = x;
            self.run_y = if y == self.last_y { self.run_y + 1 } else { 1 };
            self.last_y = y;
        } else {
            self.count -= 1;
        }
        let dx = x - self.ox;
        let dy = y - self.oy;
        let sign = if positive { 1. } else { -1. };
        let z = if M == 2 {
            [dx, dx * dx, 0., 0., 0.]
        } else if O == SKEW || O == KURT {
            [dx, dx * dx, dx * dx * dx, (dx * dx) * (dx * dx), 0.]
        } else {
            [dx, dy, dx * dx, dy * dy, dx * dy]
        };
        for (i, &z) in z.iter().take(M).enumerate() {
            self.sums[i].add(sign * z);
            self.error[i] += 8. * f64::EPSILON * z.abs();
        }
    }
    fn constant_x(&self) -> bool {
        self.count > 0 && self.run_x >= self.count
    }
    fn constant_y(&self) -> bool {
        self.count > 0 && self.run_y >= self.count
    }
}

fn rebuild<const O: usize, const D: bool, const M: usize>(
    s: &mut Moments<M>,
    pan: Panel<'_>,
    p: Options,
    t: usize,
    j: usize,
) {
    *s = Moments::default();
    for r in (t + 1).saturating_sub(p.window)..=t {
        let (x, y, ok) = values::<O, D>(pan, r, j);
        if ok {
            s.update::<O>(x, y, true);
        }
    }
}

fn moments<const O: usize, const D: bool>(
    pan: Panel<'_>,
    p: Options,
    first: usize,
    t_start: usize,
    rows: RowSlice<'_>,
) {
    if O == STD || O == VAR || O == ZSCORE {
        moment_block::<O, D, 2>(pan, p, first, t_start, rows);
    } else if O == SKEW || O == KURT {
        moment_block::<O, D, 4>(pan, p, first, t_start, rows);
    } else {
        moment_block::<O, D, 5>(pan, p, first, t_start, rows);
    }
}
fn moment_block<const O: usize, const D: bool, const M: usize>(
    pan: Panel<'_>,
    p: Options,
    first: usize,
    t_start: usize,
    rows: RowSlice<'_>,
) {
    let n = rows.width();
    let mut states = vec![Moments::<M>::default(); n];
    if t_start > 0 {
        // Chunk boundaries align to 128 so non-constant windows rebuild from scratch at t_start.
        // If a column's window at t_start is constant, find the most recent non-constant 128-row
        // boundary (or 0) so the incremental state after leaving the constant run matches bit-for-bit.
        for (k, s) in states.iter_mut().enumerate() {
            let j = first + k;
            let mut sync = t_start;
            loop {
                rebuild::<O, D, M>(s, pan, p, sync, j);
                let constant = if M == 5 {
                    s.constant_y() || s.constant_x()
                } else {
                    s.constant_x()
                };
                if !constant || s.count < p.min_periods || sync == 0 {
                    break;
                }
                sync = sync.saturating_sub(128);
            }
            if sync == t_start {
                // Non-constant at t_start: `t_start % 128 == 0` will rebuild `s` on the first
                // iteration; only `count`/runs up to `t_start - 1` need not trigger a false constant.
                *s = Moments::default();
                let warm_start = (t_start + 1).saturating_sub(p.window);
                for r in warm_start..t_start {
                    let (x, y, ok) = values::<O, D>(pan, r, j);
                    if ok {
                        s.count += 1;
                        (s.run_x, s.last_x) = advance_run(s.run_x, s.last_x, x, true);
                        if M == 5 {
                            (s.run_y, s.last_y) = advance_run(s.run_y, s.last_y, y, true);
                        }
                    }
                }
            } else {
                // Reconstruct exact state from `sync` up to `t_start - 1`.
                if sync == 0 {
                    *s = Moments::default();
                }
                let start_r = if sync == 0 { 0 } else { sync + 1 };
                for r in start_r..t_start {
                    if r >= p.window {
                        let (x, y, ok) = values::<O, D>(pan, r - p.window, j);
                        if ok {
                            s.update::<O>(x, y, false);
                        }
                    }
                    let (x, y, ok) = values::<O, D>(pan, r, j);
                    if ok {
                        s.update::<O>(x, y, true);
                    }
                    let constant = if M == 5 {
                        s.constant_y() || s.constant_x()
                    } else {
                        s.constant_x()
                    };
                    if constant && s.count >= p.min_periods {
                        continue;
                    }
                    let (_, risk) = moment_result::<O, M>(s, p, x, y, ok);
                    if r % 128 == 0 || risk {
                        rebuild::<O, D, M>(s, pan, p, r, j);
                    }
                }
            }
        }
    }
    rows.for_each(t_start, |t, row| {
        for (k, dest) in row.iter_mut().enumerate() {
            *dest = f64::NAN;
            let j = first + k;
            let s = &mut states[k];
            if t >= p.window {
                let (x, y, ok) = values::<O, D>(pan, t - p.window, j);
                if ok {
                    s.update::<O>(x, y, false);
                }
            }
            let (x, y, ok) = values::<O, D>(pan, t, j);
            if ok {
                s.update::<O>(x, y, true);
            }
            // The run counter proves exact constancy without rescanning a window.
            let constant = if M == 5 {
                s.constant_y() || s.constant_x()
            } else {
                s.constant_x()
            };
            if constant && s.count >= p.min_periods {
                let z = constant_result::<O, M>(s, p, ok);
                if D || pan.valid(t * pan.n + j) {
                    *dest = z;
                }
                continue;
            }
            let (mut z, risk) = moment_result::<O, M>(s, p, x, y, ok);
            if t % 128 == 0 || risk {
                rebuild::<O, D, M>(s, pan, p, t, j);
                let (rebuilt, remaining_risk) = moment_result::<O, M>(s, p, x, y, ok);
                z = rebuilt;
                if s.constant_x() || (M == 5 && s.constant_y()) {
                    z = constant_result::<O, M>(s, p, ok);
                } else if (remaining_risk || !z.is_finite()) && s.count >= p.min_periods {
                    z = direct::<O, D>(pan, p, t, j);
                }
            }
            if D || pan.valid(t * pan.n + j) {
                *dest = z;
            }
        }
    });
}
fn constant_result<const O: usize, const M: usize>(s: &Moments<M>, p: Options, today: bool) -> f64 {
    if s.count < p.min_periods {
        return f64::NAN;
    }
    if O == STD || O == VAR || O == COV {
        return if s.count > p.ddof { 0. } else { f64::NAN };
    }
    if M == 5 && !s.constant_y() && s.count >= 2 && O != CORR && O != RSQUARE {
        return if (O == RESIDUAL || O == REGRESSION_RESIDUAL) && !today {
            f64::NAN
        } else {
            0.
        };
    }
    f64::NAN
}
fn moment_result<const O: usize, const M: usize>(
    s: &Moments<M>,
    p: Options,
    x: f64,
    y: f64,
    today: bool,
) -> (f64, bool) {
    if s.count < p.min_periods || s.count == 0 {
        return (f64::NAN, false);
    }
    if s.count == 2 && !s.constant_y() && (O == RESIDUAL || O == REGRESSION_RESIDUAL) {
        return (if today { 0. } else { f64::NAN }, false);
    }
    let c = s.count as f64;
    let a = s.sums.map(Sum::value);
    let vx = if M == 5 {
        a[2] - a[0] * a[0] / c
    } else {
        a[1] - a[0] * a[0] / c
    };
    let ex = if M == 5 { s.error[2] } else { s.error[1] }
        + 2. * (a[0] / c).abs() * s.error[0]
        + 8. * f64::EPSILON * a[0] * a[0] / c;
    let mut risk = !vx.is_finite() || vx <= 0. || ex > 1e-11 * vx.abs();
    let z = if M == 2 {
        let variance = if s.count > p.ddof {
            vx / (s.count - p.ddof) as f64
        } else {
            f64::NAN
        };
        if O == VAR {
            variance
        } else if O == ZSCORE {
            if today {
                (x - s.ox - a[0] / c) / variance.sqrt()
            } else {
                f64::NAN
            }
        } else {
            variance.sqrt()
        }
    } else if M == 4 {
        let m = a[0] / c;
        let v = vx / c;
        let m3 = a[2] / c - 3. * m * a[1] / c + 2. * m * m * m;
        let m4 = a[3] / c - 4. * m * a[2] / c + 6. * m * m * a[1] / c - 3. * m * m * m * m;
        let denominator = if O == SKEW { v * v.sqrt() } else { v * v };
        let magnitude = if O == SKEW {
            a[2].abs() / c + 3. * (m * a[1]).abs() / c + 2. * m.abs().powi(3)
        } else {
            a[3].abs() / c
                + 4. * (m * a[2]).abs() / c
                + 6. * m * m * a[1].abs() / c
                + 3. * m.powi(4)
        };
        let err = if O == SKEW {
            s.error[2] + 3. * m.abs() * s.error[1] + (3. * a[1].abs() / c + 6. * m * m) * s.error[0]
        } else {
            s.error[3]
                + 4. * m.abs() * s.error[2]
                + 6. * m * m * s.error[1]
                + (4. * a[2].abs() / c + 12. * m.abs() * a[1].abs() / c + 12. * m.abs().powi(3))
                    * s.error[0]
        };
        risk |= err / c + 32. * f64::EPSILON * magnitude > 1e-11 * denominator.abs();
        if s.count < if O == SKEW { 3 } else { 4 } {
            f64::NAN
        } else if O == SKEW {
            m3 / denominator
        } else {
            m4 / denominator - 3.
        }
    } else {
        let vy = a[3] - a[1] * a[1] / c;
        let cross = a[4] - a[0] * a[1] / c;
        let ey =
            s.error[3] + 2. * (a[1] / c).abs() * s.error[1] + 8. * f64::EPSILON * a[1] * a[1] / c;
        let ec = s.error[4]
            + (a[1] * s.error[0]).abs() / c
            + (a[0] * s.error[1]).abs() / c
            + 8. * f64::EPSILON * (a[0] * a[1] / c).abs();
        risk |=
            !vy.is_finite() || vy <= 0. || ey > 1e-11 * vy.abs() || ec > 1e-11 * (cross.abs() + 1.);
        if O == COV {
            if s.count > p.ddof {
                cross / (s.count - p.ddof) as f64
            } else {
                f64::NAN
            }
        } else if s.count < 2 || vy <= 0. {
            f64::NAN
        } else if O == CORR || O == RSQUARE {
            let r = cross / vx.sqrt() / vy.sqrt();
            if O == RSQUARE { r * r } else { r }
        } else {
            let slope = cross / vy;
            if O == RESIDUAL || O == REGRESSION_RESIDUAL {
                if today {
                    x - s.ox - a[0] / c - slope * (y - s.oy - a[1] / c)
                } else {
                    f64::NAN
                }
            } else {
                slope
            }
        }
    };
    if O == RESIDUAL || O == REGRESSION_RESIDUAL {
        let magnitude = (x - s.ox).abs() + (a[0] / c).abs() + z.abs();
        risk |= 16. * f64::EPSILON * magnitude > 1e-11 * (z.abs() + 1.);
    }
    (z, risk)
}

// Allocation-free shifted two-pass fallback for extreme centered powers.
fn direct<const O: usize, const D: bool>(pan: Panel<'_>, p: Options, t: usize, j: usize) -> f64 {
    let start = (t + 1).saturating_sub(p.window);
    let mut s = Moments::<5>::default();
    for r in start..=t {
        let (x, y, ok) = values::<O, D>(pan, r, j);
        if ok {
            s.update::<COV>(x, y, true);
        }
    }
    if s.count < p.min_periods {
        return f64::NAN;
    }
    let mx = s.sums[0].value() / s.count as f64;
    let my = s.sums[1].value() / s.count as f64;
    let mut powers = [Sum::default(); 5];
    for r in start..=t {
        let (x, y, ok) = values::<O, D>(pan, r, j);
        if ok {
            let dx = (x - s.ox) - mx;
            let dy = (y - s.oy) - my;
            for (sum, v) in
                powers
                    .iter_mut()
                    .zip([dx * dx, dy * dy, dx * dy, dx.powi(3), dx.powi(4)])
            {
                sum.add(v);
            }
        }
    }
    let [vx, vy, cross, m3, m4] = powers.map(Sum::value);
    let c = s.count as f64;
    let (x, y, today) = values::<O, D>(pan, t, j);
    if O == SKEW {
        if s.count >= 3 && vx > 0. {
            (m3 / c) / (vx / c).powf(1.5)
        } else {
            f64::NAN
        }
    } else if O == KURT {
        if s.count >= 4 && vx > 0. {
            (m4 / c) / (vx / c).powi(2) - 3.
        } else {
            f64::NAN
        }
    } else if O == STD || O == VAR || O == ZSCORE {
        let v = if s.count > p.ddof {
            vx / (s.count - p.ddof) as f64
        } else {
            f64::NAN
        };
        if O == VAR {
            v
        } else if O == STD {
            v.sqrt()
        } else if today && v > 0. {
            ((x - s.ox) - mx) / v.sqrt()
        } else {
            f64::NAN
        }
    } else if O == COV {
        if s.count > p.ddof {
            cross / (s.count - p.ddof) as f64
        } else {
            f64::NAN
        }
    } else if O == CORR || O == RSQUARE {
        if vx > 0. && vy > 0. {
            let r = cross / vx.sqrt() / vy.sqrt();
            if O == RSQUARE { r * r } else { r }
        } else {
            f64::NAN
        }
    } else if vy > 0. {
        let slope = cross / vy;
        if O == RESIDUAL || O == REGRESSION_RESIDUAL {
            if today {
                (x - s.ox) - mx - slope * ((y - s.oy) - my)
            } else {
                f64::NAN
            }
        } else {
            slope
        }
    } else {
        f64::NAN
    }
}

fn extrema<const O: usize, const D: bool>(
    pan: Panel<'_>,
    p: Options,
    first: usize,
    t_start: usize,
    rows: RowSlice<'_>,
) {
    let n = rows.width();
    let w = p.window.min(pan.t);
    // A suffix for the preceding block plus the current prefix is the window.
    // Only W rows of state are stored; there is no T-by-N intermediate.
    let mut suffix = vec![0.; w * n];
    let mut indices = vec![usize::MAX; w * n];
    let mut counts = vec![0usize; w * n];
    let mut prefix = vec![0.; n];
    let mut prefix_ids = vec![usize::MAX; n];
    let mut prefix_counts = vec![0usize; n];
    let maximum = O == MAX || O == ARGMAX || O == IDXMAX;
    // Tie rule for positions: by default the newest tied extremum wins; with
    // `earliest` the oldest wins. Values (min/max) are the same either way.
    let earliest = p.earliest;
    rows.for_each(t_start, |t, row| {
        let offset = t % p.window;
        if offset == 0 {
            prefix_ids.fill(usize::MAX);
            prefix_counts.fill(0);
            if t >= p.window {
                for r in (0..w).rev() {
                    for k in 0..n {
                        let (x, _, ok) = values::<O, D>(pan, t - p.window + r, first + k);
                        let i = r * n + k;
                        if r + 1 < w {
                            suffix[i] = suffix[i + n];
                            indices[i] = indices[i + n];
                            counts[i] = counts[i + n];
                        } else {
                            indices[i] = usize::MAX;
                            counts[i] = 0;
                        }
                        counts[i] += usize::from(ok);
                        // Rows arrive newest first: a tie keeps the newer position,
                        // unless ties go to the earliest row.
                        let better = ok
                            & ((indices[i] == usize::MAX)
                                | if maximum {
                                    x > suffix[i]
                                } else {
                                    x < suffix[i]
                                }
                                | (earliest & (x == suffix[i])));
                        suffix[i] = choose(x, suffix[i], better);
                        indices[i] = choose_index(t - p.window + r, indices[i], better);
                    }
                }
            }
        }
        for (k, dest) in row.iter_mut().enumerate() {
            *dest = f64::NAN;
            let (x, _, ok) = values::<O, D>(pan, t, first + k);
            // Missing values and comparisons are data dependent: select, do not branch.
            prefix_counts[k] += usize::from(ok);
            // Rows arrive oldest first: a tie moves to the newer position by default.
            let better = ok
                & ((prefix_ids[k] == usize::MAX)
                    | if maximum {
                        x > prefix[k]
                    } else {
                        x < prefix[k]
                    }
                    | (!earliest & (x == prefix[k])));
            prefix[k] = choose(x, prefix[k], better);
            prefix_ids[k] = choose_index(t, prefix_ids[k], better);
            let (mut count, mut best, mut index) = (prefix_counts[k], prefix[k], prefix_ids[k]);
            if t >= p.window && offset + 1 < p.window {
                let i = (offset + 1) * n + k;
                count += counts[i];
                // The suffix holds older rows than the prefix.
                let better = (indices[i] != usize::MAX)
                    & ((index == usize::MAX)
                        | if maximum {
                            suffix[i] > best
                        } else {
                            suffix[i] < best
                        }
                        | (earliest & (suffix[i] == best)));
                best = choose(suffix[i], best, better);
                index = choose_index(indices[i], index, better);
            }
            let found = count >= p.min_periods;
            *dest = or_nan(
                if O == ARGMIN || O == ARGMAX {
                    t.wrapping_sub(index) as f64
                } else if O == IDXMIN || O == IDXMAX {
                    p.window.wrapping_sub(t.wrapping_sub(index)) as f64
                } else {
                    best
                },
                found & (D || pan.valid(t * pan.n + first + k)),
            );
        }
    });
}

#[derive(Clone, Copy)]
struct Node {
    value: f64,
    key: i64,
    row: usize,
    priority: u64,
    left: usize,
    right: usize,
    size: usize,
}
const NONE: usize = usize::MAX;
#[derive(Clone)]
struct OrderTree {
    nodes: Vec<Node>,
    root: usize,
}
impl OrderTree {
    fn new(window: usize) -> Self {
        Self {
            nodes: vec![
                Node {
                    value: 0.,
                    key: 0,
                    row: 0,
                    priority: 0,
                    left: NONE,
                    right: NONE,
                    size: 0
                };
                window
            ],
            root: NONE,
        }
    }
    fn size(&self, r: usize) -> usize {
        if r == NONE { 0 } else { self.nodes[r].size }
    }
    fn update(&mut self, r: usize) {
        self.nodes[r].size = 1 + self.size(self.nodes[r].left) + self.size(self.nodes[r].right);
    }
    fn less(&self, a: usize, b: usize) -> bool {
        let x = self.nodes[a];
        let y = self.nodes[b];
        x.key < y.key || (x.key == y.key && x.row < y.row)
    }
    fn merge(&mut self, a: usize, b: usize) -> usize {
        if a == NONE {
            return b;
        }
        if b == NONE {
            return a;
        }
        if self.nodes[a].priority > self.nodes[b].priority {
            let r = self.merge(self.nodes[a].right, b);
            self.nodes[a].right = r;
            self.update(a);
            a
        } else {
            let l = self.merge(a, self.nodes[b].left);
            self.nodes[b].left = l;
            self.update(b);
            b
        }
    }
    fn remove(&mut self, r: usize, old: usize) -> usize {
        if r == old {
            return self.merge(self.nodes[r].left, self.nodes[r].right);
        }
        if self.less(old, r) {
            let l = self.remove(self.nodes[r].left, old);
            self.nodes[r].left = l;
        } else {
            let right = self.remove(self.nodes[r].right, old);
            self.nodes[r].right = right;
        }
        self.update(r);
        r
    }
    fn insert(&mut self, r: usize, new: usize) -> usize {
        if r == NONE {
            return new;
        }
        if self.less(new, r) {
            let l = self.insert(self.nodes[r].left, new);
            self.nodes[r].left = l;
            if self.nodes[l].priority > self.nodes[r].priority {
                self.nodes[r].left = self.nodes[l].right;
                self.nodes[l].right = r;
                self.update(r);
                self.update(l);
                return l;
            }
        } else {
            let right = self.insert(self.nodes[r].right, new);
            self.nodes[r].right = right;
            if self.nodes[right].priority > self.nodes[r].priority {
                self.nodes[r].right = self.nodes[right].left;
                self.nodes[right].left = r;
                self.update(r);
                self.update(right);
                return right;
            }
        }
        self.update(r);
        r
    }
    fn advance(&mut self, t: usize, value: f64) {
        let i = t % self.nodes.len();
        if t >= self.nodes.len() && self.nodes[i].size != 0 {
            self.root = self.remove(self.root, i);
        }
        self.nodes[i].size = 0;
        if value.is_finite() {
            // Deterministic SplitMix priorities keep tree shape thread-independent.
            let mut z = (t as u64).wrapping_add(0x9e3779b97f4a7c15);
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            self.nodes[i] = Node {
                value,
                key: total_key(value),
                row: t,
                priority: z ^ (z >> 31),
                left: NONE,
                right: NONE,
                size: 1,
            };
            self.root = self.insert(self.root, i);
        }
    }
    fn at(&self, mut k: usize) -> f64 {
        let mut r = self.root;
        loop {
            let n = self.size(self.nodes[r].left);
            if k == n {
                return self.nodes[r].value;
            }
            if k < n {
                r = self.nodes[r].left;
            } else {
                k -= n + 1;
                r = self.nodes[r].right;
            }
        }
    }
    fn count_lt(&self, value: f64) -> usize {
        let mut r = self.root;
        let mut count = 0;
        while r != NONE {
            let node = &self.nodes[r];
            if node.value < value {
                count += self.size(node.left) + 1;
                r = node.right;
            } else {
                r = node.left;
            }
        }
        count
    }
    fn count_le(&self, value: f64) -> usize {
        let mut r = self.root;
        let mut count = 0;
        while r != NONE {
            let node = &self.nodes[r];
            if node.value <= value {
                count += self.size(node.left) + 1;
                r = node.right;
            } else {
                r = node.left;
            }
        }
        count
    }
    fn quantile(&self, q: f64) -> f64 {
        let at = q * (self.size(self.root) - 1) as f64;
        let lo = at.floor() as usize;
        let hi = at.ceil() as usize;
        let a = self.at(lo);
        a + (self.at(hi) - a) * (at - lo as f64)
    }
    /// Exact MAD over the tree's sorted values in O(log^2 W) via binary search
    /// on the two monotone deviation runs below and above the median.
    fn mad(&self) -> f64 {
        let m = self.size(self.root);
        let pos = 0.5 * (m - 1) as f64;
        let lo = pos.floor() as usize;
        let hi = pos.ceil() as usize;
        let a_med = self.at(lo);
        let median = if lo == hi {
            a_med
        } else {
            a_med + (self.at(hi) - a_med) * (pos - lo as f64)
        };
        let split = self.count_le(median);
        let na = split;
        let nb = m - split;
        let k = lo + 1;
        let mut lo_i = k.saturating_sub(nb);
        let mut hi_i = k.min(na);
        while lo_i < hi_i {
            let i = lo_i + (hi_i - lo_i) / 2;
            let j = k - i;
            let da = (self.at(split - 1 - i) - median).abs();
            let db = (self.at(split + j - 1) - median).abs();
            if da < db {
                lo_i = i + 1;
            } else {
                hi_i = i;
            }
        }
        let i = lo_i;
        let j = k - i;
        let a = match (i > 0, j > 0) {
            (true, true) => (self.at(split - i) - median)
                .abs()
                .max((self.at(split + j - 1) - median).abs()),
            (true, false) => (self.at(split - i) - median).abs(),
            (false, true) => (self.at(split + j - 1) - median).abs(),
            (false, false) => unreachable!(),
        };
        if lo == hi {
            a
        } else {
            let b = match (i < na, j < nb) {
                (true, true) => (self.at(split - 1 - i) - median)
                    .abs()
                    .min((self.at(split + j) - median).abs()),
                (true, false) => (self.at(split - 1 - i) - median).abs(),
                (false, true) => (self.at(split + j) - median).abs(),
                (false, false) => unreachable!(),
            };
            a + (b - a) * (pos - lo as f64)
        }
    }
}

#[inline]
fn find_sorted_pos(slice: &[f64], key: i64) -> usize {
    if slice.len() <= 64 {
        slice
            .iter()
            .map(|&v| usize::from(total_key(v) < key))
            .sum::<usize>()
    } else {
        slice.partition_point(|&v| total_key(v) < key)
    }
}

/// Update a contiguous `total_key`-sorted window in place with a single minimal shift.
#[inline]
fn update_sorted(window: &mut [f64], mut len: usize, old: f64, value: f64, ok: bool) {
    match (old.is_finite(), ok) {
        (true, true) => {
            let old_key = total_key(old);
            let new_key = total_key(value);
            if old_key == new_key {
                return;
            }
            let at = find_sorted_pos(&window[..len], old_key);
            debug_assert_eq!(window[at].to_bits(), old.to_bits());
            if new_key > old_key {
                let to = at + 1 + find_sorted_pos(&window[at + 1..len], new_key);
                window.copy_within(at + 1..to, at);
                window[to - 1] = value;
            } else {
                let to = find_sorted_pos(&window[..at], new_key);
                window.copy_within(to..at, to + 1);
                window[to] = value;
            }
        }
        (true, false) => {
            let at = find_sorted_pos(&window[..len], total_key(old));
            debug_assert_eq!(window[at].to_bits(), old.to_bits());
            window.copy_within(at + 1..len, at);
        }
        (false, true) => {
            let to = find_sorted_pos(&window[..len], total_key(value));
            window.copy_within(to..len, to + 1);
            window[to] = value;
            len += 1;
            let _ = len;
        }
        (false, false) => {}
    }
}

fn ordered<const O: usize, const D: bool>(
    pan: Panel<'_>,
    p: Options,
    first: usize,
    t_start: usize,
    rows: RowSlice<'_>,
) {
    let n = rows.width();
    let capacity = p.window.min(pan.t);
    // Keep cache-friendly contiguous ring/sorted buffers until O(W) shift/scan exceeds Treap cost.
    // On wide panels (many columns), Treap nodes (56 B/node) blow L2 cache at W=252, while
    // SIMD linear scan (RANK) and single-shift sorted array (MAD/MEDIAN/QUANTILE) fit in L1/L2.
    let tree = match O {
        QUANTILE | MEDIAN | MAD => p.window > 1024,
        RANK => p.window > 4096,
        _ => false,
    };
    let mut trees = if tree {
        vec![OrderTree::new(capacity); n]
    } else {
        Vec::new()
    };
    let mut ring = if tree {
        Vec::new()
    } else {
        vec![f64::NAN; capacity * n]
    };
    let mut counts = vec![0usize; n];
    // Contiguous `total_key`-sorted window per column for MAD, MEDIAN, and QUANTILE.
    let use_sorted = !tree && (O == MAD || O == QUANTILE || O == MEDIAN);
    let mut sorted_buf = if use_sorted {
        vec![0f64; capacity * n]
    } else {
        Vec::new()
    };
    if t_start > 0 {
        let warm_start = t_start.saturating_sub(capacity.saturating_sub(1));
        for t in warm_start..t_start {
            for k in 0..n {
                let j = first + k;
                let (x, _, ok) = values::<O, D>(pan, t, j);
                let value = if ok { x } else { f64::NAN };
                if tree {
                    trees[k].advance(t, value);
                    continue;
                }
                let values = &mut ring[k * capacity..(k + 1) * capacity];
                let slot = t % capacity;
                let old = values[slot];
                values[slot] = value;
                let prev_len = counts[k];
                counts[k] += usize::from(ok);
                counts[k] -= usize::from(old.is_finite());
                if use_sorted {
                    let window = &mut sorted_buf[k * capacity..(k + 1) * capacity];
                    update_sorted(window, prev_len, old, value, ok);
                }
            }
        }
    }
    rows.for_each(t_start, |t, row| {
        for (k, dest) in row.iter_mut().enumerate() {
            *dest = f64::NAN;
            let j = first + k;
            let (x, _, ok) = values::<O, D>(pan, t, j);
            let value = if ok { x } else { f64::NAN };
            if tree {
                let tr = &mut trees[k];
                tr.advance(t, value);
                let cnt = tr.size(tr.root);
                if cnt >= p.min_periods && (D || pan.valid(t * pan.n + j)) {
                    *dest = if O == RANK {
                        if !ok {
                            continue;
                        }
                        let less = tr.count_lt(x);
                        let equal = tr.count_le(x) - less;
                        let rank = less as f64 + (equal + 1) as f64 / 2.;
                        if p.normalize {
                            if cnt == 1 {
                                0.5
                            } else {
                                (rank - 1.) / (cnt - 1) as f64
                            }
                        } else {
                            rank
                        }
                    } else if O == MAD {
                        tr.mad()
                    } else {
                        tr.quantile(if O == MEDIAN { 0.5 } else { p.q })
                    };
                }
                continue;
            }
            let values = &mut ring[k * capacity..(k + 1) * capacity];
            let slot = t % capacity;
            let old = values[slot];
            values[slot] = value;
            let prev_len = counts[k];
            counts[k] += usize::from(ok);
            counts[k] -= usize::from(old.is_finite());
            if use_sorted {
                let window = &mut sorted_buf[k * capacity..(k + 1) * capacity];
                update_sorted(window, prev_len, old, value, ok);
            }
            if counts[k] < p.min_periods || (!D && !pan.valid(t * pan.n + j)) {
                continue;
            }
            *dest = if O == RANK {
                if !ok {
                    continue;
                }
                let mut less = 0usize;
                let mut equal = 0usize;
                for &v in values.iter() {
                    less += usize::from(v < x);
                    equal += usize::from(v == x);
                }
                let rank = less as f64 + (equal + 1) as f64 / 2.;
                if p.normalize {
                    if counts[k] == 1 {
                        0.5
                    } else {
                        (rank - 1.) / (counts[k] - 1) as f64
                    }
                } else {
                    rank
                }
            } else if O == PRODUCT {
                if values.contains(&0.) {
                    0.
                } else {
                    values[slot + 1..]
                        .iter()
                        .chain(&values[..=slot])
                        .filter(|v| v.is_finite())
                        .product()
                }
            } else if O == QUANTILE || O == MEDIAN {
                super::quantile(
                    &sorted_buf[k * capacity..k * capacity + counts[k]],
                    if O == MEDIAN { 0.5 } else { p.q },
                )
            } else {
                sorted_mad(&sorted_buf[k * capacity..k * capacity + counts[k]])
            };
        }
    });
}
/// The integer key whose order is `f64::total_cmp`.
#[inline(always)]
fn total_key(v: f64) -> i64 {
    let bits = v.to_bits() as i64;
    bits ^ ((((bits >> 63) as u64) >> 1) as i64)
}

/// `select(v, 0.5)` on a slice already sorted by `total_cmp`.
#[inline(always)]
fn sorted_median(s: &[f64], q: f64) -> f64 {
    let pos = q * (s.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let a = s[lo];
    if lo == hi {
        a
    } else {
        a + (s[lo + 1] - a) * (pos - lo as f64)
    }
}

/// Median absolute deviation of a nonempty window sorted by `total_cmp`, equal bit for
/// bit to two `select` calls on unordered copies. Deviations below and above the median
/// form two monotone runs (rounded subtraction is monotone), so the order statistics
/// come from binary-searching their union in O(log W). Inputs are finite, so the median
/// is finite or +/-inf (an overflowing interpolation) and never NaN; both runs stay
/// monotone either way.
fn sorted_mad(s: &[f64]) -> f64 {
    let m = s.len();
    let median = sorted_median(s, 0.5);
    let split = s.partition_point(|&v| v <= median);
    let na = split;
    let nb = m - split;
    let pos = 0.5 * (m - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let k = lo + 1;
    let mut lo_i = k.saturating_sub(nb);
    let mut hi_i = k.min(na);
    while lo_i < hi_i {
        let i = lo_i + (hi_i - lo_i) / 2;
        let j = k - i;
        let da = (s[split - 1 - i] - median).abs();
        let db = (s[split + j - 1] - median).abs();
        if da < db {
            lo_i = i + 1;
        } else {
            hi_i = i;
        }
    }
    let i = lo_i;
    let j = k - i;
    let a = match (i > 0, j > 0) {
        (true, true) => (s[split - i] - median)
            .abs()
            .max((s[split + j - 1] - median).abs()),
        (true, false) => (s[split - i] - median).abs(),
        (false, true) => (s[split + j - 1] - median).abs(),
        (false, false) => unreachable!(),
    };
    if lo == hi {
        a
    } else {
        let b = match (i < na, j < nb) {
            (true, true) => (s[split - 1 - i] - median)
                .abs()
                .min((s[split + j] - median).abs()),
            (true, false) => (s[split - 1 - i] - median).abs(),
            (false, true) => (s[split + j] - median).abs(),
            (false, false) => unreachable!(),
        };
        a + (b - a) * (pos - lo as f64)
    }
}

#[cfg(test)]
fn select(v: &mut [f64], q: f64) -> f64 {
    let pos = q * (v.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let (_, pivot, tail) = v.select_nth_unstable_by(lo, f64::total_cmp);
    let a = *pivot;
    if lo == hi {
        a
    } else {
        let b = tail.iter().copied().min_by(f64::total_cmp).unwrap();
        a + (b - a) * (pos - lo as f64)
    }
}

// A short floating expansion preserves small terms across multiple cancellations.
// This rare-path sum visits the original window in increasing time order.
fn accurate_sum(values: impl Iterator<Item = f64>) -> f64 {
    let mut partials: Vec<f64> = Vec::new();
    for mut x in values {
        let mut length = 0;
        for index in 0..partials.len() {
            let mut y = partials[index];
            if x.abs() < y.abs() {
                std::mem::swap(&mut x, &mut y);
            }
            let high = x + y;
            if !high.is_finite() {
                return high;
            }
            let low = y - (high - x);
            if low != 0. {
                partials[length] = low;
                length += 1;
            }
            x = high;
        }
        partials.truncate(length);
        partials.push(x);
    }
    partials.into_iter().rev().sum()
}
#[inline(always)]
fn add(main: &mut f64, correction: &mut f64, value: f64) {
    let adjusted = value + *correction;
    let next = *main + adjusted;
    *correction = (*main - next) + adjusted;
    *main = next;
}

/// Keeps the exact bits of `x` when `keep`, otherwise `+0.0`, without a branch.
#[inline(always)]
fn keep_bits(x: f64, keep: bool) -> f64 {
    f64::from_bits(x.to_bits() & u64::from(keep).wrapping_neg())
}

/// `a` when `pick`, otherwise `b`, selected without a branch.
#[inline(always)]
fn choose(a: f64, b: f64, pick: bool) -> f64 {
    let m = u64::from(pick).wrapping_neg();
    f64::from_bits((a.to_bits() & m) | (b.to_bits() & !m))
}
#[inline(always)]
fn choose_index(a: usize, b: usize, pick: bool) -> usize {
    let m = usize::from(pick).wrapping_neg();
    (a & m) | (b & !m)
}

/// `x` when `keep`, otherwise NaN, selected without a branch.
#[inline(always)]
fn or_nan(x: f64, keep: bool) -> f64 {
    let m = u64::from(keep).wrapping_neg();
    f64::from_bits((x.to_bits() & m) | (f64::NAN.to_bits() & !m))
}

/// The window contribution and validity of one cell for sum, mean, count and sumif.
/// Validity and the sumif condition are data dependent, so both are applied as bit
/// selections: unpredictable conditions must not become unpredictable branches.
#[inline(always)]
fn summand<const O: usize, const D: bool>(pan: Panel<'_>, i: usize) -> (f64, bool) {
    let x = pan.x[i];
    let y = if O == SUMIF { pan.y[i] } else { 0. };
    let ok = D || (x.is_finite() & (O != SUMIF || y.is_finite()) & pan.valid(i));
    let v = if O == COUNT { f64::from(x != 0.) } else { x };
    let used = if O == SUMIF { ok & (y != 0.) } else { ok };
    (keep_bits(v, used), ok)
}

/// One row of a column block as equal-length slices, so the update loops below carry no
/// bounds checks or mask branches and vectorize; `valid` is all true without a mask.
struct Lanes<'a> {
    x: &'a [f64],
    y: &'a [f64],
    valid: &'a [bool],
}
impl<'a> Lanes<'a> {
    #[inline(always)]
    fn new<const O: usize>(
        pan: Panel<'a>,
        r: usize,
        first: usize,
        n: usize,
        all: &'a [bool],
    ) -> Self {
        let i = r * pan.n + first;
        Self {
            x: &pan.x[i..i + n],
            y: if O == SUMIF {
                &pan.y[i..i + n]
            } else {
                &pan.x[i..i + n]
            },
            valid: if pan.mask.is_empty() {
                &all[..n]
            } else {
                &pan.mask[i..i + n]
            },
        }
    }
    /// Same contribution and validity as `summand`.
    #[inline(always)]
    fn get<const O: usize, const D: bool>(&self, k: usize) -> (f64, bool) {
        let (x, y) = (self.x[k], self.y[k]);
        let ok = D || (x.is_finite() & (O != SUMIF || y.is_finite()) & self.valid[k]);
        let v = if O == COUNT { f64::from(x != 0.) } else { x };
        let used = if O == SUMIF { ok & (y != 0.) } else { ok };
        (keep_bits(v, used), ok)
    }
}

fn sum_rows<const O: usize, const D: bool>(
    pan: Panel<'_>,
    p: Options,
    first: usize,
    t_start: usize,
    rows: RowSlice<'_>,
) {
    if p.exact {
        exact_sum_rows::<O, D>(pan, p, first, t_start, rows);
        return;
    }
    if p.window <= SHORT_SUM_WINDOW {
        short_sum_rows::<O, D>(pan, p, first, t_start, rows);
        return;
    }
    let n = rows.width();
    let (mut main, mut correction, mut peak) = (vec![0.; n], vec![0.; n], vec![0f64; n]);
    let mut counts = vec![0usize; n];
    let (mut run, mut last) = (vec![0usize; n], vec![f64::NAN; n]);
    let mut redo = vec![false; n];
    let all = vec![true; n];
    if t_start > 0 && O != COUNT {
        // Chunk boundaries align to 512 so `t % 512 == 0` rebuilds main/correction/counts/peak
        // from scratch at t_start; warm up only the trailing equal-run detector.
        let warm_start = (t_start + 1).saturating_sub(p.window);
        for r in warm_start..t_start {
            let lanes = Lanes::new::<O>(pan, r, first, n, &all);
            for k in 0..n {
                let (a, ok) = lanes.get::<O, D>(k);
                (run[k], last[k]) = advance_run(run[k], last[k], a, ok);
            }
        }
    }
    rows.for_each(t_start, |t, row| {
        let (main, correction, peak) = (&mut main[..n], &mut correction[..n], &mut peak[..n]);
        let (counts, run, last) = (&mut counts[..n], &mut run[..n], &mut last[..n]);
        if t % 512 == 0 {
            main.fill(0.);
            correction.fill(0.);
            counts.fill(0);
            peak.fill(0.);
            for r in (t + 1).saturating_sub(p.window)..=t {
                let lanes = Lanes::new::<O>(pan, r, first, n, &all);
                for k in 0..n {
                    let (a, ok) = lanes.get::<O, D>(k);
                    add(&mut main[k], &mut correction[k], a);
                    peak[k] = peak[k].max(a.abs());
                    counts[k] += usize::from(ok);
                }
            }
            // The equal run spans all history, so a rebuild only extends it by today.
            if O != COUNT {
                let lanes = Lanes::new::<O>(pan, t, first, n, &all);
                for k in 0..n {
                    let (a, ok) = lanes.get::<O, D>(k);
                    (run[k], last[k]) = advance_run(run[k], last[k], a, ok);
                }
            }
        } else {
            if t >= p.window {
                let lanes = Lanes::new::<O>(pan, t - p.window, first, n, &all);
                for k in 0..n {
                    let (a, ok) = lanes.get::<O, D>(k);
                    add(&mut main[k], &mut correction[k], -a);
                    counts[k] -= usize::from(ok);
                }
            }
            let lanes = Lanes::new::<O>(pan, t, first, n, &all);
            for k in 0..n {
                let (a, ok) = lanes.get::<O, D>(k);
                add(&mut main[k], &mut correction[k], a);
                counts[k] += usize::from(ok);
                if O != COUNT {
                    (run[k], last[k]) = advance_run(run[k], last[k], a, ok);
                }
            }
        }
        let row = &mut row[..n];
        let today = Lanes::new::<O>(pan, t, first, n, &all);
        let mut any = false;
        for k in 0..n {
            peak[k] = peak[k].max(main[k].abs());
            let raw = main[k] + correction[k];
            // All valid contributions equal (often all zero): the correctly rounded sum is
            // one product. Counts are integer sums already, so they skip the check.
            let constant = (O != COUNT) & (counts[k] > 0) & (run[k] >= counts[k]);
            let product = counts[k] as f64 * last[k];
            let value = choose(product, raw, constant);
            // A constant window drops the residue its state carried: the state becomes
            // the exact sum, the rounded product plus its exact rounding error (fma).
            // Doing this in the vectorized pass measured cheaper than a separate reset pass.
            let residual = (counts[k] as f64).mul_add(last[k], -product);
            main[k] = choose(product, main[k], constant);
            correction[k] = choose(residual, correction[k], constant);
            peak[k] = choose(product.abs(), peak[k], constant);
            redo[k] = !constant
                & (!raw.is_finite() | (8. * f64::EPSILON * peak[k] > 1e-11 * (raw.abs() + 1.)));
            any |= redo[k];
            row[k] = or_nan(
                window_result::<O>(value, counts[k], constant, last[k]),
                (counts[k] >= p.min_periods) & (D || today.valid[k]),
            );
        }
        if any {
            for k in (0..n).filter(|&k| redo[k]) {
                let mut contributions = Vec::with_capacity(p.window.min(t + 1));
                counts[k] = 0;
                for r in (t + 1).saturating_sub(p.window)..=t {
                    let (a, ok) = summand::<O, D>(pan, r * pan.n + first + k);
                    if ok {
                        counts[k] += 1;
                        contributions.push(a);
                    }
                }
                peak[k] = contributions.iter().fold(0f64, |m, x| m.max(x.abs()));
                let value = accurate_sum(contributions.into_iter());
                main[k] = value;
                correction[k] = 0.;
                row[k] = or_nan(
                    window_result::<O>(value, counts[k], false, last[k]),
                    (counts[k] >= p.min_periods) & (D || pan.valid(t * pan.n + first + k)),
                );
            }
        }
    });
}

/// Windows up to this length are summed directly instead of incrementally: at this
/// length the direct sum is no slower (docs/PANELOPS_BENCHMARKS.md), and each cell then
/// depends only on its own window, never on the rows that left it.
const SHORT_SUM_WINDOW: usize = 3;

/// Sum or mean of one window. A window whose valid contributions are all equal
/// (`constant`, from the trailing equal run) has mean exactly that value; `sum` already
/// holds its correctly rounded product. `+ 0.` makes every zero result positive.
#[inline(always)]
fn window_result<const O: usize>(sum: f64, count: usize, constant: bool, last: f64) -> f64 {
    if O == MEAN {
        choose(last + 0., sum / count as f64, constant)
    } else {
        sum + 0.
    }
}

/// Short windows: each window is summed directly in time order with error-free
/// transformations (two-sum), vectorized across columns. The sum plus its exactly
/// accumulated errors rounds once, so the result is the correctly rounded window sum and
/// depends only on the window; a cell whose error sum was itself inexact, or that
/// overflowed, takes the correctly rounded scalar sum.
fn short_sum_rows<const O: usize, const D: bool>(
    pan: Panel<'_>,
    p: Options,
    first: usize,
    t_start: usize,
    rows: RowSlice<'_>,
) {
    let n = rows.width();
    let (mut total, mut lost) = (vec![0f64; n], vec![0f64; n]);
    let mut counts = vec![0usize; n];
    let (mut run, mut last) = (vec![0usize; n], vec![f64::NAN; n]);
    let mut redo = vec![false; n];
    let mut partials = Vec::with_capacity(8);
    let all = vec![true; n];
    let mut ring = vec![0f64; p.window * n];
    let warm_start = t_start.saturating_sub(p.window.saturating_sub(1));
    if t_start > 0 {
        for r in warm_start..t_start {
            let lanes = Lanes::new::<O>(pan, r, first, n, &all);
            let slot = &mut ring[(r % p.window) * n..(r % p.window + 1) * n];
            for k in 0..n {
                let (a, ok) = lanes.get::<O, D>(k);
                slot[k] = a;
                counts[k] += usize::from(ok);
                (run[k], last[k]) = advance_run(run[k], last[k], a, ok);
            }
        }
    }
    rows.for_each(t_start, |t, row| {
        let (total, lost) = (&mut total[..n], &mut lost[..n]);
        let (counts, run, last, row) = (
            &mut counts[..n],
            &mut run[..n],
            &mut last[..n],
            &mut row[..n],
        );
        let start = (t + 1).saturating_sub(p.window);
        // Counts are integers, so updating them incrementally is exact.
        if t >= warm_start + p.window {
            let leaving = Lanes::new::<O>(pan, t - p.window, first, n, &all);
            for (k, c) in counts.iter_mut().enumerate() {
                *c -= usize::from(leaving.get::<O, D>(k).1);
            }
        }
        let today = Lanes::new::<O>(pan, t, first, n, &all);
        let slot = &mut ring[(t % p.window) * n..(t % p.window + 1) * n];
        for k in 0..n {
            let (a, ok) = today.get::<O, D>(k);
            slot[k] = a;
            counts[k] += usize::from(ok);
            (run[k], last[k]) = advance_run(run[k], last[k], a, ok);
        }
        // Contributions are kept once per row; the window (at most 3 rows) is summed in
        // time order in one pass. Two rows round once, so their sum is already correctly
        // rounded; three rows keep the two-sum errors and flag any loss for the exact pass.
        let slot = |r: usize| &ring[(r % p.window) * n..(r % p.window + 1) * n];
        let (a, b, c) = (slot(start), slot(start + usize::from(t > start)), slot(t));
        // Fewer than three rows only occur before the first full window, so `lost` is
        // still zero there.
        match t + 1 - start {
            1 => total.copy_from_slice(a),
            2 => {
                for k in 0..n {
                    total[k] = a[k] + c[k];
                }
            }
            // 0/1 contributions: plain sums of integers are exact.
            _ if O == COUNT => {
                for k in 0..n {
                    total[k] = a[k] + b[k] + c[k];
                }
            }
            _ => {
                for k in 0..n {
                    let (low, e1) = two_sum(a[k], b[k]);
                    let (sum, e2) = two_sum(low, c[k]);
                    let (acc, rest) = two_sum(e1, e2);
                    total[k] = sum + acc;
                    lost[k] = rest;
                }
            }
        }
        let mut any = false;
        for k in 0..n {
            let constant = (counts[k] > 0) & (run[k] >= counts[k]);
            let value = choose(counts[k] as f64 * last[k], total[k], constant);
            redo[k] = !constant & (!value.is_finite() | (lost[k] != 0.));
            any |= redo[k];
            row[k] = or_nan(
                window_result::<O>(value, counts[k], constant, last[k]),
                (counts[k] >= p.min_periods) & (D || today.valid[k]),
            );
        }
        if any {
            for k in (0..n).filter(|&k| redo[k]) {
                let value = window_sum::<O, D>(pan, start, t, first + k, &mut partials);
                row[k] = or_nan(
                    window_result::<O>(value, counts[k], false, last[k]),
                    (counts[k] >= p.min_periods) & (D || today.valid[k]),
                );
            }
        }
    });
}

/// `a + b` and its exact rounding error (Knuth's two-sum; exact for finite operands).
#[inline(always)]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let sum = a + b;
    let b_part = sum - a;
    (sum, (a - (sum - b_part)) + (b - b_part))
}

/// `exact`: each column keeps the window sum as an exact floating expansion (adding and
/// removing values is error free) and rounds it correctly at every row, so a cell depends
/// only on the multiset of values in its window. Cost does not grow with the window.
fn exact_sum_rows<const O: usize, const D: bool>(
    pan: Panel<'_>,
    p: Options,
    first: usize,
    t_start: usize,
    rows: RowSlice<'_>,
) {
    let n = rows.width();
    let mut exact: Vec<Vec<f64>> = vec![Vec::with_capacity(4); n];
    let mut counts = vec![0usize; n];
    let (mut run, mut last) = (vec![0usize; n], vec![f64::NAN; n]);
    let mut partials = Vec::with_capacity(8);
    let warm_start = t_start.saturating_sub(p.window.saturating_sub(1));
    if t_start > 0 {
        for r in warm_start..t_start {
            for k in 0..n {
                let j = first + k;
                let (a, ok) = summand::<O, D>(pan, r * pan.n + j);
                counts[k] += usize::from(ok);
                (run[k], last[k]) = advance_run(run[k], last[k], a, ok);
                if !grow(&mut exact[k], a) {
                    exact[k].clear();
                    exact[k].push(f64::NAN);
                }
            }
        }
    }
    rows.for_each(t_start, |t, row| {
        let start = (t + 1).saturating_sub(p.window);
        for (k, dest) in row.iter_mut().enumerate() {
            let j = first + k;
            let mut intact = true;
            if t >= warm_start + p.window {
                let (a, ok) = summand::<O, D>(pan, (t - p.window) * pan.n + j);
                counts[k] -= usize::from(ok);
                intact &= grow(&mut exact[k], -a);
            }
            let (a, ok) = summand::<O, D>(pan, t * pan.n + j);
            counts[k] += usize::from(ok);
            (run[k], last[k]) = advance_run(run[k], last[k], a, ok);
            intact &= grow(&mut exact[k], a);
            let rounded = match exact[k].as_slice() {
                [] => 0.,
                [single] => *single + 0.,
                parts => round_expansion(parts),
            };
            let value = if intact && rounded.is_finite() {
                rounded
            } else {
                // A partial (or the rounding) overflowed: take the window alone.
                let value = window_sum::<O, D>(pan, start, t, j, &mut partials);
                exact[k].clear();
                for r in start..=t {
                    let (a, _) = summand::<O, D>(pan, r * pan.n + j);
                    if !grow(&mut exact[k], a) {
                        exact[k].clear();
                        exact[k].push(f64::NAN);
                        break;
                    }
                }
                value
            };
            let constant = counts[k] > 0 && run[k] >= counts[k];
            *dest = or_nan(
                window_result::<O>(value, counts[k], constant, last[k]),
                (counts[k] >= p.min_periods) & (D || pan.valid(t * pan.n + j)),
            );
        }
    });
}

/// The correctly rounded sum of one window's contributions (all finite). When a partial
/// sum of the expansion overflows, an exact fixed-point sum decides the rounding, so the
/// result is ±inf only when the exact sum itself rounds beyond the largest double.
fn window_sum<const O: usize, const D: bool>(
    pan: Panel<'_>,
    start: usize,
    t: usize,
    j: usize,
    partials: &mut Vec<f64>,
) -> f64 {
    partials.clear();
    let contributions = (start..=t).map(|r| summand::<O, D>(pan, r * pan.n + j).0);
    let mut intact = true;
    for a in contributions.clone() {
        intact = intact && grow(partials, a);
    }
    let rounded = if intact {
        round_expansion(partials)
    } else {
        f64::NAN
    };
    if rounded.is_finite() {
        rounded
    } else {
        fixed_point_sum(contributions)
    }
}

const LIMBS: usize = 36;

/// The correctly rounded sum of finite values, exactly: every finite double is an
/// integer multiple of 2^-1074, so positive and negative parts accumulate as 2304-bit
/// integers (2098 bits of range plus carry room for 2^200 terms) and the difference is
/// rounded once, half to even. Only the rare overflow path uses it.
fn fixed_point_sum(values: impl Iterator<Item = f64>) -> f64 {
    let (mut positive, mut negative) = ([0u64; LIMBS], [0u64; LIMBS]);
    for v in values {
        let bits = v.to_bits();
        let exponent = ((bits >> 52) & 0x7ff) as usize;
        let fraction = bits & ((1 << 52) - 1);
        let (mantissa, shift) = if exponent == 0 {
            (fraction, 0)
        } else {
            (fraction | (1 << 52), exponent - 1)
        };
        if mantissa == 0 {
            continue;
        }
        let target = if v < 0. { &mut negative } else { &mut positive };
        let mut carry = u128::from(mantissa) << (shift % 64);
        let mut limb = shift / 64;
        while carry != 0 {
            let sum = u128::from(target[limb]) + (carry & u128::from(u64::MAX));
            target[limb] = sum as u64;
            carry = (carry >> 64) + (sum >> 64);
            limb += 1;
        }
    }
    let negative_wins = positive.iter().rev().cmp(negative.iter().rev()).is_lt();
    let (big, small) = if negative_wins {
        (negative, positive)
    } else {
        (positive, negative)
    };
    let mut magnitude = [0u64; LIMBS];
    let mut borrow = 0u64;
    for i in 0..LIMBS {
        let (d, b1) = big[i].overflowing_sub(small[i]);
        let (d, b2) = d.overflowing_sub(borrow);
        magnitude[i] = d;
        borrow = u64::from(b1 | b2);
    }
    let bit = |b: usize| (magnitude[b / 64] >> (b % 64)) & 1 == 1;
    let Some(top) = (0..LIMBS).rev().find(|&i| magnitude[i] != 0) else {
        return 0.;
    };
    let high = top * 64 + 63 - magnitude[top].leading_zeros() as usize;
    let value = if high <= 52 {
        // Below 2^53 units of 2^-1074: exactly representable.
        magnitude[0] as f64 * f64::from_bits(1)
    } else {
        let shift = high - 52;
        let mut mantissa = (shift..=high)
            .rev()
            .fold(0u64, |m, b| (m << 1) | u64::from(bit(b)));
        let half = bit(shift - 1);
        let sticky = (0..shift - 1).any(bit);
        let mut biased = shift + 1;
        if half && (sticky || mantissa & 1 == 1) {
            mantissa += 1;
            if mantissa == 1 << 53 {
                mantissa >>= 1;
                biased += 1;
            }
        }
        if biased >= 2047 {
            f64::INFINITY
        } else {
            f64::from_bits(((biased as u64) << 52) | (mantissa & ((1 << 52) - 1)))
        }
    };
    if negative_wins { -value } else { value }
}

/// Adds `x` to a nonoverlapping expansion (increasing magnitude) without rounding error.
/// Returns false, leaving the expansion unusable, when a partial sum overflows; a NaN
/// partial marks an expansion that already overflowed.
fn grow(partials: &mut Vec<f64>, mut x: f64) -> bool {
    if partials.first().is_some_and(|v| v.is_nan()) {
        return false;
    }
    if x == 0. {
        return true;
    }
    let mut length = 0;
    for index in 0..partials.len() {
        let mut y = partials[index];
        if x.abs() < y.abs() {
            std::mem::swap(&mut x, &mut y);
        }
        let high = x + y;
        if !high.is_finite() {
            return false;
        }
        let low = y - (high - x);
        if low != 0. {
            partials[length] = low;
            length += 1;
        }
        x = high;
    }
    partials.truncate(length);
    if x != 0. {
        partials.push(x);
    }
    true
}

/// Correct rounding of a nonoverlapping expansion, with the half-way correction of
/// CPython's `math.fsum`; the result depends only on the exact value represented.
fn round_expansion(partials: &[f64]) -> f64 {
    let mut m = partials.len();
    if m == 0 {
        return 0.;
    }
    m -= 1;
    let mut high = partials[m];
    let mut low = 0.;
    while m > 0 {
        let x = high;
        m -= 1;
        let y = partials[m];
        high = x + y;
        low = y - (high - x);
        if low != 0. {
            break;
        }
    }
    if m > 0 && ((low < 0. && partials[m - 1] < 0.) || (low > 0. && partials[m - 1] > 0.)) {
        let y = low * 2.;
        let x = high + y;
        if y == x - high {
            high = x;
        }
    }
    high + 0.
}

/// Length of the trailing run of equal valid values, updated without branches:
/// ties and missing values are data dependent and must not be mispredicted branches.
#[inline(always)]
fn advance_run(run: usize, last: f64, x: f64, ok: bool) -> (usize, f64) {
    let next = (run & usize::from(last == x).wrapping_neg()) + 1;
    let keep = usize::from(ok).wrapping_neg();
    (
        (next & keep) | (run & !keep),
        f64::from_bits((x.to_bits() & keep as u64) | (last.to_bits() & !(keep as u64))),
    )
}

fn std_rows<const O: usize, const D: bool>(
    pan: Panel<'_>,
    p: Options,
    first: usize,
    t_start: usize,
    rows: RowSlice<'_>,
) {
    let n = rows.width();
    let (mut s1, mut s2, mut peak, mut origin) =
        (vec![0.; n], vec![0.; n], vec![0f64; n], vec![0.; n]);
    let (mut count, mut run, mut last) = (vec![0usize; n], vec![0usize; n], vec![f64::NAN; n]);
    let mut last_reset = vec![0usize; n];
    if t_start > 0 {
        // Time-split std_rows only runs when D == true, t_start >= p.window, t_start % 512 == 0,
        // and p.window >= p.min_periods && p.window > p.ddof, so both branches overwrite all
        // accumulators at t_start; warm up only count and the equal-run detector.
        count.fill(p.window);
        let warm_start = (t_start + 1).saturating_sub(p.window);
        for r in warm_start..t_start {
            let input = &pan.x[r * pan.n + first..r * pan.n + first + n];
            for ((&x, run_k), last_k) in input.iter().zip(&mut run).zip(&mut last) {
                (*run_k, *last_k) = advance_run(*run_k, *last_k, x, true);
            }
        }
    }
    rows.for_each(t_start, |t, row| {
        if t >= p.window {
            let input = &pan.x[(t - p.window) * pan.n + first..(t - p.window) * pan.n + first + n];
            if pan.mask.is_empty() {
                for (((((&x, &o), s), ss), c), p) in input
                    .iter()
                    .zip(&origin)
                    .zip(&mut s1)
                    .zip(&mut s2)
                    .zip(&mut count)
                    .zip(&mut peak)
                {
                    let ok = D || x.is_finite();
                    let d = keep_bits(x - o, ok);
                    *s -= d;
                    *ss -= d * d;
                    *c -= usize::from(ok);
                    *p = p.max(d.abs());
                }
            } else {
                for k in 0..n {
                    let x = input[k];
                    let ok = D || (x.is_finite() & pan.valid((t - p.window) * pan.n + first + k));
                    let d = keep_bits(x - origin[k], ok);
                    let d2 = d * d;
                    s1[k] -= d;
                    s2[k] -= d2;
                    count[k] -= usize::from(ok);
                    peak[k] = peak[k].max(d.abs());
                }
            }
        }
        let input = &pan.x[t * pan.n + first..t * pan.n + first + n];
        if pan.mask.is_empty() {
            for (((((((&x, &o), s), ss), c), p), run), last) in input
                .iter()
                .zip(&origin)
                .zip(&mut s1)
                .zip(&mut s2)
                .zip(&mut count)
                .zip(&mut peak)
                .zip(&mut run)
                .zip(&mut last)
            {
                let ok = D || x.is_finite();
                let d = keep_bits(x - o, ok);
                *s += d;
                *ss += d * d;
                *c += usize::from(ok);
                *p = p.max(d.abs());
                (*run, *last) = advance_run(*run, *last, x, ok);
            }
        } else {
            for k in 0..n {
                let x = input[k];
                let ok = D || (x.is_finite() & pan.valid(t * pan.n + first + k));
                let d = keep_bits(x - origin[k], ok);
                let d2 = d * d;
                s1[k] += d;
                s2[k] += d2;
                count[k] += usize::from(ok);
                peak[k] = peak[k].max(d.abs());
                (run[k], last[k]) = advance_run(run[k], last[k], x, ok);
            }
        }
        for (k, dest) in row.iter_mut().enumerate() {
            *dest = f64::NAN;
            let mut c = count[k];
            let j = first + k;
            if c < p.min_periods || c <= p.ddof {
                continue;
            }
            if run[k] >= c {
                last_reset[k] = t;
                origin[k] = last[k];
                s1[k] = 0.;
                s2[k] = 0.;
                peak[k] = 0.;
                if D || pan.valid(t * pan.n + j) {
                    *dest = if O == ZSCORE { f64::NAN } else { 0. };
                }
                continue;
            }
            let mut mean = s1[k] / c as f64;
            let mut variance = s2[k] - s1[k] * mean;
            let error = 8.
                * f64::EPSILON
                * (2. * (t - last_reset[k]) as f64 + p.window as f64)
                * (peak[k] * peak[k] + 2. * mean.abs() * peak[k])
                + 8. * f64::EPSILON * (s1[k] * mean).abs();
            // Include rounding accumulated by ordinary updates, not just cancellation.
            let risk = error > 1e-11 * variance.abs() || variance <= 0. || !variance.is_finite();
            if t % 512 == 0 || risk {
                last_reset[k] = t;
                let mut anchor = f64::NAN;
                let mut sum1 = Sum::default();
                let mut sum2 = Sum::default();
                c = 0;
                peak[k] = 0.;
                for r in (t + 1).saturating_sub(p.window)..=t {
                    let (x, _, ok) = values::<O, D>(pan, r, j);
                    if ok {
                        if anchor.is_nan() {
                            anchor = x;
                        }
                        let d = x - anchor;
                        sum1.add(d);
                        sum2.add(d * d);
                        peak[k] = peak[k].max(d.abs());
                        c += 1;
                    }
                }
                origin[k] = anchor;
                s1[k] = sum1.value();
                s2[k] = sum2.value();

                mean = s1[k] / c as f64;
                variance = s2[k] - s1[k] * mean;
            }
            if D || pan.valid(t * pan.n + j) {
                let v = variance / (c - p.ddof) as f64;
                *dest = if O == VAR {
                    v
                } else if O == STD {
                    v.sqrt()
                } else {
                    let (x, _, ok) = values::<O, D>(pan, t, j);
                    if ok {
                        (x - origin[k] - mean) / v.sqrt()
                    } else {
                        f64::NAN
                    }
                };
            }
        }
    });
}

#[cfg(test)]
mod mad_tests {
    use super::{select, sorted_mad};

    /// The sorted-window MAD equals two selections on unordered copies, bit for bit.
    #[test]
    fn sorted_mad_matches_selection() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let pools: [&[f64]; 4] = [
            &[0., -0., 1., -1., 2., 2., 3.],
            &[1.7e308, -1.7e308, 1., 0., -5e-324, 5e-324],
            &[0.1, 0.2, 0.30000000000000004, 1e-300, -1e300],
            &[7., 7., 7., -7.],
        ];
        for round in 0..20_000 {
            let pool = pools[round % pools.len()];
            let len = 1 + (next() % 41) as usize;
            let mut v: Vec<f64> = (0..len)
                .map(|_| {
                    let x = pool[(next() % pool.len() as u64) as usize];
                    if next() % 3 == 0 {
                        x * (next() % 9) as f64
                    } else {
                        x
                    }
                })
                .collect();
            let mut sorted = v.clone();
            sorted.sort_by(f64::total_cmp);
            let median = select(&mut v, 0.5);
            for x in &mut v {
                *x = (*x - median).abs();
            }
            let expected = select(&mut v, 0.5);
            let actual = sorted_mad(&sorted);
            assert_eq!(actual.to_bits(), expected.to_bits(), "{sorted:?}");
        }
    }
}

#[cfg(test)]
mod exact_sum_tests {
    use super::{grow, round_expansion};

    fn rounded(values: &[f64]) -> f64 {
        let mut e = Vec::new();
        for &v in values {
            assert!(grow(&mut e, v));
        }
        round_expansion(&e)
    }

    #[test]
    fn expansion_sum_is_exact_and_order_free() {
        assert_eq!(rounded(&[1., 1e100, 1., -1e100]), 2.);
        assert_eq!(rounded(&[0.1, 0.2, 0.3]), 0.6);
        assert_eq!(rounded(&[0.3, 0.2, 0.1]), 0.6);
        // Half-way case: 1 + 2^-53 + 2^-106 rounds up, not to even.
        let h = 2f64.powi(-53);
        assert_eq!(rounded(&[1., h, h * h]), 1. + 2. * h);
        assert_eq!(rounded(&[h * h, h, 1.]), 1. + 2. * h);
        // Removing every value restores positive zero.
        let mut e = Vec::new();
        for v in [171.2, 3.3, 0.1, 55.5, 1e3] {
            assert!(grow(&mut e, v));
        }
        for v in [3.3, 1e3, 0.1, 171.2, 55.5] {
            assert!(grow(&mut e, -v));
        }
        assert!(e.is_empty());
        let zero = round_expansion(&e);
        assert!(zero == 0. && zero.is_sign_positive());
    }

    #[test]
    fn fixed_point_sum_rounds_correctly_at_the_extremes() {
        use super::fixed_point_sum;
        let max = f64::MAX;
        let tie = 2f64.powi(970); // half a unit in the last place of f64::MAX
        // `2f64.powi(-1074)` is 0 in debug builds (1 / 2^1074 overflows first).
        let tiny = f64::from_bits(1);
        let sum = |v: &[f64]| fixed_point_sum(v.iter().copied());
        assert_eq!(sum(&[1e308, 1e308, -1e308]), 1e308);
        assert_eq!(sum(&[1e308, -1e308, 1e308]), 1e308);
        assert_eq!(sum(&[max, max, -max]), max);
        assert_eq!(sum(&[max, max]), f64::INFINITY);
        assert_eq!(sum(&[-max, -max, 1.]), f64::NEG_INFINITY);
        // Exactly half way above f64::MAX rounds to even, i.e. overflows; anything less
        // stays at f64::MAX.
        assert_eq!(sum(&[max, tie]), f64::INFINITY);
        assert_eq!(sum(&[max, tie, -tiny]), max);
        assert_eq!(sum(&[tiny, tiny, tiny]), 3. * tiny);
        assert_eq!(sum(&[1., 2f64.powi(-53), tiny]), 1. + f64::EPSILON);
        assert_eq!(sum(&[1., 2f64.powi(-53)]), 1.);
        let zero = sum(&[-0., 3.5, -3.5]);
        assert!(zero == 0. && zero.is_sign_positive());
        let mut state = 7u64;
        for _ in 0..2000 {
            let values: Vec<f64> = (0..5)
                .map(|_| {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let e = ((state >> 33) % 120) as i32 - 60;
                    let m = (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5;
                    m * 2f64.powi(e)
                })
                .collect();
            assert_eq!(sum(&values).to_bits(), rounded(&values).to_bits());
        }
    }

    #[test]
    fn overflow_is_reported() {
        let mut e = Vec::new();
        assert!(grow(&mut e, 1e308));
        assert!(!grow(&mut e, 1e308));
    }
}
