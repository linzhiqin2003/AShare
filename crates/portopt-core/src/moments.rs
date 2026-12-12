//! Positive-weight window moments. Each worker owns a contiguous tile of securities.
use crate::{column_variance, ew_moment_count, pool};
use rayon::prelude::*;
use std::collections::BTreeMap;

pub(crate) const TILE: usize = 64;
const BLOCK: usize = 32;
const TAU: f64 = 32.;
const MEAN_RATIO: f64 = 64.;
const THRESHOLD_GUARD: f64 = 1e-9;

pub(crate) struct Tile<'a> {
    pub window: &'a [f64],
    pub n: usize,
    pub start: usize,
    pub shift: &'a [f64],
}

impl Tile<'_> {
    fn update(&self, s: &mut [f64], i: usize, floor: usize, decay: f64, lags: usize) {
        let w = self.shift.len();
        for v in s.iter_mut() {
            *v *= decay;
        }
        let row = &self.window[i * self.n + self.start..][..w];
        for (j, &v) in row.iter().enumerate() {
            if v.is_finite() {
                let x = v - self.shift[j];
                s[j] += 1.;
                s[w + j] += x;
                s[2 * w + j] += x * x;
            }
        }
        for lag in 1..=lags.min(i.saturating_sub(floor)) {
            let old = &self.window[(i - lag) * self.n + self.start..][..w];
            let offset = (3 + 4 * (lag - 1)) * w;
            let a = &mut s[offset..offset + 4 * w];
            for j in 0..w {
                if row[j].is_finite() && old[j].is_finite() {
                    let x = row[j] - self.shift[j];
                    let y = old[j] - self.shift[j];
                    a[j] += 1.;
                    a[w + j] += x;
                    a[2 * w + j] += y;
                    a[3 * w + j] += x * y;
                }
            }
        }
    }

    pub fn segment(
        &self,
        first: usize,
        last: usize,
        floor: usize,
        half: f64,
        lags: usize,
    ) -> Vec<f64> {
        let mut state = vec![0.; self.shift.len() * ew_moment_count(lags)];
        let decay = (-1. / half).exp2();
        for i in first..=last {
            self.update(&mut state, i, floor, decay, lags);
        }
        state
    }
}

#[derive(Default)]
struct Blocks {
    tail: Vec<f64>,
    tail_range: Option<(usize, usize)>,
    blocks: BTreeMap<usize, Vec<f64>>,
    middle: Vec<f64>,
    middle_range: Option<(usize, usize)>,
}

impl Blocks {
    fn moments(
        &mut self,
        p: &Tile<'_>,
        start: usize,
        day: usize,
        half: f64,
        lags: usize,
    ) -> Vec<f64> {
        let current = day / BLOCK * BLOCK;
        // All lag pairs of an independent block must lie inside this window.
        let tail_start = current.max(start);
        let floor_changes = start > 0 && tail_start - start < lags;
        let last = day - start;
        let age = |n: usize| (-(n as f64) / half).exp2();
        if self.tail_range == Some((tail_start, day.saturating_sub(1))) && day > 0 && !floor_changes
        {
            p.update(&mut self.tail, last, 0, age(1), lags);
        } else {
            self.tail = p.segment(tail_start - start, last, 0, half, lags);
        }
        self.tail_range = Some((tail_start, day));
        if tail_start == start {
            return self.tail.clone();
        }
        let middle_start = if start == 0 {
            0
        } else {
            (start + lags).div_ceil(BLOCK) * BLOCK
        };
        let head_end = middle_start.min(current);
        let mut result = self.tail.clone();
        if head_end > start {
            let head = p.segment(0, head_end - start - 1, 0, half, lags);
            let weight = age(day + 1 - head_end);
            for (v, h) in result.iter_mut().zip(head) {
                *v += weight * h;
            }
        }
        if middle_start < current {
            if self.middle_range != Some((middle_start, current)) {
                self.blocks.retain(|&k, _| k >= middle_start);
                self.middle = vec![0.; result.len()];
                for first in (middle_start..current).step_by(BLOCK) {
                    let block = self.blocks.entry(first).or_insert_with(|| {
                        p.segment(first - start, first + BLOCK - 1 - start, 0, half, lags)
                    });
                    let weight = age(current - first - BLOCK);
                    for (total, &v) in self.middle.iter_mut().zip(block.iter()) {
                        *total += weight * v;
                    }
                }
                self.middle_range = Some((middle_start, current));
            }
            let weight = age(day + 1 - current);
            for (v, m) in result.iter_mut().zip(&self.middle) {
                *v += weight * m;
            }
        }
        result
    }
}

fn variance(s: &[f64], width: usize, j: usize, scales: &[f64], shift: f64) -> (f64, bool) {
    let w = s[j];
    if w == 0. {
        return (0., false);
    }
    let mean = s[width + j] / w;
    let second = s[2 * width + j] / w;
    let mut v = second - mean * mean;
    let mut magnitude = second + mean * mean;
    for (l, &scale) in scales.iter().enumerate() {
        let a = &s[(3 + 4 * l) * width + j..];
        let (count, later, earlier, cross) = (a[0], a[width], a[2 * width], a[3 * width]);
        v += scale / w * (cross - mean * (later + earlier) + mean * mean * count);
        magnitude += scale / w
            * (cross.abs()
                + mean.abs() * (later.abs() + earlier.abs())
                + mean * mean * count.abs());
    }
    (
        v.max(0.),
        v <= 0. || v * TAU < magnitude || (shift + mean).powi(2) > MEAN_RATIO.powi(2) * v,
    )
}

// The legacy short-panel oracle normalizes weights before multiplying by
// returns. NumPy sums across strided columns in date order, except for N=1
// where the time axis is contiguous and uses a pairwise reduction.
fn short_column_variance(x: &[f64], n: usize, j: usize, weights: &[f64], lags: usize) -> f64 {
    let sum = |v: &[f64]| {
        if n == 1 {
            crate::risk::pairwise(v)
        } else {
            v.iter().sum()
        }
    };
    let row = |i: usize| x[i * n + j];
    let mut w: Vec<_> = weights
        .iter()
        .enumerate()
        .map(|(i, &w)| if row(i).is_finite() { w } else { 0. })
        .collect();
    let total = sum(&w);
    if total == 0. {
        return 0.;
    }
    for w in &mut w {
        *w /= total;
    }
    let mut terms: Vec<_> = w
        .iter()
        .enumerate()
        .map(|(i, &w)| if row(i).is_finite() { row(i) * w } else { 0. })
        .collect();
    let mean = sum(&terms);
    let z: Vec<_> = w
        .iter()
        .enumerate()
        .map(|(i, &w)| {
            if row(i).is_finite() {
                (row(i) - mean) * w.sqrt()
            } else {
                0.
            }
        })
        .collect();
    for (a, &v) in terms.iter_mut().zip(&z) {
        *a = v * v;
    }
    let mut var = sum(&terms);
    for lag in 1..=lags {
        for i in lag..z.len() {
            terms[i] = z[i] * z[i - lag];
        }
        var += 2. * (1. - lag as f64 / (lags + 1) as f64) * sum(&terms[lag..]);
    }
    var.max(0.)
}

#[derive(Default)]
pub struct SpecificMomentsEngine {
    tiles: Vec<(Blocks, Blocks)>,
    parameters: Option<(f64, f64, usize)>,
    shift: Vec<f64>,
}

pub struct MomentWindow<'a> {
    pub window: &'a [f64],
    pub day: usize,
    pub shift: &'a [f64],
    pub fast: f64,
    pub slow: f64,
    pub lags: usize,
    pub floor: f64,
    pub short_weights: Option<(&'a [f64], &'a [f64])>,
}

impl SpecificMomentsEngine {
    pub fn compute(&mut self, input: MomentWindow<'_>) -> Result<(Vec<f64>, usize), String> {
        let MomentWindow {
            window,
            day,
            shift,
            fast,
            slow,
            lags,
            floor,
            short_weights,
        } = input;
        let n = shift.len();
        if n == 0 || window.is_empty() || !window.len().is_multiple_of(n) {
            return Err("Invalid moment window".into());
        }
        if !(fast > 0. && slow > 0. && floor > 0.)
            || lags
                .checked_mul(4)
                .and_then(|m| m.checked_add(3))
                .and_then(|m| m.checked_mul(n))
                .is_none()
        {
            return Err("Invalid half-life, variance floor or lag count".into());
        }
        if self.parameters != Some((fast, slow, lags)) || self.shift != shift {
            self.tiles.clear();
            self.parameters = Some((fast, slow, lags));
            self.shift = shift.to_vec();
        }
        let t = window.len() / n;
        if t > day + 1 {
            return Err("Window precedes day zero".into());
        }
        if short_weights.is_some_and(|(f, s)| f.len() != t || s.len() != t) {
            return Err("Invalid direct weights".into());
        }
        let start = day + 1 - t;
        let used = lags.min(t - 1);
        let scales: Vec<_> = (1..=used)
            .map(|l| 2. * (1. - l as f64 / (used + 1) as f64) * (-(l as f64) / (2. * slow)).exp2())
            .collect();
        let weights = |h: f64| {
            (0..t)
                .map(|i| (-((t - 1 - i) as f64) / h).exp2())
                .collect::<Vec<_>>()
        };
        let exact = std::sync::OnceLock::new();
        self.tiles.resize_with(n.div_ceil(TILE), Default::default);
        let mut values = vec![0.; 3 * n];
        let (base, correlations) = values.split_at_mut(n);
        let (corr0, corrnw) = correlations.split_at_mut(n);
        let bad = pool(0)?.install(|| {
            self.tiles
                .par_iter_mut()
                .zip(base.par_chunks_mut(TILE))
                .zip(corr0.par_chunks_mut(TILE))
                .zip(corrnw.par_chunks_mut(TILE))
                .enumerate()
                .map(|(tile, ((((f, s), base), corr0), corrnw))| {
                    let offset = tile * TILE;
                    let width = (n - offset).min(TILE);
                    let p = Tile {
                        window,
                        n,
                        start: offset,
                        shift: &shift[offset..offset + width],
                    };
                    let slow_state = s.moments(&p, start, day, slow, lags);
                    let fast_state = (slow != fast).then(|| f.moments(&p, start, day, fast, 0));
                    let mut bad = 0;
                    for j in 0..width {
                        let run = |state: &[f64], scales: &[f64]| {
                            variance(state, width, j, scales, p.shift[j])
                        };
                        let (c, c_bad) = run(&slow_state, &[]);
                        let (v, v_bad) = fast_state
                            .as_ref()
                            .map_or((c, c_bad), |state| run(state, &[]));
                        let (nw, nw_bad) = run(&slow_state, &scales);
                        let result = if v_bad
                            || c_bad
                            || nw_bad
                            || (v - floor).abs() <= THRESHOLD_GUARD * floor
                            || (c - floor).abs() <= THRESHOLD_GUARD * floor
                        {
                            bad += 1;
                            let stock = offset + j;
                            if let Some((fw, sw)) = short_weights {
                                [
                                    short_column_variance(window, n, stock, fw, 0),
                                    short_column_variance(window, n, stock, sw, 0),
                                    short_column_variance(window, n, stock, sw, used),
                                ]
                            } else {
                                let (fw, sw) = exact.get_or_init(|| (weights(fast), weights(slow)));
                                [
                                    column_variance(window, n, stock, fw, 0),
                                    column_variance(window, n, stock, sw, 0),
                                    column_variance(window, n, stock, sw, used),
                                ]
                            }
                        } else {
                            [v, c, nw]
                        };
                        [base[j], corr0[j], corrnw[j]] = result;
                    }
                    bad
                })
                .sum()
        });
        Ok((values, bad))
    }
}
