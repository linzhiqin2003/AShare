//! Independent daily exposure fits. Parallelism is across days only.
use crate::{
    pool,
    risk::{least_squares, normal_solve, pairwise},
};
use nalgebra::{DMatrix, DVector};
use rayon::prelude::*;
use std::collections::HashMap;

fn median(values: &mut [f64]) -> f64 {
    let even = values.len().is_multiple_of(2);
    let (lower, middle, _) = values.select_nth_unstable_by(values.len() / 2, f64::total_cmp);
    if even {
        (*middle + lower.iter().copied().fold(f64::NEG_INFINITY, f64::max)) * 0.5
    } else {
        *middle
    }
}

struct CrossSection<'a> {
    rows: Vec<usize>,
    groups: Vec<usize>,
    ng: usize,
    cap: &'a [f64],
    limit: f64,
    cap_sum: f64,
}
impl CrossSection<'_> {
    fn impute(&self, x: &mut [f64], size: Option<&[f64]>, obs: &[usize], med: f64) {
        if obs.len() < 2 {
            for v in x.iter_mut().filter(|v| !v.is_finite()) {
                *v = med;
            }
            return;
        }
        let mut count = vec![0usize; self.ng];
        let mut mx = vec![0.; self.ng];
        let mut ms = vec![0.; self.ng];
        let mut overall = 0.;
        let mut overall_size = 0.;
        let mut scale = obs.len() as f64;
        for &i in obs {
            let g = self.groups[i];
            count[g] += 1;
            mx[g] += x[i];
            overall += x[i];
            if let Some(s) = size {
                ms[g] += s[i];
                overall_size += s[i];
                scale += s[i] * s[i];
            }
        }
        overall /= obs.len() as f64;
        overall_size /= obs.len() as f64;
        for g in 0..self.ng {
            if count[g] > 0 {
                mx[g] /= count[g] as f64;
                ms[g] /= count[g] as f64;
            }
        }
        let mut slope = 0.;
        let mut global_slope = 0.;
        if let Some(s) = size {
            let mut denom = 0.;
            let mut rhs = 0.;
            let mut global_denom = 0.;
            let mut global_rhs = 0.;
            for &i in obs {
                let g = self.groups[i];
                let ds = s[i] - ms[g];
                denom += ds * ds;
                rhs += (x[i] - mx[g]) * ds;
                let ds = s[i] - overall_size;
                global_denom += ds * ds;
                global_rhs += (x[i] - overall) * ds;
            }
            let y = DVector::from_iterator(obs.len(), obs.iter().map(|&i| x[i]));
            if denom > 1e-20 * scale {
                slope = rhs / denom;
                for g in 0..self.ng {
                    mx[g] -= slope * ms[g];
                }
            } else {
                let design = DMatrix::from_fn(obs.len(), self.ng + 1, |r, j| {
                    if j == self.ng {
                        s[obs[r]]
                    } else {
                        f64::from(self.groups[obs[r]] == j)
                    }
                });
                let coef = least_squares(design, &y);
                mx.copy_from_slice(&coef.as_slice()[..self.ng]);
                slope = coef[self.ng];
            }
            if x.iter()
                .enumerate()
                .any(|(i, v)| !v.is_finite() && count[self.groups[i]] == 0)
            {
                if global_denom > 1e-20 * scale && denom > 1e-20 * scale {
                    global_slope = global_rhs / global_denom;
                    overall -= global_slope * overall_size;
                } else {
                    let design =
                        DMatrix::from_fn(obs.len(), 2, |r, j| if j == 0 { 1. } else { s[obs[r]] });
                    let coef = least_squares(design, &y);
                    overall = coef[0];
                    global_slope = coef[1];
                }
            }
        }
        for (i, v) in x.iter_mut().enumerate() {
            if !v.is_finite() {
                let g = self.groups[i];
                let s = size.map_or(0., |s| s[i]);
                *v = if count[g] > 0 {
                    mx[g] + slope * s
                } else {
                    overall + global_slope * s
                };
            }
        }
    }

    fn norm(&self, mut x: Vec<f64>, size: Option<&[f64]>) -> Vec<f64> {
        let observed: Vec<_> = self
            .rows
            .iter()
            .copied()
            .filter(|&i| x[i].is_finite())
            .collect();
        if observed.is_empty() {
            x.fill(0.);
            return x;
        }
        let mut sample: Vec<_> = observed.iter().map(|&i| x[i]).collect();
        let med = median(&mut sample);
        for v in &mut sample {
            *v = (*v - med).abs();
        }
        let mad = 1.4826 * median(&mut sample);
        if mad > 0. {
            let delta = self.limit * mad;
            for v in &mut x {
                *v = v.clamp(med - delta, med + delta);
            }
        }
        if x.iter().any(|v| !v.is_finite()) {
            self.impute(&mut x, size, &observed, med);
        }
        // Masked NumPy reductions operate on packed arrays. Pairwise summation
        // matters for nearly constant large descriptors at the SD threshold.
        sample.clear();
        sample.extend(self.rows.iter().map(|&i| x[i]));
        let avg = pairwise(&sample) / sample.len() as f64;
        for v in &mut sample {
            *v = (*v - avg).powi(2);
        }
        let sd = (pairwise(&sample) / sample.len() as f64).sqrt();
        if sd > 1e-12 {
            for (v, &i) in sample.iter_mut().zip(&self.rows) {
                *v = x[i] * self.cap[i];
            }
            let mean = pairwise(&sample) / self.cap_sum;
            for v in &mut x {
                *v = (*v - mean) / sd;
            }
        } else {
            x.fill(0.);
        }
        x
    }

    fn orthogonalize(&self, mut x: Vec<f64>, size: &[f64], beta: Option<&[f64]>) -> Vec<f64> {
        let k = if beta.is_some() { 3 } else { 2 };
        let mut gram = DMatrix::zeros(k, k);
        let mut rhs = DVector::zeros(k);
        let mean = (self.rows.iter().map(|&i| self.cap[i].sqrt()).sum::<f64>()
            / self.rows.len() as f64)
            .max(1e-30);
        let row = |i: usize| [1., size[i], beta.map_or(0., |b| b[i])];
        for &i in &self.rows {
            let a = row(i);
            let w = self.cap[i].sqrt() / mean;
            for j in 0..k {
                rhs[j] += a[j] * w * x[i];
                for l in 0..=j {
                    gram[(j, l)] += a[j] * w * a[l];
                }
            }
        }
        gram.fill_upper_triangle_with_lower_triangle();
        let coef = normal_solve(gram, &rhs, 1e-18).unwrap_or_else(|| {
            let root = |r: usize| (self.cap[self.rows[r]].sqrt() / mean).sqrt();
            let a = DMatrix::from_fn(self.rows.len(), k, |r, j| row(self.rows[r])[j] * root(r));
            let y = DVector::from_fn(self.rows.len(), |r, _| x[self.rows[r]] * root(r));
            least_squares(a, &y)
        });
        for (i, v) in x.iter_mut().enumerate() {
            *v -= coef.iter().zip(row(i)).map(|(c, a)| c * a).sum::<f64>();
        }
        x
    }
}

pub struct ExposureBatch<'a> {
    pub n: usize,
    pub t: usize,
    pub raw_cap: &'a [f64],
    pub listed: &'a [bool],
    pub suspended: &'a [bool],
    pub ages: &'a [i32],
    pub industries: &'a [i64],
    pub codes: &'a [i64],
    pub pb: &'a [f64],
    pub pe: &'a [f64],
    // Per day: beta, hsigma, dastd, momentum, cmra, three turnover sums.
    pub descriptors: &'a [f64],
    pub counts: &'a [i64],
    pub external: &'a [f64],
    pub extra: usize,
    pub min_age: i32,
    pub min_days: i64,
    pub limit: f64,
}

type DayOutput<'a> = ((&'a mut [f64], &'a mut [bool]), &'a mut [f64]);

pub type Exposures = (Vec<f64>, Vec<bool>, Vec<f64>);
impl ExposureBatch<'_> {
    pub fn compute(&self, threads: usize) -> Result<Exposures, String> {
        let (t, n) = (self.t, self.n);
        let len = t * n;
        if n == 0
            || [
                self.raw_cap.len(),
                self.listed.len(),
                self.suspended.len(),
                self.ages.len(),
                self.industries.len(),
                self.pb.len(),
                self.pe.len(),
            ] != [len; 7]
            || self.descriptors.len() != len * 8
            || self.counts.len() != len * 3
            || self.external.len() != len * self.extra
            || !self.limit.is_finite()
            || self.limit <= 0.
        {
            return Err("Invalid exposure inputs".into());
        }
        let lookup: HashMap<_, _> = self
            .codes
            .iter()
            .enumerate()
            .map(|(i, &code)| (code, i))
            .collect();
        let ng = self.codes.len() + 1;
        let k = 1 + ng + 8 + self.extra;
        let mut design = vec![0.; len * k];
        let mut estimation = vec![false; len];
        let mut caps = vec![0.; len];
        let run = |(day, ((b, est), cap)): (usize, DayOutput<'_>)| {
            let start = day * n;
            let mut raw_size = vec![f64::NAN; n];
            let mut groups = Vec::with_capacity(n);
            for j in 0..n {
                let i = start + j;
                let raw = self.raw_cap[i];
                let ok = raw.is_finite() && raw > 0.;
                cap[j] = if ok { raw } else { 1. };
                if ok {
                    raw_size[j] = raw.ln();
                }
                est[j] = ok && self.listed[i] && !self.suspended[i] && self.ages[i] >= self.min_age;
                groups.push(*lookup.get(&self.industries[i]).unwrap_or(&(ng - 1)));
            }
            let mut rows: Vec<_> = (0..n).filter(|&j| est[j]).collect();
            if rows.is_empty() {
                rows.extend((0..n).filter(|&j| self.listed[start + j]));
            }
            if rows.is_empty() {
                rows.extend(0..n);
            }
            let cap_sum = pairwise(&rows.iter().map(|&i| cap[i]).collect::<Vec<_>>());
            let fit = CrossSection {
                cap_sum,
                cap,
                groups,
                rows,
                ng,
                limit: self.limit,
            };
            let size = fit.norm(raw_size, None);
            let norm = |x| fit.norm(x, Some(&size));
            let raw = |j: usize| &self.descriptors[start * 8 + j * n..][..n];
            let beta = norm(raw(0).to_vec());
            let momentum = norm(raw(3).to_vec());
            let mut residual = vec![0.; n];
            for (j, w) in [(2, 0.74), (4, 0.16), (1, 0.10)] {
                for (a, v) in residual.iter_mut().zip(norm(raw(j).to_vec())) {
                    *a += w * v;
                }
            }
            let residual = norm(fit.orthogonalize(residual, &size, Some(&beta)));
            let nonlinear =
                norm(fit.orthogonalize(size.iter().map(|v| v.powi(3)).collect(), &size, None));
            let mut liq = vec![0.; n];
            for (j, (window, w)) in [(21, 0.35), (63, 0.35), (252, 0.30)]
                .into_iter()
                .enumerate()
            {
                let count = &self.counts[start * 3 + j * n..][..n];
                let values = raw(j + 5)
                    .iter()
                    .zip(count)
                    .map(|(&sum, &count)| {
                        let total = sum * 21. / count.max(1) as f64;
                        if count < window.min(self.min_days) || total <= 0. {
                            f64::NAN
                        } else {
                            total.max(1e-30).ln()
                        }
                    })
                    .collect();
                for (a, v) in liq.iter_mut().zip(norm(values)) {
                    *a += w * v;
                }
            }
            let liquidity = norm(fit.orthogonalize(liq, &size, None));
            let inverse = |field: &[f64]| {
                norm(
                    field[start..start + n]
                        .iter()
                        .map(|&v| {
                            if v != 0. && v.is_finite() {
                                1. / v
                            } else {
                                f64::NAN
                            }
                        })
                        .collect(),
                )
            };
            let book = inverse(self.pb);
            let earnings = inverse(self.pe);
            let mut styles = vec![
                size, beta, momentum, residual, nonlinear, liquidity, book, earnings,
            ];
            for j in 0..self.extra {
                let values = (0..n)
                    .map(|i| self.external[(start + i) * self.extra + j])
                    .collect();
                styles.push(fit.norm(values, Some(&styles[0])));
            }
            for (j, row) in b.chunks_exact_mut(k).enumerate() {
                row[0] = 1.;
                row[1 + fit.groups[j]] = 1.;
                for (v, style) in row[1 + ng..].iter_mut().zip(&styles) {
                    *v = style[j];
                }
            }
        };
        if threads == 1 || t == 1 {
            design
                .chunks_mut(n * k)
                .zip(estimation.chunks_mut(n))
                .zip(caps.chunks_mut(n))
                .enumerate()
                .for_each(run);
        } else {
            pool(threads)?.install(|| {
                design
                    .par_chunks_mut(n * k)
                    .zip(estimation.par_chunks_mut(n))
                    .zip(caps.par_chunks_mut(n))
                    .enumerate()
                    .for_each(run)
            });
        }
        Ok((design, estimation, caps))
    }
}
