//! Cross-sectional fits and factor covariance estimates.
use nalgebra::{DMatrix, DVector};

// NumPy's contiguous add.reduce uses eight lanes and recursively splits at 128.
pub(crate) fn pairwise<T>(x: &[T]) -> T
where
    T: Copy + Default + std::ops::Neg<Output = T> + std::ops::Add<Output = T> + std::ops::AddAssign,
{
    if x.len() < 8 {
        return x.iter().copied().fold(-T::default(), |a, b| a + b);
    }
    if x.len() > 128 {
        let mid = (x.len() / 2) & !7;
        return pairwise(&x[..mid]) + pairwise(&x[mid..]);
    }
    let mut a: [T; 8] = x[..8].try_into().unwrap();
    let mut blocks = x[8..].chunks_exact(8);
    for block in blocks.by_ref() {
        for j in 0..8 {
            a[j] += block[j];
        }
    }
    let sum = ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]));
    blocks.remainder().iter().copied().fold(sum, |a, b| a + b)
}

pub(crate) fn least_squares(x: DMatrix<f64>, y: &DVector<f64>) -> DVector<f64> {
    // Orthogonal reduction retains small singular values that normal equations
    // would square away. Only the small triangular factor needs singular vectors.
    let (a, target) = if x.nrows() > x.ncols() {
        let n = x.ncols();
        let qr = x.qr();
        let mut qty = y.clone();
        qr.q_tr_mul(&mut qty);
        (qr.r(), qty.rows(0, n).into_owned())
    } else {
        (x, y.clone())
    };
    let svd = a.svd(true, true);
    let cutoff = svd.singular_values.max() * 1e-12;
    svd.solve(&target, cutoff).expect("SVD vectors requested")
}

pub(crate) fn normal_solve(
    gram: DMatrix<f64>,
    rhs: &DVector<f64>,
    tol: f64,
) -> Option<DVector<f64>> {
    let eigen = gram.symmetric_eigenvalues();
    if eigen.min() > eigen.max() * tol {
        Some(gram.cholesky()?.solve(rhs))
    } else {
        None
    }
}

pub struct SpecificVariance<'a> {
    pub base: &'a [f64],
    pub corr0: &'a [f64],
    pub corrnw: &'a [f64],
    pub count: &'a [i64],
    pub b: &'a [f64],
    pub k: usize,
    pub cap: &'a [f64],
    pub estimation: &'a [bool],
    pub floor: f64,
    pub cold: f64,
    pub days: usize,
    pub shrinkage: f64,
}

impl SpecificVariance<'_> {
    /// Country and mutually exclusive industries are exactly collinear. Compress
    /// their weighted design orthogonally before the SVD. Each industry's mean
    /// supplies one row. Within-industry deviations have only style columns, so
    /// their QR is narrow, even for a market with many industries.
    fn industry_svd(&self, rows: &[usize], weights: &[f64], vol: &[f64]) -> Option<DVector<f64>> {
        let k = self.k;
        let mut groups = k - 1;
        for &i in rows {
            let row = &self.b[i * k..(i + 1) * k];
            if row[0] != 1. {
                return None;
            }
            groups = row[1..=groups]
                .iter()
                .take_while(|&&x| x == 0. || x == 1.)
                .count();
            if groups == 0 {
                return None;
            }
        }
        let styles = k - 1 - groups;
        let mut membership = Vec::with_capacity(rows.len());
        let mut totals = vec![0.; groups];
        // The last column is the response; it undergoes the same row operations.
        let mut means = DMatrix::<f64>::zeros(groups, styles + 1);
        for (&i, &w) in rows.iter().zip(weights) {
            let row = &self.b[i * k..(i + 1) * k];
            let mut ones = row[1..=groups]
                .iter()
                .enumerate()
                .filter(|(_, v)| **v != 0.);
            let g = ones.next()?.0;
            if ones.next().is_some() {
                return None;
            }
            membership.push(g);
            totals[g] += w;
            for j in 0..styles {
                means[(g, j)] += w * row[1 + groups + j];
            }
            means[(g, styles)] += w * vol[i].ln();
        }
        for g in 0..groups {
            if totals[g] > 0. {
                for j in 0..=styles {
                    means[(g, j)] /= totals[g];
                }
            }
        }
        let centered = DMatrix::from_fn(rows.len(), styles + 1, |r, j| {
            let i = rows[r];
            let value = if j == styles {
                vol[i].ln()
            } else {
                self.b[i * k + 1 + groups + j]
            };
            weights[r].sqrt() * (value - means[(membership[r], j)])
        });
        let residual = centered.qr().r();
        let mut a = DMatrix::zeros(groups + residual.nrows(), k);
        let mut y = DVector::zeros(a.nrows());
        for g in 0..groups {
            let root = totals[g].sqrt();
            a[(g, 0)] = root;
            a[(g, 1 + g)] = root;
            for j in 0..styles {
                a[(g, 1 + groups + j)] = root * means[(g, j)];
            }
            y[g] = root * means[(g, styles)];
        }
        for r in 0..residual.nrows() {
            for j in 0..styles {
                a[(groups + r, 1 + groups + j)] = residual[(r, j)];
            }
            y[groups + r] = residual[(r, styles)];
        }
        Some(least_squares(a, &y))
    }

    fn structural_fit(&self, rows: &[usize], vol: &[f64]) -> DVector<f64> {
        let k = self.k;
        let mut gram = DMatrix::zeros(k, k);
        let mut rhs = DVector::zeros(k);
        let mean = rows.iter().map(|&i| self.cap[i].sqrt()).sum::<f64>() / rows.len() as f64;
        let mut nz = Vec::with_capacity(k);
        for &i in rows {
            let w = self.cap[i].sqrt() / mean;
            let y = vol[i].ln();
            nz.clear();
            nz.extend(
                self.b[i * k..(i + 1) * k]
                    .iter()
                    .copied()
                    .enumerate()
                    .filter(|(_, v)| *v != 0.),
            );
            for (pos, &(a, x)) in nz.iter().enumerate() {
                rhs[a] += w * x * y;
                for &(b, z) in &nz[pos..] {
                    gram[(b, a)] += w * x * z;
                }
            }
        }
        gram.fill_upper_triangle_with_lower_triangle();
        normal_solve(gram, &rhs, 1e-12).unwrap_or_else(|| {
            let weights: Vec<_> = rows.iter().map(|&i| self.cap[i].sqrt() / mean).collect();
            if let Some(coef) = self.industry_svd(rows, &weights, vol) {
                return coef;
            }
            let root: Vec<_> = rows
                .iter()
                .map(|&i| (self.cap[i].sqrt() / mean).sqrt())
                .collect();
            let x = DMatrix::from_fn(rows.len(), k, |r, j| self.b[rows[r] * k + j] * root[r]);
            let y = DVector::from_fn(rows.len(), |r, _| vol[rows[r]].ln() * root[r]);
            least_squares(x, &y)
        })
    }

    pub fn compute(&self) -> Result<Vec<f64>, String> {
        let n = self.base.len();
        if [
            self.corr0.len(),
            self.corrnw.len(),
            self.count.len(),
            self.cap.len(),
            self.estimation.len(),
        ] != [n; 5]
            || self.k == 0
            || n.checked_mul(self.k) != Some(self.b.len())
            || self.days == 0
        {
            return Err("Invalid specific variance dimensions".into());
        }
        let mut eligible: Vec<_> = (0..n)
            .filter(|&i| self.estimation[i] && self.cap[i].is_finite() && self.cap[i] > 0.)
            .collect();
        let rows: Vec<_> = eligible
            .iter()
            .copied()
            .filter(|&i| self.count[i] >= self.days as i64 && self.base[i] > self.floor)
            .collect();
        let mut vol: Vec<_> = (0..n)
            .map(|i| {
                let adj = if self.corr0[i] > self.floor {
                    self.corrnw[i] / self.corr0[i]
                } else {
                    1.
                };
                (self.base[i] * adj).max(self.floor).sqrt()
            })
            .collect();
        let mut structural = vec![self.cold.sqrt(); n];
        if rows.len() >= 2 {
            let coef = self.structural_fit(&rows, &vol);
            for (fit, row) in structural.iter_mut().zip(self.b.chunks_exact(self.k)) {
                *fit = row.iter().zip(coef.iter()).map(|(x, c)| x * c).sum();
            }
            let bias = rows
                .iter()
                .map(|&i| (vol[i].ln() - structural[i]).exp())
                .sum::<f64>()
                / rows.len() as f64;
            for v in &mut structural {
                *v = bias * v.clamp(-20., 5.).exp();
            }
        }
        for i in 0..n {
            let g = if self.base[i] <= self.floor {
                0.
            } else {
                (self.count[i] as f64 / self.days as f64).min(1.)
            };
            vol[i] = g * vol[i] + (1. - g) * structural[i];
        }
        eligible.sort_by(|&i, &j| self.cap[i].total_cmp(&self.cap[j]));
        let groups = 10.min(eligible.len());
        let mut start = 0;
        for g in 0..groups {
            let len = eligible.len() / groups + usize::from(g < eligible.len() % groups);
            let ix = &eligible[start..start + len];
            start += len;
            let mean = ix.iter().map(|&i| vol[i] * self.cap[i]).sum::<f64>()
                / ix.iter().map(|&i| self.cap[i]).sum::<f64>();
            let spread =
                (ix.iter().map(|&i| (vol[i] - mean).powi(2)).sum::<f64>() / len as f64).sqrt();
            for &i in ix {
                let distance = self.shrinkage * (vol[i] - mean).abs();
                let w = distance / (spread + distance).max(1e-30);
                vol[i] = w * mean + (1. - w) * vol[i];
            }
        }
        for v in &mut vol {
            *v = (*v * *v).max(self.floor);
        }
        Ok(vol)
    }
}

fn weighted_columns(x: &[f64], t: usize, k: usize, half_life: f64) -> DMatrix<f64> {
    let w: Vec<_> = (0..t)
        .map(|i| (-((t - 1 - i) as f64) / half_life).exp2())
        .collect();
    let mut result = DMatrix::zeros(t, k);
    for j in 0..k {
        let mut sum = 0.;
        let mut mean = 0.;
        for (i, &weight) in w.iter().enumerate() {
            let v = x[i * k + j];
            if v.is_finite() {
                sum += weight;
                mean += weight * v;
            }
        }
        if sum == 0. {
            continue;
        }
        mean /= sum;
        for (i, z) in result.column_mut(j).iter_mut().enumerate() {
            let v = x[i * k + j];
            if v.is_finite() {
                *z = (v - mean) * (w[i] / sum).sqrt();
            }
        }
    }
    result
}

pub fn factor_covariance(
    x: &[f64],
    t: usize,
    k: usize,
    vol_h: f64,
    corr_h: f64,
    vol_lags: usize,
    corr_lags: usize,
) -> Result<Vec<f64>, String> {
    if k == 0
        || t.checked_mul(k) != Some(x.len())
        || vol_lags >= t
        || corr_lags >= t
        || !(vol_h > 0. && corr_h > 0.)
    {
        return Err("Invalid factor covariance dimensions, half-life or lag".into());
    }
    let corr = weighted_columns(x, t, k, corr_h);
    let mut f = corr.tr_mul(&corr);
    for lag in 1..=corr_lags {
        let cross = corr.rows(lag, t - lag).tr_mul(&corr.rows(0, t - lag));
        f += (cross.transpose() + cross) * (1. - lag as f64 / (corr_lags + 1) as f64);
    }
    let vol = weighted_columns(x, t, k, vol_h);
    let scale: Vec<_> = (0..k)
        .map(|j| {
            let z = vol.column(j);
            let mut var = z.dot(&z);
            for lag in 1..=vol_lags {
                var += 2.
                    * (1. - lag as f64 / (vol_lags + 1) as f64)
                    * z.rows(lag, t - lag).dot(&z.rows(0, t - lag));
            }
            var.max(0.).sqrt() / f[(j, j)].max(1e-30).sqrt()
        })
        .collect();
    for j in 0..k {
        for i in 0..k {
            f[(i, j)] *= scale[i] * scale[j];
        }
    }
    let eig = f.symmetric_eigen();
    let positive = DMatrix::from_diagonal(&eig.eigenvalues.map(|v| v.max(0.)));
    let out = &eig.eigenvectors * positive * eig.eigenvectors.transpose();
    Ok(((out.transpose() + out) * 0.5).as_slice().to_vec())
}
