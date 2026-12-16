//! NumPy-order row kernels; deliberately distinct from compensated operators.

/// NumPy's contiguous float64 add reduction (eight lanes, 128-element leaves).
/// The leading positive zero is the ufunc reduction identity.
pub fn sum(x: &[f64]) -> f64 {
    fn pair(x: &[f64]) -> f64 {
        let n = x.len();
        if n < 8 {
            return x.iter().fold(-0.0, |a, b| a + b);
        }
        if n <= 128 {
            let mut r: [f64; 8] = x[..8].try_into().unwrap();
            let end = n - n % 8;
            for block in x[8..end].chunks_exact(8) {
                for j in 0..8 {
                    r[j] += block[j];
                }
            }
            let mut value = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
            for v in &x[end..] {
                value += v;
            }
            value
        } else {
            let half = (n / 2) / 8 * 8;
            pair(&x[..half]) + pair(&x[half..])
        }
    }
    0.0 + pair(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sum_preserves_numpy_tree_and_identity() {
        // At eight lanes, (1e16 + 1) + (-1e16 + 1) rounds to zero,
        // while the remaining four ones sum to 4. Sequential folding gives 5.
        let eight = [1e16, 1.0, -1e16, 1.0, 1.0, 1.0, 1.0, 1.0];
        for (values, expected) in [
            (vec![], 0.0_f64),
            (vec![-0.0], 0.0),
            (vec![-0.0; 8], 0.0),
            (eight[..7].to_vec(), 4.0),
            (eight.to_vec(), 4.0),
            ([eight.as_slice(), &[1.0]].concat(), 5.0),
            (eight.repeat(16), 64.0),
            ([eight.repeat(16), vec![1.0]].concat(), 65.0),
        ] {
            assert_eq!(sum(&values).to_bits(), expected.to_bits());
        }
        assert_eq!(sum(&[f64::NAN]).to_bits(), f64::NAN.to_bits());
    }

    #[test]
    fn grouping_preserves_column_order_for_ties_and_missing() {
        let mut ops = RowOps::default();
        let row = [2.0, 2.0, 1.0, 0.0, -0.0, f64::NAN];
        let mut labels = [-1; 6];
        assert!(ops.groups(&row, &mut labels, 2, true, true));
        assert_eq!(labels, [0, 0, 0, 1, 1, -1]);
        assert!(!ops.groups(&[1.0; 6], &mut labels, 2, true, true));
        assert_eq!(labels, [-1; 6]);
    }

    #[test]
    fn group_scratch_reuse_and_exposure() {
        let mut ops = RowOps::default();
        for _ in 0..2 {
            let mut row = [2.0, 6.0, 3.0, 7.0, 100.0];
            ops.group_demean(&mut row, &[801001, 801001, 801002, 801002, -1]);
            assert_eq!(&row[..4], &[-2.0, 2.0, -2.0, 2.0]);
            assert!(row[4].is_nan());
        }
        assert_eq!(
            ops.exposure(&[0.5, -0.5, 0.0], &[2.0, 6.0, 100.0], &[true, true, false]),
            -2.0
        );
    }

    #[test]
    fn shared_means_retain_full_width_reduction() {
        let mut ops = RowOps::default();
        let pool = [true; 8];
        let risk = [1e16, 1.0, -1e16, 1.0, 0.0, -0.0, f64::NAN, -0.0];
        let held = [1.0, 1.0, 1.0, 1.0, 0.0, -0.0, 0.0, -0.0];
        let mean = ops.exposure_mean(&risk, &pool);
        assert_eq!(mean.to_bits(), 0.0_f64.to_bits());
        assert_eq!(
            ops.exposure_centered(&held, &risk, &pool, mean).to_bits(),
            0.0_f64.to_bits()
        );
        for weights in [held, [-0.0; 8], [0.0; 8], [f64::NAN; 8]] {
            assert_eq!(
                ops.exposure(&weights, &risk, &pool).to_bits(),
                ops.exposure_centered(&weights, &risk, &pool, mean)
                    .to_bits()
            );
        }
    }
}

/// Reusable scratch for exact, single-row NumPy-compatible operations.
#[derive(Default)]
pub struct RowOps {
    temp: Vec<f64>,
    x: Vec<f64>,
    y: Vec<f64>,
    ids: Vec<usize>,
    order: Vec<(u64, usize)>,
    radix: Vec<(u64, usize)>,
    totals: Vec<f64>,
    counts: Vec<usize>,
    touched: Vec<usize>,
}

impl RowOps {
    // Keep all columns, including gaps, in the NumPy reduction tree. Filling
    // a fixed-width slice lets the compiler vectorize the mask and count.
    fn mean(&mut self, row: &[f64]) -> f64 {
        self.temp.resize(row.len(), 0.0);
        let mut count = 0usize;
        for (slot, &v) in self.temp.iter_mut().zip(row) {
            *slot = if v.is_nan() { 0.0 } else { v };
            count += usize::from(!v.is_nan());
        }
        if count > 0 {
            sum(&self.temp) / count as f64
        } else {
            f64::NAN
        }
    }

    pub fn demean(&mut self, row: &mut [f64]) {
        let mean = self.mean(row);
        for v in row {
            *v = if v.is_nan() { *v } else { *v - mean };
        }
    }

    /// Sequential bincount accumulation, preserving column order within groups.
    pub fn group_demean(&mut self, row: &mut [f64], groups: &[i64]) {
        let max = groups.iter().copied().max().unwrap_or(-1);
        if max < 0 {
            row.fill(f64::NAN);
            return;
        }
        let base = groups
            .iter()
            .copied()
            .filter(|&g| g >= 0)
            .min()
            .unwrap_or(0);
        if max - base > 2_000_000 {
            // Large arbitrary labels must not cause an allocation proportional
            // to the label value. This branch keeps each group's addition order.
            let mut groupsums = std::collections::BTreeMap::<i64, (f64, usize)>::new();
            for (&v, &g) in row.iter().zip(groups) {
                if !v.is_nan() && g >= 0 {
                    let e = groupsums.entry(g).or_default();
                    e.0 += v;
                    e.1 += 1;
                }
            }
            for (v, &g) in row.iter_mut().zip(groups) {
                *v = if !v.is_nan() && g >= 0 {
                    let e = groupsums[&g];
                    *v - e.0 / e.1 as f64
                } else {
                    f64::NAN
                };
            }
            return;
        }
        let width = (max - base + 1) as usize;
        if self.totals.len() < width {
            self.totals.resize(width, 0.0);
            self.counts.resize(width, 0);
        }
        for (&v, &g) in row.iter().zip(groups) {
            if !v.is_nan() && g >= 0 {
                let g = (g - base) as usize;
                if self.counts[g] == 0 {
                    self.touched.push(g);
                }
                self.totals[g] += v;
                self.counts[g] += 1;
            }
        }
        for (v, &g) in row.iter_mut().zip(groups) {
            *v = if !v.is_nan() && g >= 0 {
                *v - self.totals[(g - base) as usize] / self.counts[(g - base) as usize] as f64
            } else {
                f64::NAN
            };
        }
        for g in self.touched.drain(..) {
            self.totals[g] = 0.0;
            self.counts[g] = 0;
        }
    }

    pub fn residual(
        &mut self,
        row: &mut [f64],
        vector: &[f64],
        dot: &impl Fn(&[f64], &[f64]) -> f64,
    ) {
        self.x.clear();
        self.y.clear();
        self.ids.clear();
        for (j, (&x, &y)) in row.iter().zip(vector).enumerate() {
            if x.is_finite() && y.is_finite() {
                self.x.push(x);
                self.y.push(y);
                self.ids.push(j);
            }
        }
        row.fill(f64::NAN);
        if self.x.len() < 2 {
            return;
        }
        let mx = sum(&self.x) / self.x.len() as f64;
        let my = sum(&self.y) / self.y.len() as f64;
        for (x, y) in self.x.iter_mut().zip(&mut self.y) {
            *x -= mx;
            *y -= my;
        }
        let den = dot(&self.y, &self.y);
        let beta = if den != 0.0 {
            dot(&self.x, &self.y) / den
        } else {
            0.0
        };
        for ((&j, &x), &y) in self.ids.iter().zip(&self.x).zip(&self.y) {
            let r = x - beta * y;
            row[j] = if r.is_finite() { r } else { f64::NAN };
        }
    }

    /// Stable ordinal grouping; false means too few distinct values.
    pub fn groups(
        &mut self,
        row: &[f64],
        groups: &mut [i64],
        n: usize,
        descending: bool,
        check_distinct: bool,
    ) -> bool {
        self.order.clear();
        groups.fill(-1);
        self.order.extend(
            row.iter()
                .enumerate()
                .filter(|(_, v)| !v.is_nan())
                .map(|(j, &v)| (super::order_key(if descending { -v } else { v }), j)),
        );
        // Input column indices are strictly ascending; stable LSD radix sort preserves
        // ascending column order for ties in O(N).
        super::radix_sort_pairs(&mut self.order, &mut self.radix);
        let count = self.order.len();
        if count == 0 {
            return true;
        }
        if check_distinct
            && (count < n || 1 + self.order.windows(2).filter(|w| w[0].0 != w[1].0).count() < n)
        {
            return false;
        }
        for (rank, &(_, col)) in self.order.iter().enumerate() {
            groups[col] = (rank * n / count) as i64;
        }
        true
    }

    pub fn normalize(&mut self, row: &mut [f64]) {
        let mean = self.mean(row);
        let mut count = 0usize;
        for (v, slot) in row.iter_mut().zip(&mut self.temp) {
            *v = if v.is_nan() { *v } else { *v - mean };
            // Even a non-missing input can become NaN after centering.
            *slot = if v.is_nan() { 0.0 } else { v.abs() };
            count += usize::from(!v.is_nan());
        }
        let total = sum(&self.temp);
        if count >= 2 && total > 0.0 {
            for v in row {
                *v /= total;
            }
        } else {
            row.fill(f64::NAN);
        }
    }

    pub fn exposure(&mut self, held: &[f64], risk: &[f64], universe: &[bool]) -> f64 {
        let mean = self.exposure_mean(risk, universe);
        self.exposure_centered(held, risk, universe, mean)
    }

    pub fn exposure_mean(&mut self, risk: &[f64], universe: &[bool]) -> f64 {
        self.temp.clear();
        let mut count = 0;
        for (&v, &u) in risk.iter().zip(universe) {
            self.temp.push(if u && v.is_finite() {
                count += 1;
                v
            } else {
                0.0
            });
        }
        if count > 0 {
            sum(&self.temp) / count as f64
        } else {
            0.0
        }
    }

    pub fn exposure_centered(
        &mut self,
        held: &[f64],
        risk: &[f64],
        universe: &[bool],
        mean: f64,
    ) -> f64 {
        self.temp.resize(risk.len(), 0.0);
        for (j, v) in self.temp.iter_mut().enumerate() {
            *v = held[j]
                * if universe[j] && risk[j].is_finite() {
                    risk[j] - mean
                } else {
                    0.0
                };
        }
        sum(&self.temp)
    }
}
