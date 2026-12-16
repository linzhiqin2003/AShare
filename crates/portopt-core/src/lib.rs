#![forbid(unsafe_code)]
//! Independent numerical kernels. All array inputs use row-major layout.

pub mod exposures;
pub mod moments;
pub mod risk;
pub mod rolling;

use clarabel::algebra::CscMatrix;
pub type SparseMatrix = CscMatrix<f64>;
use clarabel::solver::*;
use nalgebra::{DMatrix, DVector};
use rayon::prelude::*;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

static NUM_THREADS: AtomicUsize = AtomicUsize::new(0);

pub fn set_num_threads(threads: usize) {
    NUM_THREADS.store(threads, Ordering::Relaxed);
}
pub fn get_num_threads() -> usize {
    match NUM_THREADS.load(Ordering::Relaxed) {
        0 => available_threads(),
        n => n,
    }
}

pub fn available_threads() -> usize {
    std::thread::available_parallelism().map_or(1, usize::from)
}

pub fn pool(threads: usize) -> Result<Arc<rayon::ThreadPool>, String> {
    let count = if threads == 0 {
        get_num_threads()
    } else {
        threads
    };
    // Keep frequently interleaved widths hot. After 16 calls without reuse,
    // retire a width even when the caller has settled on a single pool.
    // Eviction drops only the cache's Arc, never an in-flight installation.
    type Entry = (u8, Arc<rayon::ThreadPool>);
    static POOLS: Mutex<Vec<Entry>> = Mutex::new(Vec::new());
    let mut pools = POOLS.lock().unwrap_or_else(|e| e.into_inner());
    let pool = if let Some(i) = pools
        .iter()
        .position(|(_, p)| p.current_num_threads() == count)
    {
        if pools.len() == 1 {
            return Ok(Arc::clone(&pools[i].1));
        }
        pools.remove(i).1
    } else {
        Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(count)
                .build()
                .map_err(|e| e.to_string())?,
        )
    };
    let mut workers = pool.current_num_threads();
    pools.retain_mut(|(age, p)| {
        *age += 1;
        if *age >= 16 {
            return false;
        }
        workers += p.current_num_threads();
        true
    });
    // Hard bound during a burst. A wider pool may occupy the cache alone.
    while workers > 64 && !pools.is_empty() {
        workers -= pools.remove(0).1.current_num_threads();
    }
    pools.push((0, Arc::clone(&pool)));
    Ok(pool)
}

pub fn ew_variance(
    x: &[f64],
    t: usize,
    n: usize,
    half_life: f64,
    lags: usize,
    threads: usize,
) -> Result<Vec<f64>, String> {
    let weights: Vec<f64> = (0..t)
        .map(|i| (-((t - 1 - i) as f64) / half_life).exp2())
        .collect();
    Ok(pool(threads)?.install(|| {
        if lags == 0 && n >= 512 && t >= 128 && half_life > 0. {
            let full = weights.iter().sum::<f64>();
            // Allocate at most one set of normalized weights, and only
            // when some column would have needed the old temporary vector.
            let scales = OnceLock::new();
            return (0..n)
                .into_par_iter()
                .map(|j| unlagged_column(x, n, j, &weights, full, &scales))
                .collect();
        }
        (0..n)
            .into_par_iter()
            .map(|j| column_variance(x, n, j, &weights, lags))
            .collect()
    }))
}

fn column_totals(x: &[f64], n: usize, j: usize, weights: &[f64]) -> (f64, f64) {
    let t = weights.len();
    let mut sum = 0.;
    let mut mean = 0.;
    for i in 0..t {
        let v = x[i * n + j];
        if v.is_finite() {
            sum += weights[i];
            mean += weights[i] * v;
        }
    }
    (sum, mean)
}

fn unlagged_column(
    x: &[f64],
    n: usize,
    j: usize,
    weights: &[f64],
    full: f64,
    scales: &OnceLock<Vec<f64>>,
) -> f64 {
    fn squared_sum(
        x: &[f64],
        n: usize,
        j: usize,
        mean: f64,
        weights: &[f64],
        scale: impl Fn(f64) -> f64,
    ) -> f64 {
        weights
            .iter()
            .enumerate()
            .map(|(i, &w)| {
                let v = x[i * n + j];
                let z = if v.is_finite() {
                    (v - mean) * scale(w)
                } else {
                    0.
                };
                z * z
            })
            .sum::<f64>()
            .max(0.)
    }

    let (sum, numerator) = column_totals(x, n, j, weights);
    if sum == 0. {
        return 0.;
    }
    let mean = numerator / sum;
    // An identical denominator is sufficient even if some missing rows
    // have negligible weights. Keep testing each observation in both paths.
    if sum == full {
        let cached = scales.get_or_init(|| weights.iter().map(|&w| (w / full).sqrt()).collect());
        squared_sum(x, n, j, mean, cached, |s| s)
    } else {
        squared_sum(x, n, j, mean, weights, |w| (w / sum).sqrt())
    }
}

fn column_variance(x: &[f64], n: usize, j: usize, weights: &[f64], lags: usize) -> f64 {
    let t = weights.len();
    let (sum, mut mean) = column_totals(x, n, j, weights);
    if sum == 0. {
        return 0.;
    }
    mean /= sum;
    let z: Vec<f64> = (0..t)
        .map(|i| {
            let v = x[i * n + j];
            if v.is_finite() {
                (v - mean) * (weights[i] / sum).sqrt()
            } else {
                0.
            }
        })
        .collect();
    let mut variance = z.iter().map(|v| v * v).sum::<f64>();
    for lag in 1..=lags {
        let cross = (lag..t).map(|i| z[i] * z[i - lag]).sum::<f64>();
        variance += 2. * (1. - lag as f64 / (lags + 1) as f64) * cross;
    }
    variance.max(0.)
}

const BIAS_WIDTH: usize = 512;

#[derive(Clone, Copy, Default)]
struct BiasWindow {
    sum: f64,
    square: f64,
    count: usize,
}

impl BiasWindow {
    fn update<const ADD: bool>(&mut self, value: f64) {
        if value.is_finite() {
            if ADD {
                self.sum += value;
                self.square += value * value;
                self.count += 1;
            } else {
                self.sum -= value;
                self.square -= value * value;
                self.count -= 1;
            }
        }
    }

    fn deviation(&self, window: usize) -> f64 {
        if self.count == window {
            ((self.square - self.sum * self.sum / window as f64) / (window - 1) as f64)
                .max(0.)
                .sqrt()
        } else {
            f64::NAN
        }
    }
}

fn normalized_return(realized: f64, predicted: f64) -> f64 {
    if predicted > 0. {
        realized / predicted
    } else {
        f64::NAN
    }
}

struct BiasPanel<'a> {
    r: &'a [f64],
    p: &'a [f64],
    n: usize,
    window: usize,
    width: usize,
}

impl BiasPanel<'_> {
    fn update<const ADD: bool>(&self, start: usize, states: &mut [BiasWindow]) {
        let range = start..start + states.len();
        let row = self.r[range.clone()].iter().zip(&self.p[range]);
        for (state, (&r, &p)) in states.iter_mut().zip(row) {
            state.update::<ADD>(normalized_return(r, p));
        }
    }

    // Each nalgebra column is one output day. Splitting its rows partitions
    // the assets without a transpose or a second panel of intermediate values.
    fn fill(&self, first: usize, mut dest: nalgebra::DMatrixViewMut<'_, f64>) {
        let width = dest.nrows();
        if width > self.width {
            let mid = width / 2;
            let (left, right) = dest.rows_range_pair_mut(0..mid, mid..);
            rayon::join(|| self.fill(first, left), || self.fill(first + mid, right));
            return;
        }

        let mut states = vec![BiasWindow::default(); width];
        for i in 0..self.window - 1 {
            self.update::<true>(i * self.n + first, &mut states);
        }
        for (i, mut day) in dest.column_iter_mut().enumerate() {
            // Recompute the same ratio on eviction instead of keeping a ring
            // of window * width observations per task.
            if i > 0 {
                self.update::<false>((i - 1) * self.n + first, &mut states);
            }
            self.update::<true>((i + self.window - 1) * self.n + first, &mut states);
            for (value, state) in day.iter_mut().zip(states.iter()) {
                *value = state.deviation(self.window);
            }
        }
    }
}

pub fn rolling_bias(
    r: &[f64],
    p: &[f64],
    t: usize,
    n: usize,
    window: usize,
    threads: usize,
) -> Result<Vec<f64>, String> {
    let pool = pool(threads)?;
    if n >= 512 && t >= 128 && (2..=t).contains(&window) {
        let rows = t - window + 1;
        let mut out = vec![0.; rows * n];
        let panel = BiasPanel {
            r,
            p,
            n,
            window,
            width: n.div_ceil(pool.current_num_threads()).clamp(16, BIAS_WIDTH),
        };
        pool.install(|| {
            panel.fill(0, nalgebra::DMatrixViewMut::from_slice(&mut out, n, rows));
        });
        return Ok(out);
    }
    let columns: Vec<Vec<f64>> = pool.install(|| {
        (0..n)
            .into_par_iter()
            .map(|j| {
                let mut state = BiasWindow::default();
                let mut ring = vec![f64::NAN; window];
                let mut out = Vec::with_capacity(t - window + 1);
                for i in 0..t {
                    let idx = i % window;
                    state.update::<false>(ring[idx]);
                    let v = normalized_return(r[i * n + j], p[i * n + j]);
                    ring[idx] = v;
                    state.update::<true>(v);
                    if i + 1 >= window {
                        out.push(state.deviation(window));
                    }
                }
                out
            })
            .collect()
    });
    let mut out = vec![0.; (t - window + 1) * n];
    for j in 0..n {
        for i in 0..t - window + 1 {
            out[i * n + j] = columns[j][i];
        }
    }
    Ok(out)
}

pub struct RegressionInput<'a> {
    pub returns: &'a [f64],
    pub exposures: &'a [f64],
    pub cap: &'a [f64],
    pub estimation: &'a [bool],
    pub t: usize,
    pub n: usize,
    pub k: usize,
    pub varying: bool,
    pub industries: &'a [usize],
}

pub fn regress(
    input: &RegressionInput<'_>,
    threads: usize,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    let results: Vec<(Vec<f64>, Vec<f64>)> = pool(threads)?.install(|| {
        (0..input.t)
            .into_par_iter()
            .map(|day| {
                let (n, k) = (input.n, input.k);
                let r = &input.returns[day * n..(day + 1) * n];
                let cap = &input.cap[day * n..(day + 1) * n];
                let est = &input.estimation[day * n..(day + 1) * n];
                let offset = if input.varying { day * n * k } else { 0 };
                let b = &input.exposures[offset..offset + n * k];
                let mut gram_full = vec![0.0f64; k * k];
                let mut rhs_full = vec![0.0f64; k];
                let mut has_col = vec![false; k];
                let mut constraint = vec![0.0f64; k];
                let mut valid_rows: Vec<(usize, f64)> = Vec::with_capacity(n);
                let mut weight_sum = 0.;
                for i in 0..n {
                    if est[i]
                        && r[i].is_finite()
                        && cap[i].is_finite()
                        && cap[i] > 0.
                        && b[i * k..(i + 1) * k].iter().all(|v| v.is_finite())
                    {
                        let sw = cap[i].sqrt();
                        weight_sum += sw;
                        valid_rows.push((i, sw));
                    }
                }
                let mean = weight_sum / (valid_rows.len() as f64).max(1.);
                let inv_mean = 1.0 / mean;
                let mut nz: Vec<(usize, f64)> = Vec::with_capacity(k);
                for &(i, sw) in &valid_rows {
                    let w = sw * inv_mean;
                    let ri = r[i];
                    let row_b = &b[i * k..(i + 1) * k];
                    nz.clear();
                    for (j, &val) in row_b.iter().enumerate() {
                        if val != 0.0 {
                            has_col[j] = true;
                            nz.push((j, val));
                        }
                    }
                    for (a_idx, &(ja, va)) in nz.iter().enumerate() {
                        let wva = w * va;
                        rhs_full[ja] += wva * ri;
                        let row_g = &mut gram_full[ja * k..(ja + 1) * k];
                        for &(jb, vb) in &nz[a_idx..] {
                            row_g[jb] += wva * vb;
                        }
                    }
                    for &j in input.industries {
                        let val = row_b[j];
                        if val != 0.0 {
                            constraint[j] += cap[i] * val;
                        }
                    }
                }
                // Remove empty columns before checking the constrained normal system.
                let active: Vec<usize> = (0..k).filter(|&j| has_col[j]).collect();
                let q = active.len();
                let c = DVector::from_fn(q, |j, _| constraint[active[j]]);
                let norm = c.norm();
                let size = q + usize::from(norm > 0.);
                let mut system = DMatrix::zeros(size, size);
                let mut target = DVector::zeros(size);
                for (a, &ja) in active.iter().enumerate() {
                    target[a] = rhs_full[ja];
                    for (b_col, &jb) in active.iter().enumerate().skip(a) {
                        let val = gram_full[ja * k + jb];
                        system[(a, b_col)] = val;
                        system[(b_col, a)] = val;
                    }
                }
                if norm > 0. {
                    for j in 0..q {
                        system[(j, q)] = c[j] / norm;
                        system[(q, j)] = c[j] / norm;
                    }
                }
                // `system` is exact real symmetric, so its singular values equal |eigenvalues|.
                let well_conditioned = if q == 0 {
                    false
                } else {
                    let evs = system.symmetric_eigenvalues();
                    let (mut min_sv, mut max_sv) = (f64::INFINITY, 0.0f64);
                    for &v in evs.iter() {
                        let a = v.abs();
                        if a < min_sv {
                            min_sv = a;
                        }
                        if a > max_sv {
                            max_sv = a;
                        }
                    }
                    min_sv > max_sv * 1e-12
                };
                let normal = if well_conditioned {
                    system.full_piv_lu().solve(&target)
                } else {
                    None
                };
                let beta = if let Some(solution) = normal {
                    solution.rows(0, q).into_owned()
                } else if q == 0 {
                    DVector::zeros(0)
                } else {
                    // Rare rank-deficient fallback: materialize weighted active design for SVD.
                    let m = valid_rows.len();
                    let mut x = DMatrix::zeros(m, q);
                    let mut response = DVector::zeros(m);
                    for (row_idx, &(i, sw)) in valid_rows.iter().enumerate() {
                        let root = (sw * inv_mean).sqrt();
                        response[row_idx] = r[i] * root;
                        let row_b = &b[i * k..(i + 1) * k];
                        for (a, &ja) in active.iter().enumerate() {
                            x[(row_idx, a)] = row_b[ja] * root;
                        }
                    }
                    // Orthogonal Householder null space preserves the minimum-norm solution.
                    let transform = if norm > 0. {
                        let pivot = (0..q)
                            .max_by(|&i, &j| c[i].abs().total_cmp(&c[j].abs()))
                            .unwrap();
                        let mut v = &c / norm;
                        v[pivot] += if c[pivot] >= 0. { 1. } else { -1. };
                        v /= v.norm();
                        let h = DMatrix::identity(q, q) - 2. * &v * v.transpose();
                        let free: Vec<usize> = (0..q).filter(|&j| j != pivot).collect();
                        DMatrix::from_fn(q, q - 1, |i, j| h[(i, free[j])])
                    } else {
                        DMatrix::identity(q, q)
                    };
                    if transform.ncols() == 0 {
                        DVector::zeros(q)
                    } else {
                        let svd = (&x * &transform).svd(true, true);
                        let threshold = svd.singular_values.max() * 1e-12;
                        &transform
                            * svd
                                .solve(&response, threshold)
                                .expect("SVD vectors requested")
                    }
                };
                let mut coef = vec![0.; k];
                for (j, &column) in active.iter().enumerate() {
                    coef[column] = beta[j];
                }
                let residual = (0..n)
                    .map(|i| {
                        let row_b = &b[i * k..(i + 1) * k];
                        let mut fit = 0.0;
                        for (j, &val) in row_b.iter().enumerate() {
                            if val != 0.0 {
                                fit += val * coef[j];
                            }
                        }
                        r[i] - fit
                    })
                    .collect();
                (coef, residual)
            })
            .collect()
    });
    let mut factors = Vec::with_capacity(input.t * input.k);
    let mut residuals = Vec::with_capacity(input.t * input.n);
    for (f, r) in results {
        factors.extend(f);
        residuals.extend(r);
    }
    Ok((factors, residuals))
}

#[derive(Clone)]
pub struct ConicProblem {
    pub p: CscMatrix<f64>,
    pub q: Vec<f64>,
    pub a: CscMatrix<f64>,
    pub b: Vec<f64>,
    pub cones: Vec<(u8, usize)>,
}
pub type SolveResult = (Vec<f64>, String, f64, f64, f64, f64, u32, Vec<String>);

fn solve_refs(
    p: &CscMatrix<f64>,
    q: &[f64],
    a: &CscMatrix<f64>,
    b: &[f64],
    cone_specs: &[(u8, usize)],
    tolerance: f64,
) -> Result<SolveResult, String> {
    let cones: Vec<SupportedConeT<f64>> = cone_specs
        .iter()
        .map(|&(kind, size)| match kind {
            0 => ZeroConeT(size),
            1 => NonnegativeConeT(size),
            _ => SecondOrderConeT(size),
        })
        .collect();
    let mut statuses = Vec::new();
    let mut result = None;
    for (equilibrate, regularization) in
        [(true, 1e-10), (false, 1e-10), (true, 1e-12), (false, 1e-12)]
    {
        let settings = DefaultSettings {
            verbose: false,
            max_iter: 200,
            tol_gap_abs: tolerance,
            tol_gap_rel: tolerance,
            tol_feas: tolerance,
            max_threads: 1,
            static_regularization_constant: regularization,
            equilibrate_enable: equilibrate,
            ..DefaultSettings::default()
        };
        let mut solver =
            DefaultSolver::new(p, q, a, b, &cones, settings).map_err(|e| e.to_string())?;
        solver.solve();
        let solution = solver.solution;
        let status = solution.status;
        statuses.push(format!("{status:?}"));
        result = Some(solution);
        if matches!(
            status,
            SolverStatus::Solved | SolverStatus::PrimalInfeasible | SolverStatus::DualInfeasible
        ) {
            break;
        }
    }
    let s = result.expect("The numerical configuration list is nonempty");
    Ok((
        s.x,
        format!("{:?}", s.status),
        s.obj_val,
        s.obj_val_dual,
        s.r_prim,
        s.r_dual,
        s.iterations,
        statuses,
    ))
}

pub fn solve(problem: &ConicProblem, tolerance: f64) -> Result<SolveResult, String> {
    solve_refs(
        &problem.p,
        &problem.q,
        &problem.a,
        &problem.b,
        &problem.cones,
        tolerance,
    )
}

pub fn solve_many(
    template: &ConicProblem,
    qs: &[Vec<f64>],
    bs: &[Vec<f64>],
    tolerance: f64,
    threads: usize,
) -> Result<Vec<SolveResult>, String> {
    pool(threads)?.install(|| {
        qs.par_iter()
            .zip(bs.par_iter())
            .map(|(q, b)| solve_refs(&template.p, q, &template.a, b, &template.cones, tolerance))
            .collect()
    })
}

pub fn csc(
    rows: usize,
    cols: usize,
    indptr: Vec<usize>,
    indices: Vec<usize>,
    data: Vec<f64>,
) -> CscMatrix<f64> {
    CscMatrix::new(rows, cols, indptr, indices, data)
}

/// Weighted Gram covariance with Bartlett lag taper. Missing positions stay in time.
pub fn ew_covariance(
    x: &[f64],
    t: usize,
    k: usize,
    half_life: f64,
    lags: usize,
    threads: usize,
) -> Result<Vec<f64>, String> {
    let weights: Vec<f64> = (0..t)
        .map(|i| (-((t - 1 - i) as f64) / half_life).exp2())
        .collect();
    let thread_pool = pool(threads)?;
    let centered: Vec<Vec<f64>> = thread_pool.install(|| {
        (0..k)
            .into_par_iter()
            .map(|j| {
                let mut sum = 0.;
                let mut mean = 0.;
                for i in 0..t {
                    let v = x[i * k + j];
                    if v.is_finite() {
                        sum += weights[i];
                        mean += weights[i] * v;
                    }
                }
                if sum == 0. {
                    return vec![0.; t];
                }
                mean /= sum;
                (0..t)
                    .map(|i| {
                        let v = x[i * k + j];
                        if v.is_finite() {
                            (v - mean) * (weights[i] / sum).sqrt()
                        } else {
                            0.
                        }
                    })
                    .collect()
            })
            .collect()
    });
    let rows: Vec<Vec<f64>> = thread_pool.install(|| {
        (0..k)
            .into_par_iter()
            .map(|i| {
                let a = &centered[i];
                (0..=i)
                    .map(|j| {
                        let b = &centered[j];
                        let mut result = a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
                        for lag in 1..=lags {
                            let cross = (lag..t)
                                .map(|h| a[h] * b[h - lag] + b[h] * a[h - lag])
                                .sum::<f64>();
                            result += (1. - lag as f64 / (lags + 1) as f64) * cross;
                        }
                        result
                    })
                    .collect()
            })
            .collect()
    });
    let mut result = vec![0.; k * k];
    for i in 0..k {
        for j in 0..=i {
            result[i * k + j] = rows[i][j];
            result[j * k + i] = rows[i][j];
        }
    }
    Ok(result)
}

/// Number of moments kept per column by the exponentially weighted window moments.
pub fn ew_moment_count(lags: usize) -> usize {
    3 + 4 * lags
}

/// Exponentially weighted moments of rows `first..=last` of a time ordered `t` by `n`
/// window, built from empty one row at a time (`state = decay * state + terms`), so a
/// segment's value refers to its last row. Values are shifted by `shift` per column.
///
/// Per column, column-major in the result: weight sum, weighted shifted sum and squares;
/// then per lag (1-based) the pair weight, the two pair sums and the cross products,
/// each pair `(i, i - lag)` weighted by its later row and kept only if `i - lag >= floor`.
/// Every term is added with a positive weight: no value is ever subtracted, so window
/// sums assembled from segments carry no cancellation drift.
#[allow(clippy::too_many_arguments)]
pub fn ew_moments_segment(
    window: &[f64],
    t: usize,
    n: usize,
    first: usize,
    last: usize,
    floor: usize,
    shift: &[f64],
    half_life: f64,
    lags: usize,
    threads: usize,
) -> Result<Vec<f64>, String> {
    if window.len() != t * n || shift.len() != n || first > last || last >= t {
        return Err("window, shift or segment bounds have the wrong shape".into());
    }
    let m = ew_moment_count(lags);
    let mut state = vec![0.; n * m];
    pool(threads)?.install(|| {
        state
            .par_chunks_mut(m * moments::TILE)
            .enumerate()
            .for_each(|(tile, out)| {
                let start = tile * moments::TILE;
                let panel = moments::Tile {
                    window,
                    n,
                    start,
                    shift: &shift[start..start + out.len() / m],
                };
                let tile_state = panel.segment(first, last, floor, half_life, lags);
                let width = panel.shift.len();
                for (j, s) in out.chunks_exact_mut(m).enumerate() {
                    for (k, v) in s.iter_mut().enumerate() {
                        *v = tile_state[k * width + j];
                    }
                }
            });
    });
    Ok(state)
}

/// Newey-West variance from window moments with `used` lags (Bartlett weights over
/// `used`), equal in exact arithmetic to `ew_variance` on the same window. Also returns
/// the magnitude of the summed terms, a scale for the cancellation in the result.
pub fn ew_moments_variance(
    state: &[f64],
    n: usize,
    lags: usize,
    used: usize,
    half_life: f64,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    let m = ew_moment_count(lags);
    if state.len() != n * m || used > lags {
        return Err("moment state has the wrong length or too many lags".into());
    }
    let mut variance = vec![0.; n];
    let mut magnitude = vec![0.; n];
    for j in 0..n {
        let s = &state[j * m..(j + 1) * m];
        if s[0] == 0. {
            continue;
        }
        let mean = s[1] / s[0];
        let second = s[2] / s[0];
        let mut v = second - mean * mean;
        let mut size = second + mean * mean;
        for lag in 1..=used {
            let base = 3 + 4 * (lag - 1);
            let (count, later, earlier, cross) = (s[base], s[base + 1], s[base + 2], s[base + 3]);
            let scale = 2.
                * (1. - lag as f64 / (used + 1) as f64)
                * (-(lag as f64) / (2. * half_life)).exp2()
                / s[0];
            v += scale * (cross - mean * (later + earlier) + mean * mean * count);
            size += scale
                * (cross.abs()
                    + mean.abs() * (later.abs() + earlier.abs())
                    + mean * mean * count.abs());
        }
        variance[j] = v;
        magnitude[j] = size;
    }
    Ok((variance, magnitude))
}
