//! Evaluation kernels reuse lagged row orderings without materializing lagged panels.
use super::{Panel, correlation};
use rayon::prelude::*;
use std::collections::VecDeque;

fn order(
    pan: Panel<'_>,
    t: usize,
    pairs: &mut Vec<(u64, usize)>,
    radix: &mut Vec<(u64, usize)>,
) -> Vec<usize> {
    pairs.clear();
    pairs.extend(
        (0..pan.n)
            .filter(|&j| pan.x(t * pan.n + j).is_finite())
            .map(|j| (super::order_key(pan.x[t * pan.n + j]), j)),
    );
    super::radix_sort_pairs(pairs, radix);
    pairs.iter().map(|&(_, j)| j).collect()
}
fn labels(
    pan: Panel<'_>,
    t: usize,
    q: usize,
    pairs: &mut Vec<(u64, usize)>,
    radix: &mut Vec<(u64, usize)>,
) -> Vec<usize> {
    pairs.clear();
    pairs.extend(
        (0..pan.n)
            .filter(|&j| pan.x(t * pan.n + j).is_finite())
            .map(|j| (super::order_key(pan.x[t * pan.n + j]), j)),
    );
    super::radix_sort_pairs(pairs, radix);
    let mut labels = vec![usize::MAX; pan.n];
    let count = pairs.len();
    for (i, &(_, j)) in pairs.iter().enumerate() {
        labels[j] = i * q / count;
    }
    labels
}
fn rank_subset(pan: Panel<'_>, t: usize, order: &[usize], common: &[bool], out: &mut [f64]) {
    let mut start = 0;
    let mut preceding = 0;
    while start < order.len() {
        let mut end = start + 1;
        while end < order.len() && pan.x[t * pan.n + order[start]] == pan.x[t * pan.n + order[end]]
        {
            end += 1;
        }
        let count = order[start..end].iter().filter(|&&j| common[j]).count();
        let rank = preceding as f64 + (count + 1) as f64 / 2.;
        for &j in &order[start..end] {
            if common[j] {
                out[j] = rank;
            }
        }
        preceding += count;
        start = end;
    }
}

pub fn autocorr(pan: Panel<'_>, periods: usize, rank: bool) -> Vec<f64> {
    let mut out = vec![f64::NAN; pan.t];
    if pan.t == 0 || pan.n == 0 || periods >= pan.t {
        return out;
    }
    let chunk = pan.t.div_ceil(rayon::current_num_threads());
    out.par_chunks_mut(chunk)
        .enumerate()
        .for_each(|(block, dest)| {
            let start = block * chunk;
            let cached = rank && periods > 0 && periods <= 32.min(chunk);
            let mut pairs = Vec::with_capacity(pan.n);
            let mut radix = Vec::with_capacity(pan.n);
            let mut orders = VecDeque::new();
            if cached {
                for t in start.saturating_sub(periods)..start {
                    orders.push_back(order(pan, t, &mut pairs, &mut radix));
                }
            }
            let mut common = vec![false; pan.n];
            let (mut rx, mut ry) = (vec![0.; pan.n], vec![0.; pan.n]);
            let (mut x, mut y) = (Vec::with_capacity(pan.n), Vec::with_capacity(pan.n));
            for (offset, z) in dest.iter_mut().enumerate() {
                let t = start + offset;
                let now = if rank {
                    order(pan, t, &mut pairs, &mut radix)
                } else {
                    Vec::new()
                };
                if t >= periods {
                    let old = t - periods;
                    for (j, c) in common.iter_mut().enumerate() {
                        *c = pan.x(t * pan.n + j).is_finite() && pan.x(old * pan.n + j).is_finite();
                    }
                    if rank {
                        let previous;
                        let order_old = if periods == 0 {
                            &now
                        } else if cached {
                            orders.front().unwrap()
                        } else {
                            previous = order(pan, old, &mut pairs, &mut radix);
                            &previous
                        };
                        rank_subset(pan, t, &now, &common, &mut rx);
                        rank_subset(pan, old, order_old, &common, &mut ry);
                    }
                    x.clear();
                    y.clear();
                    for (j, &c) in common.iter().enumerate() {
                        if c {
                            x.push(if rank { rx[j] } else { pan.x[t * pan.n + j] });
                            y.push(if rank { ry[j] } else { pan.x[old * pan.n + j] });
                        }
                    }
                    *z = correlation(&x, &y);
                }
                if cached {
                    if orders.len() == periods {
                        orders.pop_front();
                    }
                    orders.push_back(now);
                }
            }
        });
    out
}

pub fn turnover(pan: Panel<'_>, q: usize, periods: usize) -> Vec<f64> {
    let mut out = vec![f64::NAN; pan.t * q];
    if pan.t == 0 || pan.n == 0 || periods >= pan.t {
        return out;
    }
    let chunk = pan.t.div_ceil(rayon::current_num_threads());
    out.par_chunks_mut(chunk * q)
        .enumerate()
        .for_each(|(block, rows)| {
            let start = block * chunk;
            let cached = periods > 0 && periods <= 32.min(chunk);
            let mut pairs = Vec::with_capacity(pan.n);
            let mut radix = Vec::with_capacity(pan.n);
            let mut past = VecDeque::new();
            if cached {
                for t in start.saturating_sub(periods)..start {
                    past.push_back(labels(pan, t, q, &mut pairs, &mut radix));
                }
            }
            let (mut count, mut retained) = (vec![0usize; q], vec![0usize; q]);
            for (offset, row) in rows.chunks_mut(q).enumerate() {
                let t = start + offset;
                let now = labels(pan, t, q, &mut pairs, &mut radix);
                if t >= periods {
                    let previous;
                    let old = if periods == 0 {
                        &now
                    } else if cached {
                        past.front().unwrap()
                    } else {
                        previous = labels(pan, t - periods, q, &mut pairs, &mut radix);
                        &previous
                    };
                    count.fill(0);
                    retained.fill(0);
                    for (j, &g) in now.iter().enumerate() {
                        if g != usize::MAX {
                            count[g] += 1;
                            retained[g] += usize::from(old[j] == g);
                        }
                    }
                    for (g, z) in row.iter_mut().enumerate() {
                        if count[g] > 0 {
                            *z = 1. - retained[g] as f64 / count[g] as f64;
                        }
                    }
                }
                if cached {
                    if past.len() == periods {
                        past.pop_front();
                    }
                    past.push_back(now);
                }
            }
        });
    out
}

/// Each day's valid returns sorted once, for ranking many score panels against them.
/// `order[t * n..t * n + counts[t]]` lists columns with finite, unmasked returns in
/// ascending order; `tied[k]` marks an entry equal to the one before it.
pub struct ReturnOrder {
    pub order: Vec<u32>,
    pub tied: Vec<bool>,
    pub counts: Vec<u32>,
    pub t: usize,
    pub n: usize,
}

pub fn return_order(returns: Panel<'_>) -> ReturnOrder {
    let (t, n) = (returns.t, returns.n);
    let mut order = vec![0u32; t * n];
    let mut tied = vec![false; t * n];
    if n == 0 {
        return ReturnOrder {
            order,
            tied,
            counts: vec![0; t],
            t,
            n,
        };
    }
    let counts = order
        .par_chunks_mut(n)
        .zip(tied.par_chunks_mut(n))
        .enumerate()
        .map_init(
            || (Vec::<(u64, u32)>::new(), Vec::<(u64, u32)>::new()),
            |(pairs, radix), (day, (row, ties))| {
                pairs.clear();
                pairs.extend((0..n).filter_map(|j| {
                    let y = returns.x(day * n + j);
                    y.is_finite().then(|| (super::order_key(y), j as u32))
                }));
                super::radix_sort_pairs(pairs, radix);
                for (k, &(key, j)) in pairs.iter().enumerate() {
                    row[k] = j;
                    ties[k] = k > 0 && pairs[k - 1].0 == key;
                }
                pairs.len() as u32
            },
        )
        .collect();
    ReturnOrder {
        order,
        tied,
        counts,
        t,
        n,
    }
}

#[derive(Default)]
struct OrderedScratch {
    present: Vec<bool>,
    ry: Vec<f64>,
    x: Vec<f64>,
    y: Vec<f64>,
    ids: Vec<(u64, usize)>,
    radix: Vec<(u64, usize)>,
}

/// Daily rank IC against pre-sorted returns; equals `ic(.., rank=true)` bit for bit.
/// Ties among returns are judged within the pairwise-complete subset, exactly as a
/// fresh sort of that subset would judge them.
pub fn rank_ic_ordered(scores: &[f64], returns: &ReturnOrder) -> Vec<f64> {
    let n = returns.n;
    (0..returns.t)
        .into_par_iter()
        .map_init(OrderedScratch::default, |s, day| {
            let row = &scores[day * n..(day + 1) * n];
            let count = returns.counts[day] as usize;
            let order = &returns.order[day * n..day * n + count];
            let tied = &returns.tied[day * n..day * n + count];
            s.present.clear();
            s.present.resize(n, false);
            s.ry.resize(n, 0.);
            // Common columns: finite score and a ranked return (mask already applied).
            let mut common = 0usize;
            for &j in order {
                let j = j as usize;
                let keep = row[j].is_finite();
                s.present[j] = keep;
                common += usize::from(keep);
            }
            // Average ranks over runs of equal returns, counting common columns only.
            let (mut k, mut preceding) = (0, 0usize);
            while k < count {
                let mut end = k + 1;
                while end < count && tied[end] {
                    end += 1;
                }
                let members = order[k..end]
                    .iter()
                    .filter(|&&j| s.present[j as usize])
                    .count();
                let rank = (2 * preceding + members + 1) as f64 / 2.;
                for &j in &order[k..end] {
                    s.ry[j as usize] = rank;
                }
                preceding += members;
                k = end;
            }
            s.x.clear();
            s.y.clear();
            if common > 0 {
                for (j, &value) in row.iter().enumerate() {
                    if s.present[j] {
                        s.x.push(value);
                        s.y.push(s.ry[j]);
                    }
                }
                super::rank_in_place(&mut s.x, &mut s.ids, &mut s.radix, false);
            }
            super::correlation(&s.x, &s.y)
        })
        .collect()
}

/// A conservative, vectorizable check for NumPy-compatible warning handling.
/// Within these bounds products are in [2^-480, 2^480] and positive quotients
/// in [2^-960, 2^960]. Quiet NaNs propagate. Zero times infinity and signaling
/// NaNs must take the caller's original exception path, even on masked rows.
pub fn bounded_scales(values: &[f64], scales: &[f64]) -> bool {
    const LO: u64 = (1023 - 240) << 52;
    const HI: u64 = (1023 + 240) << 52;
    const INF: u64 = f64::INFINITY.to_bits();
    const QUIET: u64 = 0x7ff8_0000_0000_0000;
    let safe = |bits: u64, other: u64| {
        (bits.wrapping_sub(LO) <= HI - LO)
            | (bits >= QUIET)
            | (bits == INF)
            | ((bits == 0) & (other != INF))
    };
    let mut bad = 0;
    for (value, scale) in values.iter().zip(scales) {
        let a = value.abs().to_bits();
        let b = scale.abs().to_bits();
        bad |= u64::from(!(safe(a, b) & safe(b, a)));
    }
    bad == 0
}

/// Below this many pairs, one worker scans less data than scheduling a pool costs.
pub const PARALLEL_CHANGES: usize = 16_384;

/// Relative changes between aligned rows of two scaled panels. Extra rows in the
/// second panel extend each search by the same amount. The mask spans the full
/// timeline, with the first panel aligned to its start and the second to its end.
pub fn forward_changes(
    start: (&[f64], &[f64]),
    finish: (&[f64], &[f64]),
    mask: &[u8],
    eligible: &[u8],
    n: usize,
) -> (Vec<f64>, Vec<i32>) {
    if start.0.is_empty() {
        return (vec![f64::NAN; mask.len()], vec![-1; mask.len()]);
    }
    let rows = start.0.len() / n;
    let extra = finish.0.len() / n - rows;
    let offset = (mask.len() - finish.0.len()) / n;
    let mut changes = vec![0.0; mask.len()];
    let mut ends = vec![0; mask.len()];
    let fill_from = if extra == 0 { start.0.len() } else { 0 };
    changes[fill_from..].fill(f64::NAN);
    ends[fill_from..].fill(-1);
    let scan = |first: usize, out: &mut [f64], days: &mut [i32]| {
        let last = first + out.len() / n;
        if extra == 0 {
            // Write each lane exactly once. A missing exit mask is equivalent
            // to applying the signal mask twice. Avoid branches on sparse rows.
            let exits = if eligible.is_empty() { mask } else { eligible };
            for (row, (out, days)) in out.chunks_mut(n).zip(days.chunks_mut(n)).enumerate() {
                let i = (first + row) * n;
                let day = (first + row + offset) as i32;
                let (x, a) = (&start.0[i..i + n], &start.1[i..i + n]);
                let (y, b) = (&finish.0[i..i + n], &finish.1[i..i + n]);
                let (left, right) = (&mask[i..i + n], &exits[i..i + n]);
                for col in 0..n {
                    let base = x[col] * a[col];
                    let price = y[col] * b[col];
                    let valid = (left[col] != 0)
                        & (right[col] != 0)
                        & (base > 0.0)
                        & base.is_finite()
                        & (price > 0.0)
                        & price.is_finite();
                    let value = if valid { price } else { f64::NAN };
                    let change = value / (if valid { base } else { 1.0 }) - 1.0;
                    out[col] = change;
                    days[col] = if change.is_finite() { day } else { -1 };
                }
            }
            return;
        }
        let mut next = vec![(f64::NAN, last + extra); n];
        for row in (first..last + extra).rev() {
            for (col, &end_value) in finish.0[row * n..(row + 1) * n].iter().enumerate() {
                let i = row * n + col;
                let value = end_value * finish.1[i];
                let valid =
                    (eligible.is_empty() || eligible[i] != 0) && value > 0.0 && value.is_finite();
                if valid {
                    next[col] = (value, row);
                }
                let (price, day) = next[col];
                if row >= last || day > row + extra {
                    continue;
                }
                if mask[i] == 0 {
                    continue;
                }
                let base = start.0[i] * start.1[i];
                if base > 0.0 && base.is_finite() {
                    let change = price / base - 1.0;
                    let j = i - first * n;
                    out[j] = change;
                    if change.is_finite() {
                        days[j] = (offset + day) as i32;
                    }
                }
            }
        }
    };
    let out = &mut changes[..start.0.len()];
    let days = &mut ends[..start.0.len()];
    if start.0.len() < PARALLEL_CHANGES {
        scan(0, out, days);
    } else {
        // Each worker reads a trailing overlap. Keep it no larger than a block
        // even for long searches, so total scanning is linear in input size.
        let block = rows.div_ceil(rayon::current_num_threads()).max(extra);
        out.par_chunks_mut(block * n)
            .zip(days.par_chunks_mut(block * n))
            .enumerate()
            .for_each(|(part, (out, days))| scan(part * block, out, days));
    }
    (changes, ends)
}
