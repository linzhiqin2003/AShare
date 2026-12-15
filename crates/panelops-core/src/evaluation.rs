//! Evaluation kernels reuse lagged row orderings without materializing lagged panels.
use super::{Panel, correlation};
use rayon::prelude::*;
use std::collections::VecDeque;

fn sorted_columns(
    pan: Panel<'_>,
    t: usize,
    pairs: &mut Vec<(u64, usize)>,
    radix: &mut Vec<(u64, usize)>,
) {
    pairs.clear();
    pairs.extend(
        (0..pan.n)
            .filter(|&j| pan.x(t * pan.n + j).is_finite())
            .map(|j| (super::order_key(pan.x[t * pan.n + j]), j)),
    );
    super::radix_sort_pairs(pairs, radix);
}

// The common columns are already in the order used by the IC kernel.
fn direct_autocorr(pan: Panel<'_>, start: usize, dest: &mut [f64], periods: usize, rank: bool) {
    let mut x = Vec::with_capacity(pan.n);
    let capacity = if rank { pan.n } else { 0 };
    let (mut pairs, mut radix) = (Vec::with_capacity(capacity), Vec::with_capacity(capacity));
    if periods == 0 {
        for (offset, z) in dest.iter_mut().enumerate() {
            let first = (start + offset) * pan.n;
            x.clear();
            x.extend(
                (first..first + pan.n)
                    .map(|j| pan.x(j))
                    .filter(|v| v.is_finite()),
            );
            if rank {
                super::rank_in_place(&mut x, &mut pairs, &mut radix, false);
            }
            *z = correlation(&x, &x);
        }
        return;
    }
    let mut y = Vec::with_capacity(pan.n);
    for (offset, z) in dest.iter_mut().enumerate() {
        let first = (start + offset) * pan.n;
        let old = first - periods * pan.n;
        x.clear();
        y.clear();
        for j in 0..pan.n {
            if pan.x(first + j).is_finite() && pan.x(old + j).is_finite() {
                x.push(pan.x[first + j]);
                y.push(pan.x[old + j]);
            }
        }
        if rank {
            super::rank_in_place(&mut x, &mut pairs, &mut radix, false);
            super::rank_in_place(&mut y, &mut pairs, &mut radix, false);
        }
        *z = correlation(&x, &y);
    }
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
    if pan.n == 0 || periods >= pan.t {
        return out;
    }
    let chunk = (pan.t - periods).div_ceil(rayon::current_num_threads());
    out[periods..]
        .par_chunks_mut(chunk)
        .enumerate()
        .for_each(|(block, dest)| {
            let start = periods + block * chunk;
            if !rank || periods == 0 || periods > 32 || periods >= dest.len() {
                direct_autocorr(pan, start, dest, periods, rank);
                return;
            }
            let mut pairs = Vec::with_capacity(pan.n);
            let mut radix = Vec::with_capacity(pan.n);
            let mut order = |day| {
                sorted_columns(pan, day, &mut pairs, &mut radix);
                pairs.iter().map(|&(_, j)| j).collect::<Vec<_>>()
            };
            let mut history: VecDeque<_> = (start - periods..start).map(&mut order).collect();
            let mut common = vec![false; pan.n];
            let (mut x, mut y) = (vec![0.; pan.n], vec![0.; pan.n]);
            for (offset, z) in dest.iter_mut().enumerate() {
                let t = start + offset;
                let old = t - periods;
                let now = order(t);
                for (j, c) in common.iter_mut().enumerate() {
                    *c = pan.x(t * pan.n + j).is_finite() && pan.x(old * pan.n + j).is_finite();
                }
                rank_subset(pan, t, &now, &common, &mut x);
                rank_subset(pan, old, &history.pop_front().unwrap(), &common, &mut y);
                // Compact in place. The destination cannot pass an unread column.
                let mut count = 0;
                for (j, &valid) in common.iter().enumerate() {
                    if valid {
                        x[count] = x[j];
                        y[count] = y[j];
                        count += 1;
                    }
                }
                *z = correlation(&x[..count], &y[..count]);
                history.push_back(now);
            }
        });
    out
}

// Sorted position i belongs to floor(i*q/n). Inverting the formula puts
// the start of group g at ceil(g*n/q), with ties still in column order.
fn visit_groups(pairs: &[(u64, usize)], q: usize, mut visit: impl FnMut(usize, &[(u64, usize)])) {
    let n = pairs.len();
    if n < q {
        // Each occupied group has just one member.
        for (i, pair) in pairs.iter().enumerate() {
            visit(i * q / n, std::slice::from_ref(pair));
        }
        return;
    }
    let mut start = 0;
    for g in 1..q {
        // g*n <= (n-1)*q, so the numerator is bounded by the original one.
        let end = (g * n).div_ceil(q);
        visit(g - 1, &pairs[start..end]);
        start = end;
    }
    visit(q - 1, &pairs[start..]);
}

pub fn turnover(pan: Panel<'_>, q: usize, periods: usize) -> Vec<f64> {
    let mut out = vec![f64::NAN; pan.t * q];
    if pan.n == 0 || periods >= pan.t {
        return out;
    }
    if periods == 0 {
        out.par_chunks_mut(q).enumerate().for_each(|(t, row)| {
            // Each occupied group is identical to itself. Empty groups stay NaN.
            let count = (0..pan.n)
                .filter(|&j| pan.x(t * pan.n + j).is_finite())
                .count();
            if count >= q {
                row.fill(0.);
            } else {
                for i in 0..count {
                    row[i * q / count] = 0.;
                }
            }
        });
        return out;
    }
    let chunk = (pan.t - periods).div_ceil(rayon::current_num_threads());
    out[periods * q..]
        .par_chunks_mut(chunk * q)
        .enumerate()
        .for_each(|(block, rows)| {
            let start = periods + block * chunk;
            let cached = periods <= 32 && periods < rows.len() / q;
            let slots = if cached { periods } else { 1 };
            // Keep each request to one row, even for wide panels and long lags.
            let mut history: Vec<_> = (0..slots).map(|_| vec![usize::MAX; pan.n]).collect();
            let mut pairs = Vec::with_capacity(pan.n);
            let mut radix = Vec::with_capacity(pan.n);
            for (offset, row) in rows.chunks_mut(q).enumerate() {
                let t = start + offset;
                let old = t - periods;
                let labels = &mut history[offset % slots];
                // The output already has pan.t*q entries, so a day/group index fits
                // in usize. A missing name may keep a stale tag but never match it.
                if !cached || offset < periods {
                    sorted_columns(pan, old, &mut pairs, &mut radix);
                    visit_groups(&pairs, q, |g, members| {
                        for &(_, j) in members {
                            labels[j] = old * q + g;
                        }
                    });
                }
                sorted_columns(pan, t, &mut pairs, &mut radix);
                visit_groups(&pairs, q, |g, members| {
                    let mut retained = 0usize;
                    for &(_, j) in members {
                        retained += usize::from(labels[j] == old * q + g);
                        labels[j] = t * q + g;
                    }
                    row[g] = 1. - retained as f64 / members.len() as f64;
                });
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

#[derive(Default)]
struct ReturnScratch {
    pairs: Vec<(u64, u32)>,
    radix: Vec<(u64, u32)>,
}

impl ReturnScratch {
    fn sorted(&mut self, returns: Panel<'_>, day: usize) -> &[(u64, u32)] {
        self.pairs.clear();
        self.pairs.extend((0..returns.n).filter_map(|j| {
            let y = returns.x(day * returns.n + j);
            y.is_finite().then(|| (super::order_key(y), j as u32))
        }));
        super::radix_sort_pairs(&mut self.pairs, &mut self.radix);
        &self.pairs
    }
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
        .map_init(ReturnScratch::default, |scratch, (day, (row, ties))| {
            let pairs = scratch.sorted(returns, day);
            for (k, &(key, j)) in pairs.iter().enumerate() {
                row[k] = j;
                ties[k] = k > 0 && pairs[k - 1].0 == key;
            }
            pairs.len() as u32
        })
        .collect();
    ReturnOrder {
        order,
        tied,
        counts,
        t,
        n,
    }
}

// In a narrow row the low 15 bits fit every column, including column 32767.
// The first word holds the full count (0..=32768), never a column or a flag.
const TIE: u16 = 1 << 15;

enum OrderStorage {
    Packed(Vec<u16>),
    Wide(ReturnOrder),
}

/// Opaque alternative to the public, unpacked ReturnOrder for repeated queries.
pub struct CachedReturnOrder {
    pub t: usize,
    pub n: usize,
    storage: OrderStorage,
}

impl CachedReturnOrder {
    pub fn new(returns: Panel<'_>) -> Self {
        let (t, n) = (returns.t, returns.n);
        let storage = if n > usize::from(TIE) {
            OrderStorage::Wide(return_order(returns))
        } else {
            let mut words = vec![0u16; t * (n + 1)];
            words.par_chunks_mut(n + 1).enumerate().for_each_init(
                ReturnScratch::default,
                |scratch, (day, row)| {
                    let pairs = scratch.sorted(returns, day);
                    row[0] = pairs.len() as u16;
                    for (k, &(key, j)) in pairs.iter().enumerate() {
                        let tied = k > 0 && pairs[k - 1].0 == key;
                        row[1 + k] = j as u16 | if tied { TIE } else { 0 };
                    }
                },
            );
            OrderStorage::Packed(words)
        };
        Self { t, n, storage }
    }

    pub fn rank_ic(&self, scores: &[f64]) -> Vec<f64> {
        let n = self.n;
        match &self.storage {
            OrderStorage::Wide(order) => rank_ic_ordered(scores, order),
            OrderStorage::Packed(words) => words
                .par_chunks(n + 1)
                .enumerate()
                .map_init(OrderedScratch::default, |s, (day, packed)| {
                    let row = &scores[day * n..(day + 1) * n];
                    let order = &packed[1..1 + usize::from(packed[0])];
                    s.rank_ic(
                        row,
                        order,
                        |word| usize::from(word & !TIE),
                        |k| order[k] & TIE != 0,
                    )
                })
                .collect(),
        }
    }
}

#[derive(Default)]
struct OrderedScratch {
    common: Vec<u64>,
    ry: Vec<f64>,
    x: Vec<f64>,
    y: Vec<f64>,
    ids: Vec<(u64, usize)>,
    radix: Vec<(u64, usize)>,
}

impl OrderedScratch {
    fn rank_ic<I: Copy>(
        &mut self,
        row: &[f64],
        order: &[I],
        column: impl Fn(I) -> usize,
        tied: impl Fn(usize) -> bool,
    ) -> f64 {
        if order.len() < 2 {
            return f64::NAN;
        }
        // One bit per common column. Only the bitmap needs clearing between
        // days, and sparse masks can skip groups of 64 columns at a time.
        self.common.clear();
        self.common.resize(row.len().div_ceil(64), 0);
        self.ry.resize(row.len(), 0.);
        let (mut k, mut preceding) = (0, 0usize);
        while k < order.len() {
            let mut end = k + 1;
            if end == order.len() || !tied(end) {
                let j = column(order[k]);
                if row[j].is_finite() {
                    preceding += 1;
                    self.common[j / 64] |= 1 << (j % 64);
                    self.ry[j] = preceding as f64;
                }
            } else {
                end += 1;
                while end < order.len() && tied(end) {
                    end += 1;
                }
                let run = &order[k..end];
                let members = run.iter().filter(|&&v| row[column(v)].is_finite()).count();
                let rank = (2 * preceding + members + 1) as f64 / 2.;
                for &v in run {
                    let j = column(v);
                    if row[j].is_finite() {
                        self.common[j / 64] |= 1 << (j % 64);
                        self.ry[j] = rank;
                    }
                }
                preceding += members;
            }
            k = end;
        }
        if preceding < 2 {
            return f64::NAN;
        }
        // Both stable score sorting and the final correlation use column order.
        self.x.clear();
        self.y.clear();
        for (block, &bits) in self.common.iter().enumerate() {
            let mut remaining = bits;
            while remaining != 0 {
                let j = block * 64 + remaining.trailing_zeros() as usize;
                self.x.push(row[j]);
                self.y.push(self.ry[j]);
                remaining &= remaining - 1;
            }
        }
        super::rank_in_place(&mut self.x, &mut self.ids, &mut self.radix, false);
        super::correlation(&self.x, &self.y)
    }
}

#[test]
fn packed_order_capacity_and_ties() {
    for n in [0, 1, 5929, 32768, 32769] {
        let mut y = vec![0.; 2 * n];
        y[n..].fill(f64::NAN);
        let panel = Panel {
            x: &y,
            y: &[],
            mask: &[],
            t: 2,
            n,
        };
        let cached = CachedReturnOrder::new(panel);
        match &cached.storage {
            OrderStorage::Packed(words) => {
                assert!(n <= 32768);
                assert_eq!(std::mem::size_of_val(words.as_slice()), 4 * (n + 1));
                assert_eq!(usize::from(words[0]), n);
                assert_eq!(words[n + 1], 0);
                for (j, &word) in words[1..1 + n].iter().enumerate() {
                    assert_eq!(usize::from(word & !TIE), j);
                    assert_eq!(word & TIE != 0, j > 0);
                }
            }
            OrderStorage::Wide(_) => assert!(n > 32768),
        }
        let scores: Vec<_> = (0..2 * n).map(|j| j as f64).collect();
        let old = rank_ic_ordered(&scores, &return_order(panel));
        assert!(
            cached
                .rank_ic(&scores)
                .iter()
                .zip(old)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }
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
            s.rank_ic(row, order, |j| j as usize, |k| tied[k])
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
