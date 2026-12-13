//! Streaming grouped research, sharing the pure-weight ledger and panelops rows.
use crate::weights::{Engine, Market, RowTarget};
use panelops_core::numpy_exact::RowOps;
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

struct Clock {
    last: Option<Instant>,
    stages: [Duration; 5],
}
impl Clock {
    fn mark(&mut self, stage: usize) {
        if let Some(last) = self.last {
            let now = Instant::now();
            self.stages[stage] += now - last;
            self.last = Some(now);
        }
    }
}

#[derive(Clone, Copy)]
pub enum Numbers<'a> {
    F32(&'a [f32]),
    F64(&'a [f64]),
}
#[derive(Clone, Copy)]
pub enum Labels<'a> {
    U32(&'a [u32]),
    I64(&'a [i64]),
}
impl Labels<'_> {
    fn get(self, i: usize) -> i64 {
        match self {
            Self::U32(x) => i64::from(x[i]),
            Self::I64(x) => x[i],
        }
    }
}
impl Numbers<'_> {
    #[inline]
    fn get(self, i: usize) -> f64 {
        match self {
            Self::F32(x) => f64::from(x[i]),
            Self::F64(x) => x[i],
        }
    }
}

#[derive(Clone)]
pub struct Input<'a> {
    pub rows: usize,
    pub cols: usize,
    pub signal_start: usize,
    pub execution_start: usize,
    pub factor: &'a [f64],
    pub logcap: &'a [f64],
    pub industry: Labels<'a>,
    pub industry_zero_missing: bool,
    pub vectors: Vec<&'a [f64]>,
    pub universes: Vec<&'a [bool]>,
    pub price: Numbers<'a>,
    pub close: Numbers<'a>,
    pub adjustment: Numbers<'a>,
    pub buy: &'a [bool],
    pub sell: &'a [bool],
    pub groups: usize,
    pub neutralize: usize,
    pub decay: usize,
    pub weighted: bool,
    pub profile: bool,
    pub weights_only: bool,
    pub rebalance: usize,
    pub record_holdings: bool,
    pub exposure_cache: Option<&'a ExposureCache>,
}

/// Task-scoped means: callers must bind this to the same prices, pools and window.
pub struct ExposureCache {
    pub means: Vec<OnceLock<[f64; 4]>>,
    prices: Option<OnceLock<Vec<PriceBlock>>>,
}
impl ExposureCache {
    pub fn new(rows: usize, pools: usize) -> Self {
        Self {
            means: (0..rows * pools).map(|_| OnceLock::new()).collect(),
            prices: None,
        }
    }

    /// Additionally bind execution price, execution start and output mode.
    pub fn with_prices(rows: usize, pools: usize) -> Self {
        Self {
            prices: Some(OnceLock::new()),
            ..Self::new(rows, pools)
        }
    }
}

#[derive(Default, Clone)]
pub struct Holdings {
    pub days: Vec<usize>,
    pub offsets: Vec<usize>,
    pub columns: Vec<u32>,
    pub weights: Vec<f64>,
}

/// Sum of observed holding days and number of entries for each side.
/// Snapshot stamps start at one. Repeated entries on the same side in one
/// snapshot count once, even if the columns arrive in an arbitrary order.
pub fn holding_intervals(
    days: &[usize],
    offsets: &[usize],
    columns: &[u32],
    weights: &[f64],
    stop: usize,
) -> Result<[(u128, usize); 2], &'static str> {
    if offsets.len() != days.len() + 1
        || offsets.first() != Some(&0)
        || offsets.last() != Some(&columns.len())
        || columns.len() != weights.len()
        || offsets.windows(2).any(|pair| pair[0] > pair[1])
    {
        return Err("invalid holdings offsets or column lengths");
    }
    // A sparse high identifier must never force an allocation up to that ID.
    let width = columns.iter().copied().max().map_or(0, |col| {
        (col as usize)
            .saturating_add(1)
            .min(columns.len().clamp(128, 65_536))
    });
    let mut dense = vec![[0usize; 2]; width];
    let mut sparse = HashMap::<u32, [usize; 2]>::new();
    let mut counts = [(0u128, 0usize); 2];
    for (i, &day) in days.iter().enumerate() {
        let end = days.get(i + 1).copied().unwrap_or(stop);
        let duration = end.checked_sub(day).ok_or("invalid holdings timeline")? as u128;
        for j in offsets[i]..offsets[i + 1] {
            let w = weights[j];
            let side = if w > 0.0 {
                0
            } else if w < 0.0 {
                1
            } else {
                continue;
            };
            let col = columns[j];
            let stamps = if let Some(pair) = dense.get_mut(col as usize) {
                pair
            } else {
                sparse.entry(col).or_default()
            };
            let last = stamps[side];
            if last != i + 1 {
                counts[side].0 += duration;
                if last == 0 || last != i {
                    counts[side].1 += 1;
                }
                stamps[side] = i + 1;
            }
        }
    }
    Ok(counts)
}

#[derive(Clone)]
pub struct Output {
    pub pnl: Vec<f64>,
    pub turnover: Vec<f64>,
    pub exposure: Vec<f64>,
    pub first_live: usize,
    pub bad_rows: Vec<usize>,
    pub stages: [f64; 5],
    pub holdings: Option<Holdings>,
}

/// Column-tiled forward-filled execution and close price history.
/// Forward-fill is strictly independent per column, so tiles advance in parallel
/// while each tile's 241-row close ring stays resident in L2 cache.
struct PriceTile {
    c0: usize,
    c1: usize,
    exec_next: usize,
    exec_last: Vec<f64>,
    exec_ring: Vec<f64>,
    close_next: usize,
    close_last: Vec<f64>,
    close_ring: Vec<f64>,
    ret_buf: Vec<f64>,
    risk_buf: [Vec<f64>; 3],
}

impl PriceTile {
    fn seed(
        raw: Numbers<'_>,
        adj: Numbers<'_>,
        cols: usize,
        c0: usize,
        c1: usize,
        start: usize,
    ) -> Vec<f64> {
        let w = c1 - c0;
        let mut last = vec![f64::NAN; w];
        let mut missing: Vec<usize> = (0..w).collect();
        for day in (0..start).rev() {
            let base = day * cols + c0;
            missing.retain(|&k| {
                let p = raw.get(base + k) * adj.get(base + k);
                if p.is_finite() && p > 0.0 {
                    last[k] = p;
                    false
                } else {
                    true
                }
            });
            if missing.is_empty() {
                break;
            }
        }
        last
    }

    fn new(input: &Input<'_>, c0: usize, c1: usize, block: usize) -> Self {
        let w = c1 - c0;
        let exec_start = input.execution_start.min(input.rows);
        let close_start = input.signal_start.saturating_sub(240);
        Self {
            c0,
            c1,
            exec_next: exec_start,
            exec_last: Self::seed(
                input.price,
                input.adjustment,
                input.cols,
                c0,
                c1,
                exec_start,
            ),
            exec_ring: vec![f64::NAN; 2 * w],
            close_next: close_start,
            close_last: if input.weights_only {
                Vec::new()
            } else {
                Self::seed(
                    input.close,
                    input.adjustment,
                    input.cols,
                    c0,
                    c1,
                    close_start,
                )
            },
            close_ring: vec![f64::NAN; if input.weights_only { 0 } else { 241 * w }],
            ret_buf: vec![0.0; block * w],
            risk_buf: std::array::from_fn(|_| {
                vec![f64::NAN; if input.weights_only { 0 } else { block * w }]
            }),
        }
    }

    #[inline]
    #[expect(clippy::too_many_arguments)]
    fn advance_one(
        raw: Numbers<'_>,
        adj: Numbers<'_>,
        cols: usize,
        c0: usize,
        w: usize,
        next: &mut usize,
        until: usize,
        last: &mut [f64],
        ring: &mut [f64],
        history: usize,
    ) {
        while *next <= until {
            let base = *next * cols + c0;
            match (raw, adj) {
                (Numbers::F64(r), Numbers::F64(a)) => {
                    let rs = &r[base..base + w];
                    let as_ = &a[base..base + w];
                    for k in 0..w {
                        let p = rs[k] * as_[k];
                        if p.is_finite() && p > 0.0 {
                            last[k] = p;
                        }
                    }
                }
                (Numbers::F32(r), Numbers::F32(a)) => {
                    let rs = &r[base..base + w];
                    let as_ = &a[base..base + w];
                    for k in 0..w {
                        let p = f64::from(rs[k]) * f64::from(as_[k]);
                        if p.is_finite() && p > 0.0 {
                            last[k] = p;
                        }
                    }
                }
                _ => {
                    for (k, v) in last.iter_mut().enumerate() {
                        let p = raw.get(base + k) * adj.get(base + k);
                        if p.is_finite() && p > 0.0 {
                            *v = p;
                        }
                    }
                }
            }
            let dst = (*next % history) * w;
            ring[dst..dst + w].copy_from_slice(last);
            *next += 1;
        }
    }

    fn step_block(&mut self, begin: usize, end: usize, input: &Input<'_>) {
        let w = self.c1 - self.c0;
        let cols = input.cols;
        let c0 = self.c0;
        for s in begin..end {
            let signal = input.signal_start + s;
            let execution = input.execution_start + s;
            if execution >= input.rows {
                continue;
            }
            let at = (s - begin) * w;
            Self::advance_one(
                input.price,
                input.adjustment,
                cols,
                c0,
                w,
                &mut self.exec_next,
                (execution + 1).min(input.rows - 1),
                &mut self.exec_last,
                &mut self.exec_ring,
                2,
            );
            let ret_dst = &mut self.ret_buf[at..at + w];
            if execution + 1 < input.rows {
                let r0 = (execution % 2) * w;
                let r1 = ((execution + 1) % 2) * w;
                let e0 = &self.exec_ring[r0..r0 + w];
                let e1 = &self.exec_ring[r1..r1 + w];
                for k in 0..w {
                    ret_dst[k] = e1[k] / e0[k] - 1.0;
                }
            } else {
                ret_dst.fill(f64::NAN);
            }
            if input.weights_only {
                continue;
            }
            Self::advance_one(
                input.close,
                input.adjustment,
                cols,
                c0,
                w,
                &mut self.close_next,
                signal,
                &mut self.close_last,
                &mut self.close_ring,
                241,
            );
            let ps = (signal % 241) * w;
            let p_row = &self.close_ring[ps..ps + w];
            let [rb0, rb1, rb2] = &mut self.risk_buf;
            let r0_dst = &mut rb0[at..at + w];
            let r1_dst = &mut rb1[at..at + w];
            let r2_dst = &mut rb2[at..at + w];
            if signal >= 240 {
                let o20 = ((signal - 20) % 241) * w;
                let o60 = ((signal - 60) % 241) * w;
                let o240 = ((signal - 240) % 241) * w;
                let d20 = &self.close_ring[o20..o20 + w];
                let d60 = &self.close_ring[o60..o60 + w];
                let d240 = &self.close_ring[o240..o240 + w];
                for k in 0..w {
                    let p = p_row[k];
                    r0_dst[k] = 1.0 - p / d20[k];
                    r1_dst[k] = 1.0 - p / d60[k];
                    r2_dst[k] = d20[k] / d240[k] - 1.0;
                }
            } else {
                let d20 = (signal >= 20).then(|| {
                    let o = ((signal - 20) % 241) * w;
                    &self.close_ring[o..o + w]
                });
                let d60 = (signal >= 60).then(|| {
                    let o = ((signal - 60) % 241) * w;
                    &self.close_ring[o..o + w]
                });
                for k in 0..w {
                    let p = p_row[k];
                    let v20 = d20.map_or(f64::NAN, |s| s[k]);
                    let v60 = d60.map_or(f64::NAN, |s| s[k]);
                    r0_dst[k] = 1.0 - p / v20;
                    r1_dst[k] = 1.0 - p / v60;
                    r2_dst[k] = f64::NAN;
                }
            }
        }
    }
}

const BLOCK: usize = 64;

// For narrow pools cache only in-pool centered values. Use the original
// column positions even for zero holdings: both the reduction tree and
// 0 * nonfinite matter. The L/S ledger is finite, so outside-pool products
// are zeros; sum's final +0 canonicalizes the sign of a zero result.
struct Centered {
    cols: Vec<usize>,
    values: Vec<[f64; 4]>,
}

impl Centered {
    fn exposure(&self, held: &[f64], scratch: &mut [Vec<f64>; 4]) -> [f64; 4] {
        for row in scratch.iter_mut() {
            row.clear();
            row.resize(held.len(), 0.);
        }
        let [size, r20, r60, momentum] = scratch;
        for (&j, v) in self.cols.iter().zip(&self.values) {
            let w = held[j];
            size[j] = w * v[0];
            r20[j] = w * v[1];
            r60[j] = w * v[2];
            momentum[j] = w * v[3];
        }
        scratch.each_ref().map(|r| crate::weights::sum(r))
    }
}

struct PriceBlock {
    centered: Vec<Centered>,
    returns: Vec<f64>,
    risk: [Vec<f64>; 3],
}

fn price_tiles(input: &Input<'_>, block: usize) -> Vec<PriceTile> {
    const WIDTH: usize = 256;
    (0..input.cols.div_ceil(WIDTH))
        .into_par_iter()
        .map(|i| PriceTile::new(input, i * WIDTH, ((i + 1) * WIDTH).min(input.cols), block))
        .collect()
}

impl PriceBlock {
    fn new(input: &Input<'_>, rows: usize) -> Self {
        let len = rows * input.cols;
        Self {
            centered: Vec::new(),
            returns: vec![0.0; len],
            risk: std::array::from_fn(|_| vec![f64::NAN; if input.weights_only { 0 } else { len }]),
        }
    }

    fn compact(&mut self, input: &Input<'_>, begin: usize, end: usize) {
        let n = input.cols;
        let pools = input.universes.len();
        let count: usize = input
            .universes
            .iter()
            .map(|u| {
                u[begin * n..end * n]
                    .iter()
                    .map(|&b| usize::from(b))
                    .sum::<usize>()
            })
            .sum();
        // Four centered doubles and a column index versus three raw
        // doubles per market column. Never expand a dense set of pools.
        if count * 5 >= (end - begin) * n * 3 {
            return;
        }
        self.centered = (0..(end - begin) * pools)
            .into_par_iter()
            .map_init(RowOps::default, |ops, i| {
                let offset = i / pools;
                let s = begin + offset;
                let universe = &input.universes[i % pools][s * n..(s + 1) * n];
                let mut cols = Vec::with_capacity(universe.iter().map(|&b| usize::from(b)).sum());
                cols.extend(
                    universe
                        .iter()
                        .enumerate()
                        .filter_map(|(j, &b)| b.then_some(j)),
                );
                let [r20, r60, momentum] = self
                    .risk
                    .each_ref()
                    .map(|v| &v[offset * n..(offset + 1) * n]);
                let factors = [&input.logcap[s * n..(s + 1) * n], r20, r60, momentum];
                let means = factors.map(|r| ops.exposure_mean(r, universe));
                let values = cols
                    .iter()
                    .map(|&j| {
                        std::array::from_fn(|k| {
                            let v = factors[k][j];
                            if v.is_finite() { v - means[k] } else { 0.0 }
                        })
                    })
                    .collect();
                Centered { cols, values }
            })
            .collect();
        self.risk = Default::default();
    }

    fn fill(&mut self, input: &Input<'_>, tiles: &mut [PriceTile], begin: usize, end: usize) {
        if tiles.is_empty() {
            return;
        }
        tiles
            .par_iter_mut()
            .for_each(|tile| tile.step_block(begin, end, input));
        let n = input.cols;
        let len = (end - begin) * n;
        let rows = self.returns[..len].par_chunks_mut(n);
        if input.weights_only {
            rows.enumerate().for_each(|(offset, ret)| {
                for tile in tiles.iter() {
                    let w = tile.c1 - tile.c0;
                    ret[tile.c0..tile.c1]
                        .copy_from_slice(&tile.ret_buf[offset * w..(offset + 1) * w]);
                }
            });
        } else {
            let [r0, r1, r2] = &mut self.risk;
            rows.zip(r0[..len].par_chunks_mut(n))
                .zip(r1[..len].par_chunks_mut(n))
                .zip(r2[..len].par_chunks_mut(n))
                .enumerate()
                .for_each(|(offset, (((ret, a), b), c))| {
                    for tile in tiles.iter() {
                        let (lo, hi) = (tile.c0, tile.c1);
                        let w = hi - lo;
                        let src = offset * w..(offset + 1) * w;
                        ret[lo..hi].copy_from_slice(&tile.ret_buf[src.clone()]);
                        a[lo..hi].copy_from_slice(&tile.risk_buf[0][src.clone()]);
                        b[lo..hi].copy_from_slice(&tile.risk_buf[1][src.clone()]);
                        c[lo..hi].copy_from_slice(&tile.risk_buf[2][src]);
                    }
                });
        }
    }
}

#[derive(Default, Clone)]
struct Normalized {
    cols: Vec<usize>,
    weights: Vec<f64>,
}

#[derive(Default)]
struct Decay {
    past: Vec<Normalized>,
    target: Vec<f64>,
}

impl Decay {
    fn new(days: usize, rows: usize) -> Self {
        Self {
            past: if days > 1 {
                vec![Normalized::default(); days.min(rows)]
            } else {
                Vec::new()
            },
            target: Vec::new(),
        }
    }

    fn step<'a>(
        &'a mut self,
        row: &'a Normalized,
        days: usize,
        start: usize,
        s: usize,
        scheduled: bool,
    ) -> RowTarget<'a> {
        if days <= 1 {
            return if scheduled {
                RowTarget::Indexed(&row.cols, &row.weights)
            } else {
                RowTarget::Hold
            };
        }
        let history = self.past.len();
        let latest = &mut self.past[s % history];
        latest.cols.clone_from(&row.cols);
        latest.weights.clear();
        latest.weights.extend(
            row.weights
                .iter()
                .map(|&x| if x.is_nan() { 0.0 } else { x }),
        );
        if !scheduled {
            return RowTarget::Hold;
        }
        self.target.clear();
        self.target.resize(row.cols.len(), 0.0);
        // Keep today's pool order (including gaps) for contiguous multiply-adds.
        // On membership changes, join against each old row independently: a
        // re-entering stock can have history on both sides of the gap.
        for k in 0..days.min(s + 1) {
            let past = &self.past[(s - k) % history];
            let scale = (days - k) as f64;
            if past.cols == row.cols {
                for (v, &x) in self.target.iter_mut().zip(&past.weights) {
                    *v += scale * x;
                }
            } else {
                let mut i = 0;
                for (v, &col) in self.target.iter_mut().zip(&row.cols) {
                    while i < past.cols.len() && past.cols[i] < col {
                        i += 1;
                    }
                    if past.cols.get(i) == Some(&col) {
                        *v += scale * past.weights[i];
                    }
                }
            }
        }
        let kk = (days - 1).min(start + s);
        let den = ((kk + 1) * days) as f64 - (kk * (kk + 1)) as f64 / 2.0;
        for (v, &x) in self.target.iter_mut().zip(&row.weights) {
            *v = if x.is_nan() { f64::NAN } else { *v / den };
        }
        RowTarget::Indexed(&row.cols, &self.target)
    }
}

struct PoolDay {
    members: Vec<Vec<usize>>,
    normalized: Normalized,
    bad: bool,
    can_open: bool,
}

// Public series are masked until the first *long/short* trade. Before
// that trade there are no frozen positions. A single permitted buy in
// the top group or sell in the bottom group suffices. Partition only
// while finding this date, without sorting the cross section.
fn can_open(row: &[f64], input: &Input<'_>, s: usize) -> bool {
    let day = input.execution_start + s;
    if day >= input.rows {
        return false;
    }
    let at = (day - input.signal_start) * input.cols;
    let mut ids: Vec<_> = row
        .iter()
        .enumerate()
        .filter_map(|(j, x)| (!x.is_nan()).then_some(j))
        .collect();
    let count = ids.len();
    if count == 0 {
        return false;
    }
    if input.groups == 1 {
        return false;
    }
    if input.buy.is_empty() || input.sell.is_empty() {
        return true;
    }
    let top = count.div_ceil(input.groups);
    let bottom = count / input.groups;
    let order = |&a: &usize, &b: &usize| row[b].partial_cmp(&row[a]).unwrap().then(a.cmp(&b));
    ids.select_nth_unstable_by(top - 1, order);
    if ids[..top].iter().any(|&j| input.buy[at + j]) {
        return true;
    }
    if bottom == 0 {
        return false;
    }
    ids.select_nth_unstable_by(count - bottom, order);
    ids[count - bottom..].iter().any(|&j| input.sell[at + j])
}

#[derive(Default)]
struct Cross {
    ops: RowOps,
    alpha: Vec<f64>,
    pool: Vec<f64>,
    labels: Vec<i64>,
    industry: Vec<i64>,
}
impl Cross {
    fn prepare(
        &mut self,
        input: &Input<'_>,
        s: usize,
        probe: &[bool],
        dot: &impl Fn(&[f64], &[f64]) -> f64,
    ) -> Vec<PoolDay> {
        let n = input.cols;
        let at = s * n;
        self.alpha.resize(n, f64::NAN);
        self.pool.resize(n, f64::NAN);
        self.labels.resize(n, -1);
        self.industry.resize(n, -1);
        for (v, &x) in self.alpha.iter_mut().zip(&input.factor[at..at + n]) {
            *v = if x.is_finite() { x } else { f64::NAN };
        }
        match input.neutralize {
            1 | 3 => {
                for (j, g) in self.industry.iter_mut().enumerate() {
                    let v = input.industry.get(at + j);
                    *g = if input.industry_zero_missing && v == 0 {
                        -1
                    } else {
                        v
                    };
                }
                self.ops.group_demean(&mut self.alpha, &self.industry);
            }
            2 => {
                self.ops.groups(
                    &input.logcap[at..at + n],
                    &mut self.labels,
                    10,
                    false,
                    false,
                );
                self.ops.group_demean(&mut self.alpha, &self.labels);
            }
            _ => (),
        }
        if input.neutralize == 3 {
            self.ops
                .residual(&mut self.alpha, &input.logcap[at..at + n], dot);
        }
        for v in &input.vectors {
            self.ops.residual(&mut self.alpha, &v[at..at + n], dot);
        }
        self.ops.demean(&mut self.alpha);
        input
            .universes
            .iter()
            .enumerate()
            .map(|(pool, universe)| {
                for (j, v) in self.pool.iter_mut().enumerate() {
                    *v = if universe[at + j] {
                        self.alpha[j]
                    } else {
                        f64::NAN
                    };
                }
                self.ops.demean(&mut self.pool);
                let mut members = Vec::new();
                let mut bad = false;
                if !input.weights_only {
                    bad = !self
                        .ops
                        .groups(&self.pool, &mut self.labels, input.groups, true, true);
                    let est = n / input.groups + 16;
                    members = (0..input.groups).map(|_| Vec::with_capacity(est)).collect();
                    for (j, &g) in self.labels.iter().enumerate() {
                        if g >= 0 {
                            members[g as usize].push(j);
                        }
                    }
                }
                let can_open = input.weights_only && probe[pool] && can_open(&self.pool, input, s);
                let mut normalized = Normalized::default();
                if input.weighted {
                    self.ops.normalize(&mut self.pool);
                    // Compact mask positions without a branch per stock.
                    normalized.cols.resize(n, 0);
                    let mut count = 0;
                    for (j, &inside) in universe[at..at + n].iter().enumerate() {
                        normalized.cols[count] = j;
                        count += usize::from(inside);
                    }
                    normalized.cols.truncate(count);
                    normalized
                        .weights
                        .extend(normalized.cols.iter().map(|&j| self.pool[j]));
                }
                PoolDay {
                    members,
                    normalized,
                    bad,
                    can_open,
                }
            })
            .collect()
    }
}

#[derive(Clone, Copy)]
pub struct Variant {
    pub decay: usize,
    pub rebalance: usize,
    pub weighted: bool,
    pub record_holdings: bool,
}

struct Book {
    variant: usize,
    pool: usize,
    group: usize,
    engine: Engine,
    pnl: Vec<f64>,
    turnover: Vec<f64>,
    held: Vec<f64>,
    active: Vec<bool>,
    first_live: usize,
    decay: Decay,
    days: usize,
    holdings: Option<Holdings>,
}

/// Bounded blocks keep reductions inside a single worker, and every book in
/// chronological order. Independent books and cross sections can run in parallel.
pub fn run(input: &Input<'_>, dot: impl Fn(&[f64], &[f64]) -> f64 + Sync) -> Vec<Output> {
    run_many(
        input,
        &[Variant {
            decay: input.decay,
            rebalance: input.rebalance,
            weighted: input.weighted,
            record_holdings: input.record_holdings,
        }],
        dot,
    )
    .remove(0)
}

/// Share each bounded cross-section/price block, retaining independent ledgers.
pub fn run_many(
    input: &Input<'_>,
    variants: &[Variant],
    dot: impl Fn(&[f64], &[f64]) -> f64 + Sync,
) -> Vec<Vec<Output>> {
    let mut schedules: Vec<Variant> = Vec::new();
    let mut decays: Vec<Vec<usize>> = Vec::new();
    let mut indices = Vec::new();
    for config in variants {
        // Snapshots are observational. Keep them once per schedule if
        // requested by any consumer and omit them from all other results.
        let at = schedules
            .iter()
            .position(|v| v.rebalance == config.rebalance)
            .unwrap_or_else(|| {
                schedules.push(*config);
                decays.push(Vec::new());
                schedules.len() - 1
            });
        schedules[at].record_holdings |= config.record_holdings;
        let weight = (config.weighted || input.weights_only).then(|| {
            let days = if config.decay <= 1 { 0 } else { config.decay };
            let list = &mut decays[at];
            list.iter().position(|&d| d == days).unwrap_or_else(|| {
                list.push(days);
                list.len() - 1
            })
        });
        indices.push((at, weight));
    }
    let output = run_distinct(input, &schedules, &decays, dot);
    if schedules.len() == variants.len() {
        return output;
    }
    let t = input.rows - input.signal_start;
    let base = if input.weights_only {
        0
    } else {
        input.groups + 1
    };
    variants
        .iter()
        .zip(indices)
        .map(|(v, (i, weight))| {
            output[i]
                .iter()
                .map(|out| {
                    let select = |data: &[f64]| {
                        let mut result =
                            Vec::with_capacity((base + usize::from(weight.is_some())) * t);
                        result.extend_from_slice(&data[..base * t]);
                        if let Some(w) = weight {
                            result.extend_from_slice(&data[(base + w) * t..(base + w + 1) * t]);
                        }
                        result
                    };
                    Output {
                        pnl: select(&out.pnl),
                        turnover: select(&out.turnover),
                        exposure: out.exposure.clone(),
                        first_live: out.first_live,
                        bad_rows: out.bad_rows.clone(),
                        stages: out.stages,
                        holdings: if v.record_holdings {
                            out.holdings.clone()
                        } else {
                            None
                        },
                    }
                })
                .collect()
        })
        .collect()
}

fn run_distinct(
    input: &Input<'_>,
    variants: &[Variant],
    decays: &[Vec<usize>],
    dot: impl Fn(&[f64], &[f64]) -> f64 + Sync,
) -> Vec<Vec<Output>> {
    let mut common = input.clone();
    common.weighted = decays.iter().any(|d| !d.is_empty());
    let input = &common;
    let n = input.cols;
    let t = input.rows - input.signal_start;
    let base = if input.weights_only {
        0
    } else {
        input.groups + 1
    };
    let books: Vec<_> = decays.iter().map(|d| base + d.len()).collect();
    let pools = input.universes.len();
    let mut outputs: Vec<Vec<_>> = books
        .iter()
        .map(|&books| {
            (0..pools)
                .map(|_| Output {
                    pnl: vec![0.0; books * t],
                    turnover: vec![0.0; books * t],
                    exposure: vec![f64::NAN; if input.weights_only { 0 } else { 4 * t }],
                    first_live: t,
                    bad_rows: Vec::new(),
                    stages: [0.0; 5],
                    holdings: None,
                })
                .collect()
        })
        .collect();
    if t == 0 || pools == 0 || variants.is_empty() {
        return outputs;
    }
    let block = BLOCK.min(t);
    let mut states = Vec::new();
    let mut ls_indices = Vec::with_capacity(variants.len() * pools);
    // Place the heavier long-short (and weighted) books first so Rayon's
    // calling thread (high-QoS P-core on hybrid CPUs) picks them up first.
    for (variant, config) in variants.iter().enumerate() {
        for pool in 0..pools {
            ls_indices.push(states.len());
            let order = (!input.weights_only)
                .then_some(input.groups)
                .into_iter()
                .chain((0..decays[variant].len()).map(|k| input.groups + 1 + k))
                .chain(0..if input.weights_only { 0 } else { input.groups });
            for group in order {
                let days = if group > input.groups {
                    decays[variant][group - input.groups - 1]
                } else {
                    0
                };
                states.push(Book {
                    variant,
                    pool,
                    group,
                    engine: Engine::new(1, n),
                    pnl: vec![0.0; t],
                    turnover: vec![0.0; t],
                    held: if group == input.groups {
                        vec![0.0; block * n]
                    } else {
                        Vec::new()
                    },
                    active: vec![false; block],
                    first_live: t,
                    days,
                    decay: Decay::new(days, t),
                    holdings: (config.record_holdings && pool == 0 && group == input.groups).then(
                        || Holdings {
                            offsets: vec![0],
                            ..Holdings::default()
                        },
                    ),
                });
            }
        }
    }
    let local_cache = (!input.weights_only && input.exposure_cache.is_none() && variants.len() > 1)
        .then(|| ExposureCache::new(t, pools));
    let exposure_cache = input.exposure_cache.or(local_cache.as_ref());
    let mut clock = Clock {
        last: input.profile.then(Instant::now),
        stages: [Duration::ZERO; 5],
    };
    // Initialize before entering a parallel iterator. Overlapping callers
    // can wait on this lock without parking the Rayon workers it needs.
    let cached = input
        .exposure_cache
        .and_then(|c| c.prices.as_ref())
        .map(|prices| {
            prices.get_or_init(|| {
                let mut tiles = price_tiles(input, block);
                (0..t)
                    .step_by(block)
                    .map(|begin| {
                        let end = (begin + block).min(t);
                        let mut prices = PriceBlock::new(input, end - begin);
                        prices.fill(input, &mut tiles, begin, end);
                        if !input.weights_only {
                            prices.compact(input, begin, end);
                        }
                        prices
                    })
                    .collect()
            })
        });
    let mut stream = cached
        .is_none()
        .then(|| (price_tiles(input, block), PriceBlock::new(input, block)));
    let mut probe = vec![input.weights_only; pools];
    clock.mark(1);
    for begin in (0..t).step_by(block) {
        let end = (begin + block).min(t);
        let signals: Vec<_> = (begin..end)
            .into_par_iter()
            .map_init(Cross::default, |cross, s| {
                cross.prepare(input, s, &probe, &dot)
            })
            .collect();
        clock.mark(0);
        let prices = if let Some(prices) = cached {
            &prices[begin / block]
        } else {
            let (tiles, prices) = stream.as_mut().unwrap();
            prices.fill(input, tiles, begin, end);
            &*prices
        };
        let PriceBlock {
            returns,
            risk,
            centered,
        } = prices;
        clock.mark(1);
        states.par_iter_mut().for_each(|state| {
            let pool = state.pool;
            let group = state.group;
            let config = variants[state.variant];
            for (offset, day) in signals.iter().enumerate() {
                let s = begin + offset;
                let execution = input.execution_start + s;
                if execution >= input.rows {
                    continue;
                }
                let dest = execution - input.signal_start;
                let at = dest * n;
                let r = offset * n;
                let plan = &day[pool];
                let scheduled = s.is_multiple_of(config.rebalance);
                let target = if group < input.groups {
                    RowTarget::Groups {
                        long: &plan.members[group],
                        short: &[],
                        long_budget: 1.0,
                        short_budget: 0.0,
                    }
                } else if group == input.groups {
                    RowTarget::Groups {
                        long: &plan.members[0],
                        short: &plan.members[input.groups - 1],
                        long_budget: 0.5,
                        short_budget: 0.5,
                    }
                } else {
                    if input.weights_only && scheduled && plan.can_open {
                        state.first_live = state.first_live.min(dest);
                    }
                    state.decay.step(
                        &plan.normalized,
                        state.days,
                        input.signal_start,
                        s,
                        scheduled,
                    )
                };
                let market = Market {
                    rows: 1,
                    cols: n,
                    returns: &returns[r..r + n],
                    buy: if input.buy.is_empty() {
                        &[]
                    } else {
                        &input.buy[at..at + n]
                    },
                    sell: if input.sell.is_empty() {
                        &[]
                    } else {
                        &input.sell[at..at + n]
                    },
                };
                (state.pnl[dest], state.turnover[dest]) = state.engine.step_opt(
                    0,
                    if scheduled { target } else { RowTarget::Hold },
                    &market,
                    0,
                    &dot,
                    false,
                );
                if scheduled && let Some(snapshot) = &mut state.holdings {
                    snapshot.days.push(dest);
                    let (live, weights) = state.engine.live_entries(0);
                    for &col in live {
                        snapshot.columns.push(col as u32);
                        snapshot.weights.push(weights[col]);
                    }
                    snapshot.offsets.push(snapshot.columns.len());
                }
                if group == input.groups {
                    let dst = &mut state.held[r..r + n];
                    dst.fill(0.0);
                    let (live, weights) = state.engine.live_entries(0);
                    for &col in live {
                        dst[col] = weights[col];
                    }
                    state.active[offset] = state.engine.active(0);
                    if state.active[offset] {
                        state.first_live = state.first_live.min(dest);
                    }
                }
            }
        });
        clock.mark(3);
        if input.weights_only {
            for (pool, needed) in probe.iter_mut().enumerate() {
                *needed = states
                    .iter()
                    .any(|state| state.pool == pool && state.first_live == t);
            }
            continue;
        }
        let exposures: Vec<_> = (0..(end - begin) * pools * variants.len())
            .into_par_iter()
            .map_init(
                || (RowOps::default(), Default::default()),
                |(ops, scratch), item| {
                    let pool = item % pools;
                    let variant = (item / pools) % variants.len();
                    let offset = item / (pools * variants.len());
                    let s = begin + offset;
                    let state = &states[ls_indices[variant * pools + pool]];
                    let mut out = [f64::NAN; 4];
                    if input.execution_start + s < input.rows && state.active[offset] {
                        let at = offset * n;
                        let held = &state.held[at..at + n];
                        if let Some(row) = centered.get(offset * pools + pool) {
                            return row.exposure(held, scratch);
                        }
                        let universe = &input.universes[pool][s * n..(s + 1) * n];
                        let factors = [
                            &input.logcap[s * n..(s + 1) * n],
                            &risk[0][at..at + n],
                            &risk[1][at..at + n],
                            &risk[2][at..at + n],
                        ];
                        if let Some(cache) = exposure_cache {
                            let means = cache.means[s * pools + pool]
                                .get_or_init(|| factors.map(|r| ops.exposure_mean(r, universe)));
                            for (k, r) in factors.iter().enumerate() {
                                out[k] = ops.exposure_centered(held, r, universe, means[k]);
                            }
                        } else {
                            for (k, r) in factors.iter().enumerate() {
                                out[k] = ops.exposure(held, r, universe);
                            }
                        }
                    }
                    out
                },
            )
            .collect();
        for (variant, config) in variants.iter().enumerate() {
            for (offset, day) in signals.iter().enumerate() {
                for (pool, plan) in day.iter().enumerate() {
                    if plan.bad && (begin + offset).is_multiple_of(config.rebalance) {
                        outputs[variant][pool]
                            .bad_rows
                            .push(input.signal_start + begin + offset);
                    }
                    let dest = input.execution_start + begin + offset - input.signal_start;
                    if dest < t {
                        let item = (offset * variants.len() + variant) * pools + pool;
                        for (k, &value) in exposures[item].iter().enumerate() {
                            outputs[variant][pool].exposure[k * t + dest] = value;
                        }
                    }
                }
            }
        }
        clock.mark(4);
    }
    for state in states {
        let group = if input.weights_only {
            state.group - input.groups - 1
        } else {
            state.group
        };
        let out = &mut outputs[state.variant][state.pool];
        out.pnl[group * t..(group + 1) * t].copy_from_slice(&state.pnl);
        out.turnover[group * t..(group + 1) * t].copy_from_slice(&state.turnover);
        if input.weights_only || group == input.groups {
            out.first_live = state.first_live;
            out.holdings = state.holdings;
        }
    }
    outputs[0][0].stages = clock.stages.map(|v| v.as_secs_f64());
    outputs
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(rows: usize, constant_factor: bool) -> Vec<Output> {
        let factor = if constant_factor {
            vec![1.0; rows * 4]
        } else {
            [4.0, 3.0, 2.0, 1.0].repeat(rows)
        };
        let logcap = [4.0, 3.0, 2.0, 1.0].repeat(rows);
        let price: Vec<_> = (0..rows).flat_map(|i| [1.0 + i as f64; 4]).collect();
        let adjustment = vec![1.0; rows * 4];
        let universe = vec![true; rows * 4];
        let input = Input {
            rows,
            cols: 4,
            signal_start: 0,
            execution_start: 1,
            factor: &factor,
            logcap: &logcap,
            industry: Labels::I64(&[]),
            industry_zero_missing: false,
            vectors: vec![],
            universes: vec![&universe, &universe],
            price: Numbers::F64(&price),
            close: Numbers::F64(&price),
            adjustment: Numbers::F64(&adjustment),
            buy: &[],
            sell: &[],
            groups: 2,
            neutralize: 0,
            decay: 3,
            weighted: true,
            profile: false,
            weights_only: false,
            rebalance: 1,
            record_holdings: false,
            exposure_cache: None,
        };
        run(&input, |x, y| {
            crate::weights::sum(&x.iter().zip(y).map(|(a, b)| a * b).collect::<Vec<_>>())
        })
    }

    #[test]
    fn every_row_survives_work_block_boundaries() {
        for t in [63, 64, 65, 128, 129, 193, 300] {
            let out = fixture(t, false);
            for pool in &out {
                assert!(pool.bad_rows.is_empty());
                assert_eq!(pool.first_live, 1);
                for day in 1..t {
                    let ret = if day + 1 < t {
                        (day + 2) as f64 / (day + 1) as f64 - 1.0
                    } else {
                        0.0
                    };
                    for group in 0..2 {
                        assert_eq!(pool.pnl[group * t + day].to_bits(), ret.to_bits());
                        assert_eq!(
                            pool.turnover[group * t + day],
                            if day == 1 { 1.0 } else { 0.0 }
                        );
                    }
                    // LS holdings [.25, .25, -.25, -.25] give size exposure 1.
                    assert_eq!(pool.exposure[day], 1.0);
                }
            }
            assert_eq!(out[0].pnl, out[1].pnl);
            assert_eq!(out[0].turnover, out[1].turnover);
        }
    }

    #[test]
    fn last_signal_is_checked_even_without_an_execution_row() {
        // Two distinct groups are impossible for an all-equal four-column row.
        let out = fixture(193, true);
        assert_eq!(out[0].bad_rows, (0..193).collect::<Vec<_>>());
        assert_eq!(out[0].first_live, 193);
    }

    #[test]
    fn empty_window_has_no_books_to_advance() {
        let out = fixture(0, false);
        assert_eq!(out.len(), 2);
        assert!(
            out.iter()
                .all(|p| p.pnl.is_empty() && p.bad_rows.is_empty())
        );
    }

    #[test]
    fn shared_targets_keep_schedules_and_pool_means_independent() {
        let rows = 193;
        let factor: Vec<_> = (0..rows)
            .flat_map(|d| (0..8).map(move |j| ((j + d) % 8) as f64))
            .collect();
        let logcap = [8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0].repeat(rows);
        let price: Vec<_> = (0..rows)
            .flat_map(|d| (0..8).map(move |j| 1.0 + (d * (j + 1)) as f64 / 1000.0))
            .collect();
        let adj = vec![1.0; rows * 8];
        let pool = vec![true; rows * 8];
        let sub = [true, true, true, true, false, false, false, false].repeat(rows);
        let buy: Vec<_> = (0..rows * 8).map(|i| i % 11 != 0).collect();
        let sell: Vec<_> = (0..rows * 8).map(|i| i % 13 != 0).collect();
        let cache = ExposureCache::new(rows, 2);
        let mut input = Input {
            rows,
            cols: 8,
            signal_start: 0,
            execution_start: 1,
            factor: &factor,
            logcap: &logcap,
            industry: Labels::I64(&[]),
            industry_zero_missing: false,
            vectors: vec![],
            universes: vec![&pool, &sub],
            price: Numbers::F64(&price),
            close: Numbers::F64(&price),
            adjustment: Numbers::F64(&adj),
            buy: &buy,
            sell: &sell,
            groups: 2,
            neutralize: 0,
            decay: 3,
            weighted: false,
            profile: false,
            weights_only: false,
            rebalance: 1,
            record_holdings: true,
            exposure_cache: Some(&cache),
        };
        let variants = [
            Variant {
                decay: 3,
                rebalance: 3,
                weighted: true,
                record_holdings: false,
            },
            Variant {
                decay: 3,
                rebalance: 1,
                weighted: false,
                record_holdings: true,
            },
            Variant {
                decay: 3,
                rebalance: 3,
                weighted: false,
                record_holdings: true,
            },
            Variant {
                decay: 3,
                rebalance: 65,
                weighted: true,
                record_holdings: true,
            },
        ];
        let dot = |x: &[f64], y: &[f64]| {
            crate::weights::sum(&x.iter().zip(y).map(|(a, b)| a * b).collect::<Vec<_>>())
        };
        let output = run_many(&input, &variants, dot);
        assert_eq!(cache.means[0].get().unwrap()[0], 4.5);
        assert_eq!(cache.means[1].get().unwrap()[0], 6.5);
        input.exposure_cache = None;
        for (variant, result) in variants.iter().zip(output) {
            input.rebalance = variant.rebalance;
            input.weighted = variant.weighted;
            input.record_holdings = variant.record_holdings;
            for (expected, actual) in run(&input, dot).into_iter().zip(result) {
                for (a, b) in [
                    (&expected.pnl, &actual.pnl),
                    (&expected.turnover, &actual.turnover),
                    (&expected.exposure, &actual.exposure),
                ] {
                    assert_eq!(
                        a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        b.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                    );
                }
                assert_eq!(expected.bad_rows, actual.bad_rows);
                assert_eq!(expected.first_live, actual.first_live);
                match (expected.holdings, actual.holdings) {
                    (Some(a), Some(b)) => {
                        assert_eq!(
                            a.days,
                            (0..rows - 1)
                                .step_by(variant.rebalance)
                                .map(|d| d + 1)
                                .collect::<Vec<_>>()
                        );
                        assert_eq!(a.days, b.days);
                        assert_eq!(a.offsets, b.offsets);
                        assert_eq!(a.columns, b.columns);
                        assert_eq!(a.weights, b.weights);
                    }
                    (None, None) => (),
                    _ => panic!("holdings flag leaked between variants"),
                }
            }
        }
    }

    #[test]
    fn compact_decay_and_ledger_match_naive_dense_history() {
        let n = 313;
        let rows = 144;
        let start = 37;
        let dot = |x: &[f64], y: &[f64]| {
            crate::weights::sum(&x.iter().zip(y).map(|(a, b)| a * b).collect::<Vec<_>>())
        };
        for days in [0usize, 1, 2, 6, 12] {
            for rebalance in [1, 5] {
                let mut history: Vec<Vec<f64>> = Vec::new();
                let mut compact = Decay::new(days, rows);
                let mut sparse = Engine::new(1, n);
                let mut dense = Engine::new(1, n);
                for s in 0..rows {
                    let mut row = Normalized::default();
                    let mut want = vec![f64::NAN; n];
                    let mut buy = vec![true; n];
                    let mut sell = vec![true; n];
                    let mut returns = vec![0.; n];
                    for j in 0..n {
                        let id = j * 23 + s * 5;
                        if (j + s / 3) % 5 < 3 {
                            want[j] = match id % 19 {
                                _ if s == 63 || id % 13 == 0 => f64::NAN,
                                0 => -0.0,
                                _ => ((id % 29) as f64 - 14.0) / 1703.0,
                            };
                            row.cols.push(j);
                            row.weights.push(want[j]);
                        }
                        let stop = id % 17 == 0 || (j == 3 && (3..23).contains(&s));
                        buy[j] = !stop && id % 7 != 0;
                        sell[j] = !stop && id % 11 != 0;
                        returns[j] = if stop {
                            f64::NAN
                        } else {
                            (id % 101) as f64 / 1000.0 - 0.05
                        };
                    }
                    history.push(want.clone());
                    if days > 1 {
                        let kk = (days - 1).min(start + s);
                        let den = ((kk + 1) * days) as f64 - (kk * (kk + 1)) as f64 / 2.0;
                        for (j, v) in want.iter_mut().enumerate() {
                            if !v.is_nan() {
                                let mut total = 0.;
                                for k in 0..days.min(s + 1) {
                                    let x = history[s - k][j];
                                    total += (days - k) as f64 * if x.is_nan() { 0.0 } else { x };
                                }
                                *v = total / den;
                            }
                        }
                    }
                    let market = Market {
                        rows: 1,
                        cols: n,
                        returns: &returns,
                        buy: &buy,
                        sell: &sell,
                    };
                    let scheduled = s % rebalance == 0;
                    let target = compact.step(&row, days, start, s, scheduled);
                    if let RowTarget::Indexed(cols, values) = &target {
                        for (&j, &v) in cols.iter().zip(*values) {
                            assert_eq!(v.to_bits(), want[j].to_bits());
                        }
                    }
                    let a = sparse.step(0, target, &market, 0, &dot);
                    let b = dense.step(
                        0,
                        if scheduled {
                            RowTarget::Dense(&want)
                        } else {
                            RowTarget::Hold
                        },
                        &market,
                        0,
                        &dot,
                    );
                    assert_eq!(
                        [a.0.to_bits(), a.1.to_bits()],
                        [b.0.to_bits(), b.1.to_bits()]
                    );
                    assert!(
                        sparse
                            .held()
                            .iter()
                            .zip(dense.held())
                            .all(|(x, y)| x.to_bits() == y.to_bits())
                    );
                }
            }
        }
    }

    #[test]
    fn distinct_decays_share_group_books_and_cached_risks() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let (rows, n) = (275, 41);
        let data: Vec<_> = (0..rows * n)
            .map(|k| 1.0 + (k % 113) as f64 / 100.)
            .collect();
        let ones = vec![1.; rows * n];
        let pool = vec![true; rows * n];
        let cache = ExposureCache::with_prices(rows, 1);
        let mut input = Input {
            rows,
            cols: n,
            signal_start: 0,
            execution_start: 1,
            factor: &data,
            logcap: &data,
            industry: Labels::I64(&[]),
            industry_zero_missing: false,
            vectors: vec![],
            universes: vec![&pool],
            price: Numbers::F64(&data),
            close: Numbers::F64(&data),
            adjustment: Numbers::F64(&ones),
            buy: &[],
            sell: &[],
            groups: 5,
            neutralize: 0,
            decay: 0,
            weighted: true,
            weights_only: false,
            profile: false,
            rebalance: 1,
            record_holdings: true,
            exposure_cache: Some(&cache),
        };
        let variants = [0, 1, 6, 12, 6].map(|decay| Variant {
            decay,
            rebalance: 1,
            weighted: true,
            record_holdings: decay != 1,
        });
        let calls = AtomicUsize::new(0);
        let dot = |x: &[f64], y: &[f64]| {
            calls.fetch_add(1, Ordering::Relaxed);
            x.iter().zip(y).map(|(a, b)| a * b).sum()
        };
        let full = run_many(&input, &variants, dot);
        // Five groups, L/S and just three weighted ledgers, no duplicate days.
        assert_eq!(calls.load(Ordering::Relaxed), (5 + 1 + 3) * (rows - 1));
        let blocks = cache.prices.as_ref().unwrap().get().unwrap();
        assert_eq!(blocks.len(), rows.div_ceil(BLOCK));
        assert!(blocks[3].risk[2][50 * n].is_finite());
        let again = run_many(&input, &variants, dot);
        input.exposure_cache = None;
        let bits = |a: &[f64]| a.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        for ((v, result), repeat) in variants.iter().zip(&full).zip(again) {
            input.decay = v.decay;
            input.record_holdings = v.record_holdings;
            let single = run(&input, dot);
            for actual in [&result[0], &repeat[0]] {
                let expected = &single[0];
                assert_eq!(bits(&actual.pnl), bits(&expected.pnl));
                assert_eq!(bits(&actual.turnover), bits(&expected.turnover));
                assert_eq!(bits(&actual.exposure), bits(&expected.exposure));
                assert_eq!(actual.first_live, expected.first_live);
                assert_eq!(actual.bad_rows, expected.bad_rows);
                assert_eq!(
                    actual.holdings.as_ref().map(|h| bits(&h.weights)),
                    expected.holdings.as_ref().map(|h| bits(&h.weights))
                );
            }
        }
        // With narrow membership the same cache stores centered values
        // instead of three full risk panels. Restore zeros before summing.
        let narrow: Vec<_> = (0..n * rows).map(|i| i % 3 == 0).collect();
        let compact = ExposureCache::with_prices(rows, 1);
        input.universes = vec![&narrow];
        let expected = run(&input, dot);
        input.exposure_cache = Some(&compact);
        let actual = run(&input, dot);
        assert_eq!(bits(&expected[0].exposure), bits(&actual[0].exposure));
        let first = &compact.prices.as_ref().unwrap().get().unwrap()[0];
        assert!(first.risk[0].is_empty());
        assert_eq!(first.centered.len(), BLOCK);
        input.universes = vec![&pool];
        let fast_cache = ExposureCache::with_prices(rows, 1);
        input.exposure_cache = Some(&fast_cache);
        input.weights_only = true;
        let fast = run_many(&input, &variants, dot);
        for (actual, expected) in fast.iter().zip(&full) {
            assert_eq!(bits(&actual[0].pnl), bits(&expected[0].pnl[6 * rows..]));
            assert_eq!(
                bits(&actual[0].turnover),
                bits(&expected[0].turnover[6 * rows..])
            );
            assert_eq!(actual[0].first_live, expected[0].first_live);
            assert!(actual[0].exposure.is_empty() && actual[0].holdings.is_none());
        }
        assert!(
            fast_cache.prices.as_ref().unwrap().get().unwrap()[0]
                .risk
                .iter()
                .all(Vec::is_empty)
        );
    }
}
