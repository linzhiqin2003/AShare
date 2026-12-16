//! Pure weight accounting. Targets are execution-day weights, never shifted here.
//! Preserve NumPy's compact column order and pairwise reductions exactly.

use rayon::prelude::*;
use tradecore::direction_allowed;

const TOL: f64 = 1e-12;

pub use panelops_core::numpy_exact::sum;

fn positive(x: f64) -> f64 {
    if x < 0.0 { 0.0 } else { x }
}

fn clean(x: f64) -> f64 {
    if x.is_nan() {
        0.0
    } else {
        x.clamp(-f64::MAX, f64::MAX)
    }
}

/// Dense targets or shared group labels. Missing labels are -1.
pub enum Plan<'a> {
    Dense(&'a [f64]),
    Groups {
        labels: &'a [i64],
        long: i64,
        short: i64,
        long_budget: f64,
        short_budget: f64,
    },
}

pub struct Market<'a> {
    pub rows: usize,
    pub cols: usize,
    pub returns: &'a [f64],
    pub buy: &'a [bool],
    pub sell: &'a [bool],
}

pub struct Output {
    pub weights: Option<Vec<f64>>,
    pub pnl: Vec<f64>,
    pub turnover: Vec<f64>,
}

#[derive(Default)]
struct Scratch {
    held: Vec<f64>,
    held_dirty: Vec<usize>,
    target: Vec<f64>,
    previous: Vec<f64>,
    current: Vec<f64>,
    returns: Vec<f64>,
    cols: Vec<usize>,
    frozen: Vec<bool>,
    select: Vec<f64>,
    negative: Vec<f64>,
    positive: Vec<f64>,
    huge_target: bool,
}

impl Scratch {
    #[inline]
    fn push(&mut self, col: usize, want: f64, prev: f64, ret: f64) {
        if prev != 0.0 || (want != 0.0 && !want.is_nan()) {
            let w = clean(want);
            self.huge_target |= w.abs() > 1e280;
            self.cols.push(col);
            self.target.push(w);
            self.previous.push(prev);
            self.returns.push(clean(ret));
        }
    }

    #[inline]
    fn push_finite_want(&mut self, col: usize, want: f64, prev: f64, ret: f64) {
        if prev != 0.0 || want != 0.0 {
            self.huge_target |= want.abs() > 1e280;
            self.cols.push(col);
            self.target.push(want);
            self.previous.push(prev);
            self.returns.push(clean(ret));
        }
    }

    fn selected_sum(&mut self, previous: bool, positive: bool, frozen: Option<bool>) -> f64 {
        let values = if previous {
            &self.previous
        } else {
            &self.target
        };
        self.select.clear();
        for (j, &v) in values.iter().enumerate() {
            if (if positive { v > 0.0 } else { v < 0.0 })
                && frozen.is_none_or(|state| self.frozen[j] == state)
            {
                self.select.push(v);
            }
        }
        let s = sum(&self.select);
        if positive { s } else { -s }
    }

    // A normalized row mixes signs almost at random. Compact both sides in
    // column order without branching on the sign. Never add padding zeros:
    // they would change the shape of the NumPy reduction tree.
    fn sides(&mut self, free_only: bool) -> (f64, f64) {
        self.positive.resize(self.target.len(), 0.0);
        self.negative.resize(self.target.len(), 0.0);
        let (mut pos, mut neg) = (0, 0);
        for (j, &v) in self.target.iter().enumerate() {
            if free_only && self.frozen[j] {
                continue;
            }
            self.positive[pos] = v;
            self.negative[neg] = v;
            pos += usize::from(v > 0.0);
            neg += usize::from(v < 0.0);
        }
        (sum(&self.positive[..pos]), -sum(&self.negative[..neg]))
    }

    fn advance(&mut self, market: &Market<'_>, start: usize, indexed: bool) {
        self.frozen.clear();
        self.frozen.resize(self.cols.len(), false);
        let buy_row = if market.buy.is_empty() {
            &[][..]
        } else {
            &market.buy[start..start + market.cols]
        };
        let sell_row = if market.sell.is_empty() {
            &[][..]
        } else {
            &market.sell[start..start + market.cols]
        };
        if !self.huge_target {
            // Iteration 0 has no frozen columns, so free == total and scale == 1.0
            // for every nonzero side (exact in IEEE-754 while total is finite).
            let mut changed = false;
            for j in 0..self.cols.len() {
                let prev = self.previous[j];
                let target = self.target[j];
                let cand = if target == 0.0 { 0.0 } else { target };
                self.current[j] = cand;
                let col = self.cols[j];
                let buy = buy_row.is_empty() || buy_row[col];
                let sell = sell_row.is_empty() || sell_row[col];
                if (!direction_allowed(true, buy, sell) && cand > prev + TOL)
                    || (!direction_allowed(false, buy, sell) && cand < prev - TOL)
                {
                    self.frozen[j] = true;
                    changed = true;
                }
            }
            if !changed {
                return;
            }
        }
        let (long, short) = if indexed {
            self.sides(false)
        } else {
            (
                self.selected_sum(false, true, None),
                self.selected_sum(false, false, None),
            )
        };
        loop {
            let (used_long, used_short, free_long, free_short) = if indexed {
                let (fl, fs) = self.sides(true);
                self.select.clear();
                let mut neg = 0;
                for (&frozen, &prev) in self.frozen.iter().zip(&self.previous) {
                    if frozen {
                        if prev > 0.0 {
                            self.select.push(prev);
                        } else if prev < 0.0 {
                            self.negative[neg] = prev;
                            neg += 1;
                        }
                    }
                }
                (sum(&self.select), -sum(&self.negative[..neg]), fl, fs)
            } else {
                let (ul, fl) = if long > 0.0 {
                    (
                        self.selected_sum(true, true, Some(true)),
                        self.selected_sum(false, true, Some(false)),
                    )
                } else {
                    (0.0, 0.0)
                };
                let (us, fs) = if short > 0.0 {
                    (
                        self.selected_sum(true, false, Some(true)),
                        self.selected_sum(false, false, Some(false)),
                    )
                } else {
                    (0.0, 0.0)
                };
                (ul, us, fl, fs)
            };
            let sl = if long > 0.0 && free_long > 0.0 {
                positive(long - used_long) / free_long
            } else {
                0.0
            };
            let ss = if short > 0.0 && free_short > 0.0 {
                positive(short - used_short) / free_short
            } else {
                0.0
            };
            let mut changed = false;
            for j in 0..self.cols.len() {
                let prev = self.previous[j];
                let target = self.target[j];
                let cand = if self.frozen[j] {
                    prev
                } else if target == 0.0 {
                    0.0
                } else {
                    target * if target > 0.0 { sl } else { ss }
                };
                self.current[j] = cand;
                if !self.frozen[j] {
                    let col = self.cols[j];
                    let buy = buy_row.is_empty() || buy_row[col];
                    let sell = sell_row.is_empty() || sell_row[col];
                    if (!direction_allowed(true, buy, sell) && cand > prev + TOL)
                        || (!direction_allowed(false, buy, sell) && cand < prev - TOL)
                    {
                        self.frozen[j] = true;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }
}

/// A target row, with group member columns in ascending order.
pub enum RowTarget<'a> {
    Hold,
    /// Ascending pool columns and matching compact weights (including gaps).
    Indexed(&'a [usize], &'a [f64]),
    Dense(&'a [f64]),
    Groups {
        long: &'a [usize],
        short: &'a [usize],
        long_budget: f64,
        short_budget: f64,
    },
}

/// Shared weight ledger used by both dense batch and streaming research modes.
pub struct Engine {
    previous: Vec<Vec<f64>>,
    live: Vec<Vec<usize>>,
    scratch: Scratch,
}
impl Engine {
    pub fn new(books: usize, cols: usize) -> Self {
        Self {
            previous: vec![vec![0.0; cols]; books],
            live: vec![Vec::new(); books],
            scratch: Scratch::default(),
        }
    }
    pub fn held(&self) -> &[f64] {
        &self.scratch.held
    }
    pub fn active(&self, book: usize) -> bool {
        !self.live[book].is_empty()
    }
    /// Sorted nonzero `(column, weight)` entries for `book` after the latest step.
    pub fn live_entries(&self, book: usize) -> (&[usize], &[f64]) {
        (&self.live[book], &self.previous[book])
    }
    pub fn step(
        &mut self,
        book: usize,
        plan: RowTarget<'_>,
        market: &Market<'_>,
        start: usize,
        dot: &impl Fn(&[f64], &[f64]) -> f64,
    ) -> (f64, f64) {
        self.step_opt(book, plan, market, start, dot, true)
    }
    pub fn step_opt(
        &mut self,
        book: usize,
        plan: RowTarget<'_>,
        market: &Market<'_>,
        start: usize,
        dot: &impl Fn(&[f64], &[f64]) -> f64,
        need_held: bool,
    ) -> (f64, f64) {
        let previous = &mut self.previous[book];
        let live = &mut self.live[book];
        let scratch = &mut self.scratch;
        let ret_row = &market.returns[start..start + market.cols];
        if !need_held && matches!(plan, RowTarget::Hold) {
            // A hold cannot change the live set, including frozen positions
            // outside today's pool. Keep exactly the compact dot operands.
            if live.is_empty() {
                return (0.0, 0.0);
            }
            scratch.current.resize(live.len(), 0.0);
            scratch.returns.resize(live.len(), 0.0);
            let mut finite = true;
            for ((w, r), &col) in scratch
                .current
                .iter_mut()
                .zip(&mut scratch.returns)
                .zip(live.iter())
            {
                *w = previous[col];
                *r = clean(ret_row[col]);
                finite &= w.is_finite();
            }
            // Preserve exceptional turnover (e.g. inf - inf) on the general path.
            if finite {
                return (dot(&scratch.current, &scratch.returns), 0.0);
            }
        }
        scratch.cols.clear();
        scratch.target.clear();
        scratch.previous.clear();
        scratch.returns.clear();
        scratch.huge_target = false;
        let indexed = matches!(plan, RowTarget::Indexed(..));
        let hold = matches!(plan, RowTarget::Hold);
        match plan {
            RowTarget::Hold => {
                for &col in live.iter() {
                    let prev = previous[col];
                    scratch.push_finite_want(col, prev, prev, ret_row[col]);
                }
            }
            RowTarget::Indexed(columns, weights) => {
                // Frozen holdings can outlive pool membership. Merge them
                // back in the exact order used by the dense dot and turnover.
                let mut i = 0;
                for (&col, &want) in columns.iter().zip(weights) {
                    while i < live.len() && live[i] < col {
                        let prev = live[i];
                        scratch.push(prev, 0.0, previous[prev], ret_row[prev]);
                        i += 1;
                    }
                    let prev = previous[col];
                    i += usize::from(prev != 0.0);
                    scratch.push(col, want, prev, ret_row[col]);
                }
                for &col in &live[i..] {
                    scratch.push(col, 0.0, previous[col], ret_row[col]);
                }
            }
            RowTarget::Dense(target) => {
                for (j, &want) in target.iter().enumerate() {
                    scratch.push(j, want, previous[j], ret_row[j]);
                }
            }
            RowTarget::Groups {
                long: l,
                short: s,
                long_budget,
                short_budget,
            } => {
                let wl = if l.is_empty() {
                    0.0
                } else {
                    long_budget * (1.0 / l.len() as f64)
                };
                if s.is_empty() {
                    // Two-way sorted merge for the common long-only case.
                    let (mut a, mut c) = (0usize, 0usize);
                    while a < l.len() && c < live.len() {
                        let il = l[a];
                        let ip = live[c];
                        if il < ip {
                            scratch.push_finite_want(il, wl, previous[il], ret_row[il]);
                            a += 1;
                        } else if ip < il {
                            scratch.push_finite_want(ip, 0.0, previous[ip], ret_row[ip]);
                            c += 1;
                        } else {
                            scratch.push_finite_want(il, wl, previous[il], ret_row[il]);
                            a += 1;
                            c += 1;
                        }
                    }
                    for &il in &l[a..] {
                        scratch.push_finite_want(il, wl, previous[il], ret_row[il]);
                    }
                    for &ip in &live[c..] {
                        scratch.push_finite_want(ip, 0.0, previous[ip], ret_row[ip]);
                    }
                } else {
                    let ws = short_budget * (1.0 / s.len() as f64);
                    let (mut a, mut b, mut c) = (0, 0, 0);
                    loop {
                        let il = l.get(a).copied().unwrap_or(usize::MAX);
                        let is = s.get(b).copied().unwrap_or(usize::MAX);
                        let ip = live.get(c).copied().unwrap_or(usize::MAX);
                        let col = il.min(is).min(ip);
                        if col == usize::MAX {
                            break;
                        }
                        let want =
                            (if col == il { wl } else { 0.0 }) - (if col == is { ws } else { 0.0 });
                        scratch.push_finite_want(col, want, previous[col], ret_row[col]);
                        a += usize::from(col == il);
                        b += usize::from(col == is);
                        c += usize::from(col == ip);
                    }
                }
            }
        }
        if need_held {
            if scratch.held.len() != market.cols {
                scratch.held.resize(market.cols, 0.0);
                scratch.held.fill(0.0);
                scratch.held_dirty.clear();
            } else {
                for &c in &scratch.held_dirty {
                    scratch.held[c] = 0.0;
                }
                scratch.held_dirty.clear();
            }
        }
        if scratch.cols.is_empty() {
            return (0.0, 0.0);
        }
        scratch.current.resize(scratch.cols.len(), 0.0);
        if hold {
            scratch.current.copy_from_slice(&scratch.previous);
        } else if market.buy.is_empty() && market.sell.is_empty() {
            scratch.current.copy_from_slice(&scratch.target);
        } else {
            scratch.advance(market, start, indexed);
        }
        let pnl = dot(&scratch.current, &scratch.returns);
        scratch.select.clear();
        live.clear();
        if need_held {
            for (j, &col) in scratch.cols.iter().enumerate() {
                let cur = scratch.current[j];
                scratch.select.push((cur - scratch.previous[j]).abs());
                previous[col] = cur;
                scratch.held[col] = cur;
                scratch.held_dirty.push(col);
                if cur != 0.0 {
                    live.push(col);
                }
            }
        } else {
            for (j, &col) in scratch.cols.iter().enumerate() {
                let cur = scratch.current[j];
                scratch.select.push((cur - scratch.previous[j]).abs());
                previous[col] = cur;
                if cur != 0.0 {
                    live.push(col);
                }
            }
        }
        (pnl, sum(&scratch.select))
    }
}

/// All plans run inside one detached call. Dot uses NumPy's installed float64
/// kernel so the BLAS provider and its accumulation order cannot change.
pub fn run_batch(
    market: &Market<'_>,
    plans: &[(Plan<'_>, bool)],
    dot: impl Fn(&[f64], &[f64]) -> f64 + Sync,
) -> Vec<Output> {
    struct Labels<'a> {
        labels: &'a [i64],
        keys: Vec<i64>,
        direct: bool,
    }
    let mut labels: Vec<Labels<'_>> = Vec::new();
    for (plan, _) in plans {
        if let Plan::Groups {
            labels: values,
            long,
            short,
            ..
        } = plan
        {
            let index = labels
                .iter()
                .position(|c| c.labels.as_ptr() == values.as_ptr())
                .unwrap_or_else(|| {
                    labels.push(Labels {
                        labels: values,
                        keys: Vec::new(),
                        direct: false,
                    });
                    labels.len() - 1
                });
            labels[index].keys.push(*long);
            if *short >= 0 {
                labels[index].keys.push(*short);
            }
        }
    }
    for cache in &mut labels {
        cache.keys.sort_unstable();
        cache.keys.dedup();
        cache.direct = cache.keys.iter().enumerate().all(|(i, &k)| k == i as i64);
    }
    let selections: Vec<_> = plans
        .iter()
        .map(|(p, _)| match p {
            Plan::Dense(_) => None,
            Plan::Groups {
                labels: values,
                long,
                short,
                ..
            } => {
                let i = labels
                    .iter()
                    .position(|c| c.labels.as_ptr() == values.as_ptr())
                    .unwrap();
                Some((
                    i,
                    labels[i].keys.binary_search(long).unwrap(),
                    labels[i].keys.binary_search(short).ok(),
                ))
            }
        })
        .collect();
    let mut outputs: Vec<_> = plans
        .iter()
        .map(|(_, keep)| Output {
            weights: keep.then(|| vec![0.0; market.rows * market.cols]),
            pnl: vec![0.0; market.rows],
            turnover: vec![0.0; market.rows],
        })
        .collect();
    if plans.is_empty() || market.rows == 0 {
        return outputs;
    }
    if plans.len() == 1 {
        let mut engine = Engine::new(1, market.cols);
        let mut members: Vec<Vec<Vec<usize>>> = labels
            .iter()
            .map(|c| vec![Vec::new(); c.keys.len()])
            .collect();
        let (plan, keep) = &plans[0];
        let out = &mut outputs[0];
        for day in 0..market.rows {
            let start = day * market.cols;
            for (ci, cache) in labels.iter().enumerate() {
                for row in &mut members[ci] {
                    row.clear();
                }
                for (j, &g) in cache.labels[start..start + market.cols].iter().enumerate() {
                    let index = if cache.direct {
                        (g >= 0 && (g as usize) < cache.keys.len()).then_some(g as usize)
                    } else {
                        cache.keys.binary_search(&g).ok()
                    };
                    if let Some(i) = index {
                        members[ci][i].push(j);
                    }
                }
            }
            let target = match plan {
                Plan::Dense(target) => RowTarget::Dense(&target[start..start + market.cols]),
                Plan::Groups {
                    long_budget,
                    short_budget,
                    ..
                } => {
                    let (cache, long, short) = selections[0].unwrap();
                    RowTarget::Groups {
                        long: &members[cache][long],
                        short: short.map_or(&[], |i| &members[cache][i]),
                        long_budget: *long_budget,
                        short_budget: *short_budget,
                    }
                }
            };
            (out.pnl[day], out.turnover[day]) =
                engine.step_opt(0, target, market, start, &dot, *keep);
            if let Some(held) = &mut out.weights {
                held[start..start + market.cols].copy_from_slice(engine.held());
            }
        }
        return outputs;
    }
    // Multi-book parallel path: bounded 64-row blocks keep memory O(BLOCK * N)
    // while running both daily label scans and independent books across cores.
    const BLOCK: usize = 64;
    let mut engines: Vec<Engine> = (0..plans.len())
        .map(|_| Engine::new(1, market.cols))
        .collect();
    for begin in (0..market.rows).step_by(BLOCK) {
        let end = (begin + BLOCK).min(market.rows);
        let block_labels: Vec<Vec<Vec<Vec<usize>>>> = labels
            .iter()
            .map(|cache| {
                let k = cache.keys.len();
                let est = market.cols / k.max(1) + 16;
                (begin..end)
                    .into_par_iter()
                    .map(|day| {
                        let start = day * market.cols;
                        let mut rows: Vec<Vec<usize>> =
                            (0..k).map(|_| Vec::with_capacity(est)).collect();
                        for (j, &g) in cache.labels[start..start + market.cols].iter().enumerate() {
                            let index = if cache.direct {
                                (g >= 0 && (g as usize) < k).then_some(g as usize)
                            } else {
                                cache.keys.binary_search(&g).ok()
                            };
                            if let Some(i) = index {
                                rows[i].push(j);
                            }
                        }
                        rows
                    })
                    .collect()
            })
            .collect();
        engines
            .par_iter_mut()
            .zip(outputs.par_iter_mut())
            .enumerate()
            .for_each(|(book, (engine, out))| {
                let (plan, keep) = &plans[book];
                let sel = selections[book];
                for day in begin..end {
                    let offset = day - begin;
                    let start = day * market.cols;
                    let target = match plan {
                        Plan::Dense(target) => {
                            RowTarget::Dense(&target[start..start + market.cols])
                        }
                        Plan::Groups {
                            long_budget,
                            short_budget,
                            ..
                        } => {
                            let (cache, long, short) = sel.unwrap();
                            let day_rows = &block_labels[cache][offset];
                            RowTarget::Groups {
                                long: &day_rows[long],
                                short: short.map_or(&[], |i| &day_rows[i]),
                                long_budget: *long_budget,
                                short_budget: *short_budget,
                            }
                        }
                    };
                    (out.pnl[day], out.turnover[day]) =
                        engine.step_opt(0, target, market, start, &dot, *keep);
                    if let Some(held) = &mut out.weights {
                        held[start..start + market.cols].copy_from_slice(engine.held());
                    }
                }
            });
    }
    outputs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buy_and_sell_freeze_changes_in_weight_not_position_sign() {
        // Covering a short is a buy; reducing a long is a sell. The reverse
        // trades remain allowed even on the same restricted columns.
        let market = Market {
            rows: 2,
            cols: 4,
            returns: &[0.0; 8],
            buy: &[true, true, true, true, false, true, false, true],
            sell: &[true, true, true, true, true, false, true, false],
        };
        let target = [-0.25, 0.25, 0.25, -0.25, 0.0, 0.0, 0.5, -0.5];
        let out = run_batch(&market, &[(Plan::Dense(&target), true)], |_, _| 0.0);
        assert_eq!(out[0].weights.as_ref().unwrap(), &target[..4].repeat(2));
        assert_eq!(out[0].turnover, [1.0, 0.0]);
        let reverse = [-0.25, 0.25, 0.25, -0.25, -0.5, 0.5, 0.0, 0.0];
        let out = run_batch(&market, &[(Plan::Dense(&reverse), true)], |_, _| 0.0);
        assert_eq!(out[0].weights.as_ref().unwrap(), &reverse);
        assert_eq!(out[0].turnover, [1.0, 1.0]);
    }

    #[test]
    fn frozen_longs_and_shorts_consume_separate_budgets() {
        let mut sell = [true; 12];
        sell[6] = false;
        let mut buy = [true; 12];
        buy[9] = false;
        let market = Market {
            rows: 2,
            cols: 6,
            returns: &[0.125; 12],
            buy: &buy,
            sell: &sell,
        };
        let target = [
            0.25, 0.25, 0.0, -0.125, -0.125, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, -0.25,
        ];
        let out = run_batch(&market, &[(Plan::Dense(&target), true)], |x, y| {
            sum(&x.iter().zip(y).map(|(a, b)| a * b).collect::<Vec<_>>())
        });
        assert_eq!(
            &out[0].weights.as_ref().unwrap()[6..],
            &[0.25, 0.0, 0.25, -0.125, 0.0, -0.125]
        );
        assert_eq!(out[0].turnover, [0.75, 0.75]);
        assert_eq!(out[0].pnl, [0.03125, 0.03125]);
    }

    #[test]
    fn frozen_weight_can_exceed_new_budget_without_reversing_free_side() {
        let market = Market {
            rows: 2,
            cols: 3,
            returns: &[0.0; 6],
            buy: &[],
            sell: &[true, true, true, false, true, true],
        };
        let target = [0.5, 0.0, -0.5, 0.0, 0.25, -0.25];
        let out = run_batch(&market, &[(Plan::Dense(&target), true)], |_, _| 0.0);
        assert_eq!(&out[0].weights.as_ref().unwrap()[3..], &[0.5, 0.0, -0.25]);
    }

    #[test]
    fn freezing_reallocates_remaining_budget() {
        let market = Market {
            rows: 2,
            cols: 4,
            returns: &[0.0; 8],
            buy: &[true, true, true, true, false, true, true, true],
            sell: &[true, true, true, true, false, true, true, true],
        };
        let target = [0.25, 0.25, 0.25, 0.25, 0.0, 0.0, 0.5, 0.5];
        let out = run_batch(&market, &[(Plan::Dense(&target), true)], |_, _| 0.0);
        assert_eq!(
            out[0].weights.as_ref().unwrap(),
            &[0.25, 0.25, 0.25, 0.25, 0.25, 0.0, 0.375, 0.375]
        );
        assert_eq!(out[0].turnover, [1.0, 0.5]);
    }

    #[test]
    fn parallel_batch_matches_serial_and_preserves_signed_zero() {
        // Source: P-030 parallel run_batch + held_dirty signed-zero regression.
        let (rows, cols) = (130, 12);
        let mut returns = vec![0.0; rows * cols];
        let mut buy = vec![true; rows * cols];
        let mut sell = vec![true; rows * cols];
        let mut labels = vec![0i64; rows * cols];
        let mut dense = vec![0.0; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                let k = r * cols + c;
                returns[k] = (((r * 7 + c * 13) % 29) as f64 - 14.0) * 0.002;
                buy[k] = (r + c * 3) % 7 != 0;
                sell[k] = (r * 2 + c * 5) % 11 != 0;
                labels[k] = ((r + c) % 4) as i64;
                dense[k] = if (r + c) % 5 == 0 {
                    -0.1
                } else if (r + c) % 3 == 0 {
                    0.15
                } else {
                    0.0
                };
            }
        }
        let market = Market {
            rows,
            cols,
            returns: &returns,
            buy: &buy,
            sell: &sell,
        };
        let dot =
            |x: &[f64], y: &[f64]| sum(&x.iter().zip(y).map(|(a, b)| a * b).collect::<Vec<_>>());
        let plans = vec![
            (
                Plan::Groups {
                    labels: &labels,
                    long: 0,
                    short: -1,
                    long_budget: 1.0,
                    short_budget: 0.0,
                },
                true,
            ),
            (
                Plan::Groups {
                    labels: &labels,
                    long: 0,
                    short: 3,
                    long_budget: 0.5,
                    short_budget: 0.5,
                },
                true,
            ),
            (Plan::Dense(&dense), true),
            (Plan::Dense(&dense), false),
        ];
        let batch = run_batch(&market, &plans, dot);
        for (i, single_plan) in plans.iter().enumerate() {
            let p = match &single_plan.0 {
                Plan::Dense(s) => Plan::Dense(s),
                Plan::Groups {
                    labels,
                    long,
                    short,
                    long_budget,
                    short_budget,
                } => Plan::Groups {
                    labels,
                    long: *long,
                    short: *short,
                    long_budget: *long_budget,
                    short_budget: *short_budget,
                },
            };
            let serial = &run_batch(&market, &[(p, single_plan.1)], dot)[0];
            assert_eq!(
                batch[i].pnl.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                serial.pnl.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            assert_eq!(
                batch[i]
                    .turnover
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                serial
                    .turnover
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                batch[i]
                    .weights
                    .as_ref()
                    .map(|w| w.iter().map(|v| v.to_bits()).collect::<Vec<_>>()),
                serial
                    .weights
                    .as_ref()
                    .map(|w| w.iter().map(|v| v.to_bits()).collect::<Vec<_>>())
            );
        }
    }
}
