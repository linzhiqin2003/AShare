//! Translate product targets and a rolling contract schedule into Stepper rows.
use crate::{Market, Output, Row, Settings, Stepper, TargetKind, Vectors, validate, with_pool};
use rayon::prelude::*;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ProductKind {
    Lots,
    Notional,
    Margin,
}

pub struct ProductSchedule<'a> {
    pub held: &'a [i64],
    pub p: usize,
    pub end_row: &'a [i64],
    pub margin_rate: &'a [f64],
    pub is_future: &'a [u8],
}

pub struct ProductPlan<'a> {
    pub weights: &'a [f64],
    pub kind: ProductKind,
}

#[derive(Default)]
pub struct ProductStats {
    pub roll_rounding_events: u64,
    pub roll_rounding_notional: f64,
    pub roll_overlap_events: u64,
    pub landings: u64,
    pub liquidation_rows: u64,
    pub liquidation_dropped_waits: u64,
    pub liquidation_dropped_units: f64,
}

pub type ProductOutput = (Output, ProductStats);

pub struct PreparedSchedule<'a> {
    schedule: ProductSchedule<'a>,
    first: Vec<i64>,
    owner: Vec<i64>,
    changed: Vec<bool>,
    ending_indptr: Vec<usize>,
    ending_cols: Vec<usize>,
    future_mask: Vec<bool>,
    validate_targets: bool,
}

impl<'a> PreparedSchedule<'a> {
    pub fn new(
        m: &Market<'_>,
        schedule: ProductSchedule<'a>,
        validate_targets: bool,
    ) -> Result<Self, String> {
        let futures = m
            .futures
            .as_ref()
            .ok_or("product schedules require a futures market")?;
        let ProductSchedule {
            held,
            p,
            end_row,
            margin_rate,
            is_future,
        } = schedule;
        if m.t == 0 || m.n == 0 || m.t.checked_mul(p) != Some(held.len()) {
            return Err("held: expected T by P contract indices".into());
        }
        if held.iter().any(|&h| h < -1 || h >= m.n as i64) {
            return Err("held: contract index outside [-1, N)".into());
        }
        if end_row.len() != m.n || end_row.iter().any(|&d| !(0..=m.t as i64).contains(&d)) {
            return Err("end_row: expected N row indices in [0, T]".into());
        }
        if is_future.len() != m.n || is_future.iter().any(|&v| v > 1) {
            return Err("is_future: expected N boolean flags".into());
        }
        if m.t.checked_mul(m.n) != Some(margin_rate.len()) {
            return Err("margin_rate: expected T by N panel".into());
        }
        let first = validate::first_close(m.price, m.t, m.n);
        // Products visited later own contracts that appear in multiple schedules.
        let mut owner = vec![-1; m.n];
        let mut changed = vec![true; m.t];
        for (day, change) in changed.iter_mut().enumerate() {
            let start = day * p;
            let row = &held[start..start + p];
            for (k, &h) in row.iter().enumerate() {
                if h >= 0 {
                    owner[h as usize] = owner[h as usize].max(k as i64);
                }
            }
            if day > 0 {
                *change = row != &held[start - p..start];
            }
        }
        let mut ending_indptr = vec![0; m.t + 1];
        for &d in end_row {
            if d < m.t as i64 {
                ending_indptr[d as usize + 1] += 1;
            }
        }
        for d in 0..m.t {
            ending_indptr[d + 1] += ending_indptr[d];
        }
        let mut cursor = ending_indptr.clone();
        let mut ending_cols = vec![0; ending_indptr[m.t]];
        for (col, &d) in end_row.iter().enumerate() {
            if d < m.t as i64 {
                ending_cols[cursor[d as usize]] = col;
                cursor[d as usize] += 1;
            }
        }
        Ok(Self {
            schedule,
            first,
            owner,
            changed,
            ending_indptr,
            ending_cols,
            future_mask: futures.kind.iter().map(|&v| v != 0).collect(),
            validate_targets,
        })
    }

    fn tradable(&self, day: usize, h: i64) -> bool {
        h >= 0
            && self.first[h as usize] <= day as i64
            && day as i64 <= self.schedule.end_row[h as usize]
    }
}

#[derive(Clone, Copy)]
enum Wait {
    Units(f64),
    Goal(f64, Option<f64>),
}

/// Valuations known at the start of this row.
struct Valuation<'a> {
    kind: ProductKind,
    price: &'a [f64],
    basis: &'a [f64],
    mult: &'a [f64],
    rate: &'a [f64],
    is_future: &'a [u8],
    equity: f64,
    buffer: f64,
}

impl Valuation<'_> {
    fn mark(&self, c: usize) -> f64 {
        if self.price[c].is_finite() {
            self.price[c]
        } else {
            self.basis[c]
        }
    }

    fn keep(&self, c: usize, lots: f64) -> f64 {
        if self.kind == ProductKind::Lots {
            return lots;
        }
        let mark = self.mark(c);
        if lots != 0.0 && self.equity > 0.0 && mark.is_finite() && mark > 0.0 {
            (lots + 0.5 * lots.signum()) * mark * self.mult[c] / (self.equity * self.buffer)
        } else {
            0.0
        }
    }

    fn goal(&self, h: usize, amount: f64) -> Result<f64, String> {
        if self.kind == ProductKind::Margin && self.is_future[h] != 0 {
            if self.rate[h] > 0.0 {
                return Ok(amount / self.rate[h]);
            }
            return Err("margin targets outside the trading window".into());
        }
        Ok(amount)
    }

    fn land(&self, h: usize, wait: Wait) -> Result<f64, String> {
        match wait {
            Wait::Units(amount) => Ok(self.keep(h, (amount / self.mult[h]).trunc())),
            Wait::Goal(amount, Some(reference)) if self.kind == ProductKind::Lots => {
                Ok((amount * reference / self.mult[h]).trunc())
            }
            Wait::Goal(amount, _) => self.goal(h, amount),
        }
    }
}

/// One bucket per owner, including an initial bucket for unowned columns.
#[derive(Default, Clone)]
struct Holdings {
    mine: Vec<usize>,
    pending: Vec<(usize, f64)>,
    fresh: Option<f64>,
}

/// Per-plan state. Pending orders and account state always come from the Stepper.
struct Driver {
    wait: Vec<Option<Wait>>,
    goal_now: Vec<f64>,
    holdings: Vec<Holdings>,
    orders: Vec<(i64, f64)>,
    stats: ProductStats,
}

impl Driver {
    fn new(p: usize) -> Self {
        Self {
            wait: vec![None; p],
            goal_now: vec![0.0; p],
            holdings: vec![Holdings::default(); p + 1],
            orders: Vec::new(),
            stats: ProductStats::default(),
        }
    }

    fn rebalance(
        &mut self,
        day: usize,
        prep: &PreparedSchedule<'_>,
        held: &[i64],
        weights: &[f64],
        prices: &Valuation<'_>,
    ) -> Result<(), String> {
        for (k, &weight) in weights.iter().enumerate() {
            // NumPy nan_to_num also saturates infinities to finite extrema.
            let goal = if weight.is_nan() {
                0.0
            } else {
                weight.clamp(f64::MIN, f64::MAX)
            };
            self.goal_now[k] = goal;
            self.wait[k] = None;
            if goal != 0.0 {
                let h = held[k];
                if prep.tradable(day, h) {
                    self.orders.push((h, prices.goal(h as usize, goal)?));
                } else {
                    self.wait[k] = Some(Wait::Goal(goal, None));
                }
            }
        }
        Ok(())
    }

    fn rolls(
        &mut self,
        day: usize,
        prep: &PreparedSchedule<'_>,
        held: &[i64],
        pending: &[(usize, f64)],
        shares: &[f64],
        prices: &Valuation<'_>,
    ) -> Result<bool, String> {
        let mult = prices.mult;
        let mut has_fresh = false;
        for group in &mut self.holdings {
            group.mine.clear();
            group.pending.clear();
            group.fresh = None;
        }
        for (c, &q) in shares.iter().enumerate() {
            if q != 0.0 {
                self.holdings[(prep.owner[c] + 1) as usize].mine.push(c);
            }
        }
        for &(c, value) in pending {
            self.holdings[(prep.owner[c] + 1) as usize]
                .pending
                .push((c, value));
        }
        for (k, group) in self.holdings[1..].iter_mut().enumerate() {
            let h = held[k];
            if !prep.tradable(day, h) {
                continue;
            }
            let h = h as usize;
            if let Some(w) = self.wait[k] {
                if group.pending.is_empty() {
                    group.fresh = Some(prices.land(h, w)?);
                    self.wait[k] = None;
                    self.stats.landings += 1;
                }
            } else if !group.mine.is_empty()
                && !group.mine.contains(&h)
                && !pending.iter().any(|&(c, _)| c == h)
            {
                let units = group.mine.iter().fold(0.0, |v, &c| v + shares[c] * mult[c]);
                let lots = (units / mult[h]).trunc();
                let rest = units - lots * mult[h];
                if rest != 0.0 {
                    self.stats.roll_rounding_events += 1;
                    self.stats.roll_rounding_notional += rest.abs() * prices.mark(h);
                }
                group.fresh = Some(prices.keep(h, lots));
            }
            has_fresh |= group.fresh.is_some();
        }
        if has_fresh {
            for (i, group) in self.holdings.iter().enumerate() {
                let h = if i == 0 { -1 } else { held[i - 1] };
                if let Some(value) = group.fresh {
                    if value != 0.0 {
                        self.orders.push((h, value));
                    }
                    continue;
                }
                self.orders
                    .extend(group.pending.iter().map(|&(c, v)| (c as i64, v)));
                for &c in &group.mine {
                    // Omitted old contracts close when another product writes a row.
                    if (h < 0 || h == c as i64) && !group.pending.iter().any(|&(i, _)| i == c) {
                        self.orders.push((c as i64, prices.keep(c, shares[c])));
                    }
                }
            }
        }
        Ok(has_fresh)
    }

    fn cancel_waits(&mut self) {
        self.stats.liquidation_rows += 1;
        for slot in &mut self.wait {
            if let Some(w) = slot.take() {
                self.stats.liquidation_dropped_waits += 1;
                if let Wait::Units(units) = w {
                    self.stats.liquidation_dropped_units += units.abs();
                }
            }
        }
    }

    fn target_row<'a>(
        &mut self,
        day: usize,
        cols: &'a mut Vec<i64>,
        vals: &'a mut Vec<f64>,
        target_kind: TargetKind,
        validate_targets: bool,
        context: &validate::Context<'_>,
    ) -> Result<Row<'a>, String> {
        self.orders.sort_by_key(|&(c, _)| c);
        cols.clear();
        vals.clear();
        for &(col, value) in &self.orders {
            cols.push(col);
            vals.push(value);
        }
        if cols.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err("cols: duplicate columns in a target row".into());
        }
        if validate_targets && vals.iter().any(|v| !v.is_finite()) {
            return Err("weights: expected finite targets".into());
        }
        validate::check_context(
            &[day as i64],
            &[0, cols.len() as i64],
            cols,
            vals,
            target_kind,
            validate_targets,
            context,
        )?;
        Ok(Row {
            cols,
            weights: vals,
            limits: &[],
        })
    }
}

pub fn simulate_one(
    m: &Market<'_>,
    s: &Settings<'_>,
    prep: &PreparedSchedule<'_>,
    plan: &ProductPlan<'_>,
) -> Result<ProductOutput, String> {
    let schedule = &prep.schedule;
    let (t, n, p) = (m.t, m.n, schedule.p);
    if plan.weights.len() != schedule.held.len() {
        return Err("weights: expected the same T by P shape as held".into());
    }
    let mult = m
        .futures
        .as_ref()
        .ok_or("expected futures market")?
        .multiplier;
    let target_kind = if plan.kind == ProductKind::Lots {
        TargetKind::Shares
    } else {
        TargetKind::Weights
    };
    let context = validate::Context {
        t,
        n,
        future: &prep.future_mask,
        allow_short: s.flags[2],
        cash_weights: !s.flags[2] && !s.flags[3],
    };
    let mut shares = vec![0.0; n];
    let mut last = vec![0.0; n];
    let mut basis = vec![0.0; n];
    let mut cost = vec![0.0; n];
    let mut entry = vec![-1; n];
    let mut peak = vec![0.0; n];
    macro_rules! vectors {
        () => {
            Vectors {
                shares: &mut shares,
                last: &mut last,
                basis: &mut basis,
                cost: &mut cost,
                entry: &mut entry,
                peak: &mut peak,
            }
        };
    }
    let mut stepper = Stepper::new(m, s);
    stepper.begin(vectors!(), m, s);
    if let Some(err) = stepper.core.out.error.take() {
        return Err(err);
    }

    let mut driver = Driver::new(p);
    let mut cols = Vec::new();
    let mut vals = Vec::new();
    let mut end_state = Vec::new();
    let (mut watch, mut carried_last) = (false, false);

    for day in 0..t {
        let held = &schedule.held[day * p..(day + 1) * p];
        let weights = &plan.weights[day * p..(day + 1) * p];
        let prices = Valuation {
            kind: plan.kind,
            price: &m.price[day * n..(day + 1) * n],
            basis: &basis,
            mult,
            rate: &schedule.margin_rate[day * n..(day + 1) * n],
            is_future: schedule.is_future,
            equity: stepper.core.equity(),
            buffer: 1.0 - s.scalars[8],
        };
        driver.orders.clear();
        let rebalance = weights.iter().any(|v| !v.is_nan());
        let mut has_fresh = false;
        if rebalance {
            driver.rebalance(day, prep, held, weights, &prices)?;
        } else if !stepper.core.bankrupt()
            && (prep.changed[day] || watch || driver.wait.iter().any(Option::is_some))
        {
            has_fresh = driver.rolls(day, prep, held, stepper.core.pending(), &shares, &prices)?;
        }

        let call = stepper.core.margin_call();
        if call {
            driver.cancel_waits();
        }
        // Some(empty) is a flatten instruction; None leaves pending orders alone.
        let row = if rebalance || has_fresh {
            Some(driver.target_row(
                day,
                &mut cols,
                &mut vals,
                target_kind,
                prep.validate_targets,
                &context,
            )?)
        } else {
            None
        };

        let ends = &prep.ending_cols[prep.ending_indptr[day]..prep.ending_indptr[day + 1]];
        end_state.clear();
        for &c in ends {
            let kept = row.map_or(shares[c] != 0.0, |r| {
                r.cols
                    .binary_search(&(c as i64))
                    .is_ok_and(|i| r.weights[i] != 0.0)
            });
            end_state.push((shares[c], kept));
        }
        let need_remaining = call && end_state.iter().any(|&(q, _)| q != 0.0);
        let exp_before = stepper.core.out.expiries.len();
        stepper.step(vectors!(), row, target_kind, m, s);
        if let Some(err) = stepper.core.out.error.take() {
            return Err(err);
        }
        if need_remaining {
            // Each expiry records the position after liquidation and before settlement.
            // An absent event means the liquidation already closed that position.
            for (qty, _) in &mut end_state {
                *qty = 0.0;
            }
            for &(d, c, qty, _, _) in &stepper.core.out.expiries[exp_before..] {
                if d == day
                    && let Ok(i) = ends.binary_search(&c)
                {
                    end_state[i].0 = qty;
                }
            }
        }
        for (&c, &(qty, kept)) in ends.iter().zip(&end_state) {
            let k = prep.owner[c];
            if !kept || (need_remaining && qty == 0.0) || k < 0 || shares[c] != 0.0 {
                continue;
            }
            let k = k as usize;
            driver.wait[k] = Some(if rebalance && !call {
                Wait::Goal(driver.goal_now[k], Some(mult[c]))
            } else if let Some(Wait::Units(previous)) = driver.wait[k] {
                Wait::Units(previous + qty * mult[c])
            } else {
                Wait::Units(qty * mult[c])
            });
        }
        if has_fresh {
            for (k, group) in driver.holdings[1..].iter().enumerate() {
                if group.fresh.is_some()
                    && group
                        .mine
                        .iter()
                        .any(|&c| c as i64 != held[k] && shares[c] != 0.0)
                {
                    driver.stats.roll_overlap_events += 1;
                }
            }
        }
        let has_pending = !stepper.core.pending().is_empty();
        watch = has_pending || carried_last;
        carried_last = has_pending;
    }
    Ok((
        stepper.result(&shares, &last, s.rules.is_some()),
        driver.stats,
    ))
}

pub fn simulate_batch(
    m: &Market<'_>,
    s: &Settings<'_>,
    prep: &PreparedSchedule<'_>,
    plans: &[ProductPlan<'_>],
    threads: usize,
) -> Result<Vec<ProductOutput>, String> {
    let run = |plan: &ProductPlan<'_>| simulate_one(m, s, prep, plan);
    if threads == 1 || plans.len() < 2 {
        return plans.iter().map(run).collect();
    }
    // Collect in input order so even the first reported failure is deterministic.
    let outputs: Vec<_> = with_pool(threads, plans.len(), || plans.par_iter().map(run).collect())
        .map_err(|e| e.to_string())?;
    outputs.into_iter().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roll_preserves_unowned_positions_and_their_pending_orders() {
        // The public book starts flat. Supply pre-existing positions at the
        // row boundary to exercise the unowned (-1) bucket of a rolling book.
        let schedule = ProductSchedule {
            held: &[2, 3],
            p: 1,
            end_row: &[2; 4],
            margin_rate: &[0.1; 8],
            is_future: &[1; 4],
        };
        let prep = PreparedSchedule {
            schedule,
            first: vec![0; 4],
            owner: vec![-1, -1, 0, 0],
            changed: vec![true; 2],
            ending_indptr: vec![0; 3],
            ending_cols: vec![],
            future_mask: vec![true; 4],
            validate_targets: true,
        };
        let prices = Valuation {
            kind: ProductKind::Lots,
            price: &[100.0; 4],
            basis: &[100.0; 4],
            mult: &[1.0, 1.0, 5.0, 10.0],
            rate: &[0.1; 4],
            is_future: &[1; 4],
            equity: 10000.0,
            buffer: 1.0,
        };
        let mut driver = Driver::new(1);
        assert!(
            driver
                .rolls(1, &prep, &[3], &[(1, -7.0)], &[3.0, 2.0, 2.0, 0.0], &prices)
                .unwrap()
        );
        assert_eq!(driver.orders, [(1, -7.0), (0, 3.0), (3, 1.0)]);
    }
}
