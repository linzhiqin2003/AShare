//! Deterministic daily spot portfolio engine; sparse holdings and target rows.
#![forbid(unsafe_code)]
use rayon::prelude::*;
use tradecore::{Account, FeeTerms, Fees, round_close, round_open as lot};
pub const BUILD_MARKER: &str = "panelbt-core-v2";
pub const DAILY: usize = 33;
pub const COUNTS: usize = 58;

pub struct Futures<'a> {
    /// Futures-column flags read as bytes: any nonzero byte is a future.
    pub kind: &'a [u8],
    pub multiplier: &'a [f64],
    pub expiry: &'a [i64],
    pub settlement: &'a [f64],
    pub margin_rate: &'a [f64],
    pub fee_rate: &'a [f64],
    pub fee_per_contract: &'a [f64],
    pub delivery_fee_rate: &'a [f64],
    pub delivery_fee_per_contract: &'a [f64],
    pub crypto: Option<crypto::Inputs<'a>>,
}

pub struct Market<'a> {
    pub t: usize,
    pub n: usize,
    pub price: &'a [f64],
    pub close: &'a [f64],
    /// Boolean mask read as bytes: any nonzero byte is true.
    pub buy: &'a [u8],
    pub sell: &'a [u8],
    pub can_short: &'a [u8],
    pub volume: &'a [f64],
    pub first_delist: &'a [i64],
    pub first_close: &'a [i64],
    pub action_indptr: &'a [i64],
    pub action_cols: &'a [i64],
    pub action_split: &'a [f64],
    pub action_div: &'a [f64],
    pub futures: Option<Futures<'a>>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum TargetKind {
    Weights = 0,
    Shares = 1,
    DeltaCash = 2,
    DeltaShares = 3,
}

impl TryFrom<u8> for TargetKind {
    type Error = &'static str;

    fn try_from(value: u8) -> Result<Self, Self::Error> {
        match value {
            0 => Ok(Self::Weights),
            1 => Ok(Self::Shares),
            2 => Ok(Self::DeltaCash),
            3 => Ok(Self::DeltaShares),
            _ => Err("kind: unknown target kind"),
        }
    }
}

impl TargetKind {
    pub fn incremental(self) -> bool {
        matches!(self, Self::DeltaCash | Self::DeltaShares)
    }

    pub fn share_lots(self) -> bool {
        matches!(self, Self::Shares | Self::DeltaShares)
    }
}

pub struct Targets<'a> {
    pub days: &'a [i64],
    pub indptr: &'a [i64],
    pub cols: &'a [i64],
    pub weights: &'a [f64],
    /// Limit price per entry (NaN: ordinary target); empty when none.
    pub limits: &'a [f64],
    pub kind: TargetKind,
}
pub struct Settings<'a> {
    pub vectors: [&'a [f64]; 16],
    pub scalars: &'a [f64],
    pub flags: &'a [bool],
    pub slippage: &'a [f64],
    pub impact: &'a [f64],
    pub borrow: &'a [f64],
    /// Declarative exit rules and limit-order settings (spot only).
    pub rules: Option<rules::Rules<'a>>,
    pub portfolio_rules: Option<&'a portfolio_rules::PortfolioRules>,
}
impl Settings<'_> {
    fn record_dense_positions(&self) -> bool {
        self.flags.get(9).copied().unwrap_or(self.flags[1])
    }

    fn record_sparse_positions(&self) -> bool {
        self.flags.get(10) == Some(&true)
    }

    #[inline]
    fn v(&self, k: usize, day: usize) -> f64 {
        let slice = self.vectors[k];
        if slice.len() == 1 {
            slice[0]
        } else {
            slice[day]
        }
    }
    #[inline]
    fn terms(&self, day: usize, buy: bool) -> FeeTerms {
        let d = usize::from(buy);
        FeeTerms {
            commission_rate: self.scalars[0],
            commission_min: self.scalars[1],
            commission_per_share: self.scalars[2],
            commission_max_rate: (self.scalars[3] >= 0.0).then_some(self.scalars[3]),
            tax_rate: self.v(d, day),
            fee_rate: self.v(2 + d, day),
            fee_per_share: self.v(4 + d, day),
        }
    }
}
pub type Trade = (usize, usize, f64, f64, f64, f64, f64, f64, f64);
pub type DelistEvent = (usize, usize, f64, f64, f64);
pub type LiquidationEvent = (usize, usize, f64);
pub type ExpiryEvent = (usize, usize, f64, f64, f64);
/// Nonzero closing quantities in compressed sparse row order.
#[derive(Clone, Default)]
pub struct SparsePositions {
    pub indptr: Vec<i64>,
    pub cols: Vec<i64>,
    pub shares: Vec<f64>,
}

impl SparsePositions {
    fn new(t: usize) -> Self {
        let mut indptr = Vec::with_capacity(t + 1);
        indptr.push(0);
        Self {
            indptr,
            ..Self::default()
        }
    }

    fn push_row(&mut self, st: &State<'_>, futures: &[usize]) {
        let start = self.cols.len();
        self.cols.extend(
            st.held
                .iter()
                .chain(futures)
                .copied()
                .filter(|&i| st.shares[i] != 0.0)
                .map(|i| i as i64),
        );
        let row = &mut self.cols[start..];
        // Both books are sorted at close, but their columns can interleave.
        if !st.held.is_empty() && !futures.is_empty() {
            row.sort_unstable();
        }
        self.shares
            .extend(row.iter().map(|&i| st.shares[i as usize]));
        self.indptr.push(self.cols.len() as i64);
    }
}

#[derive(Clone)]
pub struct Output {
    pub wallet: Option<wallets::Ledger>,
    pub daily: Vec<f64>,
    pub written_daily: u64,
    summary: Option<Box<SummaryClose>>,
    pub sparse_positions: Option<SparsePositions>,
    pub positions: Option<Vec<f64>>,
    pub trades: Option<Vec<Trade>>,
    pub events: Vec<DelistEvent>,
    pub counts: [u64; COUNTS],
    pub contribution: Vec<f64>,
    pub liquidations: Vec<(usize, usize, f64)>,
    pub bankruptcies: Vec<usize>,
    pub expiries: Vec<(usize, usize, f64, f64, f64)>,
    /// (trade index, reason) for rule and limit fills; other fills rebalance.
    pub reasons: Vec<(usize, u8)>,
    /// Rule counters; empty unless rules are configured.
    pub rule_counts: Vec<u64>,
    pub error: Option<String>,
}

impl Output {
    fn record_holdings(&mut self, base: usize, st: &State<'_>, futures: &[usize]) {
        if let Some(positions) = self.positions.as_mut() {
            positions[base..base + st.shares.len()].copy_from_slice(st.shares);
        } else if let Some(sparse) = &mut self.sparse_positions {
            sparse.push_row(st, futures);
        }
    }

    /// Write a daily metric when its bit pattern is not `+0.0`, keeping untouched
    /// planes as zero-initialized OS pages (zero page faults, zero batch copy traffic).
    #[inline(always)]
    pub(crate) fn set_daily(&mut self, k: usize, t: usize, day: usize, v: f64) {
        if v.to_bits() != 0 {
            if let Some(summary) = &mut self.summary {
                summary.row[k] = v;
            } else {
                self.daily[k * t + day] = v;
            }
            self.written_daily |= 1u64 << k;
        }
    }

    /// Accumulate a nonzero delta into daily metric `k`. Skipping `0.0` preserves exact
    /// IEEE-754 bits because `daily` starts at `+0.0` and `x + (±0.0) == x` for all `x != -0.0`.
    #[inline(always)]
    pub(crate) fn add_daily(&mut self, k: usize, t: usize, day: usize, v: f64) {
        if v != 0.0 {
            if let Some(summary) = &mut self.summary {
                summary.row[k] += v;
            } else {
                self.daily[k * t + day] += v;
            }
            self.written_daily |= 1u64 << k;
        }
    }
    fn close_day(&mut self, t: usize, day: usize, value: f64, cash: f64, unit: f64) {
        let normalized = |raw: f64| if value > 0.0 { raw * 0.5 / value } else { 0.0 };
        if let Some(summary) = &mut self.summary {
            if summary.row[2] != 0.0 {
                summary.row[2] = normalized(summary.row[2]);
            }
            summary.observe(cash, unit);
        } else if self.written_daily & (1 << 2) != 0 {
            let raw = &mut self.daily[2 * t + day];
            if *raw != 0.0 {
                *raw = normalized(*raw);
            }
        }
    }
}
#[inline]
fn cell(a: &[f64], day: usize, col: usize, m: &Market<'_>) -> f64 {
    if a.len() == 1 {
        a[0]
    } else if a.len() == m.t {
        a[day]
    } else {
        a[day * m.n + col]
    }
}
#[derive(Clone, Copy)]
struct Quote {
    price: f64,
    amount: f64,
    fees: Fees,
    slip: f64,
    impact: f64,
}
#[inline]
fn quote(q: f64, i: usize, day: usize, m: &Market<'_>, s: &Settings<'_>) -> Quote {
    quote_at(q, i, day, m.price[day * m.n + i], m, s)
}
/// Quote a fill at an explicit raw (pre-slippage) price `p`.
#[inline]
fn quote_at(q: f64, i: usize, day: usize, p: f64, m: &Market<'_>, s: &Settings<'_>) -> Quote {
    let slip = cell(s.slippage, day, i, m);
    let slipped = p * (1.0 + q.signum() * slip);
    let impact = if s.impact.is_empty() {
        0.0
    } else {
        let v = m.volume[day * m.n + i];
        if v > 0.0 && v.is_finite() {
            s.impact[day * m.n + i] * (q.abs() / v).powf(s.scalars[4])
        } else {
            f64::INFINITY
        }
    };
    let price = slipped * (1.0 + q.signum() * impact);
    Quote {
        price,
        amount: q.abs() * price,
        fees: s.terms(day, q > 0.0).charge(q.abs(), price),
        slip: q.abs() * p * slip,
        impact: q.abs() * (price - slipped).abs(),
    }
}
#[inline]
fn movement(q: f64, x: Quote) -> f64 {
    if q > 0.0 {
        -(x.amount + x.fees.commission + x.fees.tax + x.fees.other)
    } else {
        x.amount - x.fees.commission - x.fees.tax - x.fees.other
    }
}
/// Account state. The per-security vectors are borrowed so that the stepping
/// interface can keep them in caller-visible arrays without copying.
pub struct State<'s> {
    pub cash: f64,
    pub shares: &'s mut [f64],
    pub last: &'s mut [f64],
    pub held: Vec<usize>,
    pub held_dirty: bool,
}
/// Per-position bookkeeping maintained only when `T` (tracking) is compiled
/// in: the stepping interface and declarative rules. Empty slices otherwise.
pub struct Track<'s> {
    /// Quantity-weighted raw execution price of the open position.
    pub cost: &'s mut [f64],
    /// Row on which the open position was entered; -1 when flat.
    pub entry: &'s mut [i64],
    /// Highest high (long) or lowest low (short) since entry, through the
    /// previous row; the entry price on the entry row.
    pub peak: &'s mut [f64],
}
impl Track<'static> {
    pub fn none() -> Self {
        Track {
            cost: &mut [],
            entry: &mut [],
            peak: &mut [],
        }
    }
}
#[inline]
fn track_fill(
    trk: &mut Track<'_>,
    i: usize,
    before: f64,
    after: f64,
    q: f64,
    raw: f64,
    day: usize,
) {
    if after == 0.0 {
        trk.cost[i] = 0.0;
        trk.entry[i] = -1;
        trk.peak[i] = 0.0;
    } else if before == 0.0 || before.signum() != after.signum() {
        trk.cost[i] = raw;
        trk.entry[i] = day as i64;
        trk.peak[i] = raw;
    } else if after.abs() > before.abs() {
        trk.cost[i] = (before.abs() * trk.cost[i] + q.abs() * raw) / after.abs();
    }
}
impl State<'_> {
    fn account(&self, day: usize, m: &Market<'_>) -> Account {
        let mut a = Account {
            cash: self.cash,
            ..Default::default()
        };
        for &i in &self.held {
            let p = m.price[day * m.n + i];
            let x = self.shares[i] * if p.is_finite() { p } else { self.last[i] };
            if x > 0.0 { a.long += x } else { a.short -= x }
        }
        a
    }
}
#[allow(clippy::too_many_arguments)]
#[inline]
fn fill<const T: bool>(
    day: usize,
    i: usize,
    q: f64,
    raw: f64,
    carry: bool,
    forced: bool,
    m: &Market<'_>,
    s: &Settings<'_>,
    st: &mut State<'_>,
    trk: &mut Track<'_>,
    rb: &mut rules::RuleBook,
    out: &mut Output,
) {
    let x = quote_at(q, i, day, raw, m, s);
    fill_quote::<T>(day, i, q, raw, x, carry, forced, m, s, st, trk, rb, out);
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn fill_quote<const T: bool>(
    day: usize,
    i: usize,
    q: f64,
    raw: f64,
    x: Quote,
    carry: bool,
    forced: bool,
    m: &Market<'_>,
    s: &Settings<'_>,
    st: &mut State<'_>,
    trk: &mut Track<'_>,
    rb: &mut rules::RuleBook,
    out: &mut Output,
) {
    let before = st.shares[i];
    st.cash += movement(q, x);
    st.shares[i] += q;
    // Cash-flow attribution plus terminal mark equals total security P&L,
    // including execution slippage, impact, distributions and borrow charges.
    out.contribution[i] += movement(q, x);
    for (k, v) in [
        (2, x.amount),
        (3, x.fees.commission),
        (4, x.fees.tax),
        (5, x.fees.other),
        (6, x.slip),
        (9, x.impact),
    ] {
        out.add_daily(k, m.t, day, v);
    }
    out.counts[0] += 1;
    if x.fees.commission > x.amount * s.scalars[0] + q.abs() * s.scalars[2] {
        out.counts[4] += 1;
    }
    if carry {
        out.counts[8] += 1;
    }
    if x.impact > 0.0 {
        out.counts[15] += 1;
    }
    if s.scalars[2] > 0.0 || s.v(if q > 0.0 { 5 } else { 4 }, day) > 0.0 {
        out.counts[16] += 1;
    }
    if s.scalars[3] >= 0.0
        && x.fees.commission < (x.amount * s.scalars[0] + q.abs() * s.scalars[2]).max(s.scalars[1])
    {
        out.counts[17] += 1;
    }
    if st.shares[i] < before.min(0.0) {
        out.counts[18] += 1;
    }
    if before < 0.0 && q > 0.0 {
        out.counts[19] += 1;
    }
    if forced {
        out.counts[24] += 1;
        out.liquidations.push((day, i, q));
    }
    if let Some(trades) = out.trades.as_mut() {
        trades.push((
            day,
            i,
            q,
            x.price,
            x.fees.commission,
            x.fees.tax,
            x.fees.other,
            x.slip,
            x.impact,
        ));
    }
    if before == 0.0 && st.shares[i] != 0.0 {
        st.held.push(i);
        st.held_dirty = true;
    } else if before != 0.0 && st.shares[i] == 0.0 {
        st.held_dirty = true;
    }
    if T {
        track_fill(trk, i, before, st.shares[i], q, raw, day);
        rb.on_fill(i, before, q, st.shares[i]);
    }
}
fn past_close_cached(
    past_day: &mut Vec<i64>,
    past_val: &mut Vec<f64>,
    m: &Market<'_>,
    day: usize,
    i: usize,
) -> f64 {
    let d_i64 = day as i64;
    if !m.first_close.is_empty() && d_i64 <= m.first_close[i] {
        return 0.0;
    }
    if past_day.is_empty() {
        past_day.resize(m.n, -1);
        past_val.resize(m.n, 0.0);
    }
    if past_day[i] == d_i64 {
        return past_val[i];
    }
    let prev_d = past_day[i];
    let has_prev = prev_d >= 0 && prev_d < d_i64;
    let stop = if has_prev { prev_d as usize } else { 0 };
    let mut found_d: Option<usize> = None;
    let mut mark = 0.0;
    for d in (stop..day).rev() {
        let p = m.close[d * m.n + i];
        if p.is_finite() {
            found_d = Some(d);
            mark = p;
            break;
        }
    }
    let start_j = if let Some(d) = found_d {
        d + 1
    } else if has_prev {
        mark = past_val[i];
        (prev_d as usize) + 1
    } else {
        past_day[i] = d_i64;
        past_val[i] = 0.0;
        return 0.0;
    };
    if !m.action_cols.is_empty() {
        for j in start_j..=day {
            let a = m.action_indptr[j] as usize;
            let b = m.action_indptr[j + 1] as usize;
            if a < b
                && let Ok(offset) = m.action_cols[a..b].binary_search(&(i as i64))
            {
                let idx = a + offset;
                mark = (mark - m.action_div[idx]).max(0.0) / m.action_split[idx];
            }
        }
    }
    past_day[i] = d_i64;
    past_val[i] = mark;
    mark
}

#[inline]
fn step_down_quantity(q: f64, minimum: f64, step: f64, crypto_spot: bool) -> f64 {
    if step == 0.0 {
        q.next_down().max(0.0)
    } else {
        let next = spot_quantity(q - step, minimum, step, crypto_spot);
        if next < q {
            next
        } else {
            let lower = spot_quantity(q.next_down(), minimum, step, crypto_spot);
            if lower < q {
                lower
            } else {
                let units = (q / step).floor() - 1.0;
                let cand = units * step;
                if cand < q && cand >= minimum {
                    cand
                } else if q.next_down() >= minimum {
                    q.next_down()
                } else {
                    0.0
                }
            }
        }
    }
}

#[inline]
fn merge_commands<const FUT: bool>(
    commands: &mut Vec<(usize, f64)>,
    spot_held: &[usize],
    fut_held: &[usize],
    cols: &[i64],
    weights: &[f64],
) {
    commands.clear();
    if !FUT || fut_held.is_empty() {
        let (mut a, mut b) = (0, 0);
        while a < spot_held.len() && b < cols.len() {
            let ha = spot_held[a];
            let cb = cols[b] as usize;
            if ha < cb {
                commands.push((ha, 0.0));
                a += 1;
            } else {
                while b + 1 < cols.len() && cols[b + 1] as usize == cb {
                    b += 1;
                }
                commands.push((cb, weights[b]));
                if ha == cb {
                    a += 1;
                }
                b += 1;
            }
        }
        for &ha in &spot_held[a..] {
            commands.push((ha, 0.0));
        }
        while b < cols.len() {
            let cb = cols[b] as usize;
            while b + 1 < cols.len() && cols[b + 1] as usize == cb {
                b += 1;
            }
            commands.push((cb, weights[b]));
            b += 1;
        }
    } else {
        let (mut a, mut b, mut c) = (0, 0, 0);
        loop {
            let ha = spot_held.get(a).copied().unwrap_or(usize::MAX);
            let hb = fut_held.get(b).copied().unwrap_or(usize::MAX);
            let cc = cols.get(c).map_or(usize::MAX, |&x| x as usize);
            let col = ha.min(hb).min(cc);
            if col == usize::MAX {
                break;
            }
            let w = if col == cc {
                while c + 1 < cols.len() && cols[c + 1] as usize == col {
                    c += 1;
                }
                let val = weights[c];
                c += 1;
                val
            } else {
                0.0
            };
            commands.push((col, w));
            a += usize::from(col == ha);
            b += usize::from(col == hb);
        }
    }
}
fn capacity(m: &Market<'_>, s: &Settings<'_>, day: usize, i: usize, step: f64) -> f64 {
    if s.scalars[6] > 0.0 && !m.volume.is_empty() {
        let v = m.volume[day * m.n + i];
        if !v.is_finite() || v <= 0.0 {
            return 0.0;
        }
        let q = v * s.scalars[6];
        if step == 0.0 {
            q
        } else {
            (q / step).floor() * step
        }
    } else {
        f64::INFINITY
    }
}
#[inline]
fn quantity_tolerance(a: f64, b: f64) -> f64 {
    1e-9 * a.abs().max(b.abs()).max(1.0)
}
/// Quantity comparisons tolerate 1e-9 of one grid step, never cash overspending.
#[inline]
fn spot_quantity(quantity: f64, minimum: f64, step: f64, enabled: bool) -> f64 {
    if !enabled || step == 0.0 {
        return lot(quantity, minimum, step);
    }
    let units = (quantity / step + 1e-9).floor();
    let rounded = units * step;
    if rounded < minimum { 0.0 } else { rounded }
}
#[inline]
fn projected_with_quote(
    mut a: Account,
    i: usize,
    q: f64,
    x: Quote,
    current: f64,
    day: usize,
    m: &Market<'_>,
) -> Account {
    if q == 0.0 {
        return a;
    }
    a.cash += movement(q, x);
    let p = m.price[day * m.n + i];
    a.long += ((current + q).max(0.0) - current.max(0.0)) * p;
    a.short += ((current + q).min(0.0) - current.min(0.0)) * -p;
    a
}
#[inline]
fn projected(
    a: Account,
    i: usize,
    q: f64,
    current: f64,
    day: usize,
    m: &Market<'_>,
    s: &Settings<'_>,
) -> Account {
    if q == 0.0 {
        return a;
    }
    projected_with_quote(a, i, q, quote(q, i, day, m, s), current, day, m)
}
#[allow(clippy::too_many_arguments)]
fn affordable(
    cash: f64,
    desired: f64,
    i: usize,
    day: usize,
    step: f64,
    min: f64,
    m: &Market<'_>,
    s: &Settings<'_>,
    crypto_spot: bool,
) -> f64 {
    let lot = |q, min, step| spot_quantity(q, min, step, crypto_spot);
    let cost = |q: f64| {
        if q == 0.0 {
            0.0
        } else {
            -movement(q, quote(q, i, day, m, s))
        }
    };
    let terms = s.terms(day, true);
    let mut q = if s.impact.is_empty()
        && terms.commission_per_share == 0.0
        && terms.fee_per_share == 0.0
        && terms.commission_max_rate.is_none()
    {
        let p = m.price[day * m.n + i] * (1.0 + cell(s.slippage, day, i, m));
        let limit = (cash / (p * (1.0 + terms.tax_rate + terms.fee_rate + terms.commission_rate)))
            .min((cash - terms.commission_min) / (p * (1.0 + terms.tax_rate + terms.fee_rate)))
            .max(0.0);
        desired.min(lot(limit, min, step))
    } else {
        let (mut lo, mut hi) = (0.0, desired);
        for _ in 0..64 {
            let mid = (lo + hi) * 0.5;
            if mid == lo || mid == hi {
                break;
            }
            if step > 0.0 && hi - lo < step && lot(lo, min, step) == lot(hi, min, step) {
                break;
            }
            if cost(mid) <= cash {
                lo = mid
            } else {
                hi = mid
            }
        }
        lot(lo, min, step)
    };
    while q > 0.0 && cost(q) > cash {
        q = step_down_quantity(q, min, step, crypto_spot);
    }
    q
}

/// Closing statistics that can be accumulated in chronological order. Keep the
/// return plane for the second pass of the existing sample-variance calculation.
#[derive(Clone)]
struct SummaryClose {
    cash: f64,
    peak: f64,
    max_drawdown: f64,
    return_sum: f64,
    returns: Vec<f64>,
    // Reduce completed rows so multiple fills on a day keep their original grouping.
    row: [f64; DAILY],
    totals: [f64; 9],
}

impl SummaryClose {
    fn new(initial_cash: f64, returns: Vec<f64>) -> Self {
        Self {
            cash: initial_cash,
            peak: 1.0,
            max_drawdown: 0.0,
            return_sum: std::iter::empty::<f64>().sum(),
            returns,
            row: [0.0; DAILY],
            totals: [0.0; 9],
        }
    }

    #[inline]
    fn observe(&mut self, cash: f64, unit: f64) {
        let ret = self.row[15];
        self.returns.push(ret);
        for (total, plane) in self.totals.iter_mut().zip([2, 3, 4, 5, 6, 9, 30, 31, 32]) {
            *total += self.row[plane];
        }
        self.row.fill(0.0);
        self.cash = cash;
        self.return_sum += ret;
        if unit > self.peak {
            self.peak = unit;
        } else {
            let drawdown = 1.0 - unit / self.peak;
            if drawdown > self.max_drawdown {
                self.max_drawdown = drawdown;
            }
        }
    }
}

#[inline]
fn nav(equity: f64, initial_cash: f64, unit: f64) -> f64 {
    if initial_cash == 0.0 {
        unit
    } else {
        equity / initial_cash
    }
}

pub fn run(m: &Market<'_>, targets: &Targets<'_>, s: &Settings<'_>) -> Output {
    let track = s.rules.is_some() || !targets.limits.is_empty();
    let mut sc = RunScratch::new(m, s, track, false);
    if s.record_dense_positions() {
        sc.core.out.positions = Some(vec![0.0; m.t * m.n]);
    }
    run_into_scratch(m, targets, s, &mut sc, None);
    sc.core.out
}
#[inline]
fn is_future<const FUT: bool>(m: &Market<'_>, i: usize) -> bool {
    FUT && m.futures.as_ref().is_some_and(|f| f.kind[i] != 0)
}
#[inline]
fn valuation_mark<const FUT: bool>(
    day: usize,
    i: usize,
    m: &Market<'_>,
    st: &mut State<'_>,
    book: &futures::Book<'_>,
    past_day: &mut Vec<i64>,
    past_val: &mut Vec<f64>,
) -> f64 {
    let base = day * m.n;
    let p = m.price[base + i];
    if p.is_finite() {
        p
    } else if is_future::<FUT>(m, i) {
        // Held: the last settlement basis. Unheld: the previous row's
        // published settlement, as unheld spot uses the previous close.
        if st.shares[i] != 0.0 {
            book.basis[i]
        } else if day > 0 {
            m.futures.as_ref().unwrap().settlement[base - m.n + i]
        } else {
            0.0
        }
    } else {
        if st.shares[i] == 0.0 {
            st.last[i] = past_close_cached(past_day, past_val, m, day, i);
        }
        st.last[i]
    }
}
/// (minimum, step) for a column: futures trade whole contracts.
#[inline]
fn lot_terms<const FUT: bool, const C: bool>(
    m: &Market<'_>,
    s: &Settings<'_>,
    shares: bool,
    i: usize,
    day: usize,
) -> (f64, f64) {
    if is_future::<FUT>(m, i) {
        if C {
            crypto::terms(day, i, m)
        } else {
            (1.0, 1.0)
        }
    } else {
        let step = if shares && !s.flags.get(7).copied().unwrap_or(false) {
            0.0
        } else {
            s.vectors[7][i]
        };
        (s.vectors[6][i], step)
    }
}
/// Initial-margin and own-cash test; `fm` is the futures collateral (0 for spot).
#[inline]
fn feasible(a: Account, fm: f64, s: &Settings<'_>, day: usize) -> bool {
    a.margin(s.v(11, day), s.v(12, day), fm) <= a.equity()
        && (s.flags[3] || a.own_cash(s.flags[4]) - fm >= 0.0)
}
#[allow(clippy::too_many_arguments)]
#[inline]
fn project_any_quote<const FUT: bool>(
    a: Account,
    fm: f64,
    i: usize,
    q: f64,
    x: Quote,
    shares: &[f64],
    basis: &[f64],
    day: usize,
    m: &Market<'_>,
) -> (Account, f64) {
    if is_future::<FUT>(m, i) {
        futures::project_with_quote(a, fm, i, q, x, shares[i], basis[i], day, m)
    } else {
        (projected_with_quote(a, i, q, x, shares[i], day, m), fm)
    }
}
#[allow(clippy::too_many_arguments)]
#[inline]
fn project_any<const FUT: bool>(
    a: Account,
    fm: f64,
    i: usize,
    q: f64,
    shares: &[f64],
    basis: &[f64],
    day: usize,
    m: &Market<'_>,
    s: &Settings<'_>,
) -> (Account, f64) {
    if is_future::<FUT>(m, i) {
        futures::project(a, fm, i, q, shares[i], basis[i], day, m, s)
    } else {
        (projected(a, i, q, shares[i], day, m, s), fm)
    }
}
#[inline]
fn quote_any<const FUT: bool>(
    q: f64,
    i: usize,
    day: usize,
    m: &Market<'_>,
    s: &Settings<'_>,
) -> Quote {
    if is_future::<FUT>(m, i) {
        futures::quote(q, i, day, m, s)
    } else {
        quote(q, i, day, m, s)
    }
}
/// Common-factor opening basket with a prefix feasibility check. Used for every
/// margin-account opening and, in the cash specialization, for futures openings
/// that reserve collateral before the legacy cash-funded spot basket.
#[allow(clippy::too_many_arguments)]
fn open_basket<const FUT: bool, const T: bool, const C: bool>(
    orders: &mut [(usize, f64, Quote)],
    account: &mut Account,
    fm: &mut f64,
    count_spot_scaling: bool,
    rebalance: bool,
    day: usize,
    m: &Market<'_>,
    shares: bool,
    s: &Settings<'_>,
    st: &mut State<'_>,
    book: &mut futures::Book<'_>,
    trk: &mut Track<'_>,
    rb: &mut rules::RuleBook,
    out: &mut Output,
) {
    let crypto_spot = shares && s.flags.get(7).copied().unwrap_or(false);
    let lot = |q, min, step| spot_quantity(q, min, step, crypto_spot);
    if FUT {
        // Hedge openings reserve collateral before short sales and spot buys.
        orders.sort_by_key(|&(i, q, _)| (!is_future::<FUT>(m, i), q > 0.0, i));
    } else {
        orders.sort_by_key(|&(i, q, _)| (q > 0.0, i));
    }
    // Evaluate full basket using the already-computed initial quotes.
    let full = {
        let (mut a, mut margin) = (*account, *fm);
        for &(i, q, x0) in orders.iter() {
            let (minimum, step) = lot_terms::<FUT, C>(m, s, shares, i, day);
            let q1 = q.signum() * lot(q.abs(), minimum, step);
            if q1 != 0.0 {
                if q1 == q {
                    (a, margin) = project_any_quote::<FUT>(
                        a, margin, i, q1, x0, st.shares, book.basis, day, m,
                    );
                } else {
                    (a, margin) =
                        project_any::<FUT>(a, margin, i, q1, st.shares, book.basis, day, m, s);
                }
            }
        }
        (a, margin)
    };
    let scale = if feasible(full.0, full.1, s, day) {
        1.0
    } else {
        if count_spot_scaling && !(T && rb.limit_scaled[1]) {
            out.counts[20] += 1;
        }
        if FUT && orders.iter().any(|&(i, _, _)| is_future::<FUT>(m, i)) {
            out.counts[33] += 1;
        }
        struct SpotPrep {
            desired: f64,
            sign: f64,
            minimum: f64,
            step: f64,
            raw: f64,
            price: f64,
            terms: FeeTerms,
            current: f64,
            fut: bool,
            mult: f64,
            basis: f64,
            margin_rate: f64,
            fee_rate: f64,
            fee_per_contract: f64,
        }
        let prep: Option<Vec<SpotPrep>> = s.impact.is_empty().then(|| {
            orders
                .iter()
                .map(|&(i, q, _)| {
                    let (minimum, step) = lot_terms::<FUT, C>(m, s, shares, i, day);
                    let raw = m.price[day * m.n + i];
                    let slip = cell(s.slippage, day, i, m);
                    let sign = q.signum();
                    let fut = is_future::<FUT>(m, i);
                    let (mult, basis, margin_rate, fee_rate, fee_per_contract) = if fut {
                        let f = m.futures.as_ref().unwrap();
                        (
                            f.multiplier[i],
                            book.basis[i],
                            futures::rate(f.margin_rate, day, i, m),
                            futures::rate(f.fee_rate, day, i, m),
                            futures::rate(f.fee_per_contract, day, i, m),
                        )
                    } else {
                        (0.0, 0.0, 0.0, 0.0, 0.0)
                    };
                    SpotPrep {
                        desired: q.abs(),
                        sign,
                        minimum,
                        step,
                        raw,
                        price: raw * (1.0 + sign * slip),
                        terms: s.terms(day, q > 0.0),
                        current: st.shares[i],
                        fut,
                        mult,
                        basis,
                        margin_rate,
                        fee_rate,
                        fee_per_contract,
                    }
                })
                .collect()
        });
        let trial = |scale: f64| {
            let (mut a, mut margin) = (*account, *fm);
            if let Some(items) = &prep {
                for it in items {
                    let mag = lot(it.desired * scale, it.minimum, it.step);
                    if mag == 0.0 {
                        continue;
                    }
                    let q = it.sign * mag;
                    if it.fut {
                        let fee = tradecore::futures_charge(
                            q,
                            it.mult,
                            it.price,
                            it.fee_rate,
                            it.fee_per_contract,
                        );
                        a.cash +=
                            futures::realized(it.current, q, it.basis, it.price, it.mult) - fee;
                        margin -= tradecore::futures_margin(
                            it.current,
                            it.mult,
                            it.basis,
                            it.margin_rate,
                        );
                        margin += tradecore::futures_margin(
                            it.current + q,
                            it.mult,
                            it.price,
                            it.margin_rate,
                        );
                    } else {
                        let amount = mag * it.price;
                        let fees = it.terms.charge(mag, it.price);
                        a.cash += if q > 0.0 {
                            -(amount + fees.commission + fees.tax + fees.other)
                        } else {
                            amount - fees.commission - fees.tax - fees.other
                        };
                        a.long += ((it.current + q).max(0.0) - it.current.max(0.0)) * it.raw;
                        a.short += ((it.current + q).min(0.0) - it.current.min(0.0)) * -it.raw;
                    }
                }
            } else {
                for &(i, q, _) in orders.iter() {
                    let (minimum, step) = lot_terms::<FUT, C>(m, s, shares, i, day);
                    let q = q.signum() * lot(q.abs() * scale, minimum, step);
                    if q != 0.0 {
                        (a, margin) =
                            project_any::<FUT>(a, margin, i, q, st.shares, book.basis, day, m, s);
                    }
                }
            }
            (a, margin)
        };
        let (mut lo, mut hi) = (0.0, 1.0);
        for _ in 0..64 {
            let mid = (lo + hi) * 0.5;
            if mid == lo || mid == hi {
                break;
            }
            let x = trial(mid);
            if feasible(x.0, x.1, s, day) {
                lo = mid
            } else {
                hi = mid
            }
        }
        lo
    };
    for &(i, desired, x0) in orders.iter() {
        let (minimum, step) = lot_terms::<FUT, C>(m, s, shares, i, day);
        let mut q = if scale == 1.0 {
            desired.signum() * lot(desired.abs(), minimum, step)
        } else {
            desired.signum() * lot(desired.abs() * scale, minimum, step)
        };
        let mut cached_x: Option<Quote> = (q == desired).then_some(x0);
        let mut cached_proj: Option<(Account, f64)> = None;
        // An already deficient own-cash balance can make an early
        // short opening infeasible even when the whole basket fits.
        if q != 0.0 {
            let qx = cached_x.unwrap_or_else(|| quote_any::<FUT>(q, i, day, m, s));
            let x =
                project_any_quote::<FUT>(*account, *fm, i, q, qx, st.shares, book.basis, day, m);
            if !feasible(x.0, x.1, s, day) {
                let (mut lo, mut hi) = (0.0, q.abs());
                for _ in 0..64 {
                    let mid = (lo + hi) * 0.5;
                    if mid == lo || mid == hi {
                        break;
                    }
                    if step > 0.0
                        && hi - lo < step
                        && lot(lo, minimum, step) == lot(hi, minimum, step)
                    {
                        break;
                    }
                    let c = q.signum() * lot(mid, minimum, step);
                    let y =
                        project_any::<FUT>(*account, *fm, i, c, st.shares, book.basis, day, m, s);
                    if feasible(y.0, y.1, s, day) {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                q = q.signum() * lot(lo, minimum, step);
                cached_x = None;
            } else {
                cached_x = Some(qx);
                cached_proj = Some(x);
            }
        }
        if C && q == 0.0 && is_future::<FUT>(m, i) && crypto::quantity_rules(m) {
            out.counts[38] += 1;
        }
        if q.abs() > quantity_tolerance(st.shares[i] + desired, st.shares[i]) {
            let qx = cached_x.unwrap_or_else(|| quote_any::<FUT>(q, i, day, m, s));
            (*account, *fm) = cached_proj.unwrap_or_else(|| {
                project_any_quote::<FUT>(*account, *fm, i, q, qx, st.shares, book.basis, day, m)
            });
            if is_future::<FUT>(m, i) {
                book.execute_quote(
                    st.shares,
                    &mut st.cash,
                    i,
                    q,
                    day,
                    !rebalance,
                    false,
                    m,
                    out,
                    qx,
                );
            } else {
                fill_quote::<T>(
                    day,
                    i,
                    q,
                    m.price[day * m.n + i],
                    qx,
                    !rebalance,
                    false,
                    m,
                    s,
                    st,
                    trk,
                    rb,
                    out,
                );
            }
        }
    }
}
/// A target row: sorted unique columns and their weights or quantities.
#[derive(Clone, Copy)]
pub struct Row<'a> {
    pub cols: &'a [i64],
    pub weights: &'a [f64],
    /// Limit prices (NaN: ordinary target); empty when none.
    pub limits: &'a [f64],
}
/// The daily account loop, split into a pre-open phase (external flow,
/// corporate actions, delisting) and a trading-and-close phase. `run` drives
/// both phases for every row; the stepping interface drives them one row at a
/// time. Everything that persists between rows lives here or in the borrowed
/// `State`, `futures::Book` and `Track`.
#[derive(Clone)]
pub struct Core {
    pub out: Output,
    pending: Vec<(usize, f64)>,
    commands: Vec<(usize, f64)>,
    orders: Vec<(usize, f64, Quote)>,
    future_orders: Vec<(usize, f64, Quote)>,
    weights: Vec<f64>,
    forced_quantities: Vec<f64>,
    previous: f64,
    unit: f64,
    call: bool,
    bankrupt: bool,
    fm_before: f64,
    flow: f64,
    pub rb: rules::RuleBook,
    portfolio: Option<Box<portfolio_rules::Policy>>,
    static_flow: bool,
    past_day: Vec<i64>,
    past_val: Vec<f64>,
}
impl Core {
    /// `track` allocates the rule state (stepping interface, rules).
    pub fn new(m: &Market<'_>, s: &Settings<'_>, track: bool) -> Core {
        let mut core = Self::new_inner(m, s, track, true, s.record_dense_positions(), false);
        core.out.sparse_positions = s
            .record_sparse_positions()
            .then(|| SparsePositions::new(m.t));
        core
    }

    fn new_inner(
        m: &Market<'_>,
        s: &Settings<'_>,
        track: bool,
        alloc_extra: bool,
        record_positions: bool,
        summary_only: bool,
    ) -> Core {
        Core {
            out: Output {
                summary: summary_only
                    .then(|| Box::new(SummaryClose::new(s.scalars[5], Vec::with_capacity(m.t)))),
                sparse_positions: None,
                wallet: m
                    .futures
                    .as_ref()
                    .and_then(|f| f.crypto.as_ref())
                    .filter(|c| !summary_only && c.liquidation())
                    .map(|_| wallets::Ledger::new(s.scalars[5], m.t, m.n)),
                daily: vec![
                    0.0;
                    if summary_only {
                        0
                    } else if m.futures.as_ref().is_some_and(|f| f.crypto.is_some()) {
                        DAILY * m.t
                    } else {
                        30 * m.t
                    }
                ],
                written_daily: 0,
                positions: record_positions.then(|| vec![0.0; m.t * m.n]),
                trades: s.flags[1].then(Vec::new),
                events: Vec::new(),
                counts: [0; COUNTS],
                contribution: vec![0.0; m.n],
                liquidations: Vec::new(),
                bankruptcies: Vec::new(),
                expiries: Vec::new(),
                reasons: Vec::new(),
                rule_counts: Vec::new(),
                error: None,
            },
            static_flow: track && s.vectors[10].iter().any(|&x| x != 0.0),
            pending: Vec::new(),
            commands: Vec::new(),
            orders: Vec::new(),
            future_orders: Vec::new(),
            weights: if track { vec![0.0; m.n] } else { Vec::new() },
            forced_quantities: if track || alloc_extra {
                vec![0.0; m.n]
            } else {
                Vec::new()
            },
            previous: s.scalars[5],
            unit: 1.0,
            call: false,
            bankrupt: false,
            fm_before: 0.0,
            flow: 0.0,
            portfolio: s.portfolio_rules.map(portfolio_rules::Policy::new),
            rb: if track {
                rules::RuleBook::new(m.n)
            } else {
                rules::RuleBook::default()
            },
            past_day: Vec::new(),
            past_val: Vec::new(),
        }
    }
    /// Pre-open phase of `day`: external flow, corporate actions, delisting.
    pub fn open<const CLASSIC: bool, const FUT: bool, const T: bool>(
        &mut self,
        day: usize,
        m: &Market<'_>,
        s: &Settings<'_>,
        st: &mut State<'_>,
        book: &mut futures::Book<'_>,
        trk: &mut Track<'_>,
    ) {
        let Core {
            out,
            fm_before,
            flow,
            rb,
            ..
        } = self;
        // Futures collateral at the last settlement and today's rate.
        *fm_before = if FUT {
            futures::held_margin(&book.held, st.shares, book.basis, day, m)
        } else {
            0.0
        };
        // External flow is applied before corporate actions. Restricted proceeds
        // and futures collateral cannot be withdrawn; debt is never increased.
        let requested = s.v(10, day);
        if requested == 0.0 {
            *flow = 0.0;
        } else {
            let available = if CLASSIC {
                if FUT {
                    (st.cash - *fm_before).max(0.0)
                } else {
                    st.cash.max(0.0)
                }
            } else {
                let mut a = Account {
                    cash: st.cash,
                    ..Default::default()
                };
                for &i in &st.held {
                    a.short += (-st.shares[i]).max(0.0) * st.last[i]
                }
                if FUT {
                    (a.own_cash(s.flags[4]) - *fm_before).max(0.0)
                } else {
                    a.own_cash(s.flags[4]).max(0.0)
                }
            };
            // Normalize signed zero: max(+0.0, -0.0) can differ across architectures.
            let f = requested.max(-available);
            *flow = if f == 0.0 { 0.0 } else { f };
            st.cash += *flow;
            if let Some(w) = out.wallet.as_mut() {
                w.balance += *flow;
            }
            out.set_daily(12, m.t, day, *flow);
            out.set_daily(13, m.t, day, *flow - requested);
            if *flow != 0.0 {
                out.counts[12] += 1;
            }
            if *flow > requested {
                out.counts[13] += 1;
            }
        }
        let action_start = m.action_indptr[day] as usize;
        let action_end = m.action_indptr[day + 1] as usize;
        let mut removed = false;
        for idx in action_start..action_end {
            let col = m.action_cols[idx];
            let i = col as usize;
            if st.shares[i] == 0.0 {
                continue;
            }
            if m.action_div[idx] != 0.0 {
                let d = st.shares[i] * m.action_div[idx];
                let tax = if d > 0.0 { d * s.v(8, day) } else { 0.0 };
                if st.last[i] > 0.0 {
                    st.last[i] = (st.last[i] - m.action_div[idx]).max(0.0);
                }
                if T && s.rules.as_ref().is_some_and(|r| r.div_adjust) {
                    trk.cost[i] = (trk.cost[i] - m.action_div[idx]).max(0.0);
                    trk.peak[i] = (trk.peak[i] - m.action_div[idx]).max(0.0);
                }
                st.cash += d - tax;
                out.contribution[i] += d - tax;
                out.add_daily(10, m.t, day, d);
                out.add_daily(11, m.t, day, tax);
                if m.action_div[idx] > 0.0 {
                    out.counts[6] += 1;
                }
                if tax > 0.0 {
                    out.counts[11] += 1;
                }
                if d < 0.0 {
                    out.counts[22] += 1;
                }
            }
            if m.action_split[idx] != 1.0 {
                let f = m.action_split[idx];
                st.shares[i] *= f;
                st.last[i] /= f;
                if T {
                    trk.cost[i] /= f;
                    trk.peak[i] /= f;
                }
                if f != 1.0 {
                    out.counts[7] += 1;
                }
            }
            if m.first_delist[i] <= day as i64 {
                let p = st.last[i] * s.scalars[7];
                let proceeds = st.shares[i] * p;
                st.cash += proceeds;
                out.contribution[i] += proceeds;
                out.events.push((day, i, st.shares[i], p, proceeds));
                out.counts[5] += 1;
                st.shares[i] = 0.0;
                removed = true;
                if T {
                    trk.cost[i] = 0.0;
                    trk.entry[i] = -1;
                    trk.peak[i] = 0.0;
                    if !rb.due.is_empty() {
                        rb.due[i] = 0;
                    }
                }
            }
        }
        if removed {
            st.held.retain(|&i| st.shares[i] != 0.0);
        }
    }
    /// Trading and closing phase of `day`; `row` is the day's new target row.
    #[allow(clippy::too_many_arguments)]
    pub fn trade<const CLASSIC: bool, const FUT: bool, const T: bool, const C: bool>(
        &mut self,
        day: usize,
        row: Option<Row<'_>>,
        kind: TargetKind,
        m: &Market<'_>,
        s: &Settings<'_>,
        st: &mut State<'_>,
        book: &mut futures::Book<'_>,
        trk: &mut Track<'_>,
    ) {
        let shares = kind.share_lots();
        let crypto_spot = shares && s.flags.get(7).copied().unwrap_or(false);
        // Reinvest same-day net dividends at the start of trade(day) so
        // Simulator.state before step(day) never reads day's price or mask.
        if s.flags.get(8) == Some(&true) {
            let base = day * m.n;
            let action_start = m.action_indptr[day] as usize;
            let action_end = m.action_indptr[day + 1] as usize;
            for idx in action_start..action_end {
                let col = m.action_cols[idx];
                let i = col as usize;
                let before = st.shares[i];
                if before <= 0.0
                    || is_future::<FUT>(m, i)
                    || m.first_delist[i] <= day as i64
                    || m.action_div[idx] <= 0.0
                {
                    continue;
                }
                let p = m.price[base + i];
                if !p.is_finite() || p <= 0.0 || m.buy[base + i] == 0 {
                    continue;
                }
                let pre_split = if m.action_split[idx] != 1.0 {
                    before / m.action_split[idx]
                } else {
                    before
                };
                let d = pre_split * m.action_div[idx];
                let tax = d * s.v(8, day);
                let net = (d - tax).min(st.cash.max(0.0));
                if net > 0.0 {
                    st.cash -= net;
                    self.out.contribution[i] -= net;
                    st.shares[i] = before + net / p;
                    if T {
                        trk.cost[i] = (before * trk.cost[i] + net) / st.shares[i];
                    }
                }
            }
        }
        let lot = |q, min, step| spot_quantity(q, min, step, crypto_spot);
        let round_close = |q: f64, position: f64, min, step| {
            if crypto_spot {
                if q >= position || (step > 0.0 && position - q <= step * 1e-9) {
                    position
                } else {
                    spot_quantity(q, min, step, true)
                }
            } else {
                round_close(q, position, min, step)
            }
        };
        if C && FUT
            && m.futures
                .as_ref()
                .is_some_and(|f| f.crypto.as_ref().is_some_and(|c| c.liquidation()))
        {
            if self.out.error.is_none()
                && let Err(e) = crypto::trade(self, day, row, shares, m, s, st, book)
            {
                self.out.error = Some(e);
            }
            return;
        }
        let Core {
            out,
            pending,
            commands,
            orders,
            future_orders,
            forced_quantities,
            previous,
            unit,
            call,
            bankrupt,
            fm_before,
            flow,
            rb,
            past_day,
            past_val,
            ..
        } = self;
        let base = day * m.n;
        let rebalance = row.is_some();
        // Rules are compiled in only with tracking; `rules_on` is then a
        // runtime switch shared by the whole row.
        let rules = if T { s.rules.as_ref() } else { None };
        if let Some(r) = rules {
            // `cash_scaled`/`margin_scaled` count a row once whether an
            // ordinary purchase, a limit order or both were cut.
            rb.row_scaled = [out.counts[3], out.counts[20]];
            rb.limit_scaled = [false, false];
            rb.entry_fresh = r.timing != 0;
            if let Some(row) = row {
                rb.begin_row(day, row.cols, row.weights, row.limits, r);
            }
        }
        // A cash account without futures never records calls or insolvency.
        let forced = (!CLASSIC || FUT) && ((*call && s.flags[5]) || *bankrupt);
        let mut unfilled_liquidation = false;
        commands.clear();
        if rebalance {
            pending.clear();
            let row = row.unwrap();
            if kind.incremental() {
                for (&col, &value) in row.cols.iter().zip(row.weights) {
                    let i = col as usize;
                    let current = st.shares[i];
                    let future = is_future::<FUT>(m, i);
                    let target = if kind == TargetKind::DeltaShares {
                        current + value
                    } else {
                        let mark = valuation_mark::<FUT>(day, i, m, st, book, past_day, past_val);
                        if !mark.is_finite() || mark <= 0.0 {
                            continue;
                        }
                        if future {
                            current
                                + (value / (mark * m.futures.as_ref().unwrap().multiplier[i]))
                                    .trunc()
                        } else {
                            let (min, step) = lot_terms::<FUT, C>(m, s, false, i, day);
                            let qty = value.abs() / mark;
                            if value == 0.0 {
                                current
                            } else if value > 0.0 {
                                if current < 0.0 && qty >= -current {
                                    lot(qty + current, min, step)
                                } else if current < 0.0 {
                                    current + round_close(qty, -current, min, step)
                                } else {
                                    current + lot(qty, min, step)
                                }
                            } else if current > 0.0 && qty >= current {
                                -lot(qty - current, min, step)
                            } else if current > 0.0 {
                                current - round_close(qty, current, min, step)
                            } else {
                                current - lot(qty, min, step)
                            }
                        }
                    };
                    let target = if future || s.flags[2] {
                        target
                    } else {
                        target.max(0.0)
                    };
                    commands.push((i, target));
                }
            } else {
                merge_commands::<FUT>(commands, &st.held, &book.held, row.cols, row.weights);
            }
        } else if s.flags[0] {
            std::mem::swap(commands, pending);
            pending.clear();
        }
        if let Some(r) = rules
            && r.timing != 0
            && !forced
        {
            rules::intraday::<CLASSIC>(
                day, shares, *bankrupt, *fm_before, m, s, r, st, trk, rb, out, past_day, past_val,
            );
        }
        let mut account = if !commands.is_empty() || forced || rules.is_some() {
            st.account(day, m)
        } else {
            Account::default()
        };
        let mut fm = *fm_before;
        let value = account.equity();
        if forced {
            pending.clear();
            let requested_commands = commands.clone();
            commands.clear();
            if FUT {
                // Liquidation replaces the plan, but a nonzero target for an
                // expired contract is still reported rather than dropped.
                let f = m.futures.as_ref().unwrap();
                for &(i, w) in &requested_commands {
                    if f.kind[i] != 0 && day as i64 > f.expiry[i] && w != 0.0 {
                        out.add_daily(29, m.t, day, 1.0);
                        out.counts[37] += 1;
                    }
                }
            }
            let after_liquidation = |keep: f64| {
                let (mut a, mut margin) = (account, fm);
                for &i in book.held.iter().chain(&st.held) {
                    let current = st.shares[i];
                    let (minimum, step) = lot_terms::<FUT, C>(m, s, shares, i, day);
                    let magnitude =
                        round_close(current.abs() * (1.0 - keep), current.abs(), minimum, step);
                    let q = -current.signum() * magnitude;
                    if q != 0.0 && m.price[base + i].is_finite() {
                        let x = quote_any::<FUT>(q, i, day, m, s);
                        if x.price > 0.0 && x.price.is_finite() {
                            (a, margin) = project_any::<FUT>(
                                a, margin, i, q, st.shares, book.basis, day, m, s,
                            );
                        }
                    }
                }
                (a, margin)
            };
            let all = after_liquidation(0.0);
            let none = after_liquidation(1.0);
            let keep = if *bankrupt || value <= 0.0 || !feasible(all.0, all.1, s, day) {
                0.0
            } else if feasible(none.0, none.1, s, day) {
                1.0
            } else {
                let (mut lo, mut hi) = (0.0, 1.0);
                for _ in 0..64 {
                    let mid = (lo + hi) * 0.5;
                    if mid == lo || mid == hi {
                        break;
                    }
                    let x = after_liquidation(mid);
                    if feasible(x.0, x.1, s, day) {
                        lo = mid
                    } else {
                        hi = mid
                    }
                }
                lo
            };
            for &i in book.held.iter().chain(&st.held) {
                let current = st.shares[i];
                let future = is_future::<FUT>(m, i);
                let (minimum, step) = lot_terms::<FUT, C>(m, s, shares, i, day);
                let mut amount =
                    round_close(current.abs() * (1.0 - keep), current.abs(), minimum, step);
                if rebalance && let Ok(idx) = requested_commands.binary_search_by_key(&i, |x| x.0) {
                    let w = requested_commands[idx].1;
                    let p = m.price[base + i];
                    let mark = if p.is_finite() {
                        p
                    } else if future {
                        book.basis[i]
                    } else {
                        st.last[i]
                    };
                    let desired = if kind != TargetKind::Weights {
                        w
                    } else if mark > 0.0 {
                        let raw = w * value.max(0.0) * (1.0 - s.scalars[8]);
                        if future {
                            raw / (mark * m.futures.as_ref().unwrap().multiplier[i])
                        } else {
                            raw / mark
                        }
                    } else {
                        current
                    };
                    let risk_reduction = if current > 0.0 {
                        current - desired.max(0.0)
                    } else {
                        desired.min(0.0) - current
                    };
                    amount = amount.max(round_close(risk_reduction, current.abs(), minimum, step));
                }
                forced_quantities[i] = -current.signum() * amount;
                commands.push((i, current + forced_quantities[i]));
            }
        }
        orders.clear();
        future_orders.clear();
        if !CLASSIC {
            if FUT {
                // Futures reductions release collateral first; spot sales then covers.
                commands.sort_by_key(|&(i, _)| (!is_future::<FUT>(m, i), st.shares[i] < 0.0, i));
            } else {
                commands.sort_by_key(|&(i, _)| (st.shares[i] < 0.0, i));
            }
        } else if FUT {
            // Stable: the legacy spot order is unchanged.
            commands.sort_by_key(|&(i, _)| !is_future::<FUT>(m, i));
        }
        for &(i, w) in commands.iter() {
            let future = is_future::<FUT>(m, i);
            if m.first_delist[i] <= day as i64 {
                continue;
            }
            // A rule exit, a due exit or a limit entry owns the column today.
            if rules.is_some() && !forced && (rb.exited[i] || rb.due[i] != 0 || rb.limit_today[i]) {
                continue;
            }
            if future && day as i64 > m.futures.as_ref().unwrap().expiry[i] {
                if w != 0.0 {
                    out.add_daily(29, m.t, day, 1.0);
                    out.counts[37] += 1;
                }
                continue;
            }
            let p = m.price[base + i];
            let mark = valuation_mark::<FUT>(day, i, m, st, book, past_day, past_val);
            let (minimum, step) = lot_terms::<FUT, C>(m, s, shares, i, day);
            let mut rounded_to_zero = false;
            let mut target = if forced {
                w
            } else if kind != TargetKind::Weights {
                out.counts[9] += 1;
                w
            } else if mark > 0.0 {
                if future {
                    let raw = w * value.max(0.0) * (1.0 - s.scalars[8])
                        / (mark * m.futures.as_ref().unwrap().multiplier[i]);
                    // Whole contracts, rounded toward zero.
                    let contracts = raw.signum() * raw.abs().floor();
                    rounded_to_zero = raw != 0.0 && contracts == 0.0;
                    contracts
                } else {
                    let raw = w * value.max(0.0) * (1.0 - s.scalars[8]) / mark;
                    // A nonzero residual below the opening minimum is not a close.
                    if raw.abs() < minimum && st.shares[i] * raw > 0.0 {
                        raw
                    } else {
                        raw.signum() * lot(raw.abs(), minimum, step)
                    }
                }
            } else {
                0.0
            };
            if (target - st.shares[i]).abs() <= quantity_tolerance(target, st.shares[i]) {
                target = st.shares[i];
            }
            let held_notional = if future {
                st.shares[i] * mark * m.futures.as_ref().unwrap().multiplier[i]
            } else {
                st.shares[i] * mark
            };
            if !forced
                && kind == TargetKind::Weights
                && w != 0.0
                && st.shares[i] != 0.0
                && value > 0.0
                && (w - held_notional / value).abs() < s.scalars[9]
            {
                out.counts[10] += 1;
                continue;
            }
            if FUT && rounded_to_zero {
                out.counts[38] += 1;
            }
            let current = st.shares[i];
            let cap_step = if (shares && s.flags.get(7).copied().unwrap_or(false))
                || (C
                    && future
                    && m.futures
                        .as_ref()
                        .unwrap()
                        .crypto
                        .as_ref()
                        .is_some_and(|c| !c.step.is_empty() || !c.minimum.is_empty()))
            {
                0.0
            } else {
                step
            };
            let cap = capacity(m, s, day, i, cap_step);
            let mut used = 0.0;
            let mut blocked_buy = false;
            let mut blocked_sell = false;
            // Reductions, including the closing half of a sign reversal.
            let reduction = if forced {
                forced_quantities[i]
            } else if current > 0.0 && target < current {
                -round_close(current - target.max(0.0), current, minimum, step)
            } else if current < 0.0 && target > current {
                round_close(target.min(0.0) - current, -current, minimum, step)
            } else {
                0.0
            };
            if C && future
                && crypto::quantity_rules(m)
                && reduction == 0.0
                && ((current > 0.0 && target < current) || (current < 0.0 && target > current))
            {
                out.counts[38] += 1;
            }
            if reduction != 0.0 {
                let allowed = p.is_finite()
                    && tradecore::direction_allowed(
                        reduction > 0.0,
                        m.buy[base + i] != 0,
                        m.sell[base + i] != 0,
                    );
                let mut q = if allowed {
                    reduction.signum()
                        * round_close(reduction.abs().min(cap), current.abs(), minimum, step)
                } else {
                    0.0
                };
                if C && future && crypto::quantity_rules(m) && allowed && q == 0.0 {
                    out.counts[38] += 1;
                }
                if q != reduction {
                    if reduction > 0.0 {
                        blocked_buy = true
                    } else {
                        blocked_sell = true
                    }
                }
                if future {
                    // A contract reduction only releases collateral; its loss is
                    // settled at the close whether or not it is executed, so it is
                    // never trimmed by the own-cash rule. Fees may create debt.
                    if q != 0.0 {
                        let x = futures::quote(q, i, day, m, s);
                        if x.price > 0.0 && x.price.is_finite() {
                            (account, fm) = futures::project_with_quote(
                                account,
                                fm,
                                i,
                                q,
                                x,
                                st.shares[i],
                                book.basis[i],
                                day,
                                m,
                            );
                            book.execute_quote(
                                st.shares,
                                &mut st.cash,
                                i,
                                q,
                                day,
                                !rebalance,
                                forced,
                                m,
                                out,
                                x,
                            );
                            used = q.abs();
                        } else {
                            out.add_daily(25, m.t, day, 1.0);
                            out.counts[28] += 1;
                        }
                    }
                } else if q != 0.0 {
                    let mut x = quote(q, i, day, m, s);
                    let mut candidate = if CLASSIC {
                        account
                    } else {
                        projected_with_quote(account, i, q, x, st.shares[i], day, m)
                    };
                    if !CLASSIC
                        && x.price > 0.0
                        && x.price.is_finite()
                        && !s.flags[3]
                        && account.own_cash(s.flags[4]) - fm >= -1e-10 * s.scalars[5]
                        && candidate.own_cash(s.flags[4]) - fm < 0.0
                    {
                        let requested_quantity = q;
                        let (mut lo, mut hi) = (0.0, q.abs());
                        for _ in 0..64 {
                            let mid = (lo + hi) * 0.5;
                            if mid == lo || mid == hi {
                                break;
                            }
                            if step > 0.0
                                && hi - lo < step
                                && round_close(lo, current.abs(), minimum, step)
                                    == round_close(hi, current.abs(), minimum, step)
                            {
                                break;
                            }
                            let c = q.signum() * round_close(mid, current.abs(), minimum, step);
                            if projected(account, i, c, st.shares[i], day, m, s)
                                .own_cash(s.flags[4])
                                - fm
                                >= 0.0
                            {
                                lo = mid
                            } else {
                                hi = mid
                            }
                        }
                        q = q.signum() * round_close(lo, current.abs(), minimum, step);
                        if (q - requested_quantity).abs()
                            > quantity_tolerance(q, requested_quantity)
                        {
                            out.add_daily(24, m.t, day, 1.0);
                            out.counts[27] += 1;
                        }
                        if q != 0.0 {
                            x = quote(q, i, day, m, s);
                            candidate =
                                projected_with_quote(account, i, q, x, st.shares[i], day, m);
                        }
                    }
                    if q != 0.0 {
                        // Reductions remain possible in a deficient margin account.
                        // The cash-only special case retains its exact legacy check
                        // while cash is nonnegative. Once a futures loss has left
                        // debt, a sale only has to pay its own fees: it must never
                        // deepen the debt, but it need not repay it in one fill.
                        if x.price > 0.0
                            && x.price.is_finite()
                            && (!CLASSIC
                                || if st.cash >= 0.0 {
                                    st.cash + x.amount
                                        >= x.fees.commission + x.fees.tax + x.fees.other
                                } else {
                                    x.amount >= x.fees.commission + x.fees.tax + x.fees.other
                                })
                        {
                            fill_quote::<T>(
                                day, i, q, p, x, !rebalance, forced, m, s, st, trk, rb, out,
                            );
                            account = candidate;
                            used = q.abs();
                        } else if !x.price.is_finite() || x.price <= 0.0 {
                            out.add_daily(25, m.t, day, 1.0);
                            out.counts[28] += 1;
                        }
                    }
                }
                if forced && reduction.abs() - used > quantity_tolerance(reduction, current) {
                    unfilled_liquidation = true;
                }
            }
            // Openings are delayed until every reduction has been executed.
            let after = st.shares[i];
            let opening = if target > 0.0 && after >= 0.0 && target > after && target > current {
                lot(target - after, minimum, step)
            } else if target < 0.0 && after <= 0.0 && target < after && target < current {
                -lot(after - target, minimum, step)
            } else {
                0.0
            };
            if C && future
                && crypto::quantity_rules(m)
                && opening == 0.0
                && !forced
                && !*bankrupt
                && ((target > after && target > current && after >= 0.0)
                    || (target < after && target < current && after <= 0.0))
            {
                out.counts[38] += 1;
            }
            let reentry = if let Some(r) = rules {
                opening.abs() > quantity_tolerance(target, after)
                    && !forced
                    && !*bankrupt
                    && rb.blocks(i, day, r)
            } else {
                false
            };
            if reentry {
                rb.counts[5] += 1;
            } else if opening.abs() > quantity_tolerance(target, after) && !forced && !*bankrupt {
                let allowed = p.is_finite()
                    && if opening > 0.0 {
                        m.buy[base + i] != 0
                    } else {
                        // Future shorts borrow no securities.
                        m.sell[base + i] != 0
                            && (future
                                || (s.flags[2]
                                    && (m.can_short.is_empty() || (m.can_short[base + i] != 0))))
                    };
                let mut q = if allowed {
                    opening.signum() * lot(opening.abs().min((cap - used).max(0.0)), minimum, step)
                } else {
                    0.0
                };
                if C && future && crypto::quantity_rules(m) && allowed && q == 0.0 {
                    out.counts[38] += 1;
                }
                let mut cached_quote = None;
                if q != 0.0 {
                    let x = quote_any::<FUT>(q, i, day, m, s);
                    if !x.price.is_finite() || x.price <= 0.0 {
                        q = 0.0;
                        out.add_daily(25, m.t, day, 1.0);
                        out.counts[28] += 1;
                    } else {
                        cached_quote = Some(x);
                    }
                }
                if opening != q {
                    if opening > 0.0 {
                        blocked_buy = true
                    } else {
                        blocked_sell = true
                    }
                }
                if let Some(qx) = cached_quote {
                    if !future
                        && current == 0.0
                        && (rules.is_some() || !m.close[base + i].is_finite())
                    {
                        st.last[i] = past_close_cached(past_day, past_val, m, day, i);
                    }
                    if current * q < 0.0 && used > 0.0 {
                        out.counts[30] += 1;
                    }
                    if CLASSIC && future {
                        future_orders.push((i, q, qx));
                    } else {
                        orders.push((i, q, qx));
                    }
                }
            }
            if mark == 0.0 && w != 0.0 && target >= current {
                if w > 0.0 {
                    blocked_buy = true
                } else {
                    blocked_sell = true
                }
            }
            if blocked_buy {
                out.add_daily(7, m.t, day, 1.0);
                out.counts[1] += 1;
            }
            if blocked_sell {
                out.add_daily(8, m.t, day, 1.0);
                out.counts[2] += 1;
            }
            if (blocked_buy || blocked_sell) && s.flags[0] && !forced {
                pending.push((i, w));
            }
        }
        if CLASSIC && FUT && !future_orders.is_empty() {
            // Cash account: contracts reserve collateral from the current cash
            // (with long_initial = 1 the test is collateral <= cash).
            let mut a = Account {
                cash: st.cash,
                ..Default::default()
            };
            open_basket::<FUT, T, C>(
                future_orders,
                &mut a,
                &mut fm,
                false,
                rebalance,
                day,
                m,
                shares,
                s,
                st,
                book,
                trk,
                rb,
                out,
            );
        }
        if !orders.is_empty() {
            if CLASSIC {
                // Spot purchases may use cash not reserved as futures collateral.
                let free = |cash: f64| if FUT { cash - fm } else { cash };
                let total: f64 = orders.iter().map(|&(_, q, x)| -movement(q, x)).sum();
                let scale = if total > free(st.cash) {
                    if !(T && rb.limit_scaled[0]) {
                        out.counts[3] += 1;
                    }
                    free(st.cash) / total
                } else {
                    1.0
                };
                for &(i, desired, x0) in orders.iter() {
                    let (min, step) = lot_terms::<FUT, C>(m, s, shares, i, day);
                    // A single cash budget can use the full affordability search.
                    // Proportional prescaling could underspend with nonlinear impact.
                    let single_budget = kind == TargetKind::DeltaCash && orders.len() == 1;
                    let (mut q, mut qx) = if scale < 1.0 && !single_budget {
                        let q = lot(desired * scale, min, step);
                        let qx = (q > 0.0).then(|| quote(q, i, day, m, s));
                        (q, qx)
                    } else {
                        (desired, Some(x0))
                    };
                    if let Some(x) = qx
                        && -movement(q, x) > free(st.cash)
                    {
                        q = affordable(free(st.cash), q, i, day, step, min, m, s, crypto_spot);
                        qx = (q > 0.0).then(|| quote(q, i, day, m, s));
                    }
                    if q > quantity_tolerance(st.shares[i] + desired, st.shares[i]) {
                        let x = qx.unwrap_or_else(|| quote(q, i, day, m, s));
                        fill_quote::<T>(
                            day,
                            i,
                            q,
                            m.price[base + i],
                            x,
                            !rebalance,
                            false,
                            m,
                            s,
                            st,
                            trk,
                            rb,
                            out,
                        );
                    }
                }
            } else {
                open_basket::<FUT, T, C>(
                    orders,
                    &mut account,
                    &mut fm,
                    true,
                    rebalance,
                    day,
                    m,
                    shares,
                    s,
                    st,
                    book,
                    trk,
                    rb,
                    out,
                );
            }
        }
        if let Some(r) = rules
            && r.timing == 0
            && !forced
        {
            rules::intraday::<CLASSIC>(
                day, shares, *bankrupt, fm, m, s, r, st, trk, rb, out, past_day, past_val,
            );
        }
        if st.held_dirty {
            st.held.sort_unstable();
            st.held.dedup();
            st.held.retain(|&i| st.shares[i] != 0.0);
            st.held_dirty = false;
        }
        if FUT && !commands.is_empty() {
            book.held.sort_unstable();
            book.held.dedup();
            book.held.retain(|&i| st.shares[i] != 0.0);
        }
        let (mut long, mut short) = (0.0, 0.0);
        for &i in &st.held {
            let p = m.close[base + i];
            if p.is_finite() {
                st.last[i] = p;
            } else if !CLASSIC && st.last[i] == 0.0 && m.price[base + i].is_finite() {
                st.last[i] = m.price[base + i];
            }
            let v = st.shares[i] * st.last[i];
            if CLASSIC || v > 0.0 {
                long += v
            } else {
                short -= v;
                let fee = -v * cell(s.borrow, day, i, m);
                st.cash -= fee;
                out.contribution[i] -= fee;
                out.add_daily(19, m.t, day, fee);
                if fee > 0.0 {
                    out.counts[21] += 1;
                }
            }
        }
        if let Some(r) = rules {
            // Today's range extends the peak only of positions that saw all of it.
            for &i in &st.held {
                if !rb.fresh[i] {
                    let k = base + i;
                    if st.shares[i] > 0.0 && r.high[k].is_finite() {
                        trk.peak[i] = trk.peak[i].max(r.high[k]);
                    } else if st.shares[i] < 0.0 && r.low[k].is_finite() {
                        trk.peak[i] = trk.peak[i].min(r.low[k]);
                    }
                }
            }
            rb.end_row(r);
        }
        let closing_fm = if FUT {
            book.settle::<C>(st.shares, &mut st.cash, day, m, out)
        } else {
            0.0
        };
        let own = st.cash - if s.flags[4] { 0.0 } else { short };
        let own = if FUT { own - closing_fm } else { own };
        let interest = own.max(0.0) * s.v(9, day);
        let financing = (-own).max(0.0) * s.v(15, day);
        st.cash += interest - financing;
        if interest > 1e-10 {
            out.counts[14] += 1;
        }
        if financing > 1e-10 {
            out.counts[26] += 1;
        }
        let equity = st.cash + long - short;
        let denom = *previous + *flow;
        let ret = if denom > 8.0 * f64::EPSILON * s.scalars[5].max(previous.abs()).max(flow.abs()) {
            equity / denom - 1.0
        } else {
            0.0
        };
        *unit *= 1.0 + ret;
        let mut required = s.v(11, day) * long + s.v(12, day) * short;
        let mut maintenance = s.v(13, day) * long + s.v(14, day) * short;
        let mut tolerance = 1e-10 * equity.abs().max(long).max(short).max(1.0);
        if FUT {
            required += closing_fm;
            maintenance += if C
                && m.futures
                    .as_ref()
                    .unwrap()
                    .crypto
                    .as_ref()
                    .is_some_and(|c| !c.maint.is_empty())
            {
                book.held
                    .iter()
                    .map(|&i| crypto::maintenance(st.shares[i], book.basis[i], day, i, m))
                    .sum()
            } else {
                closing_fm
            };
            tolerance = tolerance.max(1e-10 * closing_fm);
        }
        // A cash account is monitored only after it has held a contract.
        let monitored = !CLASSIC || (FUT && book.seen);
        *call = monitored && (maintenance > equity + tolerance || unfilled_liquidation);
        if *call {
            out.counts[23] += 1;
            if FUT && closing_fm > 0.0 {
                out.counts[34] += 1;
            }
        }
        let valued = monitored && st.held.iter().all(|&i| st.last[i] > 0.0);
        if monitored
            && equity <= 0.0
            && !*bankrupt
            && valued
            && (!st.held.is_empty() || (FUT && !book.held.is_empty()) || st.cash < 0.0)
        {
            *bankrupt = true;
            out.bankruptcies.push(day);
            out.counts[25] += 1;
            if short > 0.0 || own < -tolerance {
                out.counts[29] += 1;
            }
        }
        out.set_daily(15, m.t, day, ret);
        if out.summary.is_none() {
            for (k, v) in [
                (0, nav(equity, s.scalars[5], *unit)),
                (1, st.cash),
                (14, interest),
                (16, *unit),
                (17, long),
                (18, short),
                (20, financing),
                (
                    21,
                    if equity > 0.0 {
                        required / equity
                    } else if required > 0.0 {
                        f64::INFINITY
                    } else {
                        0.0
                    },
                ),
                (22, if *call { 1.0 } else { 0.0 }),
                (23, equity),
            ] {
                out.set_daily(k, m.t, day, v);
            }
            if FUT {
                out.set_daily(27, m.t, day, closing_fm);
            }
        }
        out.close_day(m.t, day, value, st.cash, *unit);
        *previous = equity;
        out.record_holdings(base, st, &book.held);
    }
    fn reset(&mut self, m: &Market<'_>, s: &Settings<'_>, track: bool) {
        if let Some(summary) = &mut self.out.summary {
            let mut returns = std::mem::take(&mut summary.returns);
            returns.clear();
            **summary = SummaryClose::new(s.scalars[5], returns);
        } else {
            let mut mask = self.out.written_daily;
            while mask != 0 {
                let k = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                self.out.daily[k * m.t..(k + 1) * m.t].fill(0.0);
            }
        }
        self.out.written_daily = 0;
        self.out.contribution.fill(0.0);
        self.out.counts = [0; COUNTS];
        self.out.events.clear();
        self.out.liquidations.clear();
        self.out.bankruptcies.clear();
        self.out.expiries.clear();
        self.out.reasons.clear();
        self.out.rule_counts.clear();
        self.portfolio = s.portfolio_rules.map(portfolio_rules::Policy::new);
        self.out.error = None;
        if let Some(trades) = self.out.trades.as_mut() {
            trades.clear();
        }
        if let Some(w) = self.out.wallet.as_mut() {
            w.balance = s.scalars[5];
            w.unrealized = 0.0;
            w.entry.fill(0.0);
            w.balances.fill(0.0);
            w.unrealized_rows.fill(0.0);
        }
        self.pending.clear();
        self.commands.clear();
        self.orders.clear();
        self.future_orders.clear();
        if !self.forced_quantities.is_empty() {
            self.forced_quantities.fill(0.0);
        }
        self.previous = s.scalars[5];
        self.unit = 1.0;
        self.call = false;
        self.bankrupt = false;
        self.fm_before = 0.0;
        self.flow = 0.0;
        if !self.past_day.is_empty() {
            self.past_day.fill(-1);
            self.past_val.fill(0.0);
        }
        if track {
            if self.rb.bought.len() != m.n {
                self.rb = rules::RuleBook::new(m.n);
            } else {
                let b = &mut self.rb;
                b.bought.fill(0.0);
                b.used.fill(0.0);
                b.fresh.fill(false);
                b.exited.fill(false);
                b.marked.fill(false);
                b.touched.clear();
                b.due.fill(0);
                b.block.fill(-1);
                b.blocked.clear();
                b.limits.clear();
                b.limit_today.fill(false);
                b.limit_cols.clear();
                b.entry_fresh = false;
                b.counts = [0; rules::RULE_COUNTS];
                b.row_scaled = [0, 0];
                b.limit_scaled = [false, false];
            }
        }
    }
    /// Final marks: contribution of the positions still held after the last row.
    pub fn finish(&mut self, st: &State<'_>, s: &Settings<'_>) {
        for &i in &st.held {
            self.out.contribution[i] += st.shares[i] * st.last[i];
        }
        if s.rules.is_some() {
            self.out.rule_counts.extend(self.rb.counts);
        }
        if let Some(p) = &self.portfolio {
            self.out.rule_counts.extend(p.counts);
        }
    }
    /// A maintenance call at the last close (liquidation is due on this row).
    pub fn margin_call(&self) -> bool {
        self.call
    }
    pub fn bankrupt(&self) -> bool {
        self.bankrupt
    }
    /// Equity at the last close (initial cash before the first row).
    pub fn equity(&self) -> f64 {
        self.previous
    }
    /// Futures collateral held before the current row trades.
    pub fn fm_before(&self) -> f64 {
        self.fm_before
    }
    /// Carried price-, mask- or volume-blocked orders: (column, target).
    pub fn pending(&self) -> &[(usize, f64)] {
        &self.pending
    }
}
/// One daily account loop for every account type. `CLASSIC` selects the exact
/// long-only cash specialization; `FUT` compiles in futures columns. With
/// `FUT = true`, a futures column that is never held or targeted executes no
/// futures arithmetic, so spot results equal the `FUT = false` build bit for bit.
/// `run` and `run_batch_packed` share the same per-thread scratch workspace.
struct RunScratch {
    shares: Vec<f64>,
    last: Vec<f64>,
    basis: Vec<f64>,
    cost: Vec<f64>,
    peak: Vec<f64>,
    entry: Vec<i64>,
    core: Core,
    dirty: bool,
}

impl RunScratch {
    fn new(m: &Market<'_>, s: &Settings<'_>, track: bool, summary_only: bool) -> Self {
        let fut = m.futures.is_some();
        let core = Core::new_inner(m, s, track, !s.flags[6] || fut, false, summary_only);
        Self {
            shares: vec![0.0; m.n],
            last: vec![0.0; m.n],
            basis: if fut { vec![0.0; m.n] } else { Vec::new() },
            cost: if track { vec![0.0; m.n] } else { Vec::new() },
            peak: if track { vec![0.0; m.n] } else { Vec::new() },
            entry: if track { vec![-1; m.n] } else { Vec::new() },
            core,
            dirty: false,
        }
    }
    fn reset(&mut self, m: &Market<'_>, s: &Settings<'_>, track: bool) {
        if !self.dirty {
            self.dirty = true;
            return;
        }
        self.shares.fill(0.0);
        self.last.fill(0.0);
        if !self.basis.is_empty() {
            self.basis.fill(0.0);
        }
        if track {
            self.cost.fill(0.0);
            self.peak.fill(0.0);
            self.entry.fill(-1);
        }
        self.core.reset(m, s, track);
    }
}

fn run_loop_scratch<
    const CLASSIC: bool,
    const FUT: bool,
    const T: bool,
    const C: bool,
    const PORTFOLIO: bool,
>(
    m: &Market<'_>,
    targets: &Targets<'_>,
    s: &Settings<'_>,
    sc: &mut RunScratch,
    mut pos_dst: Option<&mut [f64]>,
) {
    let mut st = State {
        cash: s.scalars[5],
        shares: &mut sc.shares,
        last: &mut sc.last,
        held: Vec::new(),
        held_dirty: false,
    };
    let mut book = futures::Book {
        basis: &mut sc.basis,
        held: Vec::new(),
        seen: false,
    };
    let mut trk = Track {
        cost: &mut sc.cost,
        entry: &mut sc.entry,
        peak: &mut sc.peak,
    };
    let mut cursor = 0;
    for day in 0..m.t {
        sc.core
            .open::<CLASSIC, FUT, T>(day, m, s, &mut st, &mut book, &mut trk);
        let row = if cursor < targets.days.len() && targets.days[cursor] as usize == day {
            let (a, b) = (
                targets.indptr[cursor] as usize,
                targets.indptr[cursor + 1] as usize,
            );
            cursor += 1;
            Some(Row {
                cols: &targets.cols[a..b],
                weights: &targets.weights[a..b],
                limits: if targets.limits.is_empty() {
                    &[]
                } else {
                    &targets.limits[a..b]
                },
            })
        } else {
            None
        };
        if PORTFOLIO {
            sc.core
                .portfolio_trade::<CLASSIC, T>(day, row, m, s, &mut st, &mut book, &mut trk);
        } else {
            sc.core.trade::<CLASSIC, FUT, T, C>(
                day,
                row,
                targets.kind,
                m,
                s,
                &mut st,
                &mut book,
                &mut trk,
            );
        }
        if let Some(p) = pos_dst.as_deref_mut() {
            let base = day * m.n;
            p[base..base + m.n].copy_from_slice(st.shares);
        }
    }
    sc.core.finish(&st, s);
}

fn run_into_scratch(
    m: &Market<'_>,
    targets: &Targets<'_>,
    s: &Settings<'_>,
    sc: &mut RunScratch,
    pos_dst: Option<&mut [f64]>,
) {
    sc.core.out.sparse_positions = s
        .record_sparse_positions()
        .then(|| SparsePositions::new(m.t));
    let crypto = m.futures.as_ref().is_some_and(|f| f.crypto.is_some());
    let track = s.rules.is_some() || !targets.limits.is_empty();
    if s.portfolio_rules.is_some() {
        if m.futures.is_some() || targets.kind != TargetKind::Weights {
            sc.core.out.error = Some("portfolio_rules require spot weight targets".into());
            return;
        }
        return match (s.flags[6], track) {
            (true, true) => {
                run_loop_scratch::<true, false, true, false, true>(m, targets, s, sc, pos_dst)
            }
            (true, false) => {
                run_loop_scratch::<true, false, false, false, true>(m, targets, s, sc, pos_dst)
            }
            (false, true) => {
                run_loop_scratch::<false, false, true, false, true>(m, targets, s, sc, pos_dst)
            }
            (false, false) => {
                run_loop_scratch::<false, false, false, false, true>(m, targets, s, sc, pos_dst)
            }
        };
    }
    match (s.flags[6], m.futures.is_some(), track, crypto) {
        (true, false, false, false) => {
            run_loop_scratch::<true, false, false, false, false>(m, targets, s, sc, pos_dst)
        }
        (false, false, false, false) => {
            run_loop_scratch::<false, false, false, false, false>(m, targets, s, sc, pos_dst)
        }
        (true, true, false, false) => {
            run_loop_scratch::<true, true, false, false, false>(m, targets, s, sc, pos_dst)
        }
        (false, true, false, false) => {
            run_loop_scratch::<false, true, false, false, false>(m, targets, s, sc, pos_dst)
        }
        (true, false, true, false) => {
            run_loop_scratch::<true, false, true, false, false>(m, targets, s, sc, pos_dst)
        }
        (false, false, true, false) => {
            run_loop_scratch::<false, false, true, false, false>(m, targets, s, sc, pos_dst)
        }
        (true, true, true, false) => {
            run_loop_scratch::<true, true, true, false, false>(m, targets, s, sc, pos_dst)
        }
        (false, true, true, false) => {
            run_loop_scratch::<false, true, true, false, false>(m, targets, s, sc, pos_dst)
        }
        (true, false, false, true) => {
            run_loop_scratch::<true, false, false, true, false>(m, targets, s, sc, pos_dst)
        }
        (false, false, false, true) => {
            run_loop_scratch::<false, false, false, true, false>(m, targets, s, sc, pos_dst)
        }
        (true, true, false, true) => {
            run_loop_scratch::<true, true, false, true, false>(m, targets, s, sc, pos_dst)
        }
        (false, true, false, true) => {
            run_loop_scratch::<false, true, false, true, false>(m, targets, s, sc, pos_dst)
        }
        (true, false, true, true) => {
            run_loop_scratch::<true, false, true, true, false>(m, targets, s, sc, pos_dst)
        }
        (false, false, true, true) => {
            run_loop_scratch::<false, false, true, true, false>(m, targets, s, sc, pos_dst)
        }
        (true, true, true, true) => {
            run_loop_scratch::<true, true, true, true, false>(m, targets, s, sc, pos_dst)
        }
        (false, true, true, true) => {
            run_loop_scratch::<false, true, true, true, false>(m, targets, s, sc, pos_dst)
        }
    }
}

pub mod crypto;
pub mod futures;
pub mod futures_portfolio;
pub mod group_weights;
pub mod portfolio_rules;
pub mod rules;
pub mod validate;
pub mod wallets;
pub mod weights;

pub const F64_DAILY_BASE: [usize; 24] = [
    0, 1, 2, 3, 4, 5, 6, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 23, 26, 27, 28,
];
pub const F64_DAILY_CRYPTO: [usize; 27] = [
    0, 1, 2, 3, 4, 5, 6, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 23, 26, 27, 28, 30, 31,
    32,
];
pub const I64_DAILY: [usize; 5] = [7, 8, 24, 25, 29];
pub const BOOL_DAILY: usize = 22;

/// Contiguous typed batch output: eliminates per-strategy Python dicts and `np.stack` copies.
pub struct BatchOutput {
    pub crypto: bool,
    pub has_wallet: bool,
    pub has_rules: bool,
    pub n_f64: usize,
    pub count_len: usize,
    pub daily_f64: Vec<Option<Vec<f64>>>,
    pub daily_i64: Vec<Option<Vec<i64>>>,
    pub margin_call: Option<Vec<bool>>,
    pub contribution: Vec<f64>,
    pub counts: Vec<i64>,
    pub rule_counts: Option<Vec<i64>>,
    pub rule_len: usize,
    pub wallet_balance: Option<Vec<f64>>,
    pub unrealized: Option<Vec<f64>>,
    pub positions: Option<Vec<f64>>,
    pub sparse_positions: Option<Vec<SparsePositions>>,
    pub trades: Option<Vec<Vec<Trade>>>,
    pub events: Vec<Vec<DelistEvent>>,
    pub liquidations: Vec<Vec<LiquidationEvent>>,
    pub bankruptcies: Vec<Vec<usize>>,
    pub expiries: Vec<Vec<ExpiryEvent>>,
    pub reasons: Vec<Vec<(usize, u8)>>,
    pub error: Option<String>,
}

// Only explicit thread budgets need private pools. Keep a small LRU so a
// stream of varying requests cannot retain a pool for every batch size.
const POOL_LIMIT: usize = 4;
type SharedPool = std::sync::Arc<rayon::ThreadPool>;

#[derive(Default)]
struct PoolCache(Vec<SharedPool>);

impl PoolCache {
    fn get(&mut self, workers: usize) -> Result<SharedPool, rayon::ThreadPoolBuildError> {
        let pool = if let Some(i) = self
            .0
            .iter()
            .position(|p| p.current_num_threads() == workers)
        {
            self.0.remove(i)
        } else {
            let pool = SharedPool::new(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(workers)
                    .build()?,
            );
            if self.0.len() == POOL_LIMIT {
                self.0.remove(0);
            }
            pool
        };
        self.0.push(SharedPool::clone(&pool));
        Ok(pool)
    }
}

fn with_pool<R: Send>(
    threads: usize,
    tasks: usize,
    f: impl FnOnce() -> R + Send,
) -> Result<R, rayon::ThreadPoolBuildError> {
    if threads == 0 || threads == 1 || tasks <= 1 {
        return Ok(f());
    }
    static POOLS: std::sync::Mutex<PoolCache> = std::sync::Mutex::new(PoolCache(Vec::new()));
    // Release the lock before running user work. Eviction cannot invalidate
    // a pool held by an in-flight call.
    let pool = POOLS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(threads.min(tasks))?;
    Ok(pool.install(f))
}

pub fn run_batch(
    m: &Market<'_>,
    targets: &[Targets<'_>],
    s: &Settings<'_>,
    threads: usize,
) -> Result<Vec<Output>, rayon::ThreadPoolBuildError> {
    if threads == 1 || targets.len() <= 1 {
        return Ok(targets.iter().map(|t| run(m, t, s)).collect());
    }
    with_pool(threads, targets.len(), || {
        targets.par_iter().map(|t| run(m, t, s)).collect()
    })
}

/// Constant-memory scalar summary across K strategies (no (K, T) daily tensors).
pub struct SummaryBatchOutput {
    pub crypto: bool,
    pub count_len: usize,
    pub final_nav: Vec<f64>,
    pub final_unit_nav: Vec<f64>,
    pub final_equity: Vec<f64>,
    pub final_cash: Vec<f64>,
    pub max_drawdown: Vec<f64>,
    pub return_mean: Vec<f64>,
    pub return_std: Vec<f64>,
    pub total_turnover: Vec<f64>,
    pub total_commission: Vec<f64>,
    pub total_tax: Vec<f64>,
    pub total_other_fee: Vec<f64>,
    pub total_slippage: Vec<f64>,
    pub total_impact: Vec<f64>,
    pub total_funding: Vec<f64>,
    pub total_clearance_fee: Vec<f64>,
    pub total_bankruptcy_deficit: Vec<f64>,
    pub counts: Vec<i64>,
    pub error: Option<String>,
}

/// Run K strategies using per-thread scratch and return only per-strategy scalar summaries.
/// Executes the exact same accounting kernel as `run_batch_packed` without allocating (K, T) tensors.
pub fn run_batch_summary(
    m: &Market<'_>,
    targets: &[Targets<'_>],
    s: &Settings<'_>,
    threads: usize,
) -> Result<SummaryBatchOutput, rayon::ThreadPoolBuildError> {
    let k = targets.len();
    let t = m.t;
    let crypto = m.futures.as_ref().is_some_and(|f| f.crypto.is_some());
    let base_len = if crypto { COUNTS } else { 39 };
    let count_len = base_len
        + if s.portfolio_rules.is_some() {
            portfolio_rules::COUNTERS + usize::from(s.rules.is_some()) * rules::RULE_COUNTS
        } else {
            0
        };
    let mut final_nav = vec![1.0; k];
    let mut final_unit_nav = vec![1.0; k];
    let mut final_equity = vec![s.scalars[5]; k];
    let mut final_cash = vec![s.scalars[5]; k];
    let mut max_drawdown = vec![0.0; k];
    let mut return_mean = vec![0.0; k];
    let mut return_std = vec![0.0; k];
    let mut total_turnover = vec![0.0; k];
    let mut total_commission = vec![0.0; k];
    let mut total_tax = vec![0.0; k];
    let mut total_other_fee = vec![0.0; k];
    let mut total_slippage = vec![0.0; k];
    let mut total_impact = vec![0.0; k];
    let mut total_funding = vec![0.0; k];
    let mut total_clearance_fee = vec![0.0; k];
    let mut total_bankruptcy_deficit = vec![0.0; k];
    let mut counts = vec![0i64; k * count_len];
    let mut errors: Vec<Option<String>> = vec![None; k];

    if k > 0 {
        let has_rules = s.rules.is_some();
        let any_track = has_rules || targets.iter().any(|p| !p.limits.is_empty());
        // Disable per-fill trade and position recording in summary mode.
        let mut flags_no_record = s.flags.to_vec();
        flags_no_record[1] = false;
        flags_no_record.truncate(9);
        let s_summary = Settings {
            vectors: s.vectors,
            scalars: s.scalars,
            flags: &flags_no_record,
            slippage: s.slippage,
            impact: s.impact,
            borrow: s.borrow,
            rules: s.rules,
            portfolio_rules: s.portfolio_rules,
        };

        let summarize_one =
            |sc: &mut RunScratch, idx: usize| -> Result<([f64; 16], Vec<i64>), String> {
                sc.reset(m, &s_summary, any_track);
                run_into_scratch(m, &targets[idx], &s_summary, sc, None);
                let o = &mut sc.core.out;
                if let Some(err) = o.error.take() {
                    return Err(err);
                }
                let w = o.written_daily;
                let close = o.summary.as_ref().unwrap();
                let has_returns = (w & (1u64 << 15)) != 0;
                let mean = if has_returns {
                    close.return_sum / t as f64
                } else {
                    0.0
                };
                let std = if has_returns && t > 1 {
                    let var: f64 = close.returns.iter().map(|&r| (r - mean) * (r - mean)).sum();
                    (var / (t - 1) as f64).sqrt()
                } else {
                    0.0
                };
                let mut vals = [0.0; 16];
                vals[..7].copy_from_slice(&[
                    nav(sc.core.previous, s.scalars[5], sc.core.unit),
                    sc.core.unit,
                    sc.core.previous,
                    close.cash,
                    close.max_drawdown,
                    mean,
                    std,
                ]);
                vals[7..].copy_from_slice(&close.totals);
                let mut cnt: Vec<i64> = o.counts[..base_len].iter().map(|&c| c as i64).collect();
                if s_summary.portfolio_rules.is_some() {
                    cnt.extend(o.rule_counts.iter().map(|&c| c as i64));
                }
                Ok((vals, cnt))
            };

        type StrategySummary = ([f64; 16], Vec<i64>);
        let results: Vec<Result<StrategySummary, String>> = if threads == 1 || k == 1 {
            let mut sc = RunScratch::new(m, &s_summary, any_track, true);
            (0..k).map(|idx| summarize_one(&mut sc, idx)).collect()
        } else {
            with_pool(threads, k, || {
                (0..k)
                    .into_par_iter()
                    .map_init(
                        || RunScratch::new(m, &s_summary, any_track, true),
                        |sc, idx| summarize_one(sc, idx),
                    )
                    .collect()
            })?
        };

        for (idx, res) in results.into_iter().enumerate() {
            match res {
                Ok((v, cnt)) => {
                    final_nav[idx] = v[0];
                    final_unit_nav[idx] = v[1];
                    final_equity[idx] = v[2];
                    final_cash[idx] = v[3];
                    max_drawdown[idx] = v[4];
                    return_mean[idx] = v[5];
                    return_std[idx] = v[6];
                    total_turnover[idx] = v[7];
                    total_commission[idx] = v[8];
                    total_tax[idx] = v[9];
                    total_other_fee[idx] = v[10];
                    total_slippage[idx] = v[11];
                    total_impact[idx] = v[12];
                    total_funding[idx] = v[13];
                    total_clearance_fee[idx] = v[14];
                    total_bankruptcy_deficit[idx] = v[15];
                    counts[idx * count_len..(idx + 1) * count_len].copy_from_slice(&cnt);
                }
                Err(err) => {
                    errors[idx] = Some(err);
                }
            }
        }
    }

    let error = errors.into_iter().flatten().next();
    Ok(SummaryBatchOutput {
        crypto,
        count_len,
        final_nav,
        final_unit_nav,
        final_equity,
        final_cash,
        max_drawdown,
        return_mean,
        return_std,
        total_turnover,
        total_commission,
        total_tax,
        total_other_fee,
        total_slippage,
        total_impact,
        total_funding,
        total_clearance_fee,
        total_bankruptcy_deficit,
        counts,
        error,
    })
}

/// Run K strategies into pre-allocated typed contiguous batch tensors using per-thread scratch.
pub fn run_batch_packed(
    m: &Market<'_>,
    targets: &[Targets<'_>],
    s: &Settings<'_>,
    threads: usize,
) -> Result<BatchOutput, rayon::ThreadPoolBuildError> {
    let k = targets.len();
    let t = m.t;
    let n = m.n;
    let crypto = m.futures.as_ref().is_some_and(|f| f.crypto.is_some());
    let has_wallet = m
        .futures
        .as_ref()
        .and_then(|f| f.crypto.as_ref())
        .is_some_and(|c| c.liquidation());
    let has_rules = s.rules.is_some();
    let record = s.flags[1];
    let f64_idx: &[usize] = if crypto {
        &F64_DAILY_CRYPTO
    } else {
        &F64_DAILY_BASE
    };
    let n_f64 = f64_idx.len();
    let count_len = if crypto { COUNTS } else { 39 };

    let mut daily_f64: Vec<_> = (0..n_f64).map(|_| vec![0.0; k * t]).collect();
    let mut daily_i64 = I64_DAILY.map(|_| vec![0i64; k * t]);
    let mut margin_call = vec![false; k * t];
    let mut contribution = vec![0.0f64; k * n];
    let mut counts = vec![0i64; k * count_len];
    let rule_len = usize::from(has_rules) * rules::RULE_COUNTS
        + usize::from(s.portfolio_rules.is_some()) * portfolio_rules::COUNTERS;
    let mut rule_counts = (rule_len > 0).then(|| vec![0i64; k * rule_len]);
    let mut wallet_balance = has_wallet.then(|| vec![0.0f64; k * t]);
    let mut unrealized = has_wallet.then(|| vec![0.0f64; k * t]);
    let mut positions = s.record_dense_positions().then(|| vec![0.0f64; k * t * n]);
    let mut sparse_positions = s
        .record_sparse_positions()
        .then(|| vec![SparsePositions::default(); k]);
    let mut any_written = 0u64;
    let mut trades = record.then(|| vec![Vec::new(); k]);
    let mut events: Vec<Vec<DelistEvent>> = vec![Vec::new(); k];
    let mut liquidations: Vec<Vec<LiquidationEvent>> = vec![Vec::new(); k];
    let mut bankruptcies: Vec<Vec<usize>> = vec![Vec::new(); k];
    let mut expiries: Vec<Vec<ExpiryEvent>> = vec![Vec::new(); k];
    let mut reasons: Vec<Vec<(usize, u8)>> = vec![Vec::new(); k];
    let mut errors: Vec<Option<String>> = vec![None; k];

    if k > 0 {
        let any_track = has_rules || targets.iter().any(|p| !p.limits.is_empty());

        struct Slot<'a> {
            target: &'a Targets<'a>,
            written: u64,
            sparse_slot: Option<&'a mut SparsePositions>,
            f64_rows: Vec<&'a mut [f64]>,
            i64_rows: Vec<&'a mut [i64]>,
            margin_row: &'a mut [bool],
            contrib_row: &'a mut [f64],
            counts_row: &'a mut [i64],
            rule_row: Option<&'a mut [i64]>,
            wb_row: Option<&'a mut [f64]>,
            unr_row: Option<&'a mut [f64]>,
            pos_row: Option<&'a mut [f64]>,
            trades_slot: Option<&'a mut Vec<Trade>>,
            events_slot: &'a mut Vec<DelistEvent>,
            liq_slot: &'a mut Vec<LiquidationEvent>,
            bank_slot: &'a mut Vec<usize>,
            exp_slot: &'a mut Vec<ExpiryEvent>,
            reasons_slot: &'a mut Vec<(usize, u8)>,
            err_slot: &'a mut Option<String>,
        }

        let mut f64_per_k: Vec<Vec<&mut [f64]>> =
            (0..k).map(|_| Vec::with_capacity(n_f64)).collect();
        for plane in &mut daily_f64 {
            for (dst, row) in f64_per_k.iter_mut().zip(plane.chunks_exact_mut(t)) {
                dst.push(row);
            }
        }
        let mut i64_per_k: Vec<Vec<&mut [i64]>> = (0..k)
            .map(|_| Vec::with_capacity(I64_DAILY.len()))
            .collect();
        for plane in &mut daily_i64 {
            for (dst, row) in i64_per_k.iter_mut().zip(plane.chunks_exact_mut(t)) {
                dst.push(row);
            }
        }
        let mut margin_iter = margin_call.chunks_exact_mut(t);
        let mut contrib_iter = contribution.chunks_exact_mut(n);
        let mut counts_iter = counts.chunks_exact_mut(count_len);
        let mut rule_iter = rule_counts.as_mut().map(|v| v.chunks_exact_mut(rule_len));
        let mut wb_iter = wallet_balance.as_mut().map(|v| v.chunks_exact_mut(t));
        let mut unr_iter = unrealized.as_mut().map(|v| v.chunks_exact_mut(t));
        let mut pos_iter = positions.as_mut().map(|v| v.chunks_exact_mut(t * n));
        let mut sparse_iter = sparse_positions.as_mut().map(|v| v.iter_mut());
        let mut trades_iter = trades.as_mut().map(|v| v.iter_mut());
        let mut events_iter = events.iter_mut();
        let mut liq_iter = liquidations.iter_mut();
        let mut bank_iter = bankruptcies.iter_mut();
        let mut exp_iter = expiries.iter_mut();
        let mut reasons_iter = reasons.iter_mut();
        let mut err_iter = errors.iter_mut();

        let mut slots: Vec<Slot<'_>> = (0..k)
            .zip(f64_per_k)
            .zip(i64_per_k)
            .map(|((idx, f64_rows), i64_rows)| Slot {
                target: &targets[idx],
                written: 0,
                sparse_slot: sparse_iter.as_mut().and_then(|it| it.next()),
                f64_rows,
                i64_rows,
                margin_row: margin_iter.next().unwrap(),
                contrib_row: contrib_iter.next().unwrap(),
                counts_row: counts_iter.next().unwrap(),
                rule_row: rule_iter.as_mut().and_then(|it| it.next()),
                wb_row: wb_iter.as_mut().and_then(|it| it.next()),
                unr_row: unr_iter.as_mut().and_then(|it| it.next()),
                pos_row: pos_iter.as_mut().and_then(|it| it.next()),
                trades_slot: trades_iter.as_mut().and_then(|it| it.next()),
                events_slot: events_iter.next().unwrap(),
                liq_slot: liq_iter.next().unwrap(),
                bank_slot: bank_iter.next().unwrap(),
                exp_slot: exp_iter.next().unwrap(),
                reasons_slot: reasons_iter.next().unwrap(),
                err_slot: err_iter.next().unwrap(),
            })
            .collect();

        let exec_slot = |sc: &mut RunScratch, slot: &mut Slot<'_>| {
            sc.reset(m, s, any_track);
            run_into_scratch(m, slot.target, s, sc, slot.pos_row.as_deref_mut());
            let o = &mut sc.core.out;
            if let Some(err) = o.error.take() {
                *slot.err_slot = Some(err);
                return;
            }
            let written = o.written_daily;
            slot.written = written;
            if let Some(dst) = slot.sparse_slot.as_deref_mut() {
                *dst = o.sparse_positions.take().unwrap();
            }
            for (dst, &src_idx) in slot.f64_rows.iter_mut().zip(f64_idx) {
                if (written & (1u64 << src_idx)) != 0 {
                    dst.copy_from_slice(&o.daily[src_idx * t..(src_idx + 1) * t]);
                }
            }
            for (dst, &src_idx) in slot.i64_rows.iter_mut().zip(&I64_DAILY) {
                if (written & (1u64 << src_idx)) != 0 {
                    for (d, &v) in dst.iter_mut().zip(&o.daily[src_idx * t..(src_idx + 1) * t]) {
                        *d = v as i64;
                    }
                }
            }
            if (written & (1u64 << BOOL_DAILY)) != 0 {
                for (d, &v) in slot
                    .margin_row
                    .iter_mut()
                    .zip(&o.daily[BOOL_DAILY * t..(BOOL_DAILY + 1) * t])
                {
                    *d = v != 0.0;
                }
            }
            slot.contrib_row.copy_from_slice(&o.contribution);
            for (d, &c) in slot.counts_row.iter_mut().zip(&o.counts[..count_len]) {
                *d = c as i64;
            }
            if let Some(r_dst) = slot.rule_row.as_deref_mut() {
                for (d, &c) in r_dst.iter_mut().zip(&o.rule_counts) {
                    *d = c as i64;
                }
            }
            if let (Some(wb_dst), Some(unr_dst), Some(w)) = (
                slot.wb_row.as_deref_mut(),
                slot.unr_row.as_deref_mut(),
                o.wallet.as_ref(),
            ) {
                wb_dst.copy_from_slice(&w.balances);
                unr_dst.copy_from_slice(&w.unrealized_rows);
            }
            if let (Some(t_dst), Some(t_src)) = (slot.trades_slot.as_deref_mut(), o.trades.as_mut())
            {
                *t_dst = std::mem::take(t_src);
            }
            *slot.events_slot = std::mem::take(&mut o.events);
            *slot.liq_slot = std::mem::take(&mut o.liquidations);
            *slot.bank_slot = std::mem::take(&mut o.bankruptcies);
            *slot.exp_slot = std::mem::take(&mut o.expiries);
            *slot.reasons_slot = std::mem::take(&mut o.reasons);
        };

        if threads == 1 || k <= 1 {
            let mut sc = RunScratch::new(m, s, any_track, false);
            for slot in &mut slots {
                exec_slot(&mut sc, slot);
            }
        } else {
            with_pool(threads, k, || {
                slots
                    .par_iter_mut()
                    .for_each_init(|| RunScratch::new(m, s, any_track, false), exec_slot);
            })?;
        }
        any_written = slots.iter().fold(0, |mask, slot| mask | slot.written);
    }

    let written = |idx: usize| any_written & (1 << idx) != 0;
    let error = errors.into_iter().find_map(|e| e);
    Ok(BatchOutput {
        crypto,
        has_wallet,
        has_rules,
        n_f64,
        count_len,
        daily_f64: daily_f64
            .into_iter()
            .zip(f64_idx)
            .map(|(v, &idx)| written(idx).then_some(v))
            .collect(),
        daily_i64: daily_i64
            .into_iter()
            .zip(I64_DAILY)
            .map(|(v, idx)| written(idx).then_some(v))
            .collect(),
        margin_call: written(BOOL_DAILY).then_some(margin_call),
        sparse_positions,
        contribution,
        counts,
        rule_counts,
        rule_len,
        wallet_balance,
        unrealized,
        positions,
        trades,
        events,
        liquidations,
        bankruptcies,
        expiries,
        reasons,
        error,
    })
}

pub mod codec;
use codec::Codec;

/// Caller-owned per-security vectors of a stepped simulation. `basis` holds
/// futures settlement bases; `cost`, `entry` and `peak` are the position
/// bookkeeping of `Track`.
pub struct Vectors<'s> {
    pub shares: &'s mut [f64],
    pub last: &'s mut [f64],
    pub basis: &'s mut [f64],
    pub cost: &'s mut [f64],
    pub peak: &'s mut [f64],
    pub entry: &'s mut [i64],
}

/// Everything a stepped simulation owns apart from its `Vectors`.
///
/// `begin` runs the pre-open phase of row 0. Each `step` runs the trading and
/// closing phase of the current row and then the pre-open phase of the next
/// one, so between steps the visible state is exactly what is known before the
/// next row's trading: the previous close plus that row's cash flow, corporate
/// actions and delisting. The phases and their order are those of `run`.
#[derive(Clone)]
pub struct Stepper {
    pub core: Core,
    pub cash: f64,
    pub held: Vec<usize>,
    pub book_held: Vec<usize>,
    pub seen: bool,
    pub day: usize,
}

/// A snapshot with borrowed dense panels. Only the other fields, including
/// the lengths and presence flag, are staged in the intermediate buffer.
pub struct SnapshotParts<'a> {
    fields: Vec<u8>,
    daily_at: usize,
    positions_at: usize,
    daily: &'a [f64],
    positions: &'a [f64],
}

impl SnapshotParts<'_> {
    /// Exact destination size, including the trailing CRC.
    pub fn encoded_len(&self) -> Option<usize> {
        self.fields
            .len()
            .checked_add(std::mem::size_of_val(self.daily))?
            .checked_add(std::mem::size_of_val(self.positions))?
            .checked_add(4)
            .filter(|&len| len <= isize::MAX as usize)
    }

    /// Write the same bytes as `Stepper::encode` into a caller-owned buffer.
    pub fn write_to(&self, dest: &mut [u8]) -> Result<(), &'static str> {
        if self.encoded_len() != Some(dest.len()) {
            return Err("snapshot: invalid destination size");
        }
        let (body, crc) = dest.split_at_mut(dest.len() - 4);
        let mut rest = &mut *body;
        let mut start = 0;
        for (end, values) in [
            (self.daily_at, self.daily),
            (self.positions_at, self.positions),
        ] {
            let (prefix, after) = rest.split_at_mut(end - start);
            prefix.copy_from_slice(&self.fields[start..end]);
            let (panel, after) = after.split_at_mut(std::mem::size_of_val(values));
            for (chunk, value) in panel.chunks_exact_mut(8).zip(values) {
                chunk.copy_from_slice(&value.to_le_bytes());
            }
            rest = after;
            start = end;
        }
        rest.copy_from_slice(&self.fields[start..]);
        crc.copy_from_slice(&codec::crc32(body).to_le_bytes());
        Ok(())
    }
}

/// Format version 2: a CRC-32 of everything before it closes the blob.
const SNAPSHOT_MAGIC: &[u8; 8] = b"PBTSTEP3";

impl Stepper {
    /// A placeholder with no rows; replaced by `new` before use.
    pub fn new_empty() -> Stepper {
        Stepper {
            core: Core {
                out: Output {
                    summary: None,
                    sparse_positions: None,
                    wallet: None,
                    daily: Vec::new(),
                    written_daily: 0,
                    positions: None,
                    trades: None,
                    events: Vec::new(),
                    counts: [0; COUNTS],
                    contribution: Vec::new(),
                    liquidations: Vec::new(),
                    bankruptcies: Vec::new(),
                    expiries: Vec::new(),
                    reasons: Vec::new(),
                    rule_counts: Vec::new(),
                    error: None,
                },
                static_flow: false,
                pending: Vec::new(),
                commands: Vec::new(),
                orders: Vec::new(),
                future_orders: Vec::new(),
                weights: Vec::new(),
                forced_quantities: Vec::new(),
                previous: 0.0,
                unit: 1.0,
                call: false,
                bankrupt: false,
                fm_before: 0.0,
                flow: 0.0,
                rb: rules::RuleBook::default(),
                portfolio: None,
                past_day: Vec::new(),
                past_val: Vec::new(),
            },
            cash: 0.0,
            held: Vec::new(),
            book_held: Vec::new(),
            seen: false,
            day: 0,
        }
    }
    pub fn new(m: &Market<'_>, s: &Settings<'_>) -> Stepper {
        Stepper {
            core: Core::new(m, s, true),
            cash: s.scalars[5],
            held: Vec::new(),
            book_held: Vec::new(),
            seen: false,
            day: 0,
        }
    }
    fn with<R>(
        &mut self,
        v: Vectors<'_>,
        f: impl FnOnce(&mut Core, &mut State<'_>, &mut futures::Book<'_>, &mut Track<'_>) -> R,
    ) -> R {
        let mut st = State {
            cash: self.cash,
            shares: v.shares,
            last: v.last,
            held: std::mem::take(&mut self.held),
            held_dirty: false,
        };
        let mut book = futures::Book {
            basis: v.basis,
            held: std::mem::take(&mut self.book_held),
            seen: self.seen,
        };
        let mut trk = Track {
            cost: v.cost,
            entry: v.entry,
            peak: v.peak,
        };
        let r = f(&mut self.core, &mut st, &mut book, &mut trk);
        self.cash = st.cash;
        self.held = st.held;
        self.book_held = book.held;
        self.seen = book.seen;
        r
    }
    /// Pre-open phase of row 0.
    pub fn begin(&mut self, v: Vectors<'_>, m: &Market<'_>, s: &Settings<'_>) {
        match (s.flags[6], m.futures.is_some()) {
            (true, false) => self.with(v, |c, st, b, k| {
                c.open::<true, false, true>(0, m, s, st, b, k)
            }),
            (false, false) => self.with(v, |c, st, b, k| {
                c.open::<false, false, true>(0, m, s, st, b, k)
            }),
            (true, true) => self.with(v, |c, st, b, k| {
                c.open::<true, true, true>(0, m, s, st, b, k)
            }),
            (false, true) => self.with(v, |c, st, b, k| {
                c.open::<false, true, true>(0, m, s, st, b, k)
            }),
        }
    }
    /// Dynamic-flow limit at the prepared boundary, before this row's marks.
    pub fn transferable(
        &self,
        shares: &[f64],
        last: &[f64],
        m: &Market<'_>,
        s: &Settings<'_>,
    ) -> f64 {
        if self.core.bankrupt && self.core.out.wallet.is_some() {
            return 0.0;
        }
        if let Some(w) = &self.core.out.wallet {
            let f = m.futures.as_ref().unwrap();
            let mark_row = self.day.saturating_sub(1).min(m.t - 1);
            let rule_row = self.day.min(m.t - 1);
            let im: f64 = self
                .book_held
                .iter()
                .map(|&i| {
                    futures::margin(shares[i], f.settlement[mark_row * m.n + i], rule_row, i, m)
                })
                .sum();
            // Equivalent in exact arithmetic; guard a ledger rounding excess
            // from creating debt (and a spurious bankruptcy) on full withdrawal.
            return (w.balance + w.unrealized.min(0.0) - im)
                .max(0.0)
                .min((self.cash - im).max(0.0));
        }
        let restricted: f64 = if s.flags[4] {
            0.0
        } else {
            self.held
                .iter()
                .map(|&i| (-shares[i]).max(0.0) * last[i])
                .sum()
        };
        (self.cash - restricted - self.core.fm_before).max(0.0)
    }

    pub fn apply_flow(
        &mut self,
        requested: f64,
        shares: &[f64],
        last: &[f64],
        m: &Market<'_>,
        s: &Settings<'_>,
    ) -> Result<(), String> {
        if m.futures
            .as_ref()
            .is_some_and(|f| f.crypto.as_ref().is_some_and(|c| c.liquidation()))
            && self.core.out.wallet.is_none()
        {
            return Err("flow: wallet ledger unavailable after legacy snapshot restore".into());
        }
        if !requested.is_finite() {
            return Err("flow: expected finite scalar".into());
        }
        if self.core.static_flow {
            return Err("flow: cannot combine with nonzero Config.cash_flow".into());
        }
        let actual = if self.core.bankrupt && self.core.out.wallet.is_some() {
            0.0
        } else {
            requested.max(-self.transferable(shares, last, m, s))
        };
        let actual = if actual == 0.0 { 0.0 } else { actual };
        self.cash += actual;
        if let Some(w) = self.core.out.wallet.as_mut() {
            w.balance += actual;
        }
        self.core.flow = actual;
        self.core.out.daily[12 * m.t + self.day] = actual;
        self.core.out.daily[13 * m.t + self.day] = actual - requested;
        self.core.out.written_daily |= (1u64 << 12) | (1u64 << 13);
        self.core.out.counts[12] += u64::from(actual != 0.0);
        self.core.out.counts[13] += u64::from(actual != requested);
        Ok(())
    }

    /// Trade and close the current row, then open the next one.
    pub fn step(
        &mut self,
        v: Vectors<'_>,
        row: Option<Row<'_>>,
        kind: TargetKind,
        m: &Market<'_>,
        s: &Settings<'_>,
    ) {
        if s.portfolio_rules.is_some() {
            let day = self.day;
            if kind != TargetKind::Weights || m.futures.is_some() {
                self.core.out.error = Some("portfolio_rules require spot weight targets".into());
                return;
            }
            self.with(v, |c, st, b, k| {
                if s.flags[6] {
                    c.portfolio_trade::<true, true>(day, row, m, s, st, b, k);
                    if day + 1 < m.t {
                        c.open::<true, false, true>(day + 1, m, s, st, b, k);
                    }
                } else {
                    c.portfolio_trade::<false, true>(day, row, m, s, st, b, k);
                    if day + 1 < m.t {
                        c.open::<false, false, true>(day + 1, m, s, st, b, k);
                    }
                }
            });
            self.day += 1;
        } else if m.futures.as_ref().is_some_and(|f| f.crypto.is_some()) {
            self.step_selected::<true>(v, row, kind, m, s);
        } else {
            self.step_selected::<false>(v, row, kind, m, s);
        }
    }
    fn step_selected<const C: bool>(
        &mut self,
        v: Vectors<'_>,
        row: Option<Row<'_>>,
        kind: TargetKind,
        m: &Market<'_>,
        s: &Settings<'_>,
    ) {
        let day = self.day;
        assert!(day < m.t, "simulation already finished");
        match (s.flags[6], m.futures.is_some()) {
            (true, false) => self.with(v, |c, st, b, k| {
                step_day::<true, false, C>(c, day, row, kind, m, s, st, b, k)
            }),
            (false, false) => self.with(v, |c, st, b, k| {
                step_day::<false, false, C>(c, day, row, kind, m, s, st, b, k)
            }),
            (true, true) => self.with(v, |c, st, b, k| {
                step_day::<true, true, C>(c, day, row, kind, m, s, st, b, k)
            }),
            (false, true) => self.with(v, |c, st, b, k| {
                step_day::<false, true, C>(c, day, row, kind, m, s, st, b, k)
            }),
        }
        self.day += 1;
    }
    /// The finished output, with final marks added; the stepper is unchanged.
    pub fn result(&self, shares: &[f64], last: &[f64], rules: bool) -> Output {
        let mut out = self.core.out.clone();
        for &i in &self.held {
            out.contribution[i] += shares[i] * last[i];
        }
        if rules {
            out.rule_counts = self.core.rb.counts.to_vec();
        }
        if let Some(p) = &self.core.portfolio {
            out.rule_counts.extend(p.counts);
        }
        out
    }
    /// Serialize; `header` fingerprints the inputs the snapshot belongs to.
    pub fn encode(&self, header: &[u64], v: &Vectors<'_>) -> Vec<u8> {
        let (mut w, _, _) = self.snapshot_fields(header, v, true);
        let crc = codec::crc32(&w);
        w.extend_from_slice(&crc.to_le_bytes());
        w
    }
    /// Defer the dense panels for an exact-sized destination. Caller-owned
    /// state vectors are fully encoded before this method returns.
    pub fn snapshot_parts(&self, header: &[u64], v: &Vectors<'_>) -> SnapshotParts<'_> {
        let (fields, daily_at, positions_at) = self.snapshot_fields(header, v, false);
        SnapshotParts {
            fields,
            daily_at,
            positions_at,
            daily: &self.core.out.daily,
            positions: self.core.out.positions.as_deref().unwrap_or_default(),
        }
    }
    fn snapshot_fields(
        &self,
        header: &[u64],
        v: &Vectors<'_>,
        inline: bool,
    ) -> (Vec<u8>, usize, usize) {
        let c = &self.core;
        let o = &c.out;
        let mut est = 4096
            + o.trades.as_ref().map_or(0, |t| t.len() * 72)
            + o.contribution.len() * 8
            + v.shares.len() * 48;
        if inline {
            est += o.daily.len() * 8 + o.positions.as_ref().map_or(0, |p| p.len() * 8);
        }
        let mut w = Vec::with_capacity(est);
        w.extend_from_slice(if c.portfolio.is_some() {
            b"PBTSTEP5"
        } else if o.wallet.is_some() {
            b"PBTSTEP4"
        } else {
            SNAPSHOT_MAGIC
        });
        codec::put_slice(header, &mut w);
        let (daily_at, positions_at) = if inline {
            codec::put_slice(&o.daily, &mut w);
            codec::put_option_slice(o.positions.as_deref(), &mut w);
            (0, 0)
        } else {
            o.daily.len().put(&mut w);
            let at = w.len();
            o.positions.is_some().put(&mut w);
            if let Some(positions) = &o.positions {
                positions.len().put(&mut w);
            }
            (at, w.len())
        };
        codec::put_option_slice(o.trades.as_deref(), &mut w);
        codec::put_slice(&o.events, &mut w);
        o.counts.put(&mut w);
        codec::put_slice(&o.contribution, &mut w);
        codec::put_slice(&o.liquidations, &mut w);
        codec::put_slice(&o.bankruptcies, &mut w);
        codec::put_slice(&o.expiries, &mut w);
        codec::put_slice(&c.pending, &mut w);
        codec::put_slice(&c.weights, &mut w);
        codec::put_slice(&c.forced_quantities, &mut w);
        (c.previous, c.unit, c.call).put(&mut w);
        (c.bankrupt, c.fm_before, c.flow, self.cash).put(&mut w);
        codec::put_slice(&self.held, &mut w);
        codec::put_slice(&self.book_held, &mut w);
        (self.seen, self.day).put(&mut w);
        codec::put_slice(v.shares, &mut w);
        codec::put_slice(v.last, &mut w);
        codec::put_slice(v.basis, &mut w);
        codec::put_slice(v.cost, &mut w);
        codec::put_slice(v.peak, &mut w);
        codec::put_slice(v.entry, &mut w);
        codec::put_slice(&o.reasons, &mut w);
        codec::put_slice(&o.rule_counts, &mut w);
        let b = &c.rb;
        codec::put_slice(&b.bought, &mut w);
        codec::put_slice(&b.used, &mut w);
        codec::put_slice(&b.fresh, &mut w);
        codec::put_slice(&b.exited, &mut w);
        codec::put_slice(&b.marked, &mut w);
        codec::put_slice(&b.touched, &mut w);
        codec::put_slice(&b.due, &mut w);
        codec::put_slice(&b.block, &mut w);
        codec::put_slice(&b.blocked, &mut w);
        codec::put_slice(&b.limits, &mut w);
        codec::put_slice(&b.limit_today, &mut w);
        codec::put_slice(&b.limit_cols, &mut w);
        (b.entry_fresh, b.counts).put(&mut w);
        if let Some(wallet) = &o.wallet {
            wallet.put(&mut w);
        }
        if let Some(p) = &o.sparse_positions {
            p.indptr.put(&mut w);
            p.cols.put(&mut w);
            p.shares.put(&mut w);
        }
        if let Some(p) = &c.portfolio {
            p.put(&mut w);
        }
        (w, daily_at, positions_at)
    }
    /// Restore a snapshot into `self` and `v`; the header must match exactly.
    /// On any error both the stepper and the caller's vectors remain unchanged.
    pub fn decode(&mut self, blob: &[u8], header: &[u64], v: Vectors<'_>) -> Result<(), String> {
        if blob.starts_with(b"PBTSTEP1") {
            return Err(
                "snapshot: format version 1 is no longer supported; create a new snapshot".into(),
            );
        }
        let portfolio_format = blob.starts_with(b"PBTSTEP5");
        if portfolio_format != self.core.portfolio.is_some() {
            return Err("snapshot: incompatible portfolio_rules settings".into());
        }
        let old = blob.starts_with(b"PBTSTEP2");
        let wallet_format = blob.starts_with(b"PBTSTEP4");
        if wallet_format && self.core.out.wallet.is_none() {
            return Err("snapshot: incompatible wallet ledger".into());
        }
        let body = blob
            .strip_prefix(
                if portfolio_format {
                    b"PBTSTEP5"
                } else if wallet_format {
                    b"PBTSTEP4"
                } else if old {
                    b"PBTSTEP2"
                } else {
                    SNAPSHOT_MAGIC
                }
                .as_slice(),
            )
            .ok_or("snapshot: not a panelbt simulator snapshot (or an older format)")?;
        if body.len() < 4 {
            return Err("snapshot: truncated".into());
        }
        let (mut r, crc) = body.split_at(body.len() - 4);
        if codec::crc32(&blob[..blob.len() - 4]).to_le_bytes() != crc {
            return Err("snapshot: checksum mismatch (corrupted or truncated)".into());
        }
        if Vec::<u64>::take(&mut r)? != header {
            return Err("snapshot: market shape, account type or settings differ".into());
        }
        #[allow(clippy::type_complexity)]
        let (daily, positions, trades, events): (
            Vec<f64>,
            Option<Vec<f64>>,
            Option<Vec<Trade>>,
            Vec<DelistEvent>,
        ) = Codec::take(&mut r)?;
        let counts = if old {
            let old_counts: [u64; 39] = Codec::take(&mut r)?;
            let mut counts = [0; COUNTS];
            counts[..39].copy_from_slice(&old_counts);
            counts
        } else {
            Codec::take(&mut r)?
        };
        let daily = if old {
            if daily.len() % 30 != 0 {
                return Err("snapshot: inconsistent sizes".into());
            }
            let t = daily.len() / 30;
            let mut extended = daily;
            if self.core.out.daily.len() == DAILY * t {
                extended.resize(DAILY * t, 0.0);
            }
            extended
        } else {
            daily
        };
        #[allow(clippy::type_complexity)]
        let (contribution, liquidations, bankruptcies, expiries, pending): (
            Vec<f64>,
            Vec<(usize, usize, f64)>,
            Vec<usize>,
            Vec<(usize, usize, f64, f64, f64)>,
            Vec<(usize, f64)>,
        ) = Codec::take(&mut r)?;
        let (weights, forced_quantities, previous, unit, call): (
            Vec<f64>,
            Vec<f64>,
            f64,
            f64,
            bool,
        ) = Codec::take(&mut r)?;
        let (bankrupt, fm_before, flow, cash, held): (bool, f64, f64, f64, Vec<usize>) =
            Codec::take(&mut r)?;
        let (book_held, seen, day): (Vec<usize>, bool, usize) = Codec::take(&mut r)?;
        #[allow(clippy::type_complexity)]
        let (shares, last, basis, cost, peak): (
            Vec<f64>,
            Vec<f64>,
            Vec<f64>,
            Vec<f64>,
            Vec<f64>,
        ) = Codec::take(&mut r)?;
        let entry: Vec<i64> = Codec::take(&mut r)?;
        let (reasons, rule_counts): (Vec<(usize, u8)>, Vec<u64>) = Codec::take(&mut r)?;
        #[allow(clippy::type_complexity)]
        let (bought, used, fresh, exited, marked): (
            Vec<f64>,
            Vec<f64>,
            Vec<bool>,
            Vec<bool>,
            Vec<bool>,
        ) = Codec::take(&mut r)?;
        #[allow(clippy::type_complexity)]
        let (touched, due, block, blocked, limits): (
            Vec<usize>,
            Vec<u8>,
            Vec<i64>,
            Vec<usize>,
            Vec<(usize, f64, f64)>,
        ) = Codec::take(&mut r)?;
        let (limit_today, limit_cols, entry_fresh, book_counts): (
            Vec<bool>,
            Vec<usize>,
            bool,
            [u64; rules::RULE_COUNTS],
        ) = Codec::take(&mut r)?;
        let book = &self.core.rb;
        let sized = bought.len() == book.bought.len()
            && used.len() == book.used.len()
            && fresh.len() == book.fresh.len()
            && exited.len() == book.exited.len()
            && marked.len() == book.marked.len()
            && due.len() == book.due.len()
            && block.len() == book.block.len()
            && limit_today.len() == book.limit_today.len();
        let n0 = v.shares.len();
        let inside = |c: &[usize]| c.iter().all(|&i| i < n0);
        if !sized
            || !inside(&touched)
            || !inside(&blocked)
            || !inside(&limit_cols)
            || limits.iter().any(|x| x.0 >= n0)
        {
            return Err("snapshot: inconsistent sizes".into());
        }
        let wallet = if wallet_format {
            let w = wallets::Ledger::take(&mut r)?;
            let expected = self.core.out.wallet.as_ref().unwrap();
            if w.entry.len() != expected.entry.len()
                || w.balances.len() != expected.balances.len()
                || w.unrealized_rows.len() != expected.unrealized_rows.len()
            {
                return Err("snapshot: inconsistent wallet sizes".into());
            }
            Some(w)
        } else {
            None
        };
        let sparse_positions = if self.core.out.sparse_positions.is_some() {
            let p = SparsePositions {
                indptr: Codec::take(&mut r)?,
                cols: Codec::take(&mut r)?,
                shares: Codec::take(&mut r)?,
            };
            if day.checked_add(1) != Some(p.indptr.len())
                || p.indptr.first() != Some(&0)
                || p.indptr.last() != Some(&(p.cols.len() as i64))
                || p.indptr.windows(2).any(|w| w[0] > w[1])
                || p.shares.len() != p.cols.len()
                || p.cols.iter().any(|&i| i < 0 || i as usize >= n0)
                || p.shares.contains(&0.0)
                || p.indptr.windows(2).any(|w| {
                    p.cols[w[0] as usize..w[1] as usize]
                        .windows(2)
                        .any(|c| c[0] >= c[1])
                })
            {
                return Err("snapshot: invalid sparse positions".into());
            }
            Some(p)
        } else {
            None
        };
        let mut portfolio = self.core.portfolio.clone();
        if let Some(p) = &mut portfolio {
            p.restore(&mut r, day)?;
        }
        if !r.is_empty() {
            return Err("snapshot: trailing bytes".into());
        }
        let o = &self.core.out;
        let n = v.shares.len();
        let ok = |a: &Vec<f64>, b: &[f64]| a.len() == b.len();
        let held_ok = |h: &[usize]| h.iter().all(|&i| i < n);
        if !ok(&daily, &o.daily)
            || positions.as_ref().map(Vec::len) != o.positions.as_ref().map(Vec::len)
            || trades.is_some() != o.trades.is_some()
            || !ok(&contribution, &o.contribution)
            || !ok(&weights, &self.core.weights)
            || !ok(&forced_quantities, &self.core.forced_quantities)
            || !ok(&shares, v.shares)
            || !ok(&last, v.last)
            || !ok(&basis, v.basis)
            || !ok(&cost, v.cost)
            || !ok(&peak, v.peak)
            || entry.len() != v.entry.len()
            || !held_ok(&held)
            || !held_ok(&book_held)
            || pending.iter().any(|&(i, _)| i >= n)
            || day > header[1] as usize
        {
            return Err("snapshot: inconsistent sizes".into());
        }
        // Commit only after every fallible read and size check. Callers rely
        // on being able to retry with another snapshot without a backup copy.
        self.core.out = Output {
            sparse_positions,
            summary: None,
            wallet,
            daily,
            written_daily: u64::MAX,
            positions,
            trades,
            events,
            counts,
            contribution,
            liquidations,
            bankruptcies,
            expiries,
            reasons,
            rule_counts,
            error: None,
        };
        let c = &mut self.core;
        c.portfolio = portfolio;
        c.rb = rules::RuleBook {
            bought,
            used,
            fresh,
            exited,
            marked,
            touched,
            due,
            block,
            blocked,
            limits,
            limit_today,
            limit_cols,
            entry_fresh,
            counts: book_counts,
            ..Default::default()
        };
        (c.pending, c.weights, c.forced_quantities) = (pending, weights, forced_quantities);
        c.past_day.fill(-1);
        c.past_val.fill(0.0);
        (c.previous, c.unit, c.call, c.bankrupt) = (previous, unit, call, bankrupt);
        (c.fm_before, c.flow) = (fm_before, flow);
        (self.cash, self.held, self.book_held, self.seen, self.day) =
            (cash, held, book_held, seen, day);
        v.shares.copy_from_slice(&shares);
        v.last.copy_from_slice(&last);
        v.basis.copy_from_slice(&basis);
        v.cost.copy_from_slice(&cost);
        v.peak.copy_from_slice(&peak);
        v.entry.copy_from_slice(&entry);
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn step_day<const CLASSIC: bool, const FUT: bool, const C: bool>(
    c: &mut Core,
    day: usize,
    row: Option<Row<'_>>,
    kind: TargetKind,
    m: &Market<'_>,
    s: &Settings<'_>,
    st: &mut State<'_>,
    book: &mut futures::Book<'_>,
    trk: &mut Track<'_>,
) {
    c.trade::<CLASSIC, FUT, true, C>(day, row, kind, m, s, st, book, trk);
    if day + 1 < m.t {
        c.open::<CLASSIC, FUT, true>(day + 1, m, s, st, book, trk);
    }
}

#[cfg(test)]
mod memory_tests {
    use super::*;

    #[test]
    fn split_snapshots_match_contiguous_encoding() {
        let values = vec![
            -0.0,
            f64::from_bits(0x7ff8_1234_0000_0001),
            f64::from_bits(0xfff0_0000_0000_0001),
            f64::INFINITY,
            -17.125,
        ];
        let mut sim = Stepper::new_empty();
        let header = [0, 77, u64::MAX];
        let vectors = Vectors {
            shares: &mut [1.0],
            last: &mut [-0.0],
            basis: &mut [1.5],
            cost: &mut [0.0],
            peak: &mut [2.0],
            entry: &mut [-1],
        };
        for daily in [Vec::new(), values.clone(), values.repeat(30_000)] {
            sim.core.out.daily = daily;
            for positions in [None, Some(Vec::new()), Some(values.clone())] {
                sim.core.out.positions = positions;
                let expected = sim.encode(&header, &vectors);
                let parts = sim.snapshot_parts(&header, &vectors);
                assert_eq!(parts.encoded_len(), Some(expected.len()));
                assert_eq!(
                    parts.fields.len() + 4 + 8 * (parts.daily.len() + parts.positions.len()),
                    expected.len()
                );
                let mut buffer = vec![0xa5; expected.len() + 1];
                assert!(parts.write_to(&mut buffer).is_err());
                assert!(parts.write_to(&mut buffer[..expected.len() - 1]).is_err());
                assert!(buffer.iter().all(|&b| b == 0xa5));
                buffer.pop();
                parts.write_to(&mut buffer).unwrap();
                assert_eq!(buffer, expected);
            }
        }
    }

    #[test]
    fn auto_batches_share_the_current_rayon_pool() {
        // A small batch used to create a separate pool for every distinct K.
        let outer = rayon::ThreadPoolBuilder::new()
            .num_threads(5)
            .build()
            .unwrap();
        outer.install(|| {
            for jobs in 2..=5 {
                assert_eq!(with_pool(0, jobs, rayon::current_num_threads).unwrap(), 5);
            }
            assert_eq!(with_pool(2, 5, rayon::current_num_threads).unwrap(), 2);
        });
    }

    #[test]
    fn explicit_pools_are_bounded_and_in_flight_handles_survive_eviction() {
        let mut pools = PoolCache::default();
        let first = pools.get(2).unwrap();
        for n in 3..=POOL_LIMIT + 1 {
            pools.get(n).unwrap();
        }
        let recent = pools.get(3).unwrap();
        pools.get(POOL_LIMIT + 2).unwrap();
        assert_eq!(pools.0.len(), POOL_LIMIT);
        assert!(!pools.0.iter().any(|p| SharedPool::ptr_eq(p, &first)));
        assert!(SharedPool::ptr_eq(&pools.get(3).unwrap(), &recent));
        assert_eq!(first.install(rayon::current_num_threads), 2);
    }

    #[test]
    fn summary_reuses_one_time_series_per_worker() {
        let t = 128;
        let m = Market {
            t,
            n: 1,
            price: &[1.0; 128],
            close: &[1.0; 128],
            buy: &[1; 128],
            sell: &[1; 128],
            can_short: &[0; 128],
            volume: &[],
            first_delist: &[128],
            first_close: &[0],
            action_indptr: &[0; 129],
            action_cols: &[],
            action_split: &[],
            action_div: &[],
            futures: None,
        };
        let s = Settings {
            vectors: [&[0.0]; 16],
            scalars: &[1.0; 10],
            flags: &[false, false, false, false, false, false, true],
            slippage: &[0.0],
            impact: &[],
            borrow: &[0.0],
            rules: None,
            portfolio_rules: None,
        };
        let mut sc = RunScratch::new(&m, &s, false, true);
        let buffer = sc.core.out.summary.as_ref().unwrap().returns.as_ptr();
        for _ in 0..2 {
            sc.reset(&m, &s, false);
            let out = &mut sc.core.out;
            for day in 0..t {
                out.set_daily(15, t, day, -0.0);
                out.add_daily(3, t, day, 4.0);
                out.close_day(t, day, 1.0, 1.0, 1.0);
            }
            assert_eq!(out.daily.capacity(), 0);
            let summary = out.summary.as_ref().unwrap();
            assert_eq!(summary.returns.capacity(), t);
            assert_eq!(summary.returns.as_ptr(), buffer);
            assert!(
                summary
                    .returns
                    .iter()
                    .all(|r| r.to_bits() == (-0.0f64).to_bits())
            );
            assert_eq!(summary.totals[1], 4.0 * t as f64);
        }
    }
}
