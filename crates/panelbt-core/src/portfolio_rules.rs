//! Causal spot exposure policy. The policy observes only finalized unit NAVs.
//! It emits sparse rows into the ordinary execution engine, including for stops.
use super::{Codec, Core, Market, Row, Settings, State, TargetKind, Track, futures};

pub const COUNTERS: usize = 3;
const DRAWDOWN: u8 = 6;
const STOP: u8 = 7;

#[derive(Clone)]
pub struct PortfolioRules {
    pub drawdown_tiers: Vec<(f64, f64)>,
    pub drawdown_recover: Option<f64>,
    pub de_risk_on_trigger: bool,
    pub portfolio_stop: Option<f64>,
    pub portfolio_cooldown: i64,
    pub vol_target: Option<f64>,
    pub vol_window: usize,
    pub vol_ewma_halflife: Option<f64>,
    pub vol_periods_per_year: f64,
    pub vol_min_scale: f64,
    pub vol_max_scale: f64,
    pub vol_rebalance_only: bool,
}

impl PortfolioRules {
    pub fn fingerprint(&self, w: &mut Vec<u8>) {
        self.drawdown_tiers.put(w);
        self.drawdown_recover.put(w);
        self.de_risk_on_trigger.put(w);
        self.portfolio_stop.put(w);
        self.portfolio_cooldown.put(w);
        self.vol_target.put(w);
        self.vol_window.put(w);
        self.vol_ewma_halflife.put(w);
        self.vol_periods_per_year.put(w);
        self.vol_min_scale.put(w);
        self.vol_max_scale.put(w);
        self.vol_rebalance_only.put(w);
    }
}

#[derive(Clone, Default)]
struct Moments {
    returns: Vec<f64>,
    cursor: usize,
    mean: f64,
    m2: f64,
    samples: usize,
}

impl Moments {
    fn add(&mut self, x: f64, n: usize) {
        let delta = x - self.mean;
        self.mean += delta / n as f64;
        self.m2 += delta * (x - self.mean);
    }

    // Sliding Welford update. Rebuild once per revolution to bound drift
    // and whenever removal cancels almost the entire previous variance.
    fn rolling(&mut self, x: f64, window: usize) -> Option<f64> {
        if self.returns.len() < window {
            self.returns.push(x);
            self.add(x, self.returns.len());
            if self.returns.len() < window {
                return None;
            }
        } else {
            let old = std::mem::replace(&mut self.returns[self.cursor], x);
            self.cursor = (self.cursor + 1) % window;
            let delta = old - self.mean;
            self.mean -= delta / (window - 1) as f64;
            let before = self.m2;
            self.m2 -= delta * (old - self.mean);
            if self.cursor == 0 || self.m2 < before * 1e-12 {
                self.mean = 0.0;
                self.m2 = 0.0;
                for i in 0..window {
                    self.add(self.returns[(self.cursor + i) % window], i + 1);
                }
            } else {
                self.add(x, window);
            }
        }
        Some(self.m2.max(0.0) / (window - 1) as f64)
    }

    fn variance(&mut self, x: f64, window: usize, alpha: Option<f64>) -> Option<f64> {
        self.samples += 1;
        if let Some(a) = alpha {
            if self.samples == 1 {
                self.mean = x;
                return None;
            }
            let delta = x - self.mean;
            self.mean += a * delta;
            self.m2 = (1.0 - a) * (self.m2 + a * delta * delta);
            Some(self.m2)
        } else {
            self.rolling(x, window)
        }
    }
}

#[derive(Clone)]
pub(super) struct Policy {
    peak: f64,
    stop_peak: f64,
    tier: usize,
    tier_count: usize,
    window: usize,
    cooldown: i64,
    applied: f64,
    vol: f64,
    alpha: Option<f64>,
    moments: Moments,
    pub counts: [u64; COUNTERS],
    reason: u8,
    // Scratch only, never part of a snapshot.
    cols: Vec<i64>,
    weights: Vec<f64>,
}

impl Policy {
    pub fn new(r: &PortfolioRules) -> Box<Self> {
        Box::new(Self {
            peak: 1.0,
            stop_peak: 1.0,
            tier: 0,
            tier_count: r.drawdown_tiers.len(),
            window: r.vol_window,
            cooldown: 0,
            applied: 1.0,
            vol: 1.0,
            alpha: r.vol_ewma_halflife.map(|h| 1.0 - 0.5_f64.powf(1.0 / h)),
            moments: Moments::default(),
            counts: [0; COUNTERS],
            reason: 0,
            cols: Vec::new(),
            weights: Vec::new(),
        })
    }

    fn dd_scale(&self, r: &PortfolioRules) -> f64 {
        if self.tier == 0 {
            1.0
        } else {
            r.drawdown_tiers[self.tier - 1].1
        }
    }

    fn observe(&mut self, r: &PortfolioRules, previous: f64, unit: f64, triggered: bool) {
        self.peak = self.peak.max(unit);
        self.stop_peak = self.stop_peak.max(unit);
        // A carried stop may keep its reason well after the cooldown expires.
        // Reset only at the boundary, never again on a delayed fill.
        let expires = if triggered {
            self.cooldown == 0
        } else {
            self.cooldown == 1
        };
        if !triggered && self.cooldown > 0 {
            self.cooldown -= 1;
        }
        if expires {
            self.stop_peak = unit;
        }
        let dd = drawdown(unit, self.peak);
        let tier = r
            .drawdown_tiers
            .partition_point(|&(threshold, _)| threshold <= dd);
        if tier > self.tier || r.drawdown_recover.is_none_or(|threshold| dd <= threshold) {
            self.tier = tier;
        }
        if let Some(target) = r.vol_target
            && previous > 0.0
            && let Some(var) =
                self.moments
                    .variance(unit / previous - 1.0, r.vol_window, self.alpha)
        {
            let annual = var.sqrt() * r.vol_periods_per_year.sqrt();
            self.vol = if annual > 0.0 {
                (target / annual).clamp(r.vol_min_scale, r.vol_max_scale)
            } else {
                r.vol_max_scale
            };
        }
    }

    // The pure signal phase has no access to market prices.
    fn decide(
        &mut self,
        r: &PortfolioRules,
        unit: f64,
        scheduled: bool,
        held: bool,
    ) -> (Action, bool) {
        if self.cooldown == -1 && scheduled {
            self.cooldown = 0;
            self.stop_peak = unit;
        }
        let triggered = self.cooldown == 0
            && r.portfolio_stop
                .is_some_and(|stop| drawdown(unit, self.stop_peak) >= stop);
        if triggered {
            self.counts[1] += 1;
            self.cooldown = r.portfolio_cooldown;
        }
        let dd = self.dd_scale(r);
        let scale = dd * self.vol;
        // In target-only mode volatility cancels out of the reduction ratio.
        let active = if r.vol_rebalance_only { dd } else { scale };
        let previous = self.applied;
        if triggered || self.cooldown != 0 {
            self.reason = STOP;
            self.applied = 0.0;
            return (Action::Flatten, triggered);
        }
        if scheduled {
            self.reason = 0;
            self.applied = active;
            self.counts[2] += u64::from(self.vol != 1.0);
            return (Action::Scale(scale), false);
        }
        if r.de_risk_on_trigger && active < previous && held {
            self.applied = active;
            self.reason = DRAWDOWN;
            self.counts[0] += 1;
            return (Action::Reduce(active / previous), false);
        }
        (Action::Hold, false)
    }

    pub fn put(&self, w: &mut Vec<u8>) {
        (self.peak, self.stop_peak, self.tier, self.cooldown).put(w);
        (self.applied, self.vol, self.counts, self.reason).put(w);
        let m = &self.moments;
        m.returns.put(w);
        (m.cursor, m.mean, m.m2, m.samples).put(w);
    }

    pub fn restore(&mut self, data: &mut &[u8], day: usize) -> Result<(), String> {
        (self.peak, self.stop_peak, self.tier, self.cooldown) = Codec::take(data)?;
        (self.applied, self.vol, self.counts, self.reason) = Codec::take(data)?;
        let m = &mut self.moments;
        m.returns = Codec::take(data)?;
        (m.cursor, m.mean, m.m2, m.samples) = Codec::take(data)?;
        let length = if self.alpha.is_some() {
            0
        } else {
            m.samples.min(self.window)
        };
        if self.tier > self.tier_count
            || m.cursor >= m.returns.len().max(1)
            || m.samples > day
            || m.returns.len() != length
            || self.cooldown < -1
            || !matches!(self.reason, 0 | DRAWDOWN | STOP)
        {
            return Err("snapshot: invalid portfolio state".into());
        }
        Ok(())
    }
}

fn drawdown(unit: f64, peak: f64) -> f64 {
    if peak > 0.0 {
        (1.0 - unit / peak).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

enum Action {
    Hold,
    Scale(f64),
    Reduce(f64),
    Flatten,
}

impl Core {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn portfolio_trade<const CLASSIC: bool, const T: bool>(
        &mut self,
        day: usize,
        row: Option<Row<'_>>,
        m: &Market<'_>,
        s: &Settings<'_>,
        st: &mut State<'_>,
        book: &mut futures::Book<'_>,
        trk: &mut Track<'_>,
    ) {
        let r = s.portfolio_rules.unwrap();
        let mut policy = self.portfolio.take().unwrap();
        let previous = self.unit;
        let (action, triggered) = policy.decide(r, previous, row.is_some(), !st.held.is_empty());
        let cols = &mut policy.cols;
        let weights = &mut policy.weights;
        weights.clear();
        let order = match action {
            Action::Hold => None,
            Action::Flatten => Some(Row {
                cols: &[],
                weights: &[],
                limits: &[],
            }),
            Action::Scale(scale) => row.map(|row| {
                weights.extend(row.weights.iter().map(|&w| w * scale));
                Row { weights, ..row }
            }),
            Action::Reduce(ratio) => {
                // Size against the same marks as the weight engine. An opening
                // gap must not turn a proportional reduction into a purchase.
                cols.clear();
                let value = st.account(day, m).equity();
                if ratio > 0.0 && value > 0.0 {
                    for &i in &st.held {
                        let p = m.price[day * m.n + i];
                        let mark = if p.is_finite() { p } else { st.last[i] };
                        cols.push(i as i64);
                        weights.push(st.shares[i] * mark / value * ratio);
                    }
                }
                Some(Row {
                    cols,
                    weights,
                    limits: &[],
                })
            }
        };
        let start = self.out.trades.as_ref().map_or(0, Vec::len);
        let tagged = self.out.reasons.len();
        self.trade::<CLASSIC, false, T, false>(
            day,
            order,
            TargetKind::Weights,
            m,
            s,
            st,
            book,
            trk,
        );
        // An intraday exit owns its fill even on an automatic rebalance.
        if policy.reason != 0
            && let Some(trades) = &self.out.trades
        {
            let mut next = tagged;
            let end = self.out.reasons.len();
            for i in start..trades.len() {
                if next < end && self.out.reasons[next].0 == i {
                    next += 1;
                } else {
                    self.out.reasons.push((i, policy.reason));
                }
            }
        }
        policy.observe(r, previous, self.unit, triggered);
        if self.pending.is_empty() {
            policy.reason = 0;
        }
        self.portfolio = Some(policy);
    }
}
