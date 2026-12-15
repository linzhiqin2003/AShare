//! Deterministic, IO-free cash account and snapshot matching engine.
#![forbid(unsafe_code)]
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tradecore::{FixedFeeTerms, fixed_dividend_net, fixed_lot_valid, rate_ceil};

mod atomic;

pub const WIDTH: usize = 18;
pub const SCALE: i64 = 10_000;
const MAX_PRICE: i64 = 1_000_000_000;
const MAX_QTY: i64 = 1_000_000_000;
const MAX_CASH: i64 = 1_000_000_000_000_000_000;

mod feed_undo;
pub use feed_undo::FeedError;

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Side {
    Buy,
    Sell,
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Phase {
    Preopen,
    OpenAuction,
    Continuous,
    Break,
    CloseAuction,
    Closed,
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    Limit,
    Market,
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Reject {
    Session,
    UnknownSymbol,
    NoQuote,
    Suspended,
    Quantity,
    Tick,
    PriceBand,
    Cash,
    Sellable,
    UnknownOrder,
    Time,
    AlreadySettled,
    InvalidAction,
}

#[derive(Clone, Default, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Fees {
    pub commission: i64,
    pub tax: i64,
    pub other: i64,
}
impl Fees {
    pub fn total(&self) -> i64 {
        self.commission + self.tax + self.other
    }
    fn difference(&self, old: &Self) -> Self {
        Self {
            commission: self.commission - old.commission,
            tax: self.tax - old.tax,
            other: self.other - old.other,
        }
    }
    fn add(&mut self, x: &Self) {
        self.commission += x.commission;
        self.tax += x.tax;
        self.other += x.other;
    }
}
pub trait CostModel: Clone {
    fn cumulative(
        &self,
        symbol: usize,
        profile: Option<&Instrument>,
        side: Side,
        notional: i64,
    ) -> Fees;
}
pub trait LotRule: Clone {
    fn valid(
        &self,
        symbol: usize,
        profile: Option<&Instrument>,
        qty: i64,
        side: Side,
        available: i64,
    ) -> bool;
}
fn zero(value: &i64) -> bool {
    *value == 0
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SimpleCosts {
    pub commission_ppm: i64,
    pub minimum: i64,
    pub sell_tax_ppm: i64,
    #[serde(default, skip_serializing_if = "zero")]
    pub buy_tax_ppm: i64,
    #[serde(default, skip_serializing_if = "zero")]
    pub fee_rate_buy_ppm: i64,
    #[serde(default, skip_serializing_if = "zero")]
    pub fee_rate_sell_ppm: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub commission_max_ppm: Option<i64>,
}

impl SimpleCosts {
    fn valid(&self) -> bool {
        [
            self.commission_ppm,
            self.buy_tax_ppm,
            self.sell_tax_ppm,
            self.fee_rate_buy_ppm,
            self.fee_rate_sell_ppm,
            self.commission_max_ppm.unwrap_or(0),
        ]
        .into_iter()
        .all(|r| (0..=1_000_000).contains(&r))
            && (0..=MAX_CASH / 4).contains(&self.minimum)
    }
}

pub type TradeCoreCosts = SimpleCosts;
pub type TradeCoreLots = SimpleLots;

impl CostModel for SimpleCosts {
    fn cumulative(
        &self,
        _symbol: usize,
        profile: Option<&Instrument>,
        side: Side,
        value: i64,
    ) -> Fees {
        let model = profile.map_or(self, |p| &p.costs);
        let terms = FixedFeeTerms {
            commission_ppm: model.commission_ppm,
            minimum: model.minimum,
            buy_tax_ppm: model.buy_tax_ppm,
            sell_tax_ppm: model.sell_tax_ppm,
            commission_max_ppm: model.commission_max_ppm,
            fee_rate_buy_ppm: model.fee_rate_buy_ppm,
            fee_rate_sell_ppm: model.fee_rate_sell_ppm,
        };
        let fees = terms.charge(value, side == Side::Sell);
        Fees {
            commission: fees.commission,
            tax: fees.tax,
            other: fees.other,
        }
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SimpleLots {
    pub step: i64,
    #[serde(default)]
    pub minimum: i64,
}
impl LotRule for SimpleLots {
    fn valid(
        &self,
        _symbol: usize,
        profile: Option<&Instrument>,
        qty: i64,
        side: Side,
        available: i64,
    ) -> bool {
        let model = profile.map_or(self, |p| &p.lots);
        qty <= MAX_QTY
            && fixed_lot_valid(
                qty,
                side == Side::Sell,
                available,
                model.minimum,
                model.step,
            )
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Instrument {
    pub name: String,
    pub profile_id: String,
    pub cost_model: String,
    pub lot_model: String,
    pub tick: i64,
    pub t_plus_one: bool,
    pub costs: SimpleCosts,
    pub lots: SimpleLots,
}
impl Instrument {
    fn valid(&self) -> bool {
        !self.name.is_empty()
            && !self.profile_id.is_empty()
            && self.cost_model == "simple-v1"
            && self.lot_model == "minimum-step-v1"
            && (1..=MAX_PRICE).contains(&self.tick)
            && (1..=MAX_QTY).contains(&self.lots.step)
            && (0..=MAX_QTY).contains(&self.lots.minimum)
            && self.costs.valid()
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Config {
    pub symbols: usize,
    #[serde(default)]
    pub instruments: Vec<Instrument>,
    #[serde(default)]
    pub utc_offset_seconds: i64,
    pub initial_cash: i64,
    pub tick: i64,
    pub participation_ppm: i64,
    pub t_plus_one: bool,
    pub enforce_bands: bool,
    pub slippage_ticks: i64,
    pub slippage_ppm: i64,
    #[serde(default, skip_serializing_if = "zero")]
    pub dividend_tax_ppm: i64,
    pub costs: SimpleCosts,
    pub lots: SimpleLots,
    pub margin_model: String,
}
impl Config {
    pub fn validate(&self) -> Result<(), String> {
        if (!self.instruments.is_empty()
            && (self.instruments.len() != self.symbols
                || self.instruments.iter().any(|p| !p.valid())))
            || self.utc_offset_seconds.unsigned_abs() > 86_400
            || self.symbols == 0
            || self.symbols > 100_000
            || !(0..=MAX_CASH).contains(&self.initial_cash)
            || self.tick <= 0
            || self.tick > MAX_PRICE
            || !(0..=1_000_000).contains(&self.participation_ppm)
            || self.slippage_ticks < 0
            || self.slippage_ticks > 10_000
            || !(0..=1_000_000).contains(&self.slippage_ppm)
            || !(1..=MAX_QTY).contains(&self.lots.step)
            || !self.costs.valid()
            || !(0..=1_000_000).contains(&self.dividend_tax_ppm)
            || self.margin_model != "cash"
        {
            return Err("invalid configuration or unsupported margin model".into());
        }
        Ok(())
    }
}
#[derive(Clone, Default, Debug, Serialize, Deserialize)]
pub struct Position {
    pub total: i64,
    pub sellable: i64,
    pub frozen: i64,
    pub cost: i64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Order {
    pub id: u64,
    pub symbol: usize,
    pub side: Side,
    pub kind: Kind,
    pub qty: i64,
    pub remaining: i64,
    pub price: i64,
    pub time: i64,
    pub reserve: i64,
    pub notional: i64,
    pub fees: Fees,
    pub status: String,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Action {
    pub symbol: usize,
    pub cash_per_share: i64,
    pub split_num: i64,
    pub split_den: i64,
    pub reference_price: Option<i64>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum Input {
    Session {
        time: i64,
        day: i32,
        phase: Phase,
    },
    Order {
        time: i64,
        symbol: usize,
        side: Side,
        kind: Kind,
        qty: i64,
        price: i64,
    },
    Cancel {
        time: i64,
        id: u64,
    },
    Settle {
        time: i64,
        day: i32,
        actions: Vec<Action>,
        interest: i64,
    },
    Corporate {
        time: i64,
        #[serde(default)]
        day: Option<i32>,
        actions: Vec<Action>,
    },
    Transfer {
        time: i64,
        amount: i64,
    },
    Append {
        time: i64,
        instruments: Vec<Instrument>,
    },
}
impl Input {
    fn time(&self) -> i64 {
        match self {
            Self::Session { time, .. }
            | Self::Order { time, .. }
            | Self::Cancel { time, .. }
            | Self::Settle { time, .. }
            | Self::Corporate { time, .. }
            | Self::Transfer { time, .. }
            | Self::Append { time, .. } => *time,
        }
    }
}
#[derive(Clone, Serialize, Deserialize)]
pub struct State {
    pub version: u32,
    pub config: Config,
    pub day: i32,
    pub time: i64,
    pub phase: Phase,
    pub cash: i64,
    pub frozen: i64,
    pub positions: Vec<Position>,
    pub quotes: Vec<Option<[i64; WIDTH]>>,
    pub corporate_done: Vec<bool>,
    pub corporate_dates: Vec<i32>,
    pub actions_through: i32,
    pub event_sequence: u64,
    pub order_offset: u64,
    pub auction_done: Vec<[bool; 2]>,
    pub marks: Vec<i64>,
    pub orders: Vec<Order>,
    pub fees: Fees,
    pub day_fees: Fees,
    #[serde(default, skip_serializing_if = "zero")]
    pub dividend_tax: i64,
    pub flows: i64,
    pub settled_day: i32,
    pub quote_received: Vec<i64>,
}
impl State {
    fn has_negative_volume(&self) -> bool {
        self.quotes.iter().flatten().any(|q| q[7] < 0)
    }
}

mod output;
pub use output::AccountSnapshot;

#[derive(Clone)]
pub struct Engine<C: CostModel = SimpleCosts, L: LotRule = SimpleLots> {
    pub state: State,
    costs: C,
    lots: L,
    active: Vec<Vec<usize>>,
    pending: Vec<Value>,
    wide_events: bool,
    // Incoming quotes are validated, but old snapshots only checked vector lengths.
    restored_negative_volume: bool,
}
impl Engine<SimpleCosts, SimpleLots> {
    pub fn new(config: Config) -> Result<Self, String> {
        config.validate()?;
        let n = config.symbols;
        let costs = config.costs.clone();
        let lots = config.lots.clone();
        let state = State {
            version: 3,
            cash: config.initial_cash,
            flows: config.initial_cash,
            dividend_tax: 0,
            config,
            day: 0,
            time: 0,
            phase: Phase::Closed,
            frozen: 0,
            positions: vec![Position::default(); n],
            quotes: vec![None; n],
            quote_received: vec![0; n],
            corporate_done: vec![false; n],
            corporate_dates: vec![0; n],
            actions_through: 0,
            event_sequence: 0,
            order_offset: 0,
            auction_done: vec![[false; 2]; n],
            marks: vec![0; n],
            orders: vec![],
            fees: Fees::default(),
            day_fees: Fees::default(),
            settled_day: 0,
        };
        Ok(Self::from_parts(state, costs, lots, false))
    }
    pub fn restore(s: &str) -> Result<Self, String> {
        let state: State = serde_json::from_str(s).map_err(|_| "invalid state".to_string())?;
        Self::from_state(state)
    }
    /// Validate a detached state and rebuild active orders with an empty output queue.
    /// The same checks apply to a persisted snapshot and a live preflight copy.
    pub fn from_state(state: State) -> Result<Self, String> {
        let restored_negative_volume = state.has_negative_volume();
        Self::checked(state, restored_negative_volume)
    }

    /// Reuse the live volume guard without rescanning every quote on each trial.
    /// As with the active order index, external state changes require reconstruction.
    pub fn preflight_copy(&self) -> Result<Self, String> {
        Self::checked(self.state.clone(), self.restored_negative_volume)
    }

    fn checked(state: State, restored_negative_volume: bool) -> Result<Self, String> {
        state.config.validate()?;
        if state.version != 3
            || state.positions.len() != state.config.symbols
            || state.quotes.len() != state.config.symbols
            || state.marks.len() != state.config.symbols
            || state.quote_received.len() != state.config.symbols
            || state.auction_done.len() != state.config.symbols
            || state.corporate_done.len() != state.config.symbols
            || state.corporate_dates.len() != state.config.symbols
            // Reject an unrepresentable final ID before checking individual orders.
            || state.order_offset > u64::MAX - state.orders.len() as u64
            || state.orders.iter().enumerate().any(|(i, o)| {
                o.symbol >= state.config.symbols || o.id != state.order_offset + i as u64 + 1
            })
        {
            return Err("invalid state layout".into());
        }
        let costs = state.config.costs.clone();
        let lots = state.config.lots.clone();
        Ok(Self::from_parts(
            state,
            costs,
            lots,
            restored_negative_volume,
        ))
    }
}
impl<C: CostModel, L: LotRule> Engine<C, L> {
    pub fn with_models(state: State, costs: C, lots: L) -> Self {
        let restored_negative_volume = state.has_negative_volume();
        Self::from_parts(state, costs, lots, restored_negative_volume)
    }

    fn from_parts(state: State, costs: C, lots: L, restored_negative_volume: bool) -> Self {
        let mut active = vec![vec![]; state.config.symbols];
        for (i, o) in state.orders.iter().enumerate() {
            if o.remaining > 0 && o.status == "open" {
                active[o.symbol].push(i);
            }
        }
        Self {
            state,
            restored_negative_volume,
            costs,
            lots,
            active,
            pending: vec![],
            wide_events: false,
        }
    }
    pub fn dump(&self) -> String {
        serde_json::to_string(&self.state).expect("integer state")
    }
    /// Return events as Value objects. See account() for the wide-integer convention.
    /// Use drain_json() to retain JSON integers over the full valuation range.
    pub fn drain(&mut self) -> Vec<Value> {
        self.wide_events = false;
        std::mem::take(&mut self.pending)
    }
    /// Marked value and total equity, in exact ledger units.
    pub fn valuation(&self) -> (i128, i128) {
        let market_value: i128 = self
            .state
            .positions
            .iter()
            .zip(&self.state.marks)
            .map(|(p, price)| p.total as i128 * (*price) as i128)
            .sum();
        let equity = self.state.cash as i128 + self.state.frozen as i128 + market_value;
        (market_value, equity)
    }
    /// Return a legacy Value. Amounts outside the supported Number range are
    /// exact decimal strings. Serialize account_snapshot() for JSON integers.
    pub fn account(&self) -> Value {
        self.account_snapshot().into_value()
    }
    fn emit(&mut self, mut event: Value) {
        self.state.event_sequence += 1;
        event["seq"] = json!(self.state.event_sequence);
        event["day"] = json!(self.state.day);
        self.pending.push(event);
    }
    fn changed(&mut self, symbol: Option<usize>) {
        self.emit(json!({"type":"account","time":self.state.time,"cash":self.state.cash,"frozen":self.state.frozen,"symbol":symbol,"position":symbol.map(|s|self.state.positions[s].clone())}));
    }
    fn reject(&mut self, reason: Reject, id: Option<u64>) {
        self.emit(json!({"type":"rejected","time":self.state.time,"reason":reason,"id":id}));
    }
    fn reserve_for(&self, o: &Order, remaining: i64, notional: i64, fees: &Fees) -> i64 {
        if o.side == Side::Sell || remaining == 0 {
            return 0;
        }
        let limit = remaining * o.price;
        limit
            + self
                .costs
                .cumulative(
                    o.symbol,
                    self.state.config.instruments.get(o.symbol),
                    o.side,
                    notional + limit,
                )
                .total()
            - fees.total()
    }
    pub fn apply(&mut self, input: Input) {
        if input.time() < self.state.time {
            self.reject(Reject::Time, None);
            return;
        }
        self.state.time = input.time();
        match input {
            Input::Append { instruments, .. } => {
                // Index only the additions. Existing names are borrowed and scanned once.
                let mut added = std::collections::BTreeSet::new();
                let config = &self.state.config;
                if config.instruments.len() != config.symbols
                    || config.symbols + instruments.len() > 100_000
                    || instruments
                        .iter()
                        .any(|p| !p.valid() || !added.insert(p.name.as_str()))
                    || config
                        .instruments
                        .iter()
                        .any(|p| added.contains(p.name.as_str()))
                {
                    self.reject(Reject::InvalidAction, None);
                    return;
                }
                for instrument in instruments {
                    self.state.config.instruments.push(instrument);
                    self.state.positions.push(Position::default());
                    self.state.quotes.push(None);
                    self.state.quote_received.push(0);
                    self.state.marks.push(0);
                    self.state.corporate_done.push(false);
                    self.state.corporate_dates.push(0);
                    self.state.auction_done.push([false; 2]);
                    self.active.push(vec![]);
                    self.state.config.symbols += 1;
                }
                self.emit(json!({"type":"appended", "time":self.state.time, "symbols":self.state.config.symbols}));
            }
            Input::Session { day, phase, .. } => {
                if day < self.state.day
                    || (day != self.state.day && self.state.day != self.state.settled_day)
                {
                    self.reject(Reject::Session, None);
                    return;
                }
                if day != self.state.day {
                    self.state.order_offset += self.state.orders.len() as u64;
                    self.state.orders.clear();
                    for orders in &mut self.active {
                        orders.clear();
                    }
                    self.state.quotes.fill(None);
                    self.restored_negative_volume = false;
                    self.state.quote_received.fill(0);
                    self.state.auction_done.fill([false; 2]);
                    self.state.corporate_done.fill(false);
                    self.state.day_fees = Fees::default();
                    self.state.day = day;
                }
                if phase != self.state.phase
                    && matches!(self.state.phase, Phase::OpenAuction | Phase::CloseAuction)
                {
                    let kind = if self.state.phase == Phase::OpenAuction {
                        1
                    } else {
                        2
                    };
                    for s in 0..self.state.config.symbols {
                        if let Some(q) = self.state.quotes[s]
                            && q[17] == kind
                            && !self.state.auction_done[s][kind as usize - 1]
                        {
                            self.match_quote(s, &q, q[16], true);
                            self.state.auction_done[s][kind as usize - 1] = true;
                        }
                    }
                }
                self.state.phase = phase;
                self.emit(json!({"type":"session","time":self.state.time,"day":day,"phase":phase}));
            }
            Input::Order {
                symbol,
                side,
                kind,
                qty,
                price,
                ..
            } => self.order(symbol, side, kind, qty, price),
            Input::Cancel { id, .. } => {
                if id <= self.state.order_offset
                    || id > self.state.order_offset + self.state.orders.len() as u64
                    || self.state.orders[(id - self.state.order_offset - 1) as usize].status
                        != "open"
                {
                    self.reject(Reject::UnknownOrder, Some(id));
                    return;
                }
                let i = (id - self.state.order_offset - 1) as usize;
                let s = self.state.orders[i].symbol;
                self.finish(i, "cancelled");
                self.active[s].retain(|&j| j != i);
            }
            Input::Transfer { amount, .. } => {
                let cash = self.state.cash as i128 + amount as i128;
                if !(0..=MAX_CASH as i128).contains(&cash) {
                    self.reject(Reject::Cash, None);
                    return;
                }
                self.state.cash = cash as i64;
                self.state.flows += amount;
                self.changed(None);
            }
            Input::Corporate { actions, day, .. } => {
                let action_day = day.unwrap_or(self.state.day);
                if self.state.phase != Phase::Preopen
                    || self.state.orders.iter().any(|o| o.status == "open")
                    || action_day < self.state.actions_through
                    || action_day > self.state.day
                    || !self.valid_actions(&actions, action_day)
                {
                    self.reject(Reject::InvalidAction, None);
                    return;
                }
                self.actions(&actions, action_day);
                self.state.actions_through = action_day;
            }
            Input::Settle {
                day,
                actions,
                interest,
                ..
            } => {
                if day == self.state.settled_day {
                    self.reject(Reject::AlreadySettled, None);
                    return;
                }
                if day != self.state.day || self.state.phase != Phase::Closed {
                    self.reject(Reject::Session, None);
                    return;
                }
                if !self.valid_actions(&actions, day)
                    || interest.unsigned_abs() > (MAX_CASH / 4) as u64
                    || self.state.cash as i128 + self.state.frozen as i128 + (interest as i128) < 0
                {
                    self.reject(Reject::InvalidAction, None);
                    return;
                }
                for i in 0..self.state.orders.len() {
                    if self.state.orders[i].status == "open" {
                        self.finish(i, "expired");
                        self.active[self.state.orders[i].symbol].clear();
                    }
                }
                self.actions(&actions, day);
                self.state.actions_through = self.state.actions_through.max(day);
                self.state.cash += interest;
                for p in &mut self.state.positions {
                    p.sellable = p.total;
                }
                self.state.settled_day = day;
                self.changed(None);
                let account = self.account();
                self.wide_events |=
                    account["equity"].is_string() || account["market_value"].is_string();
                let mut event = json!({"type":"settled", "time":self.state.time, "day":day});
                event["account"] = account;
                self.emit(event);
            }
        }
    }
    fn valid_actions(&self, actions: &[Action], day: i32) -> bool {
        let mut seen = std::collections::BTreeSet::new();
        actions.iter().all(|a| {
            a.symbol < self.state.config.symbols
                && self.state.corporate_dates[a.symbol] < day
                && seen.insert(a.symbol)
                && (0..=MAX_PRICE).contains(&a.cash_per_share)
                && (1..=1000).contains(&a.split_num)
                && (1..=1000).contains(&a.split_den)
                && a.reference_price
                    .is_none_or(|p| (1..=MAX_PRICE).contains(&p))
                && self.state.positions[a.symbol].total as i128 * a.split_num as i128
                    / a.split_den as i128
                    <= MAX_QTY as i128
        })
    }
    fn actions(&mut self, actions: &[Action], day: i32) {
        for a in actions {
            self.state.corporate_done[a.symbol] = day == self.state.day;
            self.state.corporate_dates[a.symbol] = day;
            let p = &mut self.state.positions[a.symbol];
            let old = p.total;
            let gross = old
                .checked_mul(a.cash_per_share)
                .expect("accounting overflow");
            let (dividend, tax) = fixed_dividend_net(gross, self.state.config.dividend_tax_ppm);
            self.state.dividend_tax = self
                .state
                .dividend_tax
                .checked_add(tax)
                .expect("accounting overflow");
            self.state.cash = self
                .state
                .cash
                .checked_add(dividend)
                .expect("accounting overflow");
            p.total = old * a.split_num / a.split_den;
            p.sellable = p.sellable * a.split_num / a.split_den;
            p.cost = (p.cost - dividend).max(0);
            self.state.marks[a.symbol] = a.reference_price.unwrap_or(
                (self.state.marks[a.symbol] - a.cash_per_share).max(0) * a.split_den / a.split_num,
            );
            if let Some(q) = &mut self.state.quotes[a.symbol] {
                q[2] = self.state.marks[a.symbol];
            }
            let after = p.total;
            let mut event = json!({"type":"corporate","time":self.state.time,"ex_day":day,"symbol":a.symbol,"dividend":dividend,"before":old,"after":after});
            if self.state.config.dividend_tax_ppm != 0 {
                event["dividend_tax"] = json!(tax);
            }
            self.emit(event);
            self.changed(Some(a.symbol));
        }
    }
    fn order(&mut self, symbol: usize, side: Side, kind: Kind, qty: i64, price: i64) {
        let reason = if !matches!(
            self.state.phase,
            Phase::Continuous | Phase::OpenAuction | Phase::CloseAuction
        ) || self.state.day == self.state.settled_day
        {
            Some(Reject::Session)
        } else if symbol >= self.state.config.symbols {
            Some(Reject::UnknownSymbol)
        } else if let Some(q) = self.state.quotes[symbol] {
            let p = &self.state.positions[symbol];
            if q[15] != 0 {
                Some(Reject::Suspended)
            } else if !self.lots.valid(
                symbol,
                self.state.config.instruments.get(symbol),
                qty,
                side,
                p.sellable,
            ) {
                Some(Reject::Quantity)
            } else if price <= 0 || price > MAX_PRICE || price % self.tick(symbol) != 0 {
                Some(Reject::Tick)
            } else if self.state.config.enforce_bands
                && ((q[13] > 0 && price > q[13]) || (q[14] > 0 && price < q[14]))
            {
                Some(Reject::PriceBand)
            } else if side == Side::Sell && qty > p.sellable {
                Some(Reject::Sellable)
            } else {
                None
            }
        } else {
            Some(Reject::NoQuote)
        };
        if let Some(r) = reason {
            self.reject(r, None);
            return;
        }
        let id = self.state.order_offset + self.state.orders.len() as u64 + 1;
        let mut o = Order {
            id,
            symbol,
            side,
            kind,
            qty,
            remaining: qty,
            price,
            time: self.state.time,
            reserve: 0,
            notional: 0,
            fees: Fees::default(),
            status: "open".into(),
        };
        o.reserve = self.reserve_for(&o, o.remaining, o.notional, &o.fees);
        if o.reserve > self.state.cash {
            self.reject(Reject::Cash, None);
            return;
        }
        self.state.cash -= o.reserve;
        self.state.frozen += o.reserve;
        if side == Side::Sell {
            self.state.positions[symbol].sellable -= qty;
            self.state.positions[symbol].frozen += qty;
        }
        self.active[symbol].push(self.state.orders.len());
        self.state.orders.push(o);
        self.emit(json!({"type":"accepted","time":self.state.time,"id":id}));
        self.changed(Some(symbol));
    }
    // The caller updates the active index, once per batch when matching or expiring.
    fn finish(&mut self, i: usize, status: &str) {
        let o = &mut self.state.orders[i];
        self.state.cash += o.reserve;
        self.state.frozen -= o.reserve;
        o.reserve = 0;
        o.status = status.into();
        let s = o.symbol;
        if o.side == Side::Sell {
            self.state.positions[s].sellable += o.remaining;
            self.state.positions[s].frozen -= o.remaining;
        }
        let (id, remaining) = (o.id, o.remaining);
        self.emit(json!({"type":"ended","time":self.state.time,"id":id,"status":status,"remaining":remaining}));
        self.changed(Some(s));
    }
    pub fn validate_quotes(rows: &[i64], symbols: usize) -> Result<(), String> {
        if !rows.len().is_multiple_of(WIDTH) {
            return Err("quotes must have 18 columns".into());
        }
        for q in rows.chunks_exact(WIDTH) {
            if q[0] < 0
                || q[0] as usize >= symbols
                || q[1] < 0
                || q[2] <= 0
                || q[2] > MAX_PRICE
                || q[3..7].iter().any(|&v| !(0..=MAX_PRICE).contains(&v))
                || q[7] < 0
                || q[7] > 1_000_000_000_000
                || q[8] < 0
                || q[9..15]
                    .iter()
                    .any(|&v| !(-1..=1_000_000_000_000).contains(&v))
                || q[9] > MAX_PRICE
                || q[11] > MAX_PRICE
                || q[13] > MAX_PRICE
                || q[14] > MAX_PRICE
                || !(0..=1).contains(&q[15])
                || !(0..=1_000_000_000_000).contains(&q[16])
                || !(0..=2).contains(&q[17])
            {
                return Err("invalid quote".into());
            }
        }
        Ok(())
    }
    fn tick(&self, symbol: usize) -> i64 {
        self.state
            .config
            .instruments
            .get(symbol)
            .map_or(self.state.config.tick, |p| p.tick)
    }
    pub fn feed(&mut self, rows: &[i64]) -> Result<(), String> {
        self.feed_at(rows, None)
    }
    /// Receipt time orders inputs; exchange timestamps only describe quote freshness.
    pub fn feed_at(&mut self, rows: &[i64], received_at: Option<i64>) -> Result<(), String> {
        self.validate_feed(rows, received_at)?;
        self.apply_quotes(rows, received_at);
        Ok(())
    }

    fn validate_feed(&self, rows: &[i64], received_at: Option<i64>) -> Result<(), String> {
        Self::validate_quotes(rows, self.state.config.symbols)?;
        if received_at.is_some_and(|t| t < self.state.time) {
            return Err("receipt time precedes engine time".into());
        }
        Ok(())
    }

    fn apply_quotes(&mut self, rows: &[i64], received_at: Option<i64>) {
        for row in rows.chunks_exact(WIDTH) {
            let q: [i64; WIDTH] = row.try_into().expect("validated width");
            let s = q[0] as usize;
            // Synthetic clocks (< year 2000) have no civil date. Production feeds do.
            if q[1] >= 946_684_800_000
                && civil_day(q[1], self.state.config.utc_offset_seconds) != self.state.day
            {
                continue;
            }
            let old = self.state.quotes[s];
            if old.is_some_and(|v| {
                q[1] < v[1]
                    || (q[1] == v[1]
                        && !(q[17] > 0
                            && v[17] == 0
                            && q[2..16] == v[2..16]
                            && !self.state.auction_done[s][q[17] as usize - 1]
                            && matches!(
                                self.state.phase,
                                Phase::OpenAuction | Phase::CloseAuction
                            )))
                    || (q[7] < v[7] && self.state.phase != Phase::Closed)
            }) {
                continue;
            }
            let delta = old.map_or(0, |v| q[7] - v[7]);
            self.state.time = received_at.unwrap_or(self.state.time);
            self.state.quotes[s] = Some(q);
            self.state.marks[s] = q[2];
            if self.state.phase == Phase::Continuous && q[17] == 0 {
                self.match_quote(s, &q, delta, false);
            }
            self.state.quote_received[s] = self.state.time;
        }
        if let Some(t) = received_at {
            self.state.time = t;
        }
    }
    fn match_quote(&mut self, s: usize, q: &[i64; WIDTH], volume: i64, auction: bool) {
        if q[15] != 0 || self.active[s].is_empty() {
            return;
        }
        let mut capacity =
            ((volume as i128 * self.state.config.participation_ppm as i128) / 1_000_000) as i64;
        let mut ask = q[10].max(0);
        let mut bid = q[12].max(0);
        let mut ended = false;
        let mut prices = [None, None];
        for cursor in 0..self.active[s].len() {
            if capacity <= 0 {
                break;
            }
            let i = self.active[s][cursor];
            let o = &self.state.orders[i];
            let buy = o.side == Side::Buy;
            if q[1] <= o.time || (!auction && self.state.quote_received[s] < o.time) {
                continue;
            }
            let book = if buy { q[9] } else { q[11] };
            let auction_price = if auction && q[17] == 1 { q[3] } else { q[2] };
            if (buy && q[13] > 0 && auction_price >= q[13] && (book <= 0 || ask == 0))
                || (!buy && q[14] > 0 && auction_price <= q[14] && (book <= 0 || bid == 0))
            {
                continue;
            }
            if !auction && book == 0 {
                continue;
            }
            // The quote and per-symbol execution rules stay fixed for this batch.
            let price = *prices[buy as usize].get_or_insert_with(|| {
                let base = if auction {
                    auction_price
                } else if book > 0 {
                    book
                } else {
                    q[2]
                };
                let tick = self.tick(s);
                let slip = self.state.config.slippage_ticks * tick
                    + rate_ceil(base, self.state.config.slippage_ppm);
                if buy {
                    (base + slip + tick - 1) / tick * tick
                } else {
                    (base - slip) / tick * tick
                }
            });
            if price <= 0
                || (buy && price > o.price)
                || (!buy && price < o.price)
                || (self.state.config.enforce_bands
                    && ((q[13] > 0 && price > q[13]) || (q[14] > 0 && price < q[14])))
            {
                continue;
            }
            let depth = if auction || book < 0 {
                i64::MAX
            } else if buy {
                ask
            } else {
                bid
            };
            let qty = o.remaining.min(capacity).min(depth);
            if qty <= 0 {
                continue;
            }
            let value = price * qty;
            let notional = o.notional + value;
            let cumulative =
                self.costs
                    .cumulative(s, self.state.config.instruments.get(s), o.side, notional);
            let fees = cumulative.difference(&o.fees);
            if !buy && self.state.cash as i128 + value as i128 - (fees.total() as i128) < 0 {
                self.reject(Reject::Cash, Some(o.id));
                self.finish(i, "unaffordable_fees");
                ended = true;
                continue;
            }
            let (id, side) = (o.id, o.side);
            let remaining = o.remaining - qty;
            let reserve = self.reserve_for(o, remaining, notional, &cumulative);
            if buy {
                self.state.frozen += reserve - o.reserve;
                self.state.cash += o.reserve - reserve - value - fees.total();
                let p = &mut self.state.positions[s];
                p.total += qty;
                p.cost += value + fees.total();
                if !self
                    .state
                    .config
                    .instruments
                    .get(s)
                    .map_or(self.state.config.t_plus_one, |p| p.t_plus_one)
                {
                    p.sellable += qty;
                }
            } else {
                self.state.cash += value - fees.total();
                let p = &mut self.state.positions[s];
                p.cost = if p.total == qty {
                    0
                } else {
                    (p.cost as i128 * (p.total - qty) as i128 / p.total as i128) as i64
                };
                p.total -= qty;
                p.frozen -= qty;
            }
            self.state.fees.add(&fees);
            self.state.day_fees.add(&fees);
            let next = &mut self.state.orders[i];
            next.remaining = remaining;
            next.notional = notional;
            next.fees = cumulative;
            next.reserve = reserve;
            capacity -= qty;
            if !auction && book > 0 {
                if buy {
                    ask -= qty;
                } else {
                    bid -= qty;
                }
            }
            self.emit(json!({"type":"fill","time":self.state.time,"quote_time":q[1],"id":id,"symbol":s,"side":side,"qty":qty,"price":price,"fees":fees,"auction":auction,"fallback":!auction && book<0}));
            self.changed(Some(s));
            if remaining == 0 {
                self.finish(i, "filled");
                ended = true;
            }
        }
        if ended {
            // Keep FIFO order, including skipped orders ahead of the first fill.
            self.active[s].retain(|&i| self.state.orders[i].status == "open");
        }
    }
}

// Gregorian civil date from epoch days; no wall clock or timezone database IO.
fn civil_day(ms: i64, offset: i64) -> i32 {
    let z = (ms / 1000 + offset).div_euclid(86_400) + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = mp + if mp < 10 { 3 } else { -9 };
    ((y + i64::from(m <= 2)) * 10_000 + m * 100 + d) as i32
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn directional_fees_and_capped_minimum_use_profile_terms() {
        let model: SimpleCosts = serde_json::from_value(json!({
            "commission_ppm":250,"minimum":50000,"sell_tax_ppm":500,
            "buy_tax_ppm":20,"fee_rate_buy_ppm":10,"fee_rate_sell_ppm":10,
            "commission_max_ppm":50
        }))
        .unwrap();
        assert_eq!(
            model.cumulative(0, None, Side::Buy, 9_999_999),
            Fees {
                commission: 500,
                tax: 200,
                other: 100
            }
        );
        assert_eq!(
            model.cumulative(0, None, Side::Sell, 9_999_999),
            Fees {
                commission: 500,
                tax: 5000,
                other: 100
            }
        );
    }

    #[test]
    fn fees_and_lots_are_replaceable() {
        let cost = SimpleCosts {
            commission_ppm: 250,
            minimum: 50_000,
            sell_tax_ppm: 500,
            ..Default::default()
        };
        assert_eq!(
            cost.cumulative(0, None, Side::Buy, 1_000_000).total(),
            50_000
        );
        assert_eq!(
            cost.cumulative(0, None, Side::Sell, 1_000_000).total(),
            50_500
        );
        let lot = SimpleLots {
            step: 100,
            minimum: 100,
        };
        assert!(lot.valid(0, None, 100, Side::Buy, 0));
        assert!(!lot.valid(0, None, 99, Side::Buy, 0));
        assert!(lot.valid(0, None, 99, Side::Sell, 99));
    }
}

#[cfg(test)]
mod regression_tests {
    use super::*;
    fn broker() -> Engine {
        Engine::new(
            serde_json::from_value(json!({
                "symbols":1,"initial_cash":10000000000_i64,"tick":100,
                "participation_ppm":100000,"t_plus_one":true,"enforce_bands":true,
                "slippage_ticks":0,"slippage_ppm":0,"margin_model":"cash",
                "costs":{"commission_ppm":250,"minimum":50000,"sell_tax_ppm":500},
                "lots":{"step":100,"minimum":100}
            }))
            .unwrap(),
        )
        .unwrap()
    }
    fn quote(time: i64, volume: i64) -> [i64; WIDTH] {
        [
            0, time, 100000, 100000, 100000, 100000, 100000, volume, 0, 100000, 1000, 100000, 1000,
            110000, 90000, 0, 0, 0,
        ]
    }
    #[test]
    fn preflight_checks_the_same_layout_as_restoring_a_snapshot() {
        let state = broker().state;
        for invalid in [
            State {
                version: 0,
                ..state.clone()
            },
            State {
                marks: vec![],
                ..state.clone()
            },
            State {
                quotes: vec![],
                ..state.clone()
            },
            State {
                quote_received: vec![],
                ..state.clone()
            },
            State {
                config: Config {
                    tick: 0,
                    ..state.config.clone()
                },
                ..state.clone()
            },
        ] {
            let json = serde_json::to_string(&invalid).unwrap();
            let from_json = Engine::restore(&json).err().unwrap();
            let mut live = broker();
            live.state = invalid.clone();
            assert_eq!(live.preflight_copy().err().unwrap(), from_json);
            assert_eq!(Engine::from_state(invalid).err().unwrap(), from_json);
        }
    }
    #[test]
    fn civil_dates_and_injected_offset() {
        assert_eq!(civil_day(1794447000000, 28800), 20261112);
        assert_eq!(civil_day(0, 0), 19700101);
    }
    #[test]
    fn baseline_precedes_order_capacity() {
        let mut b = broker();
        b.apply(Input::Session {
            time: 0,
            day: 1,
            phase: Phase::Continuous,
        });
        b.feed(&quote(1, 0)).unwrap();
        b.apply(Input::Order {
            time: 2,
            symbol: 0,
            side: Side::Buy,
            kind: Kind::Limit,
            qty: 1000,
            price: 110000,
        });
        b.feed(&quote(3, 10000)).unwrap();
        assert_eq!(b.state.positions[0].total, 0);
        b.feed(&quote(4, 11000)).unwrap();
        assert_eq!(b.state.positions[0].total, 100);
        assert_eq!(b.state.positions[0].sellable, 0);
        let frozen = b.state.frozen;
        assert!(frozen > 0);
        b.apply(Input::Cancel { time: 5, id: 1 });
        assert_eq!(b.state.frozen, 0);
        assert_eq!(b.state.cash, 10000000000 - 10000000 - 50000);
    }
    #[test]
    fn compaction_preserves_blocked_and_partially_filled_orders() {
        let mut b = broker();
        b.apply(Input::Session {
            time: 0,
            day: 1,
            phase: Phase::Continuous,
        });
        b.feed(&quote(1, 0)).unwrap();
        for price in [90000, 100000, 100000, 90000, 100000, 100000] {
            b.apply(Input::Order {
                time: 2,
                symbol: 0,
                side: Side::Buy,
                kind: Kind::Limit,
                qty: 100,
                price,
            });
        }
        b.feed(&quote(3, 0)).unwrap();
        assert_eq!(b.active[0], [0, 1, 2, 3, 4, 5]);
        b.feed(&quote(4, 2500)).unwrap();
        assert_eq!(b.active[0], [0, 3, 4, 5]);
        assert_eq!(b.state.orders[4].remaining, 50);
        b.apply(Input::Cancel { time: 5, id: 4 });
        assert_eq!(b.active[0], [0, 4, 5]);
        let mut q = quote(6, 4250);
        q[9] = 90000;
        b.feed(&q).unwrap();
        let fills: Vec<_> = b
            .drain()
            .into_iter()
            .filter(|e| e["type"] == "fill")
            .map(|e| (e["id"].as_u64().unwrap(), e["qty"].as_i64().unwrap()))
            .collect();
        assert_eq!(
            fills,
            [(2, 100), (3, 100), (5, 50), (1, 100), (5, 50), (6, 25)]
        );
        assert_eq!(b.active[0], [5]);
        assert_eq!(b.state.orders[5].remaining, 75);
        b.apply(Input::Session {
            time: 7,
            day: 1,
            phase: Phase::Closed,
        });
        b.apply(Input::Settle {
            time: 8,
            day: 1,
            actions: Vec::new(),
            interest: 0,
        });
        assert!(b.active[0].is_empty());
        assert_eq!(b.state.orders[5].status, "expired");
        assert_eq!(b.state.frozen, 0);
    }

    #[test]
    fn fee_rejections_release_shares_without_using_capacity() {
        let mut b = broker();
        b.apply(Input::Session {
            time: 0,
            day: 1,
            phase: Phase::Continuous,
        });
        b.state.cash = 0;
        b.state.positions[0].total = 300;
        b.state.positions[0].sellable = 300;
        let mut q = quote(1, 0);
        q[14] = 100;
        b.feed(&q).unwrap();
        for price in [100, 200, 100] {
            b.apply(Input::Order {
                time: 2,
                symbol: 0,
                side: Side::Sell,
                kind: Kind::Limit,
                qty: 100,
                price,
            });
        }
        q[1] = 3;
        b.feed(&q).unwrap();
        q[1] = 4;
        q[7] = 1000;
        q[11] = 100;
        b.feed(&q).unwrap();
        assert_eq!(b.state.orders[0].status, "unaffordable_fees");
        assert_eq!(b.state.orders[2].status, "unaffordable_fees");
        assert_eq!(b.active[0], [1]);
        assert_eq!(b.state.positions[0].sellable, 200);
        assert_eq!(b.state.positions[0].frozen, 100);
        b.feed(&quote(5, 2000)).unwrap();
        assert!(b.active[0].is_empty());
        assert_eq!(b.state.orders[1].status, "filled");
        assert_eq!(b.state.positions[0].total, 200);
        assert_eq!(b.state.positions[0].frozen, 0);
    }

    #[test]
    fn locked_open_auction_never_fills() {
        let mut b = broker();
        b.apply(Input::Session {
            time: 0,
            day: 1,
            phase: Phase::OpenAuction,
        });
        b.feed(&quote(1, 0)).unwrap();
        b.apply(Input::Order {
            time: 2,
            symbol: 0,
            side: Side::Buy,
            kind: Kind::Limit,
            qty: 1000,
            price: 110000,
        });
        let mut q = quote(3, 10000);
        q[3] = 110000;
        q[9] = 0;
        q[10] = 0;
        q[16] = 10000;
        q[17] = 1;
        b.feed(&q).unwrap();
        b.apply(Input::Session {
            time: 4,
            day: 1,
            phase: Phase::Continuous,
        });
        assert_eq!(b.state.positions[0].total, 0);
    }
    #[test]
    fn rollback_restores_sale_and_transfer_balances() {
        let mut b = broker();
        b.apply(Input::Session {
            time: 0,
            day: 1,
            phase: Phase::Continuous,
        });
        b.feed_at(&quote(1, 0), Some(1)).unwrap();
        b.state.positions[0].total = 100;
        b.state.positions[0].sellable = 100;
        b.state.event_sequence = u64::MAX;
        for input in [
            Input::Order {
                time: 2,
                symbol: 0,
                side: Side::Sell,
                kind: Kind::Limit,
                qty: 100,
                price: 100000,
            },
            Input::Transfer {
                time: 2,
                amount: 100,
            },
        ] {
            let before = b.dump();
            assert!(b.apply_atomic(input).is_err());
            assert_eq!(b.dump(), before);
            assert!(b.active[0].is_empty());
        }
    }

    #[test]
    fn failed_commands_keep_queued_output_and_fifo_on_the_original_engine() {
        let mut b = broker();
        b.apply(Input::Session {
            time: 0,
            day: 1,
            phase: Phase::Continuous,
        });
        b.feed_at(&quote(1, 0), Some(1)).unwrap();
        let order = Input::Order {
            time: 2,
            symbol: 0,
            side: Side::Buy,
            kind: Kind::Limit,
            qty: 100,
            price: 110000,
        };
        for _ in 0..3 {
            b.apply(order.clone());
        }
        let mut reference = b.clone();
        let sequence = b.state.event_sequence;
        for input in [order, Input::Cancel { time: 3, id: 2 }] {
            // Trap at the second emit, after modifying the active index.
            b.state.event_sequence = u64::MAX - 1;
            let before = b.dump();
            let unchanged = b.state.quotes.as_ptr();
            assert!(b.apply_atomic(input).is_err());
            assert_eq!(b.dump(), before);
            assert_eq!(b.state.quotes.as_ptr(), unchanged);
            assert_eq!(b.active, reference.active);
            assert_eq!(b.pending, reference.pending);
            b.state.event_sequence = sequence;
        }
        // Resume without reloading a snapshot. Only the first two can fill.
        for engine in [&mut b, &mut reference] {
            engine.feed_at(&quote(4, 0), Some(4)).unwrap();
            engine.feed_at(&quote(5, 2000), Some(5)).unwrap();
        }
        assert_eq!(b.state.positions[0].total, 200);
        assert_eq!(b.active[0], vec![2]);
        assert_eq!(b.dump(), reference.dump());
        assert_eq!(b.drain(), reference.drain());
    }

    #[test]
    fn malformed_batch_is_atomic() {
        let mut b = broker();
        let before = b.dump();
        let mut q = quote(3, 1);
        q[0] = 1;
        assert!(b.feed(&q).is_err());
        assert_eq!(b.dump(), before);
    }
    #[test]
    #[should_panic(expected = "overflow")]
    fn accounting_overflow_traps_in_release_too() {
        std::hint::black_box(Fees {
            commission: i64::MAX,
            tax: 1,
            other: 0,
        })
        .total();
    }
}
