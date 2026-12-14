//! Transaction boundary for quote batches on the built-in account model.
use std::panic::{AssertUnwindSafe, catch_unwind};

use super::{Engine, Fees, Order, Phase, Position, WIDTH};

#[derive(Debug)]
pub enum FeedError {
    Invalid(String),
    Overflow,
}

struct MarketRow {
    symbol: usize,
    quote: Option<[i64; WIDTH]>,
    received: i64,
    mark: i64,
}

struct Orders {
    symbol: usize,
    position: Position,
    open: Vec<(usize, Order)>,
}

struct FeedUndo {
    time: i64,
    cash: i64,
    frozen: i64,
    fees: Fees,
    day_fees: Fees,
    sequence: u64,
    pending: usize,
    market: Vec<MarketRow>,
    trades: Vec<Orders>,
}

impl FeedUndo {
    // Called only after validation. The same symbol may occur many times in one batch.
    fn capture(engine: &Engine, rows: &[i64]) -> Option<Self> {
        let state = &engine.state;
        // A corrupt prior volume can overflow the delta before matching, even
        // for halted or unrelated rows. Normal feeds never introduce negatives.
        if !engine.restored_negative_volume {
            let may_match = state.phase == Phase::Continuous
                && state.orders.iter().any(|o| o.status == "open")
                && rows
                    .chunks_exact(WIDTH)
                    .any(|q| q[15] == 0 && q[17] == 0 && !engine.active[q[0] as usize].is_empty());
            if !may_match {
                return None;
            }
        }
        let n = state.config.symbols;
        let mut seen = vec![false; n];
        let mut market = Vec::with_capacity((rows.len() / WIDTH).min(n));
        let mut trades = Vec::new();
        for row in rows.chunks_exact(WIDTH) {
            let symbol = row[0] as usize;
            if std::mem::replace(&mut seen[symbol], true) {
                continue;
            }
            // A later symbol can overflow even if this one only updates a mark.
            market.push(MarketRow {
                symbol,
                quote: state.quotes[symbol],
                received: state.quote_received[symbol],
                mark: state.marks[symbol],
            });
            let queue = &engine.active[symbol];
            if !queue.is_empty() {
                trades.push(Orders {
                    symbol,
                    position: state.positions[symbol].clone(),
                    open: queue
                        .iter()
                        .map(|&i| (i, state.orders[i].clone()))
                        .collect(),
                });
            }
        }
        Some(Self {
            time: state.time,
            cash: state.cash,
            frozen: state.frozen,
            fees: state.fees.clone(),
            day_fees: state.day_fees.clone(),
            sequence: state.event_sequence,
            pending: engine.pending.len(),
            market,
            trades,
        })
    }

    fn restore(self, engine: &mut Engine) {
        let state = &mut engine.state;
        state.time = self.time;
        state.cash = self.cash;
        state.frozen = self.frozen;
        state.fees = self.fees;
        state.day_fees = self.day_fees;
        state.event_sequence = self.sequence;
        engine.pending.truncate(self.pending);
        for row in self.market {
            state.quotes[row.symbol] = row.quote;
            state.quote_received[row.symbol] = row.received;
            state.marks[row.symbol] = row.mark;
        }
        for Orders {
            symbol,
            position,
            open,
        } in self.trades
        {
            state.positions[symbol] = position;
            let queue = &mut engine.active[symbol];
            queue.clear();
            for (i, order) in open {
                state.orders[i] = order;
                queue.push(i);
            }
        }
    }
}

impl Engine {
    /// Validate the entire batch and roll back matching arithmetic failures.
    pub fn feed_atomic(&mut self, rows: &[i64], received_at: Option<i64>) -> Result<(), FeedError> {
        self.validate_feed(rows, received_at)
            .map_err(FeedError::Invalid)?;
        let before = FeedUndo::capture(self, rows);
        if catch_unwind(AssertUnwindSafe(|| self.apply_quotes(rows, received_at))).is_err() {
            if let Some(before) = before {
                before.restore(self);
            }
            return Err(FeedError::Overflow);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Input, Kind, Side};
    use serde_json::json;

    fn quote(symbol: i64) -> [i64; WIDTH] {
        [
            symbol, 1, 100000, 100000, 100000, 100000, 100000, 0, 0, 100000, 1000, 100000, 1000,
            110000, 90000, 0, 0, 0,
        ]
    }

    fn engine() -> Engine {
        Engine::new(
            serde_json::from_value(json!({
                "symbols":5500, "initial_cash":10000000000_i64, "tick":100,
                "participation_ppm":100000, "t_plus_one":true,"enforce_bands":true,
                "slippage_ticks":0,"slippage_ppm":0,"margin_model":"cash",
                "costs":{"commission_ppm":250,"minimum":50000,"sell_tax_ppm":500},
                "lots":{"step":100,"minimum":100}
            }))
            .unwrap(),
        )
        .unwrap()
    }

    #[test]
    fn rollover_clears_old_volume_risk_but_keeps_event_days() {
        let mut state = engine().state;
        let mut old = quote(42);
        old[7] = i64::MIN;
        state.quotes[42] = Some(old);
        let mut restored = Engine::from_state(state).unwrap();
        assert!(FeedUndo::capture(&restored, &quote(42)).is_some());
        let trial = restored.preflight_copy().unwrap();
        assert!(FeedUndo::capture(&trial, &quote(42)).is_some());
        restored.apply(Input::Transfer { time: 0, amount: 1 });
        restored.apply(Input::Session {
            time: 1,
            day: 1,
            phase: Phase::Continuous,
        });
        assert!(restored.state.quotes[42].is_none());
        assert!(FeedUndo::capture(&restored, &quote(42)).is_none());
        let events = restored.drain();
        assert_eq!(events.first().unwrap()["day"], 0);
        assert_eq!(events.last().unwrap()["day"], 1);
    }

    #[test]
    fn snapshot_scales_with_distinct_symbols_and_open_orders() {
        let mut engine = engine();
        engine.apply(Input::Session {
            time: 0,
            day: 1,
            phase: Phase::Continuous,
        });
        engine
            .feed(&[quote(0), quote(42), quote(5499)].concat())
            .unwrap();
        assert!(FeedUndo::capture(&engine, &quote(0)).is_none());
        for symbol in [0, 42, 0, 0] {
            engine.apply(Input::Order {
                time: 2,
                symbol,
                side: Side::Buy,
                kind: Kind::Limit,
                qty: 100,
                price: 110000,
            });
        }
        engine.apply(Input::Cancel { time: 3, id: 3 });
        assert!(FeedUndo::capture(&engine, &quote(5499)).is_none());
        let mut halted = quote(0);
        halted[15] = 1;
        assert!(FeedUndo::capture(&engine, &halted).is_none());
        let rows = [quote(5499), halted, quote(0), quote(0), quote(5499)].concat();
        let before = FeedUndo::capture(&engine, &rows).unwrap();
        assert_eq!(before.market.len(), 2);
        assert_eq!(before.trades.len(), 1);
        let orders = &before.trades[0];
        assert_eq!(orders.symbol, 0);
        assert_eq!(
            orders.open.iter().map(|(_, o)| o.id).collect::<Vec<_>>(),
            [1, 4]
        );
        assert_eq!(before.pending, engine.pending.len());
    }
}
