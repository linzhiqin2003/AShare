//! Roll back accounting traps before returning control to the Python caller.

use std::panic::{AssertUnwindSafe, catch_unwind};

use super::{Engine, Input, Order, Position};

/// Only for the built-in stateless models. An order can append one order, a
/// cancellation can edit one existing order, and either can touch one position.
/// None of these commands can remove old events, change the day or trade.
struct CommandUndo {
    time: i64,
    cash: i64,
    frozen: i64,
    flows: i64,
    sequence: u64,
    pending: usize,
    orders: usize,
    cancelled: Option<(usize, Order)>,
    position: Option<(usize, Position)>,
}

impl CommandUndo {
    fn capture(engine: &Engine, input: &Input) -> Option<Self> {
        let state = &engine.state;
        let mut cancelled = None;
        let symbol = match *input {
            Input::Transfer { .. } => None,
            Input::Order { symbol, .. } => Some(symbol),
            Input::Cancel { id, .. } => {
                // Rejects, including unknown IDs, still advance the clock and emit.
                cancelled = id
                    .checked_sub(state.order_offset)
                    .and_then(|n| n.checked_sub(1))
                    .and_then(|n| usize::try_from(n).ok())
                    .and_then(|i| state.orders.get(i).map(|o| (i, o.clone())));
                cancelled.as_ref().map(|(_, o)| o.symbol)
            }
            Input::Append { .. }
            | Input::Session { .. }
            | Input::Settle { .. }
            | Input::Corporate { .. } => return None,
        };
        Some(Self {
            time: state.time,
            cash: state.cash,
            frozen: state.frozen,
            flows: state.flows,
            sequence: state.event_sequence,
            pending: engine.events.pending.len(),
            orders: state.orders.len(),
            cancelled,
            position: symbol.and_then(|s| state.positions.get(s).map(|p| (s, p.clone()))),
        })
    }

    fn restore(self, engine: &mut Engine) {
        let state = &mut engine.state;
        state.time = self.time;
        state.cash = self.cash;
        state.frozen = self.frozen;
        state.flows = self.flows;
        state.event_sequence = self.sequence;
        engine.events.pending.truncate(self.pending);
        state.orders.truncate(self.orders);
        if let Some((i, order)) = self.cancelled {
            state.orders[i] = order;
        }
        if let Some((s, position)) = self.position {
            state.positions[s] = position;
            // Rebuild only on failure, in the same FIFO order as with_models.
            let active = &mut engine.active[s];
            active.clear();
            for (i, o) in state.orders.iter().enumerate() {
                if o.symbol == s && o.remaining > 0 && o.status == "open" {
                    active.push(i);
                }
            }
        }
    }
}

impl Engine {
    /// Apply one input with the same rollback semantics for global and local commands.
    /// A regular rejection is a successful application with a rejected event.
    pub fn apply_atomic(&mut self, input: Input) -> Result<(), &'static str> {
        let local = CommandUndo::capture(self, &input);
        let full = local.is_none().then(|| self.clone());
        if catch_unwind(AssertUnwindSafe(|| self.apply(input))).is_err() {
            if let Some(undo) = local {
                undo.restore(self);
            } else if let Some(before) = full {
                *self = before;
            }
            return Err("accounting overflow; input not applied");
        }
        Ok(())
    }
}
