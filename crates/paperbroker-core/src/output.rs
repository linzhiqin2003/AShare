//! Ordered integer output. The restart image has its own independent field order.
use serde::ser::{Serialize, SerializeMap, Serializer};
use serde_json::{Number, Value};

use super::{CostModel, Engine, Fees, LotRule, Phase, Position};

// The old Value maps used lexicographic keys. Keep that order on the wire.
#[derive(serde::Serialize)]
struct PositionFields {
    cost: i64,
    frozen: i64,
    sellable: i64,
    total: i64,
}

impl From<&Position> for PositionFields {
    fn from(p: &Position) -> Self {
        Self {
            cost: p.cost,
            frozen: p.frozen,
            sellable: p.sellable,
            total: p.total,
        }
    }
}

#[derive(serde::Serialize)]
struct FeeFields {
    commission: i64,
    other: i64,
    tax: i64,
}

impl From<&Fees> for FeeFields {
    fn from(f: &Fees) -> Self {
        Self {
            commission: f.commission,
            other: f.other,
            tax: f.tax,
        }
    }
}

/// A point-in-time account, including values wider than u64.
#[derive(serde::Serialize)]
pub struct AccountSnapshot<'a> {
    cash: i64,
    day: i32,
    day_fees: FeeFields,
    #[serde(skip_serializing_if = "Option::is_none")]
    dividend_tax: Option<i64>,
    equity: i128,
    fees: FeeFields,
    flows: i64,
    frozen: i64,
    market_value: i128,
    phase: Phase,
    #[serde(serialize_with = "ordered_positions")]
    positions: &'a [Position],
}

fn ordered_positions<S: Serializer>(
    positions: &[Position],
    serializer: S,
) -> Result<S::Ok, S::Error> {
    serializer.collect_seq(positions.iter().map(PositionFields::from))
}

impl AccountSnapshot<'_> {
    /// Exact marked value and equity, in ledger units.
    pub fn valuation(&self) -> (i128, i128) {
        (self.market_value, self.equity)
    }

    // Value's default Number supports only i64 and u64. Its string fallback is
    // confined to the compatibility API. Direct JSON serialization uses i128.
    pub(super) fn into_value(mut self) -> Value {
        fn take_wide(amount: &mut i128) -> Option<String> {
            if *amount >= i64::MIN as i128 && *amount <= u64::MAX as i128 {
                return None;
            }
            if Number::from_i128(*amount).is_some() {
                return None; // The caller enabled serde_json arbitrary_precision.
            }
            Some(std::mem::take(amount).to_string())
        }
        let equity = take_wide(&mut self.equity);
        let marked = take_wide(&mut self.market_value);
        let mut account = serde_json::to_value(self).expect("integer account");
        if let Some(s) = equity {
            account["equity"] = Value::String(s);
        }
        if let Some(s) = marked {
            account["market_value"] = Value::String(s);
        }
        account
    }
}

impl<C: CostModel, L: LotRule> Engine<C, L> {
    /// Keep the numeric fields typed until the output boundary.
    pub fn account_snapshot(&self) -> AccountSnapshot<'_> {
        let s = &self.state;
        let (market_value, equity) = self.valuation();
        AccountSnapshot {
            cash: s.cash,
            day: s.day,
            day_fees: (&s.day_fees).into(),
            dividend_tax: (s.config.dividend_tax_ppm != 0).then_some(s.dividend_tax),
            equity,
            fees: (&s.fees).into(),
            flows: s.flows,
            frozen: s.frozen,
            market_value,
            phase: s.phase,
            positions: &s.positions,
        }
    }

    /// Return events with exact integer amounts and consume the same queue as drain().
    pub fn drain_json(&mut self) -> String {
        let wide = self.events.wide;
        let events = self.drain();
        if wide {
            serde_json::to_string(&WideEvents(&events)).expect("integer events")
        } else {
            serde_json::to_string(&events).expect("integer events")
        }
    }
}

struct WideEvents<'a>(&'a [Value]);

impl Serialize for WideEvents<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(self.0.iter().map(WideRecord))
    }
}

// Only a settlement record can contain an account. In the rare mixed batch,
// restore the two wide fields as JSON integers, without touching any strings
// in other positions, order statuses, or user-controlled fields.
struct WideRecord<'a>(&'a Value);

impl Serialize for WideRecord<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let Some(fields) = self.0.as_object() else {
            return self.0.serialize(serializer);
        };
        let mut map = serializer.serialize_map(Some(fields.len()))?;
        for (key, value) in fields {
            match (key.as_str(), value) {
                ("account", _) => map.serialize_entry(key, &WideRecord(value))?,
                ("equity" | "market_value", Value::String(text)) => {
                    let amount = text.parse::<i128>().map_err(serde::ser::Error::custom)?;
                    map.serialize_entry(key, &amount)?;
                }
                _ => map.serialize_entry(key, value)?,
            }
        }
        map.end()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Input, Kind, Side, WIDTH};
    use serde_json::json;

    fn engine() -> Engine {
        Engine::new(
            serde_json::from_value(json!({
                "symbols":1, "initial_cash":10000000000_i64, "tick":100,
                "participation_ppm":100000,"t_plus_one":true,"enforce_bands":true,
                "slippage_ticks":0,"slippage_ppm":0,"margin_model":"cash",
                "costs":{"commission_ppm":250,"minimum":50000,"sell_tax_ppm":500},
                "lots":{"step":100,"minimum":100}
            }))
            .unwrap(),
        )
        .unwrap()
    }

    #[test]
    fn both_output_interfaces_agree_and_consume_once() {
        let mut b = engine();
        b.apply(Input::Session {
            time: 0,
            day: 1,
            phase: Phase::Continuous,
        });
        let mut row: [i64; WIDTH] = [
            0, 1, 100000, 100000, 100000, 100000, 100000, 0, 0, 100000, 1000, 100000, 1000, 110000,
            90000, 0, 0, 0,
        ];
        b.feed(&row).unwrap();
        for symbol in [1, 0] {
            b.apply(Input::Order {
                time: 2,
                symbol,
                side: Side::Buy,
                kind: Kind::Limit,
                qty: 100,
                price: 110000,
            });
        }
        row[1] = 2;
        b.feed(&row).unwrap();
        row[1] = 3;
        row[7] = 1000;
        b.feed(&row).unwrap();
        b.apply(Input::Session {
            time: 4,
            day: 1,
            phase: Phase::Closed,
        });
        b.apply(Input::Settle {
            time: 5,
            day: 1,
            actions: Vec::new(),
            interest: 0,
        });
        let state = b.dump();
        let mut other = b.clone();
        let raw = b.drain_json();
        let records = other.drain();
        assert_eq!(raw, serde_json::to_string(&records).unwrap());
        assert!(records.iter().any(|e| e["type"] == "fill"));
        assert_eq!(records.last().unwrap()["account"], b.account());
        assert_eq!(b.drain_json(), "[]");
        assert!(other.drain().is_empty());
        assert_eq!(b.dump(), state);
    }

    #[test]
    fn wide_integers_remain_exact_in_queries_and_queued_settlement() {
        let mut b = engine();
        b.apply(Input::Session {
            time: 0,
            day: 1,
            phase: Phase::Closed,
        });
        b.state.positions[0].total = 19_000_000_000;
        b.state.marks[0] = 1_000_000_000;
        b.apply(Input::Settle {
            time: 1,
            day: 1,
            actions: Vec::new(),
            interest: 0,
        });
        let expected = (
            19_000_000_000_000_000_000_i128,
            19_000_000_010_000_000_000_i128,
        );
        let snapshot = b.account_snapshot();
        assert_eq!(snapshot.valuation(), expected);
        let mut other = b.clone();
        let wire = serde_json::to_string(&snapshot).unwrap();
        assert!(wire.contains(&format!("\"market_value\":{}", expected.0)));
        assert!(wire.contains(&format!("\"equity\":{}", expected.1)));
        assert!(other.drain_json().contains(&wire));
        let legacy = b.account();
        if Number::from_i128(expected.0).is_none() {
            assert_eq!(legacy["market_value"], expected.0.to_string());
            assert_eq!(legacy["equity"], expected.1.to_string());
        }
        assert_eq!(
            legacy["equity"].to_string().trim_matches('"'),
            expected.1.to_string()
        );
        assert_eq!(b.drain().last().unwrap()["account"], legacy);
        assert!(!b.events.wide);
        assert!(!other.events.wide);
        assert_eq!(other.drain_json(), "[]");
    }
}
