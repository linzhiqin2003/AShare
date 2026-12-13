//! Standalone check of the pre-existing Rust Value API. Build against each
//! release library with rustc as described in docs/perf_log.d/P-086-values.md.
use paperbroker_core::{Engine, Input, Kind, Phase, Side};
use std::{hint::black_box, time::Instant};

fn main() {
    for n in [4, 5500] {
        let mut b = Engine::new(
            serde_json::from_value(serde_json::json!({
                "symbols":n,"initial_cash":10000000000_i64,"tick":100,
                "participation_ppm":100000,"t_plus_one":true,"enforce_bands":true,
                "slippage_ticks":0,"slippage_ppm":0,"margin_model":"cash",
                "costs":{"commission_ppm":250,"minimum":50000,"sell_tax_ppm":500},
                "lots":{"step":100,"minimum":100}
            }))
            .unwrap(),
        )
        .unwrap();
        b.apply(Input::Session {
            time: 0,
            day: 1,
            phase: Phase::Continuous,
        });
        b.feed(&[
            0, 1, 100000, 100000, 100000, 100000, 100000, 0, 0, 100000, 1000, 100000, 1000, 110000,
            90000, 0, 0, 0,
        ])
        .unwrap();
        b.drain();
        for field in ["value", "emit"] {
            let mut runs = vec![];
            let count = if field == "emit" || n == 4 {
                5000u64
            } else {
                10
            };
            for k in 0..6 {
                let start = Instant::now();
                for i in 0..count {
                    if field == "value" {
                        black_box(black_box(&b).account());
                    } else {
                        b.apply(Input::Order {
                            time: 2,
                            symbol: 0,
                            side: Side::Buy,
                            kind: Kind::Limit,
                            qty: 100,
                            price: 110000,
                        });
                        b.apply(Input::Cancel {
                            time: 2,
                            id: k * count + i + 1,
                        });
                        black_box(b.drain());
                    }
                }
                if k > 0 {
                    runs.push(start.elapsed().as_nanos() / u128::from(count));
                }
            }
            runs.sort();
            print!("{field}:{n}={} ", runs[2]);
        }
        assert_eq!(b.state.orders.len(), 30000);
        assert_eq!(b.state.frozen, 0);
        assert_eq!(b.state.cash, 10000000000);
        assert!(
            b.state
                .orders
                .iter()
                .all(|order| order.status == "cancelled")
        );
    }
    println!()
}
