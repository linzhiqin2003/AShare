use panelbt_core::weights::{Engine, Market, RowTarget};

fn dot(x: &[f64], y: &[f64]) -> f64 {
    if x.len() == 1 {
        return x[0] * y[0];
    }
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|v| v.to_bits()).collect()
}

fn check_hold(engine: &mut Engine, book: usize, market: &Market<'_>, start: usize) {
    let (cols, weights) = engine.live_entries(book);
    let original = (cols.to_vec(), bits(weights));
    let compact: Vec<_> = cols.iter().map(|&j| weights[j]).collect();
    let check = |x: &[f64], y: &[f64]| {
        assert!(!compact.is_empty());
        assert_eq!(bits(x), bits(&compact));
        let returns: Vec<_> = original
            .0
            .iter()
            .map(|&j| {
                let r = market.returns[start + j];
                if r.is_nan() {
                    0.0
                } else {
                    r.clamp(-f64::MAX, f64::MAX)
                }
            })
            .collect();
        assert_eq!(bits(y), bits(&returns));
        dot(x, y)
    };
    let actual = engine.step_opt(book, RowTarget::Hold, market, start, &check, false);
    let (cols, weights) = engine.live_entries(book);
    assert_eq!(cols, original.0);
    assert_eq!(bits(weights), original.1);
    // The dense snapshot path still executes the full turnover reduction.
    let reference = engine.step(book, RowTarget::Hold, market, start, &dot);
    assert_eq!(actual.0.to_bits(), reference.0.to_bits());
    assert_eq!(actual.1.to_bits(), reference.1.to_bits());
}

#[test]
fn hold_keeps_frozen_exits_and_compact_dot_order_across_books() {
    let mut engine = Engine::new(2, 5);
    let returns = [0.0; 5]
        .into_iter()
        .chain([-0.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.75])
        .collect::<Vec<_>>();
    let market = Market {
        rows: 2,
        cols: 5,
        returns: &returns,
        buy: &[],
        sell: &[],
    };
    check_hold(&mut engine, 0, &market, 5);
    engine.step(0, RowTarget::Indexed(&[0], &[0.4]), &market, 0, &dot);
    check_hold(&mut engine, 0, &market, 5);
    engine.step(
        1,
        RowTarget::Dense(&[0., 0.25, 0.25, -0.25, -0.25]),
        &market,
        0,
        &dot,
    );
    let frozen = Market {
        sell: &[false, true, true, true, true],
        rows: 1,
        ..market
    };
    engine.step_opt(
        0,
        RowTarget::Indexed(&[1, 4], &[0.5, -0.5]),
        &frozen,
        0,
        &dot,
        false,
    );
    assert_eq!(engine.live_entries(0).0, &[0, 1, 4]);
    for book in [0, 1, 0, 1] {
        check_hold(&mut engine, book, &market, 5);
    }
    engine.step(0, RowTarget::Indexed(&[], &[]), &market, 0, &dot);
    assert!(!engine.active(0));
    check_hold(&mut engine, 0, &market, 5);
    check_hold(&mut engine, 1, &market, 0);
}

#[test]
fn exceptional_hold_preserves_nonfinite_turnover() {
    let mut engine = Engine::new(1, 2);
    let market = Market {
        rows: 1,
        cols: 2,
        returns: &[0.1, 0.2],
        buy: &[true; 2],
        sell: &[true; 2],
    };
    // An overflowing long budget scales by inf / inf.
    engine.step(0, RowTarget::Dense(&[f64::MAX; 2]), &market, 0, &dot);
    assert!(engine.live_entries(0).1[0].is_nan());
    check_hold(&mut engine, 0, &market, 0);
}
