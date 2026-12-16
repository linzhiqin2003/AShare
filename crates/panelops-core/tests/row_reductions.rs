use panelops_core::numpy_exact::{RowOps, sum};

fn assert_bits(row: &[f64], expected: &[f64]) {
    assert_eq!(row.len(), expected.len());
    for (col, (&x, &y)) in row.iter().zip(expected).enumerate() {
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "width={}, column={col}",
            row.len()
        );
    }
}

// Keep the original passes separate. The reduction itself is unchanged and
// has its own tests for the exact NumPy tree.
fn reference(row: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let valid = row.iter().filter(|x| !x.is_nan()).count();
    let padded: Vec<_> = row
        .iter()
        .map(|&x| if x.is_nan() { 0.0 } else { x })
        .collect();
    let mean = if valid == 0 {
        f64::NAN
    } else {
        sum(&padded) / valid as f64
    };
    let mut centered = row.to_vec();
    for x in &mut centered {
        if !x.is_nan() {
            *x -= mean;
        }
    }
    let mut weights = centered.clone();
    let valid = weights.iter().filter(|x| !x.is_nan()).count();
    let absolute: Vec<_> = weights
        .iter()
        .map(|x| if x.is_nan() { 0.0 } else { x.abs() })
        .collect();
    let norm = sum(&absolute);
    if valid >= 2 && norm > 0.0 {
        for x in &mut weights {
            *x /= norm;
        }
    } else {
        weights.fill(f64::NAN);
    }
    (centered, weights)
}

#[test]
fn row_width_and_missing_positions_survive_scratch_reuse() {
    let mut ops = RowOps::default();
    let gap = f64::from_bits(0xfff8_0000_0000_0042);
    let values = [
        1e16,
        gap,
        -1e16,
        1.0,
        -0.0,
        0.0,
        1e-200,
        -3.0,
        1.0,
        4.0,
        f64::NAN,
    ];
    for n in [0, 1, 2, 7, 8, 9, 127, 128, 129, 5929, 3, 259, 0, 15] {
        let mixed: Vec<_> = values.iter().copied().cycle().take(n).collect();
        for mut row in [mixed, vec![gap; n], vec![-0.0; n], vec![7.0; n]] {
            let (centered, weights) = reference(&row);
            let mut copy = row.clone();
            ops.demean(&mut copy);
            assert_bits(&copy, &centered);
            ops.normalize(&mut row);
            assert_bits(&row, &weights);
        }
    }
}

#[test]
fn normalize_counts_values_after_centering() {
    // With +inf as the mean only one non-NaN column remains. Counting
    // inputs instead would divide -inf by +inf and retain a different NaN.
    for mut row in [
        vec![f64::INFINITY, 1.0],
        vec![f64::NEG_INFINITY, 2.0, f64::NAN],
        vec![f64::MAX, f64::MAX, 0.0, -0.0],
    ] {
        let (_, expected) = reference(&row);
        RowOps::default().normalize(&mut row);
        assert_bits(&row, &expected);
    }
}
