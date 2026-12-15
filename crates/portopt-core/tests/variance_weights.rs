use portopt_core::ew_variance;

#[test]
fn wide_no_lag_variance_matches_the_scalar_path_bit_for_bit() {
    for (t, n) in [(128usize, 512usize), (133, 529), (300, 1103)] {
        let x: Vec<_> = (0..t * n)
            .map(|i| {
                let j = i % n;
                match j % 59 {
                    0 => f64::from_bits(0x7ff8_0000_0000_0001),
                    1 if i >= n => f64::NAN,
                    2 => -0.,
                    3 => f64::from_bits(1),
                    4 => f64::MAX,
                    5 => {
                        if (i / n).is_multiple_of(2) {
                            -1.0e140
                        } else {
                            1.0e140
                        }
                    }
                    6 => 1.0 + (i % 9) as f64 * f64::EPSILON,
                    _ if (i * 13).is_multiple_of(97) => f64::NAN,
                    _ => ((i * 131 % 571) as f64 - 285.) / 10997.,
                }
            })
            .collect();
        for half_life in [f64::MIN_POSITIVE, 0.5, 84., 252., f64::INFINITY] {
            // A narrow partition uses the unchanged column implementation.
            let mut reference = Vec::with_capacity(n);
            for first in (0..n).step_by(211) {
                let width = (n - first).min(211);
                let part: Vec<_> = x
                    .chunks_exact(n)
                    .flat_map(|row| row[first..first + width].iter().copied())
                    .collect();
                reference.extend(ew_variance(&part, t, width, half_life, 0, 1).unwrap());
            }
            for threads in [1, 4] {
                let actual = ew_variance(&x, t, n, half_life, 0, threads).unwrap();
                assert_eq!(actual.len(), n);
                for (j, (a, b)) in actual.iter().zip(&reference).enumerate() {
                    assert_eq!(a.to_bits(), b.to_bits(), "{t}x{n}, h={half_life}, col={j}");
                }
            }
        }
    }
}
