use portopt_core::rolling_bias;

// Keep the former ring algorithm as an independent bitwise reference.
fn reference(r: &[f64], p: &[f64], n: usize, window: usize) -> Vec<f64> {
    let t = r.len() / n;
    let mut result = vec![f64::NAN; (t - window + 1) * n];
    for j in 0..n {
        let mut sum = 0.;
        let mut square = 0.;
        let mut count = 0;
        let mut ring = vec![f64::NAN; window];
        for i in 0..t {
            let old = ring[i % window];
            if old.is_finite() {
                sum -= old;
                square -= old * old;
                count -= 1;
            }
            let at = i * n + j;
            let value = if p[at] > 0. { r[at] / p[at] } else { f64::NAN };
            ring[i % window] = value;
            if value.is_finite() {
                sum += value;
                square += value * value;
                count += 1;
            }
            if i + 1 >= window && count == window {
                result[(i + 1 - window) * n + j] = ((square - sum * sum / window as f64)
                    / (window - 1) as f64)
                    .max(0.)
                    .sqrt();
            }
        }
    }
    result
}

#[test]
fn tiled_and_narrow_outputs_keep_eviction_order_and_missing_values() {
    for (t, n, window) in [
        (127, 513, 2),
        (128, 511, 53),
        (128, 512, 2),
        (131, 513, 131),
        (377, 919, 252),
        (384, 1301, 19),
        (129, 2048, 129),
        (129, 2049, 3),
        (133, 4097, 128),
    ] {
        let mut r = Vec::new();
        let mut p = Vec::new();
        for i in 0..t * n {
            r.push(match i % 2341 {
                0 => -0.0,
                1 => f64::from_bits(0x7ff8_1234_0000_0001),
                2 => f64::MAX,
                _ => ((i * 43 % 367) as f64 - 183.0) / 8192.,
            });
            p.push(match i % 1777 {
                0 => f64::NAN,
                1 => -0.,
                2 => -1.,
                3 => f64::from_bits(1),
                _ => 0.01 + (i % 59) as f64 * 0.001,
            });
        }
        let expected = reference(&r, &p, n, window);
        for threads in [1, 4] {
            let got = rolling_bias(&r, &p, t, n, window, threads).unwrap();
            assert_eq!(got.len(), expected.len());
            for (i, (value, original)) in got.iter().zip(&expected).enumerate() {
                assert_eq!(
                    value.to_bits(),
                    original.to_bits(),
                    "{t}x{n}, w={window}, offset {i}"
                );
            }
        }
    }
}
