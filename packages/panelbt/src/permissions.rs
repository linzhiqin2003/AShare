//! One pass over aligned, contiguous directional price limits.
use numpy::{PyReadonlyArray1, PyReadwriteArray1};
use pyo3::{exceptions::PyValueError, prelude::*};

type Prices<'py> = PyReadonlyArray1<'py, f64>;
type Mask<'py> = PyReadwriteArray1<'py, u8>;

fn signaling(value: f64) -> bool {
    value.is_nan() & (value.to_bits() & (1 << 51) == 0)
}

/// Keep the GIL throughout the borrow. The Python caller supplies two fresh
/// arrays and discards both when NumPy's floating-point handling is needed.
#[pyfunction]
pub fn fill_permissions(
    price: Prices<'_>,
    upper: Prices<'_>,
    lower: Prices<'_>,
    suspended: PyReadonlyArray1<'_, u8>,
    mut masks: (Mask<'_>, Mask<'_>),
    tolerance: f64,
    span: Option<(Prices<'_>, Prices<'_>)>,
) -> PyResult<bool> {
    let price = price.as_slice()?;
    let upper = upper.as_slice()?;
    let lower = lower.as_slice()?;
    // A NumPy bool can have any nonzero underlying byte. Read as bytes so
    // even a noncanonical true value is handled without forming a Rust bool.
    let suspended = suspended.as_slice()?;
    let buy = masks.0.as_slice_mut()?;
    let sell = masks.1.as_slice_mut()?;
    let span = match &span {
        Some((h, l)) => Some((h.as_slice()?, l.as_slice()?)),
        None => None,
    };
    let n = price.len();
    if [
        upper.len(),
        lower.len(),
        suspended.len(),
        buy.len(),
        sell.len(),
    ]
    .into_iter()
    .any(|len| len != n)
        || span.is_some_and(|(h, l)| h.len() != n || l.len() != n)
    {
        return Err(PyValueError::new_err("permission length mismatch"));
    }

    let mut replay = false;
    for i in 0..n {
        let p = price[i];
        let up = upper[i];
        let down = lower[i];
        replay |= signaling(p) | signaling(up) | signaling(down);
        let valid = p.is_finite() & (p > 0.) & (suspended[i] == 0);
        let max_price = up - tolerance;
        let min_price = down + tolerance;
        let mut at_up = p >= max_price;
        let mut at_down = p <= min_price;
        if let Some((h, l)) = span {
            let high = h[i];
            let low = l[i];
            let spread = (high - low).abs();
            replay |= signaling(high)
                | signaling(low)
                | high.is_infinite()
                | low.is_infinite()
                | spread.is_infinite();
            let locked = high.is_finite() & low.is_finite() & (spread <= tolerance);
            at_up |= locked & (high >= max_price);
            at_down |= locked & (low <= min_price);
        }
        buy[i] = u8::from(valid & !(up.is_finite() & at_up));
        sell[i] = u8::from(valid & !(down.is_finite() & at_down));
    }
    Ok(!replay)
}
