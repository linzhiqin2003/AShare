//! One pass over aligned, contiguous directional price limits.
use numpy::{PyReadonlyArray1, PyReadwriteArray1};
use pyo3::{exceptions::PyValueError, prelude::*};

type Prices<'py> = PyReadonlyArray1<'py, f64>;
type Mask<'py> = PyReadwriteArray1<'py, u8>;

// Exponent all ones and quiet bit clear identifies infinity or a signaling
// NaN. Ordinary quiet NaNs (missing prices) fail the ordered comparisons.
fn exceptional(value: f64) -> bool {
    const EXPONENT: u64 = f64::INFINITY.to_bits();
    const QUIET: u64 = 1 << 51;
    value.to_bits() & (EXPONENT | QUIET) == EXPONENT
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
    if upper.len() != n
        || lower.len() != n
        || suspended.len() != n
        || buy.len() != n
        || sell.len() != n
        || span.is_some_and(|(h, l)| h.len() != n || l.len() != n)
    {
        return Err(PyValueError::new_err("permission length mismatch"));
    }

    // Check for exceptional values once per block. On replay the caller
    // discards these private masks before evaluating the original expressions.
    for start in (0..n).step_by(16_384) {
        let end = (start + 16_384).min(n);
        let mut replay = false;
        for i in start..end {
            let p = price[i];
            let up = upper[i];
            let down = lower[i];
            replay |= exceptional(p) | exceptional(up) | exceptional(down);
            let valid = (p > 0.) & (suspended[i] == 0);
            let max_price = up - tolerance;
            let min_price = down + tolerance;
            let mut at_up = p >= max_price;
            let mut at_down = p <= min_price;
            if let Some((h, l)) = span {
                let high = h[i];
                let low = l[i];
                let spread = (high - low).abs();
                replay |= exceptional(high) | exceptional(low) | spread.is_infinite();
                let locked = spread <= tolerance;
                at_up |= locked & (high >= max_price);
                at_down |= locked & (low <= min_price);
            }
            buy[i] = u8::from(valid & !at_up);
            sell[i] = u8::from(valid & !at_down);
        }
        if replay {
            return Ok(false);
        }
    }
    Ok(true)
}
