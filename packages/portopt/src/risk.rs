use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use portopt_core::risk::SpecificVariance;
use pyo3::{exceptions::PyValueError, prelude::*};

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn specific_variance<'py>(
    py: Python<'py>,
    base: PyReadonlyArray1<'py, f64>,
    corr0: PyReadonlyArray1<'py, f64>,
    corrnw: PyReadonlyArray1<'py, f64>,
    count: PyReadonlyArray1<'py, i64>,
    b: PyReadonlyArray2<'py, f64>,
    cap: PyReadonlyArray1<'py, f64>,
    estimation: PyReadonlyArray1<'py, bool>,
    floor: f64,
    cold: f64,
    days: usize,
    shrinkage: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let input = SpecificVariance {
        base: base.as_slice()?,
        corr0: corr0.as_slice()?,
        corrnw: corrnw.as_slice()?,
        count: count.as_slice()?,
        b: b.as_slice()?,
        cap: cap.as_slice()?,
        estimation: estimation.as_slice()?,
        k: b.shape()[1],
        floor,
        cold,
        days,
        shrinkage,
    };
    Ok(py
        .detach(|| input.compute())
        .map_err(PyValueError::new_err)?
        .into_pyarray(py))
}

#[pyfunction]
fn factor_covariance<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f64>,
    vol_h: f64,
    corr_h: f64,
    vol_lags: usize,
    corr_lags: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let (t, k) = (x.shape()[0], x.shape()[1]);
    let data = x.as_slice()?;
    Ok(py
        .detach(|| {
            portopt_core::risk::factor_covariance(data, t, k, vol_h, corr_h, vol_lags, corr_lags)
        })
        .map_err(PyValueError::new_err)?
        .into_pyarray(py))
}
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<SpecificMomentsEngine>()?;
    m.add_function(wrap_pyfunction!(exposures_batch, m)?)?;
    m.add_function(wrap_pyfunction!(rolling_descriptors_batch, m)?)?;
    m.add_function(wrap_pyfunction!(specific_variance, m)?)?;
    m.add_function(wrap_pyfunction!(factor_covariance, m)?)?;
    Ok(())
}

#[pyclass]
struct SpecificMomentsEngine(portopt_core::moments::SpecificMomentsEngine);

#[pymethods]
impl SpecificMomentsEngine {
    #[new]
    fn new() -> Self {
        Self(Default::default())
    }
    fn clear(&mut self) {
        self.0 = Default::default();
    }
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(window,day,shift,fast,slow,lags,floor,short_weights=None))]
    fn variances<'py>(
        &mut self,
        py: Python<'py>,
        window: PyReadonlyArray2<'py, f64>,
        day: usize,
        shift: PyReadonlyArray1<'py, f64>,
        fast: f64,
        slow: f64,
        lags: usize,
        floor: f64,
        short_weights: Option<[PyReadonlyArray1<'py, f64>; 2]>,
    ) -> PyResult<(Bound<'py, PyArray1<f64>>, usize)> {
        if window.shape()[1] != shift.len() {
            return Err(PyValueError::new_err("Shift and window dimensions differ"));
        }
        let short_weights = match &short_weights {
            Some([f, s]) => Some((f.as_slice()?, s.as_slice()?)),
            None => None,
        };
        let input = portopt_core::moments::MomentWindow {
            short_weights,
            window: window.as_slice()?,
            day,
            shift: shift.as_slice()?,
            fast,
            slow,
            lags,
            floor,
        };
        let (v, count) = py
            .detach(|| self.0.compute(input))
            .map_err(PyValueError::new_err)?;
        Ok((v.into_pyarray(py), count))
    }
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn rolling_descriptors_batch<'py>(
    py: Python<'py>,
    mut state: Vec<numpy::PyReadwriteArrayDyn<'py, f64>>,
    mut counts: Vec<numpy::PyReadwriteArrayDyn<'py, i64>>,
    mut market: numpy::PyReadwriteArray1<'py, f64>,
    mut valid: numpy::PyReadwriteArray1<'py, bool>,
    returns: PyReadonlyArray2<'py, f64>,
    cap: PyReadonlyArray2<'py, f64>,
    listed: PyReadonlyArray2<'py, bool>,
    suspended: PyReadonlyArray2<'py, bool>,
    turnover: PyReadonlyArray2<'py, f64>,
    ages: PyReadonlyArray2<'py, i32>,
    logs: [PyReadonlyArray2<'py, f64>; 3],
    dates: [usize; 4],
    windows: [usize; 3],
    decay: [f64; 3],
    expired: [f64; 3],
    min_days: i64,
    min_age: i32,
    single_precision: [bool; 3],
    threads: usize,
) -> PyResult<()> {
    let [offset, first, end, output_first] = dates;
    let [beta_window, momentum_skip, momentum_window] = windows;
    let [a, b, c] = &logs;
    let p = portopt_core::rolling::RollingInput {
        n: returns.shape()[1],
        offset,
        first,
        end,
        output_first,
        returns: returns.as_slice()?,
        cap: cap.as_slice()?,
        listed: listed.as_slice()?,
        suspended: suspended.as_slice()?,
        turnover: turnover.as_slice()?,
        ages: ages.as_slice()?,
        logs: [a.as_slice()?, b.as_slice()?, c.as_slice()?],
        beta_window,
        momentum_skip,
        momentum_window,
        decay,
        expired,
        min_days,
        min_age,
        single_precision,
    };
    let state = state
        .iter_mut()
        .map(|s| s.as_slice_mut())
        .collect::<Result<Vec<_>, _>>()?;
    let counts = counts
        .iter_mut()
        .map(|s| s.as_slice_mut())
        .collect::<Result<Vec<_>, _>>()?;
    let market = market.as_slice_mut()?;
    let valid = valid.as_slice_mut()?;
    py.detach(|| portopt_core::rolling::batch(p, state, counts, market, valid, threads))
        .map_err(PyValueError::new_err)
}

type ExposureArrays<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<bool>>,
    Bound<'py, PyArray1<f64>>,
);
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn exposures_batch<'py>(
    py: Python<'py>,
    cap: PyReadonlyArray2<'py, f64>,
    listed: PyReadonlyArray2<'py, bool>,
    suspended: PyReadonlyArray2<'py, bool>,
    ages: PyReadonlyArray2<'py, i32>,
    industries: PyReadonlyArray2<'py, i64>,
    codes: Vec<i64>,
    pb: PyReadonlyArray2<'py, f64>,
    pe: PyReadonlyArray2<'py, f64>,
    raw: numpy::PyReadonlyArray3<'py, f64>,
    counts: numpy::PyReadonlyArray3<'py, i64>,
    external: numpy::PyReadonlyArray3<'py, f64>,
    min_age: i32,
    min_days: i64,
    limit: f64,
    threads: usize,
) -> PyResult<ExposureArrays<'py>> {
    let input = portopt_core::exposures::ExposureBatch {
        n: cap.shape()[1],
        t: cap.shape()[0],
        raw_cap: cap.as_slice()?,
        listed: listed.as_slice()?,
        suspended: suspended.as_slice()?,
        ages: ages.as_slice()?,
        industries: industries.as_slice()?,
        codes: &codes,
        pb: pb.as_slice()?,
        pe: pe.as_slice()?,
        descriptors: raw.as_slice()?,
        counts: counts.as_slice()?,
        external: external.as_slice()?,
        extra: external.shape()[2],
        min_age,
        min_days,
        limit,
    };
    let (b, est, cap) = py
        .detach(|| input.compute(threads))
        .map_err(PyValueError::new_err)?;
    Ok((
        b.into_pyarray(py),
        est.into_pyarray(py),
        cap.into_pyarray(py),
    ))
}
