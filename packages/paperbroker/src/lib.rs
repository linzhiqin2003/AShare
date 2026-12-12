//! Borrow contiguous NumPy inputs without copying; keep the GIL during borrowing.
#![forbid(unsafe_code)]
use numpy::{PyReadonlyArray2, PyUntypedArrayMethods};
use paperbroker_core::{Config, CostModel, Engine, Input, Side, SimpleCosts, SimpleLots, WIDTH};
use pyo3::{
    exceptions::{PyOverflowError, PyValueError},
    prelude::*,
};

#[pyclass]
struct BrokerCore {
    engine: Engine,
}
#[pymethods]
impl BrokerCore {
    #[new]
    fn new(config: &str) -> PyResult<Self> {
        let config: Config = serde_json::from_str(config)
            .map_err(|_| PyValueError::new_err("invalid config JSON"))?;
        Ok(Self {
            engine: Engine::new(config).map_err(PyValueError::new_err)?,
        })
    }
    fn apply(&mut self, event: &str) -> PyResult<()> {
        let input: Input =
            serde_json::from_str(event).map_err(|_| PyValueError::new_err("invalid event JSON"))?;
        let before = self.engine.clone();
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.engine.apply(input))) {
            Ok(()) => Ok(()),
            Err(_) => {
                self.engine = before;
                Err(PyOverflowError::new_err(
                    "accounting overflow; input not applied",
                ))
            }
        }
    }
    #[pyo3(signature = (quotes, received_at=None))]
    fn feed(
        &mut self,
        quotes: PyReadonlyArray2<'_, i64>,
        received_at: Option<i64>,
    ) -> PyResult<()> {
        if quotes.shape()[1] != WIDTH {
            return Err(PyValueError::new_err("quotes must have 18 columns"));
        }
        let rows = quotes.as_slice()?;
        // No accounting is performed without open orders; avoid cloning a whole
        // market universe on the common observation-only path.
        let before = self
            .engine
            .state
            .orders
            .iter()
            .any(|o| o.status == "open")
            .then(|| self.engine.clone());
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.engine.feed_at(rows, received_at)
        })) {
            Ok(result) => result.map_err(PyValueError::new_err),
            Err(_) => {
                if let Some(before) = before {
                    self.engine = before;
                }
                Err(PyOverflowError::new_err(
                    "accounting overflow; input not applied",
                ))
            }
        }
    }
    #[staticmethod]
    fn validate_quotes(quotes: PyReadonlyArray2<'_, i64>, symbols: usize) -> PyResult<()> {
        if quotes.shape()[1] != WIDTH {
            return Err(PyValueError::new_err("quotes must have 18 columns"));
        }
        Engine::<SimpleCosts, SimpleLots>::validate_quotes(quotes.as_slice()?, symbols)
            .map_err(PyValueError::new_err)
    }
    fn buy_fees(&self, symbol: usize, notional: i64) -> PyResult<i64> {
        let config = &self.engine.state.config;
        if symbol >= config.symbols || notional < 0 {
            return Err(PyValueError::new_err("invalid fee request"));
        }
        let fees =
            config
                .costs
                .cumulative(symbol, config.instruments.get(symbol), Side::Buy, notional);
        fees.commission
            .checked_add(fees.tax)
            .and_then(|v| v.checked_add(fees.other))
            .ok_or_else(|| PyOverflowError::new_err("fee overflow"))
    }
    fn dump(&self) -> String {
        self.engine.dump()
    }
    fn account(&self) -> String {
        self.engine.account().to_string()
    }
    fn session_state(&self) -> String {
        let s = &self.engine.state;
        serde_json::json!({
            "day":s.day,
            "time":s.time,
            "phase":s.phase,
            "settled_day":s.settled_day,
        })
        .to_string()
    }
    fn quote_snapshot<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyList>> {
        // Copy the rows directly to Python lists while the engine is borrowed.
        pyo3::types::PyList::new(
            py,
            self.engine
                .state
                .quotes
                .iter()
                .map(|row| row.as_ref().map(|q| q.as_slice())),
        )
    }
    fn events(&mut self) -> String {
        serde_json::to_string(&self.engine.drain()).expect("integer events")
    }
    #[staticmethod]
    fn restore(state: &str) -> PyResult<Self> {
        Ok(Self {
            engine: Engine::restore(state).map_err(PyValueError::new_err)?,
        })
    }
}
#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<BrokerCore>()?;
    Ok(())
}
