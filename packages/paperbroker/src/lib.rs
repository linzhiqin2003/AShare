//! Borrow contiguous NumPy inputs without copying; keep the GIL during borrowing.
#![forbid(unsafe_code)]
use numpy::{PyReadonlyArray2, PyUntypedArrayMethods};
use paperbroker_core::{Config, CostModel, Engine, Input, Side, SimpleCosts, SimpleLots, WIDTH};
use pyo3::{
    exceptions::{PyOverflowError, PyValueError},
    prelude::*,
};

/// Owned planning data. No references into engine state survive cancellation.
#[pyclass(frozen, get_all, module = "paperbroker._core")]
struct TargetRow {
    symbol: usize,
    last: i64,
    total: i64,
    halted: bool,
    ask: i64,
    bid: i64,
    upper: i64,
    lower: i64,
    tick: i64,
    step: i64,
    minimum: i64,
}

type TargetState = (i128, Vec<TargetRow>, Vec<(usize, u64, i128)>);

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
    fn _config_json(&self) -> String {
        serde_json::to_string(&self.engine.state.config).expect("integer config")
    }
    fn _symbol_names(&self) -> Vec<&str> {
        self.engine
            .state
            .config
            .instruments
            .iter()
            .map(|p| p.name.as_str())
            .collect()
    }
    fn _clock(&self) -> i64 {
        self.engine.state.time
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
    /// Capture the quoted symbols and outstanding signed quantities in ledger order.
    fn _target_state(&self) -> PyResult<TargetState> {
        let state = &self.engine.state;
        let (_, equity) = self.engine.valuation();
        let mut rows = Vec::new();
        for (symbol, quote) in state.quotes.iter().enumerate() {
            let Some(q) = quote else { continue };
            let profile = state
                .config
                .instruments
                .get(symbol)
                .ok_or_else(|| PyValueError::new_err("missing instrument profile"))?;
            rows.push(TargetRow {
                symbol,
                last: q[2],
                total: state.positions[symbol].total,
                halted: q[15] != 0,
                ask: q[9],
                bid: q[11],
                upper: q[13],
                lower: q[14],
                tick: profile.tick,
                step: profile.lots.step,
                minimum: profile.lots.minimum,
            });
        }
        let orders = state
            .orders
            .iter()
            .filter(|o| o.status == "open")
            .map(|o| {
                let remaining = i128::from(o.remaining);
                let signed = if o.side == Side::Buy {
                    remaining
                } else {
                    -remaining
                };
                (o.symbol, o.id, signed)
            })
            .collect();
        Ok((equity, rows, orders))
    }
    fn _cash(&self) -> i64 {
        self.engine.state.cash
    }
    fn _sellable(&self, symbol: usize) -> PyResult<i64> {
        self.engine
            .state
            .positions
            .get(symbol)
            .map(|p| p.sellable)
            .ok_or_else(|| PyValueError::new_err("invalid symbol"))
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
    /// Fork only persisted state, just like restore(dump()), and return its clock.
    fn _trial(&self) -> PyResult<(Self, i32, i64)> {
        let state = &self.engine.state;
        let engine = Engine::from_state(state.clone()).map_err(PyValueError::new_err)?;
        Ok((Self { engine }, state.day, state.time))
    }
    fn dump(&self) -> String {
        self.engine.dump()
    }
    fn account(&self) -> String {
        serde_json::to_string(&self.engine.account_snapshot()).expect("integer account")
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
        self.engine.drain_json()
    }
    #[staticmethod]
    fn restore(state: &str) -> PyResult<Self> {
        Ok(Self {
            engine: Engine::restore(state).map_err(PyValueError::new_err)?,
        })
    }
    /// Read account, names, marks and orders under one shared engine borrow.
    fn report_inputs(&self) -> String {
        let state = &self.engine.state;
        let names: Vec<_> = state
            .config
            .instruments
            .iter()
            .map(|p| p.name.as_str())
            .collect();
        serde_json::to_string(&(
            self.engine.account_snapshot(),
            names,
            &state.marks,
            &state.orders,
        ))
        .expect("integer report")
    }
}
#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<BrokerCore>()?;
    Ok(())
}
