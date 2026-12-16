//! Read-only NumPy borrowing; release the GIL during independent simulations.
#![deny(unsafe_code)]
// The sole unsafe boundary calls NumPy's own float64 dot function, preserving
// the installed BLAS provider's exact rounding while the GIL is released.
mod group_weights;
#[allow(unsafe_code)]
mod numpy_dot;
mod permissions;
mod weights;
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyUntypedArrayMethods,
    ndarray::{Array2, Array3},
};
use panelbt_core::futures_portfolio::{
    self, PreparedSchedule, ProductKind, ProductPlan, ProductSchedule,
};
use panelbt_core::{
    BatchOutput, Futures, Market, Output, Row, Settings, Stepper, TargetKind, Targets, Vectors,
    portfolio_rules::PortfolioRules,
    rules::Rules,
    validate::{self, Context, Domain},
};
use pyo3::{
    exceptions::PyValueError,
    prelude::*,
    types::{PyBytes, PyDict, PyList, PyTuple},
};
use rayon::prelude::*;
type PreparedActions<'py> = (
    PyReadonlyArray1<'py, i64>,
    PyReadonlyArray1<'py, i64>,
    PyReadonlyArray1<'py, i64>,
    PyReadonlyArray1<'py, f64>,
    PyReadonlyArray1<'py, f64>,
);
type Plan<'a> = (
    PyReadonlyArray1<'a, i64>,
    PyReadonlyArray1<'a, i64>,
    PyReadonlyArray1<'a, i64>,
    PyReadonlyArray1<'a, f64>,
    u8,
    PyReadonlyArray1<'a, f64>,
);
/// Rule terms: (max_hold, timing, both_target, cooldown, dividend_adjusts,
/// sell_lock, until_next, limit_touch).
type RuleTerms = (i64, u8, bool, i64, bool, bool, bool, bool);

type PortfolioSpec = (
    Vec<(f64, f64)>,
    Option<f64>,
    bool,
    Option<f64>,
    i64,
    Option<f64>,
    usize,
    Option<f64>,
    f64,
    f64,
    f64,
    bool,
);

fn portfolio_rules(spec: PortfolioSpec) -> PyResult<PortfolioRules> {
    let (
        drawdown_tiers,
        drawdown_recover,
        de_risk_on_trigger,
        portfolio_stop,
        portfolio_cooldown,
        vol_target,
        vol_window,
        vol_ewma_halflife,
        vol_periods_per_year,
        vol_min_scale,
        vol_max_scale,
        vol_rebalance_only,
    ) = spec;
    if vol_window < 2
        || !(vol_min_scale >= 0.0 && vol_min_scale <= vol_max_scale && vol_max_scale.is_finite())
    {
        return Err(PyValueError::new_err(
            "invalid portfolio volatility settings",
        ));
    }
    Ok(PortfolioRules {
        drawdown_tiers,
        drawdown_recover,
        de_risk_on_trigger,
        portfolio_stop,
        portfolio_cooldown,
        vol_target,
        vol_window,
        vol_ewma_halflife,
        vol_periods_per_year,
        vol_min_scale,
        vol_max_scale,
        vol_rebalance_only,
    })
}

/// Rules from six flattened arrays (open, high, low: T×N; stop, take, trail:
/// empty, 1, N or T×N) and the scalar terms.
fn rules<'a>(t: usize, n: usize, arrays: &[&'a [f64]], terms: RuleTerms) -> PyResult<Rules<'a>> {
    if arrays.len() != 6
        || arrays[..3].iter().any(|a| a.len() != t * n)
        || arrays[3..]
            .iter()
            .any(|a| ![0, 1, n, t * n].contains(&a.len()))
        || terms.1 > 2
    {
        return Err(PyValueError::new_err("invalid rule argument lengths"));
    }
    Ok(Rules {
        open: arrays[0],
        high: arrays[1],
        low: arrays[2],
        stop: arrays[3],
        take: arrays[4],
        trail: arrays[5],
        max_hold: terms.0,
        timing: terms.1,
        both_target: terms.2,
        cooldown: terms.3,
        div_adjust: terms.4,
        sell_lock: terms.5,
        until_next: terms.6,
        limit_touch: terms.7,
    })
}
/// Length and index checks protecting every slice the kernel reads, then the
/// borrowed market and settings. Shared by `run` and `Simulator`.
#[allow(clippy::too_many_arguments)]
fn assemble<'a>(
    t: usize,
    n: usize,
    fs: &[&'a [f64]],
    ms: &[&'a [u8]],
    vs: [&'a [f64]; 16],
    scalars: &'a [f64],
    flags: &'a [bool],
    first: &'a [i64],
    first_close: &'a [i64],
    action_indptr: &'a [i64],
    action_cols: &'a [i64],
    action_split: &'a [f64],
    action_div: &'a [f64],
    kind: &'a [u8],
    multiplier: &'a [f64],
    expiry: &'a [i64],
    panels: &[&'a [f64]],
    validate_actions: bool,
) -> PyResult<(Market<'a>, Settings<'a>)> {
    if fs.len() != 8 || ms.len() != 4 || scalars.len() != 10 || !(7..=11).contains(&flags.len()) {
        return Err(PyValueError::new_err("invalid internal argument lengths"));
    }
    for (i, a) in fs.iter().enumerate() {
        let valid = if i < 2 {
            a.len() == t * n
        } else if i < 5 {
            a.is_empty() || a.len() == t * n
        } else {
            a.len() == 1 || a.len() == t || a.len() == t * n || (i == 6 && a.is_empty())
        };
        if !valid {
            return Err(PyValueError::new_err("invalid panel length"));
        }
    }
    for (i, a) in ms.iter().enumerate() {
        if a.len() != t * n && (i < 2 || !a.is_empty()) {
            return Err(PyValueError::new_err("invalid mask length"));
        }
    }
    for (i, a) in vs.iter().enumerate() {
        let valid = if i == 6 || i == 7 {
            a.len() == n
        } else {
            a.len() == 1 || a.len() == t
        };
        if !valid {
            return Err(PyValueError::new_err("invalid vector length"));
        }
    }
    if first.len() != n || (!first_close.is_empty() && first_close.len() != n) {
        return Err(PyValueError::new_err("invalid delist length"));
    }
    if action_split.len() != action_cols.len()
        || action_div.len() != action_cols.len()
        || action_indptr.len() != t + 1
        || action_indptr.first() != Some(&0)
        || action_indptr.last().copied() != Some(action_cols.len() as i64)
        || (validate_actions
            && (action_indptr.windows(2).any(|w| w[0] > w[1])
                || action_cols.iter().any(|&i| i < 0 || i as usize >= n)))
    {
        return Err(PyValueError::new_err("invalid corporate-action index"));
    }
    let futures = if kind.is_empty() {
        if !multiplier.is_empty() || !expiry.is_empty() || !panels.is_empty() {
            return Err(PyValueError::new_err("invalid empty futures arguments"));
        }
        None
    } else {
        if kind.len() != n
            || multiplier.len() != n
            || expiry.len() != n
            || ![6, 16].contains(&panels.len())
            || panels[0].len() != t * n
            || panels[1..6]
                .iter()
                .any(|a| ![1, n, t * n].contains(&a.len()))
        {
            return Err(PyValueError::new_err("invalid futures argument lengths"));
        }
        if panels.len() == 16 {
            panelbt_core::crypto::check_shapes(&panels[6..], t, n)
                .map_err(PyValueError::new_err)?;
        }
        Some(Futures {
            kind,
            multiplier,
            expiry,
            settlement: panels[0],
            margin_rate: panels[1],
            fee_rate: panels[2],
            fee_per_contract: panels[3],
            delivery_fee_rate: panels[4],
            delivery_fee_per_contract: panels[5],
            crypto: (panels.len() == 16).then(|| panelbt_core::crypto::Inputs::new(&panels[6..])),
        })
    };
    let m = Market {
        t,
        n,
        price: fs[0],
        close: fs[1],
        volume: fs[2],
        buy: ms[0],
        sell: ms[1],
        can_short: ms[3],
        first_delist: first,
        first_close,
        action_indptr,
        action_cols,
        action_split,
        action_div,
        futures,
    };
    let s = Settings {
        vectors: vs,
        scalars,
        flags,
        slippage: fs[5],
        impact: fs[6],
        borrow: fs[7],
        rules: None,
        portfolio_rules: None,
    };
    Ok((m, s))
}
/// Transpose native fill records once. NumPy takes ownership of each vector.
fn trade_columns<'py>(
    py: Python<'py>,
    trades: &[panelbt_core::Trade],
    reasons: &[(usize, u8)],
) -> PyResult<Bound<'py, PyTuple>> {
    let len = trades.len();
    let (mut day, mut col) = (Vec::with_capacity(len), Vec::with_capacity(len));
    let mut amounts: [Vec<f64>; 7] = std::array::from_fn(|_| Vec::with_capacity(len));
    for &(d, c, q, p, commission, tax, fee, slip, impact) in trades {
        day.push(d as i64);
        col.push(c as i64);
        for (dst, value) in amounts
            .iter_mut()
            .zip([q, p, commission, tax, fee, slip, impact])
        {
            dst.push(value);
        }
    }
    let mut reason = vec![0u8; len];
    for &(i, code) in reasons {
        *reason
            .get_mut(i)
            .ok_or_else(|| PyValueError::new_err("invalid trade reason index"))? = code;
    }
    let mut columns = vec![
        day.into_pyarray(py).into_any(),
        col.into_pyarray(py).into_any(),
    ];
    columns.extend(amounts.map(|v| v.into_pyarray(py).into_any()));
    columns.push(reason.into_pyarray(py).into_any());
    PyTuple::new(py, columns)
}

fn sparse_columns(
    py: Python<'_>,
    p: panelbt_core::SparsePositions,
) -> PyResult<Bound<'_, PyTuple>> {
    PyTuple::new(
        py,
        [
            p.indptr.into_pyarray(py).into_any(),
            p.cols.into_pyarray(py).into_any(),
            p.shares.into_pyarray(py).into_any(),
        ],
    )
}

fn output_dict<'py>(
    py: Python<'py>,
    o: Output,
    t: usize,
    n: usize,
) -> PyResult<Bound<'py, PyDict>> {
    if let Some(error) = &o.error {
        return Err(PyValueError::new_err(error.clone()));
    }
    let fields = o.daily.len() / t;
    let count_len = if fields == panelbt_core::DAILY {
        panelbt_core::COUNTS
    } else {
        39
    };
    let d = PyDict::new(py);
    if let Some(wallet) = o.wallet {
        d.set_item("wallet_balance", wallet.balances.into_pyarray(py))?;
        d.set_item("unrealized", wallet.unrealized_rows.into_pyarray(py))?;
    }
    d.set_item(
        "daily",
        Array2::from_shape_vec((fields, t), o.daily)
            .map_err(|e| PyValueError::new_err(e.to_string()))?
            .into_pyarray(py),
    )?;
    if let Some(p) = o.positions {
        d.set_item(
            "positions",
            Array2::from_shape_vec((t, n), p)
                .map_err(|e| PyValueError::new_err(e.to_string()))?
                .into_pyarray(py),
        )?;
    } else if let Some(p) = o.sparse_positions {
        d.set_item("positions", sparse_columns(py, p)?)?;
    } else {
        d.set_item("positions", py.None())?;
    }
    if let Some(trades) = &o.trades {
        d.set_item("trades", trade_columns(py, trades, &o.reasons)?)?;
    } else {
        d.set_item("trades", py.None())?;
    }
    d.set_item("events", o.events)?;
    d.set_item("counts", o.counts[..count_len].to_vec())?;
    d.set_item("contribution", o.contribution.into_pyarray(py))?;
    d.set_item("liquidations", o.liquidations)?;
    d.set_item("bankruptcies", o.bankruptcies)?;
    d.set_item("expiries", o.expiries)?;
    d.set_item("rule_counts", o.rule_counts)?;
    Ok(d)
}
fn target_kind(code: u8) -> PyResult<TargetKind> {
    TargetKind::try_from(code).map_err(PyValueError::new_err)
}

fn check_target_market(kind: TargetKind, m: &Market<'_>, s: &Settings<'_>) -> Result<(), String> {
    if s.portfolio_rules.is_some() && (kind != TargetKind::Weights || m.futures.is_some()) {
        return Err("portfolio_rules require spot weight targets without futures".into());
    }
    if kind.incremental() {
        if s.flags.get(7) == Some(&true) {
            return Err("delta targets are incompatible with crypto_spot".into());
        }
        if m.futures
            .as_ref()
            .and_then(|f| f.crypto.as_ref())
            .is_some_and(|c| c.liquidation())
        {
            return Err("delta targets are incompatible with exchange liquidation".into());
        }
    }
    Ok(())
}

fn check_plans(
    py: Python<'_>,
    m: &Market<'_>,
    s: &Settings<'_>,
    targets: &[Targets<'_>],
    validated: &[bool],
    kind: &[u8],
    context: (bool, bool),
) -> PyResult<()> {
    if validated.len() != targets.len() {
        return Err(PyValueError::new_err("invalid internal argument lengths"));
    }
    let future_mask: Vec<bool> = kind.iter().map(|&x| x != 0).collect();
    let ctx = Context {
        t: m.t,
        n: m.n,
        future: &future_mask,
        allow_short: context.0,
        cash_weights: context.1,
    };
    let has_futures = m.futures.is_some();
    let has_rules = s.rules.is_some();
    // Structural checks run BEFORE context indexing so malformed CSR pointers
    // never panic out-of-bounds, and without a redundant GIL-held rescan.
    let check_one = |(p, &v): (&Targets<'_>, &bool)| -> Result<(), String> {
        check_target_market(p.kind, m, s)?;
        if p.kind.incremental() && !p.limits.is_empty() {
            return Err("limits are incompatible with delta targets".into());
        }
        if p.indptr.len() != p.days.len() + 1
            || p.indptr.first() != Some(&0)
            || p.indptr.last().copied() != Some(p.cols.len() as i64)
            || p.cols.len() != p.weights.len()
            || (!p.limits.is_empty() && p.limits.len() != p.weights.len())
            || (!p.limits.is_empty() && !has_rules)
            || p.indptr.windows(2).any(|w| w[0] > w[1])
        {
            return Err("invalid sparse plan".into());
        }
        if has_futures && p.limits.iter().any(|x| x.is_finite()) {
            return Err(
                "limits: limit targets are not supported in markets with futures columns".into(),
            );
        }
        validate::check_context(p.days, p.indptr, p.cols, p.weights, p.kind, v, &ctx)
    };
    let checked: Vec<Result<(), String>> = py.detach(|| {
        if targets.len() <= 1 {
            targets.iter().zip(validated).map(check_one).collect()
        } else {
            targets.par_iter().zip(validated).map(check_one).collect()
        }
    });
    if let Some(Err(message)) = checked.into_iter().find(|r| r.is_err()) {
        return Err(PyValueError::new_err(message));
    }
    Ok(())
}

fn batch_plane<T: numpy::Element>(
    py: Python<'_>,
    data: Option<Vec<T>>,
    shape: (usize, usize),
) -> PyResult<Option<Bound<'_, PyArray2<T>>>> {
    data.map(|v| {
        Array2::from_shape_vec(shape, v)
            .map(|a| a.into_pyarray(py))
            .map_err(|e| PyValueError::new_err(e.to_string()))
    })
    .transpose()
}

fn batch_dict<'py>(
    py: Python<'py>,
    o: BatchOutput,
    k: usize,
    t: usize,
    n: usize,
) -> PyResult<Bound<'py, PyDict>> {
    if let Some(error) = o.error {
        return Err(PyValueError::new_err(error));
    }
    let d = PyDict::new(py);
    d.set_item("packed", true)?;
    d.set_item("crypto", o.crypto)?;
    d.set_item(
        "daily_f64",
        o.daily_f64
            .into_iter()
            .map(|p| batch_plane(py, p, (k, t)))
            .collect::<PyResult<Vec<_>>>()?,
    )?;
    d.set_item(
        "daily_i64",
        o.daily_i64
            .into_iter()
            .map(|p| batch_plane(py, p, (k, t)))
            .collect::<PyResult<Vec<_>>>()?,
    )?;
    d.set_item("margin_call", batch_plane(py, o.margin_call, (k, t))?)?;
    d.set_item(
        "contribution",
        Array2::from_shape_vec((k, n), o.contribution)
            .map_err(|e| PyValueError::new_err(e.to_string()))?
            .into_pyarray(py),
    )?;
    d.set_item(
        "counts",
        Array2::from_shape_vec((k, o.count_len), o.counts)
            .map_err(|e| PyValueError::new_err(e.to_string()))?
            .into_pyarray(py),
    )?;
    if let Some(rc) = o.rule_counts {
        d.set_item(
            "rule_counts",
            Array2::from_shape_vec((k, o.rule_len), rc)
                .map_err(|e| PyValueError::new_err(e.to_string()))?
                .into_pyarray(py),
        )?;
    } else {
        d.set_item("rule_counts", py.None())?;
    }
    if let (Some(wb), Some(unr)) = (o.wallet_balance, o.unrealized) {
        d.set_item(
            "wallet_balance",
            Array2::from_shape_vec((k, t), wb)
                .map_err(|e| PyValueError::new_err(e.to_string()))?
                .into_pyarray(py),
        )?;
        d.set_item(
            "unrealized",
            Array2::from_shape_vec((k, t), unr)
                .map_err(|e| PyValueError::new_err(e.to_string()))?
                .into_pyarray(py),
        )?;
    }
    if let Some(p) = o.positions {
        d.set_item(
            "positions",
            Array3::from_shape_vec((k, t, n), p)
                .map_err(|e| PyValueError::new_err(e.to_string()))?
                .into_pyarray(py),
        )?;
    } else if let Some(positions) = o.sparse_positions {
        let rows = positions
            .into_iter()
            .map(|p| sparse_columns(py, p))
            .collect::<PyResult<Vec<_>>>()?;
        d.set_item("positions", rows)?;
    } else {
        d.set_item("positions", py.None())?;
    }
    if let Some(trades_list) = &o.trades {
        let tables = trades_list
            .iter()
            .zip(&o.reasons)
            .map(|(tr, rs)| trade_columns(py, tr, rs))
            .collect::<PyResult<Vec<_>>>()?;
        d.set_item("trades", PyList::new(py, tables)?)?;
    } else {
        d.set_item("trades", py.None())?;
    }
    d.set_item("events", o.events)?;
    d.set_item("liquidations", o.liquidations)?;
    d.set_item("bankruptcies", o.bankruptcies)?;
    d.set_item("expiries", o.expiries)?;
    Ok(d)
}

type MarketInputs<'py> = (
    Vec<PyReadonlyArray2<'py, f64>>,
    Vec<PyReadonlyArray2<'py, u8>>,
    Vec<PyReadonlyArray1<'py, f64>>,
    Vec<f64>,
    Vec<bool>,
    PyReadonlyArray1<'py, i64>,
    PreparedActions<'py>,
    (
        PyReadonlyArray1<'py, u8>,
        PyReadonlyArray1<'py, f64>,
        PyReadonlyArray1<'py, i64>,
        Vec<PyReadonlyArray2<'py, f64>>,
    ),
    Option<(Vec<PyReadonlyArray1<'py, f64>>, RuleTerms)>,
);

fn borrow_market<'a>(inputs: &'a MarketInputs<'_>) -> PyResult<(Market<'a>, Settings<'a>)> {
    let (floats, masks, vectors, scalars, flags, first_delist, actions, future, rule_spec) = inputs;
    if floats.is_empty() {
        return Err(PyValueError::new_err("invalid internal argument lengths"));
    }
    let shape = floats[0].shape();
    let (t, n) = (shape[0], shape[1]);
    let fs: Vec<&[f64]> = floats
        .iter()
        .map(|x| x.as_slice())
        .collect::<Result<_, _>>()?;
    let ms: Vec<&[u8]> = masks
        .iter()
        .map(|x| x.as_slice())
        .collect::<Result<_, _>>()?;
    let vs_vec: Vec<&[f64]> = vectors
        .iter()
        .map(|x| x.as_slice())
        .collect::<Result<_, _>>()?;
    let vs: [&[f64]; 16] = vs_vec
        .try_into()
        .map_err(|_| PyValueError::new_err("invalid internal argument lengths"))?;
    let panels: Vec<&[f64]> = future
        .3
        .iter()
        .map(|x| x.as_slice())
        .collect::<Result<_, _>>()?;
    let kind = future.0.as_slice()?;
    let rule_arrays: Vec<&[f64]> = match rule_spec {
        Some((a, _)) => a.iter().map(|x| x.as_slice()).collect::<Result<_, _>>()?,
        None => Vec::new(),
    };
    let (m, mut s) = assemble(
        t,
        n,
        &fs,
        &ms,
        vs,
        scalars,
        flags,
        first_delist.as_slice()?,
        actions.2.as_slice()?,
        actions.0.as_slice()?,
        actions.1.as_slice()?,
        actions.3.as_slice()?,
        actions.4.as_slice()?,
        kind,
        future.1.as_slice()?,
        future.2.as_slice()?,
        &panels,
        true,
    )?;
    if let Some((_, terms)) = rule_spec.as_ref() {
        s.rules = Some(rules(t, n, &rule_arrays, *terms)?);
    }
    Ok((m, s))
}

type ScheduleInputs<'py> = (
    PyReadonlyArray2<'py, i64>,
    PyReadonlyArray1<'py, i64>,
    PyReadonlyArray2<'py, f64>,
    PyReadonlyArray1<'py, u8>,
);
type ProductResult<'py> = (Bound<'py, PyDict>, Bound<'py, PyDict>);

#[pyfunction]
fn simulate_futures_products<'py>(
    py: Python<'py>,
    market: MarketInputs<'py>,
    schedule: ScheduleInputs<'py>,
    weights: PyReadonlyArray2<'py, f64>,
    kind: &str,
    validate: bool,
) -> PyResult<ProductResult<'py>> {
    let mut results =
        simulate_futures_products_batch(py, market, schedule, vec![weights], kind, validate, 1)?;
    Ok(results.pop().expect("one product plan"))
}

#[pyfunction]
fn simulate_futures_products_batch<'py>(
    py: Python<'py>,
    market: MarketInputs<'py>,
    schedule: ScheduleInputs<'py>,
    weights_list: Vec<PyReadonlyArray2<'py, f64>>,
    kind: &str,
    validate: bool,
    threads: usize,
) -> PyResult<Vec<ProductResult<'py>>> {
    let kind = match kind {
        "lots" => ProductKind::Lots,
        "notional" => ProductKind::Notional,
        "margin" => ProductKind::Margin,
        _ => return Err(PyValueError::new_err("unknown product target kind")),
    };
    let (m, s) = borrow_market(&market)?;
    let (held, end_row, margin_rate, is_future) = schedule;
    let shape = held.shape();
    if shape[0] != m.t || weights_list.iter().any(|w| w.shape() != shape) {
        return Err(PyValueError::new_err(
            "held and weights must have the same T by P shape",
        ));
    }
    if margin_rate.shape() != [m.t, m.n] {
        return Err(PyValueError::new_err("margin_rate: expected T by N panel"));
    }
    let schedule = ProductSchedule {
        held: held.as_slice()?,
        p: shape[1],
        end_row: end_row.as_slice()?,
        margin_rate: margin_rate.as_slice()?,
        is_future: is_future.as_slice()?,
    };
    let plans: Vec<_> = weights_list
        .iter()
        .map(|w| {
            Ok(ProductPlan {
                weights: w.as_slice()?,
                kind,
            })
        })
        .collect::<PyResult<_>>()?;
    let outputs = py
        .detach(|| {
            let prep = PreparedSchedule::new(&m, schedule, validate)?;
            futures_portfolio::simulate_batch(&m, &s, &prep, &plans, threads)
        })
        .map_err(PyValueError::new_err)?;
    outputs
        .into_iter()
        .map(|(out, stats)| {
            let d = PyDict::new(py);
            d.set_item("roll_rounding_events", stats.roll_rounding_events)?;
            d.set_item("roll_rounding_notional", stats.roll_rounding_notional)?;
            d.set_item("roll_overlap_events", stats.roll_overlap_events)?;
            d.set_item("landings", stats.landings)?;
            d.set_item("liquidation_rows", stats.liquidation_rows)?;
            d.set_item("liquidation_dropped_waits", stats.liquidation_dropped_waits)?;
            d.set_item("liquidation_dropped_units", stats.liquidation_dropped_units)?;
            Ok((output_dict(py, out, m.t, m.n)?, d))
        })
        .collect()
}

#[pyfunction]
#[pyo3(signature = (floats, masks, plans, vectors, scalars, flags, first_delist, actions, future, validated, context, threads, rule_spec=None, portfolio_spec=None))]
#[allow(clippy::too_many_arguments)]
fn run<'py>(
    py: Python<'py>,
    floats: Vec<PyReadonlyArray2<'py, f64>>,
    masks: Vec<PyReadonlyArray2<'py, u8>>,
    plans: Vec<Plan<'py>>,
    vectors: Vec<PyReadonlyArray1<'py, f64>>,
    scalars: Vec<f64>,
    flags: Vec<bool>,
    first_delist: PyReadonlyArray1<'py, i64>,
    actions: PreparedActions<'py>,
    future: (
        PyReadonlyArray1<'py, u8>,
        PyReadonlyArray1<'py, f64>,
        PyReadonlyArray1<'py, i64>,
        Vec<PyReadonlyArray2<'py, f64>>,
    ),
    validated: Vec<bool>,
    context: (bool, bool),
    threads: usize,
    rule_spec: Option<(Vec<PyReadonlyArray1<'py, f64>>, RuleTerms)>,
    portfolio_spec: Option<PortfolioSpec>,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    let inputs = (
        floats,
        masks,
        vectors,
        scalars,
        flags,
        first_delist,
        actions,
        future,
        rule_spec,
    );
    let (m, mut s) = borrow_market(&inputs)?;
    let (t, n) = (m.t, m.n);
    let kind = m.futures.as_ref().map_or(&[][..], |f| f.kind);
    let portfolio = portfolio_spec.map(portfolio_rules).transpose()?;
    s.portfolio_rules = portfolio.as_ref();
    let targets: Vec<Targets<'_>> = plans
        .iter()
        .map(|p| {
            Ok(Targets {
                days: p.0.as_slice()?,
                indptr: p.1.as_slice()?,
                cols: p.2.as_slice()?,
                weights: p.3.as_slice()?,
                limits: p.5.as_slice()?,
                kind: target_kind(p.4)?,
            })
        })
        .collect::<PyResult<_>>()?;
    check_plans(py, &m, &s, &targets, &validated, kind, context)?;
    let outputs = py
        .detach(|| panelbt_core::run_batch(&m, &targets, &s, threads))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    outputs
        .into_iter()
        .map(|o| output_dict(py, o, t, n))
        .collect()
}

#[pyfunction]
#[pyo3(signature = (floats, masks, plans, vectors, scalars, flags, first_delist, actions, future, validated, context, threads, rule_spec=None, portfolio_spec=None))]
#[allow(clippy::too_many_arguments)]
fn run_batch<'py>(
    py: Python<'py>,
    floats: Vec<PyReadonlyArray2<'py, f64>>,
    masks: Vec<PyReadonlyArray2<'py, u8>>,
    plans: Vec<Plan<'py>>,
    vectors: Vec<PyReadonlyArray1<'py, f64>>,
    scalars: Vec<f64>,
    flags: Vec<bool>,
    first_delist: PyReadonlyArray1<'py, i64>,
    actions: PreparedActions<'py>,
    future: (
        PyReadonlyArray1<'py, u8>,
        PyReadonlyArray1<'py, f64>,
        PyReadonlyArray1<'py, i64>,
        Vec<PyReadonlyArray2<'py, f64>>,
    ),
    validated: Vec<bool>,
    context: (bool, bool),
    threads: usize,
    rule_spec: Option<(Vec<PyReadonlyArray1<'py, f64>>, RuleTerms)>,
    portfolio_spec: Option<PortfolioSpec>,
) -> PyResult<Bound<'py, PyDict>> {
    if floats.is_empty() {
        return Err(PyValueError::new_err("invalid internal argument lengths"));
    }
    let shape = floats[0].shape();
    let (t, n) = (shape[0], shape[1]);
    let fs: Vec<&[f64]> = floats
        .iter()
        .map(|x| x.as_slice())
        .collect::<Result<_, _>>()?;
    let ms: Vec<&[u8]> = masks
        .iter()
        .map(|x| x.as_slice())
        .collect::<Result<_, _>>()?;
    let vs_vec: Vec<&[f64]> = vectors
        .iter()
        .map(|x| x.as_slice())
        .collect::<Result<_, _>>()?;
    let vs: [&[f64]; 16] = vs_vec
        .try_into()
        .map_err(|_| PyValueError::new_err("invalid internal argument lengths"))?;
    let panels: Vec<&[f64]> = future
        .3
        .iter()
        .map(|x| x.as_slice())
        .collect::<Result<_, _>>()?;
    let kind = future.0.as_slice()?;
    let rule_arrays: Vec<&[f64]> = match &rule_spec {
        Some((a, _)) => a.iter().map(|x| x.as_slice()).collect::<Result<_, _>>()?,
        None => Vec::new(),
    };
    let (m, mut s) = assemble(
        t,
        n,
        &fs,
        &ms,
        vs,
        &scalars,
        &flags,
        first_delist.as_slice()?,
        actions.2.as_slice()?,
        actions.0.as_slice()?,
        actions.1.as_slice()?,
        actions.3.as_slice()?,
        actions.4.as_slice()?,
        kind,
        future.1.as_slice()?,
        future.2.as_slice()?,
        &panels,
        true,
    )?;
    if let Some((_, terms)) = rule_spec {
        s.rules = Some(rules(t, n, &rule_arrays, terms)?);
    }
    let portfolio = portfolio_spec.map(portfolio_rules).transpose()?;
    s.portfolio_rules = portfolio.as_ref();
    let targets: Vec<Targets<'_>> = plans
        .iter()
        .map(|p| {
            Ok(Targets {
                days: p.0.as_slice()?,
                indptr: p.1.as_slice()?,
                cols: p.2.as_slice()?,
                weights: p.3.as_slice()?,
                limits: p.5.as_slice()?,
                kind: target_kind(p.4)?,
            })
        })
        .collect::<PyResult<_>>()?;
    check_plans(py, &m, &s, &targets, &validated, kind, context)?;
    let k = targets.len();
    let packed = py
        .detach(|| panelbt_core::run_batch_packed(&m, &targets, &s, threads))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    batch_dict(py, packed, k, t, n)
}

#[pyfunction]
#[pyo3(signature = (floats, masks, plans, vectors, scalars, flags, first_delist, actions, future, validated, context, threads, rule_spec=None, portfolio_spec=None))]
#[allow(clippy::too_many_arguments)]
fn run_batch_summary<'py>(
    py: Python<'py>,
    floats: Vec<PyReadonlyArray2<'py, f64>>,
    masks: Vec<PyReadonlyArray2<'py, u8>>,
    plans: Vec<Plan<'py>>,
    vectors: Vec<PyReadonlyArray1<'py, f64>>,
    scalars: Vec<f64>,
    flags: Vec<bool>,
    first_delist: PyReadonlyArray1<'py, i64>,
    actions: PreparedActions<'py>,
    future: (
        PyReadonlyArray1<'py, u8>,
        PyReadonlyArray1<'py, f64>,
        PyReadonlyArray1<'py, i64>,
        Vec<PyReadonlyArray2<'py, f64>>,
    ),
    validated: Vec<bool>,
    context: (bool, bool),
    threads: usize,
    rule_spec: Option<(Vec<PyReadonlyArray1<'py, f64>>, RuleTerms)>,
    portfolio_spec: Option<PortfolioSpec>,
) -> PyResult<Bound<'py, PyDict>> {
    if floats.is_empty() {
        return Err(PyValueError::new_err("invalid internal argument lengths"));
    }
    let shape = floats[0].shape();
    let (t, n) = (shape[0], shape[1]);
    let fs: Vec<&[f64]> = floats
        .iter()
        .map(|x| x.as_slice())
        .collect::<Result<_, _>>()?;
    let ms: Vec<&[u8]> = masks
        .iter()
        .map(|x| x.as_slice())
        .collect::<Result<_, _>>()?;
    let vs_vec: Vec<&[f64]> = vectors
        .iter()
        .map(|x| x.as_slice())
        .collect::<Result<_, _>>()?;
    let vs: [&[f64]; 16] = vs_vec
        .try_into()
        .map_err(|_| PyValueError::new_err("invalid internal argument lengths"))?;
    let panels: Vec<&[f64]> = future
        .3
        .iter()
        .map(|x| x.as_slice())
        .collect::<Result<_, _>>()?;
    let kind = future.0.as_slice()?;
    let rule_arrays: Vec<&[f64]> = match &rule_spec {
        Some((a, _)) => a.iter().map(|x| x.as_slice()).collect::<Result<_, _>>()?,
        None => Vec::new(),
    };
    let (m, mut s) = assemble(
        t,
        n,
        &fs,
        &ms,
        vs,
        &scalars,
        &flags,
        first_delist.as_slice()?,
        actions.2.as_slice()?,
        actions.0.as_slice()?,
        actions.1.as_slice()?,
        actions.3.as_slice()?,
        actions.4.as_slice()?,
        kind,
        future.1.as_slice()?,
        future.2.as_slice()?,
        &panels,
        true,
    )?;
    if let Some((_, terms)) = rule_spec {
        s.rules = Some(rules(t, n, &rule_arrays, terms)?);
    }
    let portfolio = portfolio_spec.map(portfolio_rules).transpose()?;
    s.portfolio_rules = portfolio.as_ref();
    let targets: Vec<Targets<'_>> = plans
        .iter()
        .map(|p| {
            Ok(Targets {
                days: p.0.as_slice()?,
                indptr: p.1.as_slice()?,
                cols: p.2.as_slice()?,
                weights: p.3.as_slice()?,
                limits: p.5.as_slice()?,
                kind: target_kind(p.4)?,
            })
        })
        .collect::<PyResult<_>>()?;
    check_plans(py, &m, &s, &targets, &validated, kind, context)?;
    let k = targets.len();
    let o = py
        .detach(|| panelbt_core::run_batch_summary(&m, &targets, &s, threads))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    if let Some(error) = &o.error {
        return Err(PyValueError::new_err(error.clone()));
    }
    let d = PyDict::new(py);
    d.set_item("final_nav", o.final_nav.into_pyarray(py))?;
    d.set_item("final_unit_nav", o.final_unit_nav.into_pyarray(py))?;
    d.set_item("final_equity", o.final_equity.into_pyarray(py))?;
    d.set_item("final_cash", o.final_cash.into_pyarray(py))?;
    d.set_item("max_drawdown", o.max_drawdown.into_pyarray(py))?;
    d.set_item("return_mean", o.return_mean.into_pyarray(py))?;
    d.set_item("return_std", o.return_std.into_pyarray(py))?;
    d.set_item("total_turnover", o.total_turnover.into_pyarray(py))?;
    d.set_item("total_commission", o.total_commission.into_pyarray(py))?;
    d.set_item("total_tax", o.total_tax.into_pyarray(py))?;
    d.set_item("total_other_fee", o.total_other_fee.into_pyarray(py))?;
    d.set_item("total_slippage", o.total_slippage.into_pyarray(py))?;
    d.set_item("total_impact", o.total_impact.into_pyarray(py))?;
    d.set_item("total_funding", o.total_funding.into_pyarray(py))?;
    d.set_item(
        "total_clearance_fee",
        o.total_clearance_fee.into_pyarray(py),
    )?;
    d.set_item(
        "total_bankruptcy_deficit",
        o.total_bankruptcy_deficit.into_pyarray(py),
    )?;
    d.set_item(
        "counts",
        Array2::from_shape_vec((k, o.count_len), o.counts)
            .map_err(|e| PyValueError::new_err(e.to_string()))?
            .into_pyarray(py),
    )?;
    Ok(d)
}
/// Read both dense inputs in their native row-major layout without copying.
#[pyfunction]
#[allow(clippy::type_complexity)]
fn extract_actions<'py>(
    py: Python<'py>,
    split: PyReadonlyArray2<'py, f64>,
    cash_div: PyReadonlyArray2<'py, f64>,
    nan_as_none: bool,
    validate: bool,
) -> PyResult<(
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
)> {
    if split.shape() != cash_div.shape() || !split.is_c_contiguous() || !cash_div.is_c_contiguous()
    {
        return Err(PyValueError::new_err(
            "actions: expected matching C-contiguous matrices",
        ));
    }
    let (t, n) = (split.shape()[0], split.shape()[1]);
    let (s, d) = (split.as_slice()?, cash_div.as_slice()?);
    let a = py
        .detach(|| validate::extract_actions(s, d, t, n, nan_as_none, validate))
        .map_err(PyValueError::new_err)?;
    Ok((
        a.days.into_pyarray(py),
        a.cols.into_pyarray(py),
        a.splits.into_pyarray(py),
        a.dividends.into_pyarray(py),
    ))
}

#[pyfunction]
fn replace_nan<'py>(
    py: Python<'py>,
    arr: PyReadonlyArray2<'py, f64>,
    fill: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    if !arr.is_c_contiguous() {
        return Err(PyValueError::new_err("arr: expected C-contiguous matrix"));
    }
    let shape = (arr.shape()[0], arr.shape()[1]);
    let input = arr.as_slice()?;
    let replace = |&x: &f64| if x.is_nan() { fill } else { x };
    let out = py.detach(|| {
        if input.len() < 32768 {
            input.iter().map(replace).collect()
        } else {
            input.par_iter().map(replace).collect()
        }
    });
    Ok(Array2::from_shape_vec(shape, out)
        .map_err(|e| PyValueError::new_err(e.to_string()))?
        .into_pyarray(py))
}

/// Market content checks (when `validate`) and preparation: first delist row
/// per column and the sparse corporate-action index.
#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
#[pyo3(signature = (price, close, buy, sell, volume, split, dividend, delist, can_short, validate, action_days=None, action_cols_in=None, action_split_in=None, action_div_in=None))]
fn prepare_market<'py>(
    py: Python<'py>,
    price: PyReadonlyArray2<'py, f64>,
    close: PyReadonlyArray2<'py, f64>,
    buy: PyReadonlyArray2<'py, u8>,
    sell: PyReadonlyArray2<'py, u8>,
    volume: PyReadonlyArray2<'py, f64>,
    split: PyReadonlyArray2<'py, f64>,
    dividend: PyReadonlyArray2<'py, f64>,
    delist: PyReadonlyArray2<'py, u8>,
    can_short: PyReadonlyArray2<'py, u8>,
    validate: bool,
    action_days: Option<PyReadonlyArray1<'py, i64>>,
    action_cols_in: Option<PyReadonlyArray1<'py, i64>>,
    action_split_in: Option<PyReadonlyArray1<'py, f64>>,
    action_div_in: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<(
    Bound<'py, numpy::PyArray1<i64>>,
    Bound<'py, numpy::PyArray1<i64>>,
    Bound<'py, numpy::PyArray1<i64>>,
    Bound<'py, numpy::PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
)> {
    let shape = price.shape();
    let (t, n) = (shape[0], shape[1]);
    let floats = [
        price.as_slice()?,
        close.as_slice()?,
        volume.as_slice()?,
        split.as_slice()?,
        dividend.as_slice()?,
    ];
    let bytes = [
        buy.as_slice()?,
        sell.as_slice()?,
        delist.as_slice()?,
        can_short.as_slice()?,
    ];
    for (i, a) in floats.iter().enumerate() {
        if a.len() != t * n && (i < 2 || !a.is_empty()) {
            return Err(PyValueError::new_err("invalid panel length"));
        }
    }
    for (i, a) in bytes.iter().enumerate() {
        if a.len() != t * n && (i < 2 || !a.is_empty()) {
            return Err(PyValueError::new_err("invalid mask length"));
        }
    }
    let [price, close, volume, split, dividend] = floats;
    let [buy, sell, delist, can_short] = bytes;
    let sparse = match (
        &action_days,
        &action_cols_in,
        &action_split_in,
        &action_div_in,
    ) {
        (None, None, None, None) => None,
        (Some(d), Some(c), Some(s), Some(v)) if split.is_empty() && dividend.is_empty() => {
            Some((d.as_slice()?, c.as_slice()?, s.as_slice()?, v.as_slice()?))
        }
        _ => {
            return Err(PyValueError::new_err(
                "actions: pass either dense or all four sparse columns",
            ));
        }
    };
    let result = py.detach(|| -> Result<_, &'static str> {
        if validate && validate::any_bad(price, Domain::PositiveOrNan) {
            return Err("exec_price: expected finite positive values or NaN");
        }
        let first_close = validate::scan_close(close, t, n, validate)?;
        if validate {
            if validate::any_nonbool(buy) {
                return Err("can_buy: expected boolean values 0 or 1");
            }
            if validate::any_nonbool(sell) {
                return Err("can_sell: expected boolean values 0 or 1");
            }
            if validate::any_bad(volume, Domain::NonnegativeOrNan) {
                return Err("volume: expected finite nonnegative values or NaN");
            }
        }
        // Fused delist scan; defer reporting invalid delist bytes until after
        // split/cash_div checks so per-field error precedence stays unchanged.
        let (first, bad_delist) = validate::scan_delist(delist, t, n, validate);
        let extracted;
        let (d, c, s, v) = if let Some(rows) = sparse {
            rows
        } else {
            extracted = validate::extract_actions(split, dividend, t, n, false, false)?;
            (
                extracted.days.as_slice(),
                extracted.cols.as_slice(),
                extracted.splits.as_slice(),
                extracted.dividends.as_slice(),
            )
        };
        let index = validate::action_index(d, c, s, v, &first, t, validate)?;
        if bad_delist {
            return Err("delist: expected boolean values 0 or 1");
        }
        if validate && validate::any_nonbool(can_short) {
            return Err("can_short: expected boolean values 0 or 1");
        }
        Ok((first, first_close, index))
    });
    let (first, first_close, index) = result.map_err(PyValueError::new_err)?;
    Ok((
        first.into_pyarray(py),
        first_close.into_pyarray(py),
        index.indptr.into_pyarray(py),
        index.cols.into_pyarray(py),
        index.splits.into_pyarray(py),
        index.dividends.into_pyarray(py),
    ))
}

/// Validate optional cryptocurrency inputs in the native boundary.
#[pyfunction]
fn validate_crypto(
    py: Python<'_>,
    kind: PyReadonlyArray1<'_, u8>,
    margin: PyReadonlyArray2<'_, f64>,
    extras: Vec<PyReadonlyArray2<'_, f64>>,
    liquidation: Vec<PyReadonlyArray2<'_, f64>>,
    t: usize,
) -> PyResult<()> {
    let kind = kind.as_slice()?;
    let margin = margin.as_slice()?;
    let mut a: Vec<&[f64]> = extras
        .iter()
        .map(|x| x.as_slice())
        .collect::<Result<_, _>>()?;
    if a.len() != 5 || ![0, 5].contains(&liquidation.len()) {
        return Err(PyValueError::new_err("invalid crypto arguments"));
    }
    if liquidation.is_empty() {
        a.extend([&[][..]; 5]);
    } else {
        for x in &liquidation {
            a.push(x.as_slice()?);
        }
    }
    py.detach(|| panelbt_core::crypto::validate(kind, margin, &a, t))
        .map_err(PyValueError::new_err)
}

/// Copy into a fresh C-order result before mutating anything. The result
/// cannot be observed by the caller until its last row has been filled.
#[pyfunction]
fn _fill_forward<'py>(
    py: Python<'py>,
    source: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    // Casting a subclass can publish the new buffer via __array_finalize__
    // before the detached write. Only a plain ndarray guarantees privacy.
    if !source.is_exact_instance_of::<PyArray2<f64>>() {
        return Err(PyValueError::new_err("expected a base ndarray"));
    }
    let out = source.cast_array::<f64>(false)?;
    let columns = out.shape()[1];
    if columns == 0 || out.shape()[0] <= 1 {
        return Ok(out);
    }
    {
        let mut writer = out
            .try_readwrite()
            .map_err(|_| PyValueError::new_err("could not borrow the fresh output"))?;
        let data = writer.as_slice_mut()?;
        py.detach(|| {
            let (mut previous, rest) = data.split_at_mut(columns);
            for row in rest.chunks_exact_mut(columns) {
                for (current, &last) in row.iter_mut().zip(previous.iter()) {
                    if !current.is_finite() && last.is_finite() {
                        *current = last;
                    }
                }
                previous = row;
            }
        });
    }
    Ok(out)
}

/// Parallel single-pass validation of optional OHLC bar panels.
#[pyfunction]
fn validate_ohlc(
    py: Python<'_>,
    open: PyReadonlyArray2<'_, f64>,
    high: PyReadonlyArray2<'_, f64>,
    low: PyReadonlyArray2<'_, f64>,
) -> PyResult<()> {
    let (o, h, l) = (open.as_slice()?, high.as_slice()?, low.as_slice()?);
    if !o.is_empty() && !h.is_empty() && !l.is_empty() && (o.len() != h.len() || o.len() != l.len())
    {
        return Err(PyValueError::new_err("invalid OHLC panel lengths"));
    }
    py.detach(|| validate::validate_ohlc(o, h, l))
        .map_err(PyValueError::new_err)
}

type DensePlanOut<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    bool,
    f64,
);

/// Parallel extraction of sparse CSR targets from a dense T×N panel.
#[pyfunction]
#[pyo3(signature = (weights, limits, validate, kind=0))]
fn from_dense<'py>(
    py: Python<'py>,
    weights: PyReadonlyArray2<'py, f64>,
    limits: PyReadonlyArray2<'py, f64>,
    validate: bool,
    kind: u8,
) -> PyResult<DensePlanOut<'py>> {
    if target_kind(kind)?.incremental() && !limits.is_empty() {
        return Err(PyValueError::new_err(
            "limits are incompatible with delta targets",
        ));
    }
    let shape = weights.shape();
    let (t, n) = (shape[0], shape[1]);
    let w = weights.as_slice()?;
    let lim = limits.as_slice()?;
    if !lim.is_empty() && lim.len() != w.len() {
        return Err(PyValueError::new_err(
            "limits: expected the shape of weights",
        ));
    }
    let plan = py
        .detach(|| validate::from_dense(w, lim, t, n, validate))
        .map_err(PyValueError::new_err)?;
    Ok((
        plan.days.into_pyarray(py),
        plan.indptr.into_pyarray(py),
        plan.cols.into_pyarray(py),
        plan.weights.into_pyarray(py),
        plan.limits.into_pyarray(py),
        plan.has_negative,
        plan.max_row_sum,
    ))
}

/// Futures content checks in the original order; shapes are checked in Python.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn validate_futures(
    py: Python<'_>,
    kind: PyReadonlyArray1<'_, u8>,
    multiplier: PyReadonlyArray1<'_, f64>,
    expiry: PyReadonlyArray1<'_, i64>,
    settlement: PyReadonlyArray2<'_, f64>,
    action_cols: PyReadonlyArray1<'_, i64>,
    split: PyReadonlyArray1<'_, f64>,
    dividend: PyReadonlyArray1<'_, f64>,
    delist: PyReadonlyArray2<'_, u8>,
    rates: Vec<(String, PyReadonlyArray2<'_, f64>)>,
) -> PyResult<()> {
    let shape = settlement.shape();
    let (t, n) = (shape[0], shape[1]);
    let kind = kind.as_slice()?;
    let multiplier = multiplier.as_slice()?;
    let expiry = expiry.as_slice()?;
    let settlement = settlement.as_slice()?;
    let (split, dividend, delist) = (split.as_slice()?, dividend.as_slice()?, delist.as_slice()?);
    let rates: Vec<(String, &[f64])> = rates
        .iter()
        .map(|(k, a)| Ok((k.clone(), a.as_slice()?)))
        .collect::<PyResult<_>>()?;
    if kind.len() != n || multiplier.len() != n || expiry.len() != n {
        return Err(PyValueError::new_err("invalid futures argument lengths"));
    }
    let action_cols = action_cols.as_slice()?;
    if action_cols.len() != split.len()
        || action_cols.len() != dividend.len()
        || action_cols.iter().any(|&c| c < 0 || c as usize >= n)
    {
        return Err(PyValueError::new_err("invalid corporate-action columns"));
    }
    if !delist.is_empty() && delist.len() != t * n {
        return Err(PyValueError::new_err("invalid mask length"));
    }
    let message = py.detach(|| -> Option<String> {
        if validate::any_nonbool(kind) {
            return Some("is_future: expected boolean values 0 or 1".into());
        }
        let columns: Vec<usize> = (0..n).filter(|&i| kind[i] != 0).collect();
        if columns
            .iter()
            .any(|&i| !multiplier[i].is_finite() || multiplier[i] <= 0.0)
        {
            return Some("multiplier: futures columns require finite positive values".into());
        }
        if columns
            .iter()
            .any(|&i| expiry[i] < 0 || expiry[i] > t as i64)
        {
            return Some("expiry: futures columns require row indices in [0, T]".into());
        }
        if validate::any_in_columns(settlement, n, &columns, |x: f64| !x.is_finite() || x <= 0.0) {
            return Some("settlement: futures columns require finite positive prices".into());
        }
        if action_cols
            .iter()
            .zip(split)
            .any(|(&c, &s)| kind[c as usize] != 0 && s != 1.0)
        {
            return Some("split: futures columns cannot have corporate actions".into());
        }
        if action_cols
            .iter()
            .zip(dividend)
            .any(|(&c, &d)| kind[c as usize] != 0 && d != 0.0)
        {
            return Some("cash_div: futures columns cannot have corporate actions".into());
        }
        if !delist.is_empty() && validate::any_in_columns(delist, n, &columns, |x: u8| x != 0) {
            return Some("delist: futures columns use expiry, not delisting".into());
        }
        for (name, a) in &rates {
            if validate::any_bad(a, Domain::Nonnegative) {
                return Some(format!("{name}: expected finite nonnegative values"));
            }
        }
        None
    });
    match message {
        Some(m) => Err(PyValueError::new_err(m)),
        None => Ok(()),
    }
}

/// Sparse-plan checks; returns (sorted, has_negative, max_row_sum).
#[pyfunction]
#[pyo3(signature = (days, indptr, cols, weights, validate, kind=0))]
fn check_plan(
    py: Python<'_>,
    days: PyReadonlyArray1<'_, i64>,
    indptr: PyReadonlyArray1<'_, i64>,
    cols: PyReadonlyArray1<'_, i64>,
    weights: PyReadonlyArray1<'_, f64>,
    validate: bool,
    kind: u8,
) -> PyResult<(bool, bool, f64)> {
    target_kind(kind)?;
    let (days, indptr, cols, weights) = (
        days.as_slice()?,
        indptr.as_slice()?,
        cols.as_slice()?,
        weights.as_slice()?,
    );
    let summary = py
        .detach(|| validate::check_plan(days, indptr, cols, weights, validate))
        .map_err(PyValueError::new_err)?;
    Ok((summary.sorted, summary.has_negative, summary.max_row_sum))
}

/// Caller-visible per-security state arrays of a stepped simulation.
struct Arrays {
    shares: Py<PyArray1<f64>>,
    last: Py<PyArray1<f64>>,
    basis: Py<PyArray1<f64>>,
    cost: Py<PyArray1<f64>>,
    peak: Py<PyArray1<f64>>,
    entry: Py<PyArray1<i64>>,
}

/// One simulation advanced a row at a time; identical arithmetic to `run`.
///
/// Market panels are borrowed again on every step (no copy); the small per-day
/// and per-security vectors are copied once at construction. `step` releases
/// the GIL, so different simulators can advance in different threads.
#[pyclass(module = "panelbt._core")]
struct Simulator {
    floats: [Py<PyArray2<f64>>; 8],
    masks: [Py<PyArray2<u8>>; 4],
    vectors: [Vec<f64>; 16],
    scalars: Vec<f64>,
    flags: Vec<bool>,
    first: Vec<i64>,
    first_close: Vec<i64>,
    indptr: Vec<i64>,
    cols: Vec<i64>,
    action_split: Vec<f64>,
    action_div: Vec<f64>,
    kind: Vec<u8>,
    multiplier: Vec<f64>,
    expiry: Vec<i64>,
    panels: Vec<Py<PyArray2<f64>>>,
    t: usize,
    n: usize,
    target_kind: TargetKind,
    validate: bool,
    context: (bool, bool),
    future_mask: Vec<bool>,
    rule_arrays: Vec<Py<PyArray1<f64>>>,
    rule_terms: Option<RuleTerms>,
    portfolio: Option<PortfolioRules>,
    /// Digest of the market panels, computed by the Python layer.
    market_digest: Vec<u8>,
    action_index_validated: bool,
    stepper: Stepper,
    arrays: Arrays,
}

type FutureSpec<'py> = (
    PyReadonlyArray1<'py, u8>,
    PyReadonlyArray1<'py, f64>,
    PyReadonlyArray1<'py, i64>,
    Vec<Bound<'py, PyArray2<f64>>>,
);

/// Borrow every market panel of `sim` read-only on the stack (zero heap Vec
/// allocations on spot markets) and call `f` with the market, settings and
/// the remaining mutable parts.
macro_rules! with_market {
    ($py:expr, $sim:expr, |$m:ident, $s:ident, $stepper:ident, $arrays:ident| $body:expr) => {{
        let Simulator {
            floats,
            masks,
            vectors,
            scalars,
            flags,
            first,
            first_close,
            indptr,
            cols,
            action_split,
            action_div,
            kind,
            multiplier,
            expiry,
            panels,
            t,
            n,
            rule_arrays,
            rule_terms,
            portfolio,
            action_index_validated,
            stepper: $stepper,
            arrays: $arrays,
            ..
        } = $sim;
        let fr = [
            floats[0]
                .bind($py)
                .try_readonly()
                .map_err(|e| PyValueError::new_err(e.to_string()))?,
            floats[1]
                .bind($py)
                .try_readonly()
                .map_err(|e| PyValueError::new_err(e.to_string()))?,
            floats[2]
                .bind($py)
                .try_readonly()
                .map_err(|e| PyValueError::new_err(e.to_string()))?,
            floats[3]
                .bind($py)
                .try_readonly()
                .map_err(|e| PyValueError::new_err(e.to_string()))?,
            floats[4]
                .bind($py)
                .try_readonly()
                .map_err(|e| PyValueError::new_err(e.to_string()))?,
            floats[5]
                .bind($py)
                .try_readonly()
                .map_err(|e| PyValueError::new_err(e.to_string()))?,
            floats[6]
                .bind($py)
                .try_readonly()
                .map_err(|e| PyValueError::new_err(e.to_string()))?,
            floats[7]
                .bind($py)
                .try_readonly()
                .map_err(|e| PyValueError::new_err(e.to_string()))?,
        ];
        let mr = [
            masks[0]
                .bind($py)
                .try_readonly()
                .map_err(|e| PyValueError::new_err(e.to_string()))?,
            masks[1]
                .bind($py)
                .try_readonly()
                .map_err(|e| PyValueError::new_err(e.to_string()))?,
            masks[2]
                .bind($py)
                .try_readonly()
                .map_err(|e| PyValueError::new_err(e.to_string()))?,
            masks[3]
                .bind($py)
                .try_readonly()
                .map_err(|e| PyValueError::new_err(e.to_string()))?,
        ];
        let pr: Vec<PyReadonlyArray2<'_, f64>> = if panels.is_empty() {
            Vec::new()
        } else {
            panels
                .iter()
                .map(|a| a.bind($py).try_readonly())
                .collect::<Result<_, _>>()
                .map_err(|e| PyValueError::new_err(e.to_string()))?
        };
        let fs = [
            fr[0].as_slice()?,
            fr[1].as_slice()?,
            fr[2].as_slice()?,
            fr[3].as_slice()?,
            fr[4].as_slice()?,
            fr[5].as_slice()?,
            fr[6].as_slice()?,
            fr[7].as_slice()?,
        ];
        let ms = [
            mr[0].as_slice()?,
            mr[1].as_slice()?,
            mr[2].as_slice()?,
            mr[3].as_slice()?,
        ];
        let ps: Vec<&[f64]> = if pr.is_empty() {
            Vec::new()
        } else {
            pr.iter().map(|x| x.as_slice()).collect::<Result<_, _>>()?
        };
        let vs: [&[f64]; 16] = std::array::from_fn(|k| vectors[k].as_slice());
        let rr: Vec<PyReadonlyArray1<'_, f64>> = if rule_arrays.is_empty() {
            Vec::new()
        } else {
            rule_arrays
                .iter()
                .map(|a| a.bind($py).try_readonly())
                .collect::<Result<_, _>>()
                .map_err(|e| PyValueError::new_err(e.to_string()))?
        };
        let rs: Vec<&[f64]> = if rr.is_empty() {
            Vec::new()
        } else {
            rr.iter().map(|x| x.as_slice()).collect::<Result<_, _>>()?
        };
        #[allow(unused_mut)]
        let ($m, mut $s) = assemble(
            *t,
            *n,
            &fs,
            &ms,
            vs,
            scalars,
            flags,
            first,
            first_close,
            indptr,
            cols,
            action_split,
            action_div,
            kind,
            multiplier,
            expiry,
            &ps,
            !*action_index_validated,
        )?;
        $s.portfolio_rules = portfolio.as_ref();
        if let Some(terms) = *rule_terms {
            $s.rules = Some(rules(*t, *n, &rs, terms)?);
        }
        $body
    }};
}

macro_rules! with_vectors {
    ($py:expr, $arrays:expr, |$v:ident| $body:expr) => {{
        let mut a = $arrays
            .shares
            .bind($py)
            .try_readwrite()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let mut b = $arrays
            .last
            .bind($py)
            .try_readwrite()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let mut c = $arrays
            .basis
            .bind($py)
            .try_readwrite()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let mut d = $arrays
            .cost
            .bind($py)
            .try_readwrite()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let mut e = $arrays
            .peak
            .bind($py)
            .try_readwrite()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let mut f = $arrays
            .entry
            .bind($py)
            .try_readwrite()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let $v = Vectors {
            shares: a.as_slice_mut()?,
            last: b.as_slice_mut()?,
            basis: c.as_slice_mut()?,
            cost: d.as_slice_mut()?,
            peak: e.as_slice_mut()?,
            entry: f.as_slice_mut()?,
        };
        $body
    }};
}

impl Simulator {
    /// Fingerprint of the inputs a snapshot must be restored against.
    fn header(&self, py: Python<'_>, market_digest: &[u8]) -> PyResult<Vec<u64>> {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut mix = |x: u64| {
            for b in x.to_le_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x100_0000_01b3);
            }
        };
        for (i, v) in self.vectors.iter().enumerate() {
            if i != 6 && i != 7 && v.len() == 1 {
                let bits = v[0].to_bits();
                for _ in 0..self.t {
                    mix(bits);
                }
            } else {
                for x in v {
                    mix(x.to_bits());
                }
            }
        }
        for x in &self.scalars {
            mix(x.to_bits());
        }
        for &f in &self.flags {
            mix(u64::from(f));
        }
        mix(market_digest.len() as u64);
        for &b in market_digest {
            mix(u64::from(b));
        }
        if let Some(r) = self.rule_terms {
            for x in [
                r.0 as u64,
                u64::from(r.1),
                u64::from(r.2),
                r.3 as u64,
                u64::from(r.4),
                u64::from(r.5),
                u64::from(r.6),
                u64::from(r.7),
            ] {
                mix(x);
            }
            // Every rule percentage cell (stop, take, trail), with its length;
            // the open/high/low panels are market data and not fingerprinted.
            for a in self.rule_arrays.iter().skip(3) {
                let a = a
                    .bind(py)
                    .try_readonly()
                    .map_err(|e| PyValueError::new_err(e.to_string()))?;
                let a = a.as_slice()?;
                mix(a.len() as u64);
                for x in a {
                    mix(x.to_bits());
                }
            }
        } else {
            mix(u64::MAX);
        }
        if let Some(r) = &self.portfolio {
            let mut data = Vec::new();
            r.fingerprint(&mut data);
            for byte in data {
                mix(u64::from(byte));
            }
        }
        Ok(vec![
            2,
            self.t as u64,
            self.n as u64,
            u64::from(!self.kind.is_empty()),
            self.target_kind as u64,
            h,
        ])
    }
}

#[pymethods]
impl Simulator {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new<'py>(
        py: Python<'py>,
        floats: Vec<Bound<'py, PyArray2<f64>>>,
        masks: Vec<Bound<'py, PyArray2<u8>>>,
        vectors: Vec<PyReadonlyArray1<'py, f64>>,
        scalars: Vec<f64>,
        flags: Vec<bool>,
        first_delist: PyReadonlyArray1<'py, i64>,
        actions: PreparedActions<'py>,
        future: FutureSpec<'py>,
        target_kind_code: u8,
        context: (bool, bool),
        validate: bool,
        rule_spec: Option<(Vec<Bound<'py, PyArray1<f64>>>, RuleTerms)>,
        market_digest: Vec<u8>,
        portfolio_spec: Option<PortfolioSpec>,
    ) -> PyResult<Self> {
        if floats.len() != 8 || masks.len() != 4 || vectors.len() != 16 {
            return Err(PyValueError::new_err("invalid internal argument lengths"));
        }
        let shape = floats[0].shape();
        let (t, n) = (shape[0], shape[1]);
        let kind = future.0.as_slice()?.to_vec();
        let floats_arr: [Py<PyArray2<f64>>; 8] = floats
            .into_iter()
            .map(|a| a.unbind())
            .collect::<Vec<_>>()
            .try_into()
            .map_err(|_| PyValueError::new_err("invalid internal argument lengths"))?;
        let masks_arr: [Py<PyArray2<u8>>; 4] = masks
            .into_iter()
            .map(|a| a.unbind())
            .collect::<Vec<_>>()
            .try_into()
            .map_err(|_| PyValueError::new_err("invalid internal argument lengths"))?;
        let vectors_arr: [Vec<f64>; 16] = vectors
            .iter()
            .map(|v| Ok(v.as_slice()?.to_vec()))
            .collect::<PyResult<Vec<_>>>()?
            .try_into()
            .map_err(|_| PyValueError::new_err("invalid internal argument lengths"))?;
        let mut sim = Simulator {
            floats: floats_arr,
            masks: masks_arr,
            vectors: vectors_arr,
            scalars,
            flags,
            first: first_delist.as_slice()?.to_vec(),
            first_close: actions.2.as_slice()?.to_vec(),
            indptr: actions.0.as_slice()?.to_vec(),
            cols: actions.1.as_slice()?.to_vec(),
            action_split: actions.3.as_slice()?.to_vec(),
            action_div: actions.4.as_slice()?.to_vec(),
            future_mask: kind.iter().map(|&x| x != 0).collect(),
            kind,
            multiplier: future.1.as_slice()?.to_vec(),
            expiry: future.2.as_slice()?.to_vec(),
            panels: future.3.iter().map(|a| a.clone().unbind()).collect(),
            t,
            n,
            target_kind: target_kind(target_kind_code)?,
            validate,
            context,
            rule_arrays: rule_spec
                .as_ref()
                .map(|(a, _)| a.iter().map(|x| x.clone().unbind()).collect())
                .unwrap_or_default(),
            rule_terms: rule_spec.as_ref().map(|x| x.1),
            market_digest,
            portfolio: portfolio_spec.map(portfolio_rules).transpose()?,
            action_index_validated: false,
            stepper: Stepper::new_empty(),
            arrays: Arrays {
                shares: PyArray1::zeros(py, n, false).unbind(),
                last: PyArray1::zeros(py, n, false).unbind(),
                basis: PyArray1::zeros(py, n, false).unbind(),
                cost: PyArray1::zeros(py, n, false).unbind(),
                peak: PyArray1::zeros(py, n, false).unbind(),
                entry: PyArray1::from_vec(py, vec![-1i64; n]).unbind(),
            },
        };
        let kind = sim.target_kind;
        with_market!(py, &mut sim, |m, s, stepper, arrays| {
            check_target_market(kind, &m, &s).map_err(PyValueError::new_err)?;
            *stepper = Stepper::new(&m, &s);
            with_vectors!(py, arrays, |v| stepper.begin(v, &m, &s));
        });
        sim.action_index_validated = true;
        Ok(sim)
    }

    /// Trade and close the current row with an optional target row, then
    /// open the next row. Returns that day's daily metric values.
    #[pyo3(signature = (cols=None, weights=None, limits=None, flow=None))]
    fn step<'py>(
        &mut self,
        py: Python<'py>,
        cols: Option<PyReadonlyArray1<'_, i64>>,
        weights: Option<PyReadonlyArray1<'_, f64>>,
        limits: Option<PyReadonlyArray1<'_, f64>>,
        flow: Option<f64>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        if let Some(error) = &self.stepper.core.out.error {
            return Err(PyValueError::new_err(error.clone()));
        }
        let day = self.stepper.day;
        if day >= self.t {
            return Err(PyValueError::new_err(
                "simulation finished: every row has been stepped",
            ));
        }
        let (c, w) = match (&cols, &weights) {
            (Some(c), Some(w)) => (Some(c.as_slice()?), Some(w.as_slice()?)),
            (None, None) => (None, None),
            _ => {
                return Err(PyValueError::new_err(
                    "cols and weights must be given together",
                ));
            }
        };
        if let (Some(c), Some(w)) = (c, w) {
            if c.len() != w.len() {
                return Err(PyValueError::new_err(
                    "cols/weights: expected equal lengths",
                ));
            }
            if c.iter().any(|&x| x < 0 || x as usize >= self.n) {
                return Err(PyValueError::new_err(format!(
                    "cols: expected index < N={}",
                    self.n
                )));
            }
            if c.windows(2).any(|x| x[0] >= x[1]) {
                return Err(PyValueError::new_err(
                    "cols: expected sorted unique columns",
                ));
            }
            if self.validate && validate::any_bad(w, Domain::Finite) {
                return Err(PyValueError::new_err("weights: expected finite targets"));
            }
            let ctx = Context {
                t: self.t,
                n: self.n,
                future: &self.future_mask,
                allow_short: self.context.0,
                cash_weights: self.context.1,
            };
            validate::check_context(
                &[day as i64],
                &[0, c.len() as i64],
                c,
                w,
                self.target_kind,
                self.validate,
                &ctx,
            )
            .map_err(PyValueError::new_err)?;
        }
        if limits.is_some() && self.target_kind.incremental() {
            return Err(PyValueError::new_err(
                "limits are incompatible with delta targets",
            ));
        }
        let lim: &[f64] = match &limits {
            Some(x) => x.as_slice()?,
            None => &[],
        };
        if !lim.is_empty() {
            if self.rule_terms.is_none() {
                return Err(PyValueError::new_err(
                    "limits: limit targets require Config(rules=Rules(...))",
                ));
            }
            if c.is_none_or(|c| c.len() != lim.len()) {
                return Err(PyValueError::new_err(
                    "limits: expected one limit per target entry",
                ));
            }
            if lim.iter().any(|&x| x.is_infinite() || x <= 0.0) {
                return Err(PyValueError::new_err(
                    "limits: expected positive limit prices or NaN",
                ));
            }
        }
        let row = c.zip(w).map(|(cols, weights)| Row {
            cols,
            weights,
            limits: lim,
        });
        let shares = self.target_kind;
        let t = self.t;
        let has_crypto = self.panels.len() == 16;
        with_market!(py, self, |m, s, stepper, arrays| {
            with_vectors!(py, arrays, |v| {
                if let Some(flow) = flow {
                    stepper
                        .apply_flow(flow, v.shares, v.last, &m, &s)
                        .map_err(PyValueError::new_err)?;
                }
                py.detach(|| stepper.step(v, row, shares, &m, &s));
            });
            if let Some(error) = &stepper.core.out.error {
                return Err(PyValueError::new_err(error.clone()));
            }
            let d = &stepper.core.out.daily;
            let n_daily = if has_crypto {
                d.len() / t
            } else {
                30.min(d.len() / t)
            };
            let w_pair = stepper
                .core
                .out
                .wallet
                .as_ref()
                .map(|w| [w.balances[day], w.unrealized_rows[day]]);
            let total = 1 + n_daily + usize::from(w_pair.is_some()) * 2;
            PyTuple::new(
                py,
                (0..total).map(|idx| {
                    if idx == 0 {
                        day.into_pyobject(py).unwrap().into_any()
                    } else if idx <= n_daily {
                        d[(idx - 1) * t + day].into_pyobject(py).unwrap().into_any()
                    } else {
                        w_pair.unwrap()[idx - 1 - n_daily]
                            .into_pyobject(py)
                            .unwrap()
                            .into_any()
                    }
                }),
            )
        })
    }

    /// (next row, cash, last-close equity, margin call due, bankrupt).
    fn scalars(&self) -> (usize, f64, f64, bool, bool) {
        let c = &self.stepper.core;
        (
            self.stepper.day,
            self.stepper.cash,
            c.equity(),
            c.margin_call(),
            c.bankrupt(),
        )
    }

    /// Read-only collateral check using caller-supplied reference prices.
    fn opening_feasible(
        &mut self,
        py: Python<'_>,
        targets: PyReadonlyArray1<'_, f64>,
        prices: PyReadonlyArray1<'_, f64>,
        flow: f64,
    ) -> PyResult<bool> {
        let targets = targets.as_slice()?;
        let prices = prices.as_slice()?;
        if targets.len() != self.n
            || prices.len() != self.n
            || !flow.is_finite()
            || targets.iter().any(|q| !q.is_finite() || q.fract() != 0.0)
        {
            return Err(PyValueError::new_err(
                "opening_feasible: expected N finite contract targets/prices and finite flow",
            ));
        }
        with_market!(py, self, |m, _s, stepper, arrays| {
            if stepper.core.out.wallet.is_none() {
                return Err(PyValueError::new_err(
                    "opening_feasible requires an available liquidation wallet ledger",
                ));
            }
            if stepper.day >= m.t {
                return Err(PyValueError::new_err(
                    "opening_feasible: simulator finished",
                ));
            }
            let shares = arrays.shares.bind(py).readonly();
            let basis = arrays.basis.bind(py).readonly();
            let held = shares.as_slice()?;
            if prices.iter().enumerate().any(|(i, p)| {
                (held[i] != 0.0 || targets[i] != 0.0) && (!p.is_finite() || *p <= 0.0)
            }) {
                return Err(PyValueError::new_err(
                    "opening_feasible: held/target columns need positive finite reference prices",
                ));
            }
            Ok(!stepper.core.bankrupt()
                && panelbt_core::crypto::opening_feasible(
                    stepper.day,
                    stepper.cash + flow,
                    held,
                    basis.as_slice()?,
                    targets,
                    prices,
                    &m,
                ))
        })
    }

    /// Wallet fields use the prepared boundary, never this row's mark_open.
    #[allow(clippy::type_complexity)]
    fn wallet<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyResult<(
        Option<f64>,
        Option<f64>,
        f64,
        Bound<'py, PyArray1<f64>>,
        f64,
        f64,
    )> {
        with_market!(py, self, |m, s, stepper, arrays| {
            if m.futures
                .as_ref()
                .is_some_and(|f| f.crypto.as_ref().is_some_and(|c| c.liquidation()))
                && stepper.core.out.wallet.is_none()
            {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "wallet ledger unavailable after legacy snapshot restore",
                ));
            }
            let shares = arrays.shares.bind(py).readonly();
            let last = arrays.last.bind(py).readonly();
            let q = shares.as_slice()?;
            let mut nominal = 0.0;
            let mut initial = 0.0;
            if let Some(f) = &m.futures {
                let mark_row = stepper.day.saturating_sub(1).min(m.t - 1);
                let rule_row = stepper.day.min(m.t - 1);
                for &i in &stepper.book_held {
                    let value = q[i].abs() * f.multiplier[i] * f.settlement[mark_row * m.n + i];
                    nominal += value;
                    let r = if f.margin_rate.len() == 1 {
                        f.margin_rate[0]
                    } else if f.margin_rate.len() == m.n {
                        f.margin_rate[i]
                    } else {
                        f.margin_rate[rule_row * m.n + i]
                    };
                    initial += value * r;
                }
            }
            let transferable = stepper.transferable(q, last.as_slice()?, &m, &s);
            let w = stepper.core.out.wallet.as_ref();
            Ok((
                w.map(|w| w.balance),
                w.map(|w| w.unrealized),
                transferable,
                w.map_or_else(Vec::new, |w| w.entry.clone())
                    .into_pyarray(py),
                nominal,
                initial,
            ))
        })
    }

    /// Combined state query (scalars + pending + wallet) in one PyO3 boundary
    /// crossing; skips market panel borrowing entirely for spot-only accounts.
    #[allow(clippy::type_complexity)]
    fn state_info<'py>(
        &mut self,
        py: Python<'py>,
        legacy_wallet: bool,
    ) -> PyResult<(
        (usize, f64, f64, bool, bool),
        (
            Option<Bound<'py, PyArray1<i64>>>,
            Option<Bound<'py, PyArray1<f64>>>,
        ),
        (
            Option<f64>,
            Option<f64>,
            f64,
            Option<Bound<'py, PyArray1<f64>>>,
            f64,
            f64,
        ),
    )> {
        let day = self.stepper.day;
        let cash = self.stepper.cash;
        let equity = self.stepper.core.equity();
        let call = self.stepper.core.margin_call();
        let bankrupt = self.stepper.core.bankrupt();
        let p = self.stepper.core.pending();
        let pending = if p.is_empty() {
            (None, None)
        } else {
            (
                Some(
                    p.iter()
                        .map(|x| x.0 as i64)
                        .collect::<Vec<_>>()
                        .into_pyarray(py),
                ),
                Some(p.iter().map(|x| x.1).collect::<Vec<_>>().into_pyarray(py)),
            )
        };
        let scalars = (day, cash, equity, call, bankrupt);
        if legacy_wallet {
            return Ok((scalars, pending, (None, None, 0.0, None, 0.0, 0.0)));
        }
        if self.kind.is_empty() {
            // Spot-only fast path: transferable never reads market panels.
            let fm_before = self.stepper.core.fm_before();
            let transferable = if !self.flags[2] || self.flags[4] {
                (cash - fm_before).max(0.0)
            } else {
                let shares = self.arrays.shares.bind(py).readonly();
                let last = self.arrays.last.bind(py).readonly();
                let q = shares.as_slice()?;
                let lp = last.as_slice()?;
                let restricted: f64 = self
                    .stepper
                    .held
                    .iter()
                    .map(|&i| (-q[i]).max(0.0) * lp[i])
                    .sum();
                (cash - restricted - fm_before).max(0.0)
            };
            return Ok((scalars, pending, (None, None, transferable, None, 0.0, 0.0)));
        }
        let wallet_info = with_market!(py, self, |m, s, stepper, arrays| {
            if m.futures
                .as_ref()
                .is_some_and(|f| f.crypto.as_ref().is_some_and(|c| c.liquidation()))
                && stepper.core.out.wallet.is_none()
            {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "wallet ledger unavailable after legacy snapshot restore",
                ));
            }
            let shares = arrays.shares.bind(py).readonly();
            let last = arrays.last.bind(py).readonly();
            let q = shares.as_slice()?;
            let mut nominal = 0.0;
            let mut initial = 0.0;
            if let Some(f) = &m.futures {
                let mark_row = stepper.day.saturating_sub(1).min(m.t - 1);
                let rule_row = stepper.day.min(m.t - 1);
                for &i in &stepper.book_held {
                    let value = q[i].abs() * f.multiplier[i] * f.settlement[mark_row * m.n + i];
                    nominal += value;
                    let r = if f.margin_rate.len() == 1 {
                        f.margin_rate[0]
                    } else if f.margin_rate.len() == m.n {
                        f.margin_rate[i]
                    } else {
                        f.margin_rate[rule_row * m.n + i]
                    };
                    initial += value * r;
                }
            }
            let transferable = stepper.transferable(q, last.as_slice()?, &m, &s);
            let w = stepper.core.out.wallet.as_ref();
            Ok::<_, PyErr>((
                w.map(|w| w.balance),
                w.map(|w| w.unrealized),
                transferable,
                w.map(|w| w.entry.clone().into_pyarray(py)),
                nominal,
                initial,
            ))
        })?;
        Ok((scalars, pending, wallet_info))
    }

    /// Copy only the live columns. Both native books are already sparse.
    fn held_cols<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        let mut cols: Vec<_> = self
            .stepper
            .held
            .iter()
            .chain(&self.stepper.book_held)
            .map(|&i| i as i64)
            .collect();
        if !self.stepper.book_held.is_empty() && !self.stepper.held.is_empty() {
            cols.sort_unstable();
        }
        cols.into_pyarray(py)
    }

    /// Carried blocked orders as (columns, targets) arrays.
    fn pending<'py>(
        &self,
        py: Python<'py>,
    ) -> (Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<f64>>) {
        let p = self.stepper.core.pending();
        (
            p.iter()
                .map(|x| x.0 as i64)
                .collect::<Vec<_>>()
                .into_pyarray(py),
            p.iter().map(|x| x.1).collect::<Vec<_>>().into_pyarray(py),
        )
    }

    /// The live state arrays: shares, last, futures basis, cost, peak, entry.
    #[allow(clippy::type_complexity)]
    fn arrays<'py>(
        &self,
        py: Python<'py>,
    ) -> (
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<i64>>,
    ) {
        let a = &self.arrays;
        (
            a.shares.bind(py).clone(),
            a.last.bind(py).clone(),
            a.basis.bind(py).clone(),
            a.cost.bind(py).clone(),
            a.peak.bind(py).clone(),
            a.entry.bind(py).clone(),
        )
    }

    fn result<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        if self.stepper.day < self.t {
            return Err(PyValueError::new_err(format!(
                "simulation unfinished: {} of {} rows stepped",
                self.stepper.day, self.t
            )));
        }
        let shares = self
            .arrays
            .shares
            .bind(py)
            .try_readonly()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let last = self
            .arrays
            .last
            .bind(py)
            .try_readonly()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let out = self.stepper.result(
            shares.as_slice()?,
            last.as_slice()?,
            self.rule_terms.is_some(),
        );
        output_dict(py, out, self.t, self.n)
    }

    #[pyo3(signature = (digest=None))]
    fn snapshot<'py>(
        &mut self,
        py: Python<'py>,
        digest: Option<&[u8]>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        if let Some(error) = &self.stepper.core.out.error {
            return Err(PyValueError::new_err(error.clone()));
        }
        let header = self.header(py, digest.unwrap_or(&self.market_digest))?;
        let stepper = &self.stepper;
        let out = &stepper.core.out;
        // The final bytes are zero-initialized by PyO3. Avoid paying for a
        // second pass over a large trade log to skip a small panel copy.
        let cells = out.daily.len() + out.positions.as_ref().map_or(0, Vec::len);
        if cells >= 131_072
            && cells
                >= 9 * out.trades.as_ref().map_or(0, Vec::len)
                    + 2 * out.sparse_positions.as_ref().map_or(0, |p| p.shares.len())
                    + 8 * self.n
        {
            let parts = with_vectors!(py, self.arrays, |v| stepper.snapshot_parts(&header, &v));
            let len = parts
                .encoded_len()
                .ok_or_else(|| PyValueError::new_err("snapshot: too large"))?;
            return PyBytes::new_with(py, len, |dst| {
                parts.write_to(dst).map_err(PyValueError::new_err)
            });
        }
        let blob = with_vectors!(py, self.arrays, |v| stepper.encode(&header, &v));
        Ok(PyBytes::new(py, &blob))
    }

    #[pyo3(signature = (blob, digest=None))]
    fn load(&mut self, py: Python<'_>, blob: &[u8], digest: Option<&[u8]>) -> PyResult<()> {
        let header = self.header(py, digest.unwrap_or(&self.market_digest))?;
        // decode validates the full payload before it changes either owner.
        with_vectors!(py, self.arrays, |v| self.stepper.decode(blob, &header, v))
            .map_err(PyValueError::new_err)
    }
}

/// Small import-time probes; no detached call or Python callback is needed.
#[pyfunction]
fn _numpy_sums<'py>(
    py: Python<'py>,
    probes: Vec<PyReadonlyArray1<'py, f64>>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let sums = probes
        .iter()
        .map(|p| Ok(panelbt_core::weights::sum(p.as_slice()?)))
        .collect::<PyResult<Vec<_>>>()?;
    Ok(sums.into_pyarray(py))
}

#[pymodule(name = "_core")]
fn panelbt_ext(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(_numpy_sums, m)?)?;
    m.add_function(wrap_pyfunction!(group_weights::run_group_weights, m)?)?;
    m.add_function(wrap_pyfunction!(group_weights::holding_intervals, m)?)?;
    m.add_class::<group_weights::ExposureCache>()?;
    m.add_function(wrap_pyfunction!(weights::run_weights_batch, m)?)?;
    m.add_function(wrap_pyfunction!(simulate_futures_products, m)?)?;
    m.add_function(wrap_pyfunction!(simulate_futures_products_batch, m)?)?;
    m.add_function(wrap_pyfunction!(run, m)?)?;
    m.add_function(wrap_pyfunction!(run_batch, m)?)?;
    m.add_function(wrap_pyfunction!(run_batch_summary, m)?)?;
    m.add_function(wrap_pyfunction!(prepare_market, m)?)?;
    m.add_function(wrap_pyfunction!(extract_actions, m)?)?;
    m.add_function(wrap_pyfunction!(replace_nan, m)?)?;
    m.add_function(wrap_pyfunction!(_fill_forward, m)?)?;
    m.add_function(wrap_pyfunction!(validate_ohlc, m)?)?;
    m.add_function(wrap_pyfunction!(permissions::fill_permissions, m)?)?;
    m.add_function(wrap_pyfunction!(from_dense, m)?)?;
    m.add_function(wrap_pyfunction!(validate_futures, m)?)?;
    m.add_function(wrap_pyfunction!(validate_crypto, m)?)?;
    m.add_function(wrap_pyfunction!(check_plan, m)?)?;
    m.add_class::<Simulator>()?;
    m.add("VALIDATION_CHUNK", validate::CHUNK)?;
    m.add("BUILD_MARKER", panelbt_core::BUILD_MARKER)?;
    m.add("SOURCE_SHA256", env!("PANELBT_SOURCE_SHA256"))?;
    Ok(())
}
