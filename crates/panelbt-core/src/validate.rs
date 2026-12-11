//! Content validation and market preparation, parallel over fixed chunks.
//!
//! Every check reports only whether *some* value is invalid; messages carry no
//! position, so the scan may stop at the first bad chunk any thread finds.
//! Structural checks that protect memory safety live in the binding and run
//! whether or not content validation is requested.
use rayon::prelude::*;

/// Elements per parallel scan chunk. Tests place bad values on both sides of
/// these boundaries.
pub const CHUNK: usize = 1 << 14;

#[derive(Clone, Copy, Debug)]
pub enum Domain {
    /// Finite positive or NaN (prices).
    PositiveOrNan,
    /// Finite nonnegative or NaN (volume).
    NonnegativeOrNan,
    /// Finite positive (split multipliers).
    Positive,
    /// Finite nonnegative (dividends, rates).
    Nonnegative,
    /// Any finite value (target weights).
    Finite,
}

#[inline]
fn bad(x: f64, d: Domain) -> bool {
    match d {
        Domain::PositiveOrNan => x.is_infinite() || x <= 0.0,
        Domain::NonnegativeOrNan => x.is_infinite() || x < 0.0,
        Domain::Positive => !x.is_finite() || x <= 0.0,
        Domain::Nonnegative => !x.is_finite() || x < 0.0,
        Domain::Finite => !x.is_finite(),
    }
}

/// Inputs of at most one chunk are scanned on the calling thread: for small
/// plans the thread fan-out costs more than the scan.
pub const SERIAL: usize = CHUNK;

/// Scan `a` in `CHUNK`-sized pieces, in parallel when there is more than one.
fn any_chunk<T: Sync>(a: &[T], test: impl Fn(&[T]) -> bool + Sync + Send) -> bool {
    if a.len() <= SERIAL {
        a.chunks(CHUNK).any(test)
    } else {
        a.par_chunks(CHUNK).any(test)
    }
}

/// True when any value lies outside the domain.
pub fn any_bad(a: &[f64], d: Domain) -> bool {
    any_chunk(a, |c| c.iter().any(|&x| bad(x, d)))
}

/// Boolean panels are read as bytes; anything other than 0 or 1 is invalid.
pub fn any_nonbool(a: &[u8]) -> bool {
    any_chunk(a, |c| c.iter().any(|&x| x > 1))
}

/// True when any cell of the listed columns fails `test`.
pub fn any_in_columns<T: Copy + Sync>(
    a: &[T],
    n: usize,
    columns: &[usize],
    test: impl Fn(T) -> bool + Sync,
) -> bool {
    if columns.is_empty() || n == 0 {
        return false;
    }
    let rows = (CHUNK / n).max(1);
    let scan = |block: &[T]| {
        block
            .chunks(n)
            .any(|row| columns.iter().any(|&i| test(row[i])))
    };
    if a.len() <= SERIAL {
        a.chunks(rows * n).any(scan)
    } else {
        a.par_chunks(rows * n).any(scan)
    }
}

/// First row with a nonzero delist byte per column; `t` when never delisted.
pub fn first_delist(delist: &[u8], t: usize, n: usize) -> Vec<i64> {
    scan_delist(delist, t, n, false).0
}

/// Fused delist validation (`x <= 1`) and `first_delist` scan in one pass.
/// Returns `(first_delist, has_invalid_byte)` so callers can preserve field error precedence.
pub fn scan_delist(delist: &[u8], t: usize, n: usize, validate: bool) -> (Vec<i64>, bool) {
    let t_i64 = t as i64;
    if delist.is_empty() || n == 0 {
        return (vec![t_i64; n], false);
    }
    let rows = (t / (rayon::current_num_threads() * 2).max(1)).max((CHUNK / n).max(1));
    let scan_block = |(block, cells): (usize, &[u8])| {
        let mut first = vec![t_i64; n];
        let mut bad = false;
        for (r, row) in cells.chunks(n).enumerate() {
            // Fast SIMD-friendly check: almost all rows in delist masks are all zero.
            if row.iter().all(|&x| x == 0) {
                continue;
            }
            let day = (block * rows + r) as i64;
            for (i, &x) in row.iter().enumerate() {
                if x != 0 {
                    if validate && x > 1 {
                        bad = true;
                    }
                    if first[i] == t_i64 {
                        first[i] = day;
                    }
                }
            }
        }
        (first, bad)
    };
    if delist.len() <= SERIAL {
        scan_block((0, delist))
    } else {
        delist
            .par_chunks(rows * n)
            .enumerate()
            .map(scan_block)
            .reduce(
                || (vec![t_i64; n], false),
                |(mut a, ba), (b, bb)| {
                    for (x, y) in a.iter_mut().zip(b) {
                        *x = (*x).min(y);
                    }
                    (a, ba || bb)
                },
            )
    }
}

/// First row with a finite close price per column; `t` when never finite.
pub fn first_close(close: &[f64], t: usize, n: usize) -> Vec<i64> {
    scan_close(close, t, n, false).unwrap()
}

/// Fused close validation (`PositiveOrNan`) and `first_close` scan in one pass.
pub fn scan_close(
    close: &[f64],
    t: usize,
    n: usize,
    validate: bool,
) -> Result<Vec<i64>, &'static str> {
    let t_i64 = t as i64;
    if close.is_empty() || n == 0 {
        return Ok(vec![t_i64; n]);
    }
    let rows = (t / (rayon::current_num_threads() * 2).max(1)).max((CHUNK / n).max(1));
    let scan_block = |(block, cells): (usize, &[f64])| {
        let mut first = vec![t_i64; n];
        let mut bad = false;
        let mut remaining = n;
        for (r, row) in cells.chunks(n).enumerate() {
            let day = (block * rows + r) as i64;
            if validate {
                if remaining > 0 {
                    for (i, &x) in row.iter().enumerate() {
                        if x.is_infinite() || x <= 0.0 {
                            bad = true;
                        }
                        if first[i] == t_i64 && x.is_finite() {
                            first[i] = day;
                            remaining -= 1;
                        }
                    }
                } else if row.iter().any(|&x| x.is_infinite() || x <= 0.0) {
                    bad = true;
                }
            } else {
                if remaining == 0 {
                    break;
                }
                for (i, &x) in row.iter().enumerate() {
                    if first[i] == t_i64 && x.is_finite() {
                        first[i] = day;
                        remaining -= 1;
                    }
                }
            }
        }
        (first, bad)
    };
    let (first, bad) = if close.len() <= SERIAL {
        scan_block((0, close))
    } else {
        close
            .par_chunks(rows * n)
            .enumerate()
            .map(scan_block)
            .reduce(
                || (vec![t_i64; n], false),
                |(mut a, ba), (b, bb)| {
                    for (x, y) in a.iter_mut().zip(b) {
                        *x = (*x).min(y);
                    }
                    (a, ba || bb)
                },
            )
    };
    if bad {
        Err("close: expected finite positive values or NaN")
    } else {
        Ok(first)
    }
}

/// Sorted non-neutral corporate actions, before union with first delist dates.
#[derive(Debug, Default)]
pub struct ActionRows {
    pub days: Vec<i64>,
    pub cols: Vec<i64>,
    pub splits: Vec<f64>,
    pub dividends: Vec<f64>,
}

fn check_action_values(splits: &[f64], dividends: &[f64]) -> Result<(), &'static str> {
    if splits.iter().any(|x| !x.is_finite() || *x <= 0.0) {
        return Err("split: expected finite positive values");
    }
    if dividends.iter().any(|x| !x.is_finite() || *x < 0.0) {
        return Err("cash_div: expected finite nonnegative values");
    }
    Ok(())
}

/// Scan contiguous row blocks in parallel. Only event cells leave each worker.
pub fn extract_actions(
    split: &[f64],
    dividend: &[f64],
    t: usize,
    n: usize,
    nan_as_none: bool,
    validate: bool,
) -> Result<ActionRows, &'static str> {
    if n == 0 || (split.is_empty() && dividend.is_empty()) {
        return Ok(ActionRows::default());
    }
    let block_rows = (CHUNK / n).max(1);
    let scan = |rows: std::ops::Range<usize>| {
        let mut out = ActionRows::default();
        for day in rows {
            let base = day * n;
            for col in 0..n {
                let s = if split.is_empty() {
                    1.0
                } else {
                    split[base + col]
                };
                let d = if dividend.is_empty() {
                    0.0
                } else {
                    dividend[base + col]
                };
                let s = if nan_as_none && s.is_nan() { 1.0 } else { s };
                let d = if nan_as_none && d.is_nan() { 0.0 } else { d };
                if s != 1.0 || d != 0.0 {
                    out.days.push(day as i64);
                    out.cols.push(col as i64);
                    out.splits.push(s);
                    out.dividends.push(d);
                }
            }
        }
        out
    };
    let out = if t * n <= SERIAL {
        scan(0..t)
    } else {
        let blocks: Vec<_> = (0..t.div_ceil(block_rows))
            .into_par_iter()
            .map(|b| scan(b * block_rows..((b + 1) * block_rows).min(t)))
            .collect();
        let mut out = ActionRows::default();
        for block in blocks {
            out.append(block);
        }
        out
    };
    if validate {
        check_action_values(&out.splits, &out.dividends)?;
    }
    Ok(out)
}

impl ActionRows {
    fn append(&mut self, mut other: Self) {
        self.days.append(&mut other.days);
        self.cols.append(&mut other.cols);
        self.splits.append(&mut other.splits);
        self.dividends.append(&mut other.dividends);
    }
}

#[derive(Debug, Default)]
pub struct ActionIndex {
    pub indptr: Vec<i64>,
    pub cols: Vec<i64>,
    pub splits: Vec<f64>,
    pub dividends: Vec<f64>,
}

/// Merge sorted events and per-day delists without scanning neutral price cells.
pub fn action_index(
    days: &[i64],
    cols: &[i64],
    splits: &[f64],
    dividends: &[f64],
    first: &[i64],
    t: usize,
    validate: bool,
) -> Result<ActionIndex, &'static str> {
    if [cols.len(), splits.len(), dividends.len()]
        .iter()
        .any(|&l| l != days.len())
    {
        return Err("actions: columns must have equal lengths");
    }
    let mut previous = None;
    for (&day, &col) in days.iter().zip(cols) {
        if day < 0
            || day as usize >= t
            || col < 0
            || col as usize >= first.len()
            || previous.is_some_and(|p| p >= (day, col))
        {
            return Err("actions: expected in-bounds, strictly ordered (day, col) indices");
        }
        previous = Some((day, col));
    }
    if validate {
        check_action_values(splits, dividends)?;
    }
    if days.is_empty() && first.iter().all(|&day| day as usize >= t) {
        return Ok(ActionIndex {
            indptr: vec![0; t + 1],
            ..ActionIndex::default()
        });
    }
    let mut delists = vec![Vec::new(); t];
    for (col, &day) in first.iter().enumerate() {
        if (day as usize) < t {
            delists[day as usize].push(col as i64);
        }
    }
    let mut index = ActionIndex::default();
    let mut event = 0;
    index.indptr.push(0);
    for (day, delist) in delists.iter().enumerate() {
        let mut delist = delist.iter().copied().peekable();
        while days.get(event) == Some(&(day as i64)) || delist.peek().is_some() {
            let col = if days.get(event) == Some(&(day as i64)) {
                if splits[event] == 1.0 && dividends[event] == 0.0 {
                    event += 1;
                    continue;
                }
                cols[event]
            } else {
                i64::MAX
            };
            let next = col.min(delist.peek().copied().unwrap_or(i64::MAX));
            let (s, d) = if col == next {
                event += 1;
                (splits[event - 1], dividends[event - 1])
            } else {
                (1.0, 0.0)
            };
            if delist.peek() == Some(&next) {
                delist.next();
            }
            index.cols.push(next);
            index.splits.push(s);
            index.dividends.push(d);
        }
        index.indptr.push(index.cols.len() as i64);
    }
    Ok(index)
}

/// Parallel single-pass validation of optional OHLC bar panels (`open`, `high`, `low`).
pub fn validate_ohlc(open: &[f64], high: &[f64], low: &[f64]) -> Result<(), &'static str> {
    if !open.is_empty() && !high.is_empty() && !low.is_empty() {
        let len = open.len();
        let scan_chunk = |c: usize| -> (bool, bool, bool, bool) {
            let start = c * CHUNK;
            let end = (start + CHUNK).min(len);
            let (mut bo, mut bh, mut bl, mut br) = (false, false, false, false);
            for k in start..end {
                let (o, h, l) = (open[k], high[k], low[k]);
                if o.is_infinite() || o <= 0.0 {
                    bo = true;
                }
                if h.is_infinite() || h <= 0.0 {
                    bh = true;
                }
                if l.is_infinite() || l <= 0.0 {
                    bl = true;
                }
                if l > h || l > o || o > h {
                    br = true;
                }
            }
            (bo, bh, bl, br)
        };
        let n_chunks = len.div_ceil(CHUNK);
        let (bo, bh, bl, br) = if len <= SERIAL {
            (0..n_chunks).map(scan_chunk).fold(
                (false, false, false, false),
                |(a0, a1, a2, a3), (b0, b1, b2, b3)| (a0 || b0, a1 || b1, a2 || b2, a3 || b3),
            )
        } else {
            (0..n_chunks).into_par_iter().map(scan_chunk).reduce(
                || (false, false, false, false),
                |(a0, a1, a2, a3), (b0, b1, b2, b3)| (a0 || b0, a1 || b1, a2 || b2, a3 || b3),
            )
        };
        if bo {
            return Err("open: expected finite positive values or NaN");
        }
        if bh {
            return Err("high: expected finite positive values or NaN");
        }
        if bl {
            return Err("low: expected finite positive values or NaN");
        }
        if br {
            return Err("open/high/low: expected low <= open <= high");
        }
        return Ok(());
    }
    if !open.is_empty() && any_bad(open, Domain::PositiveOrNan) {
        return Err("open: expected finite positive values or NaN");
    }
    if !high.is_empty() && any_bad(high, Domain::PositiveOrNan) {
        return Err("high: expected finite positive values or NaN");
    }
    if !low.is_empty() && any_bad(low, Domain::PositiveOrNan) {
        return Err("low: expected finite positive values or NaN");
    }
    Ok(())
}

/// Parallel extraction of sparse CSR targets from a dense T×N matrix.
pub struct DensePlan {
    pub days: Vec<i64>,
    pub indptr: Vec<i64>,
    pub cols: Vec<i64>,
    pub weights: Vec<f64>,
    pub limits: Vec<f64>,
    pub has_negative: bool,
    pub max_row_sum: f64,
}

pub fn from_dense(
    weights: &[f64],
    limits: &[f64],
    t: usize,
    n: usize,
    validate: bool,
) -> Result<DensePlan, &'static str> {
    let has_lim = !limits.is_empty();
    let block_rows = (t / (rayon::current_num_threads() * 4).max(1)).max((CHUNK / n.max(1)).max(1));
    let n_blocks = t.div_ceil(block_rows);
    struct Block {
        days: Vec<i64>,
        counts: Vec<usize>,
        cols: Vec<i64>,
        vals: Vec<f64>,
        lims: Vec<f64>,
        has_neg: bool,
        max_sum: f64,
        bad_weight: bool,
        bad_limit: bool,
    }
    let scan = |b: usize| -> Block {
        let r0 = b * block_rows;
        let r1 = (r0 + block_rows).min(t);
        let mut blk = Block {
            days: Vec::new(),
            counts: Vec::new(),
            cols: Vec::new(),
            vals: Vec::new(),
            lims: Vec::new(),
            has_neg: false,
            max_sum: 0.0,
            bad_weight: false,
            bad_limit: false,
        };
        for day in r0..r1 {
            let row = &weights[day * n..(day + 1) * n];
            if row.iter().all(|x| x.is_nan()) {
                continue;
            }
            blk.days.push(day as i64);
            let mut cnt = 0usize;
            let mut row_sum = 0.0f64;
            if has_lim {
                let lrow = &limits[day * n..(day + 1) * n];
                for c in 0..n {
                    let w = row[c];
                    let l = lrow[c];
                    let keep = (!w.is_nan() && w != 0.0) || !l.is_nan();
                    if keep {
                        let v = if w.is_nan() { 0.0 } else { w };
                        if validate && !v.is_finite() {
                            blk.bad_weight = true;
                        }
                        if l.is_infinite() || l <= 0.0 {
                            blk.bad_limit = true;
                        }
                        blk.cols.push(c as i64);
                        blk.vals.push(v);
                        blk.lims.push(l);
                        blk.has_neg |= v < 0.0;
                        row_sum += v;
                        cnt += 1;
                    }
                }
            } else {
                for (c, &w) in row.iter().enumerate() {
                    if !w.is_nan() && w != 0.0 {
                        if validate && !w.is_finite() {
                            blk.bad_weight = true;
                        }
                        blk.cols.push(c as i64);
                        blk.vals.push(w);
                        blk.has_neg |= w < 0.0;
                        row_sum += w;
                        cnt += 1;
                    }
                }
            }
            blk.counts.push(cnt);
            blk.max_sum = blk.max_sum.max(row_sum);
        }
        blk
    };
    let blocks: Vec<Block> = if t * n <= SERIAL {
        (0..n_blocks).map(scan).collect()
    } else {
        (0..n_blocks).into_par_iter().map(scan).collect()
    };
    if blocks.iter().any(|b| b.bad_limit) {
        return Err("limits: expected positive limit prices or NaN");
    }
    if validate && blocks.iter().any(|b| b.bad_weight) {
        return Err("weights: expected finite targets");
    }
    let n_days: usize = blocks.iter().map(|b| b.days.len()).sum();
    let nnz: usize = blocks.iter().map(|b| b.cols.len()).sum();
    let mut days = Vec::with_capacity(n_days);
    let mut indptr = Vec::with_capacity(n_days + 1);
    let mut cols = Vec::with_capacity(nnz);
    let mut vals = Vec::with_capacity(nnz);
    let mut lims = Vec::with_capacity(if has_lim { nnz } else { 0 });
    let mut has_negative = false;
    let mut max_row_sum = 0.0f64;
    indptr.push(0i64);
    let mut acc = 0usize;
    for blk in blocks {
        days.extend_from_slice(&blk.days);
        for c in blk.counts {
            acc += c;
            indptr.push(acc as i64);
        }
        cols.extend_from_slice(&blk.cols);
        vals.extend_from_slice(&blk.vals);
        if has_lim {
            lims.extend_from_slice(&blk.lims);
        }
        has_negative |= blk.has_neg;
        max_row_sum = max_row_sum.max(blk.max_sum);
    }
    Ok(DensePlan {
        days,
        indptr,
        cols,
        weights: vals,
        limits: lims,
        has_negative,
        max_row_sum,
    })
}

/// Facts about a sparse plan that the Python layer caches.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlanSummary {
    /// Columns strictly increase within every row (sorted and unique).
    pub sorted: bool,
    pub has_negative: bool,
    pub max_row_sum: f64,
}

/// Plan checks in the original NumPy order. `validate=false` keeps only the
/// pointer and index checks that slicing and indexing depend on.
pub fn check_plan(
    days: &[i64],
    indptr: &[i64],
    cols: &[i64],
    weights: &[f64],
    validate: bool,
) -> Result<PlanSummary, String> {
    if validate && (days.iter().any(|&d| d < 0) || days.windows(2).any(|w| w[1] <= w[0])) {
        return Err("days: expected nonnegative strictly increasing rebalance indices".into());
    }
    if indptr.len() != days.len() + 1
        || indptr[0] != 0
        || indptr[indptr.len() - 1] != cols.len() as i64
        || indptr.windows(2).any(|w| w[1] < w[0])
    {
        return Err("indptr: expected length R+1, nondecreasing from 0 to nnz".into());
    }
    if cols.len() != weights.len() || any_chunk(cols, |c| c.iter().any(|&x| x < 0)) {
        return Err("cols/weights: expected equal lengths and nonnegative cols".into());
    }
    if validate && any_bad(weights, Domain::Finite) {
        return Err("weights: expected finite targets".into());
    }
    let row = |w: &[i64]| {
        let (a, b) = (w[0] as usize, w[1] as usize);
        let sorted = cols[a..b].windows(2).all(|x| x[0] < x[1]);
        let mut sum = 0.0;
        let mut negative = false;
        for &x in &weights[a..b] {
            sum += x;
            negative |= x < 0.0;
        }
        (sorted, negative, sum)
    };
    let rows: Vec<(bool, bool, f64)> = if cols.len() <= SERIAL {
        indptr.windows(2).map(row).collect()
    } else {
        indptr.par_windows(2).map(row).collect()
    };
    Ok(PlanSummary {
        sorted: rows.iter().all(|r| r.0),
        has_negative: rows.iter().any(|r| r.1),
        max_row_sum: rows.iter().fold(0.0, |m: f64, r| m.max(r.2)),
    })
}

/// Account context for plan checks applied when a plan meets a market.
#[derive(Clone, Copy, Debug)]
pub struct Context<'a> {
    pub t: usize,
    pub n: usize,
    pub future: &'a [bool],
    pub allow_short: bool,
    /// Long-only unlevered weights: spot row sums must not exceed 1+1e-9.
    pub cash_weights: bool,
}

/// Context checks for one plan, in the original NumPy order. Bounds are always
/// checked; sign, integer and row-sum checks only for validated plans.
pub fn check_context(
    days: &[i64],
    indptr: &[i64],
    cols: &[i64],
    weights: &[f64],
    kind: super::TargetKind,
    validate: bool,
    c: &Context<'_>,
) -> Result<(), String> {
    if days.iter().any(|&d| d < 0 || d as usize >= c.t) {
        return Err(format!("days: expected index < T={}", c.t));
    }
    if cols.iter().any(|&x| x < 0 || x as usize >= c.n) {
        return Err(format!("cols: expected index < N={}", c.n));
    }
    if !validate {
        return Ok(());
    }
    let future = |x: i64| !c.future.is_empty() && c.future[x as usize];
    if !kind.incremental()
        && !c.allow_short
        && cols
            .iter()
            .zip(weights)
            .any(|(&x, &w)| w < 0.0 && !future(x))
    {
        return Err("weights: negative targets require allow_short".into());
    }
    if kind.share_lots()
        && cols
            .iter()
            .zip(weights)
            .any(|(&x, &w)| future(x) && w != w.trunc())
    {
        return Err("futures shares: target contracts must be integers".into());
    }
    if kind == super::TargetKind::Weights && c.cash_weights {
        for w in indptr.windows(2) {
            let (a, b) = (w[0] as usize, w[1] as usize);
            let mut sum = 0.0;
            for k in a..b {
                sum += if future(cols[k]) { 0.0 } else { weights[k] };
            }
            if sum > 1.0 + 1e-9 {
                return Err("weights: cash account requires row sum <= 1 + 1e-9".into());
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn domains_match_numpy_rules() {
        let nan = f64::NAN;
        assert!(!any_bad(&[1.0, nan], Domain::PositiveOrNan));
        assert!(any_bad(&[0.0], Domain::PositiveOrNan));
        assert!(any_bad(&[f64::NEG_INFINITY], Domain::PositiveOrNan));
        assert!(!any_bad(&[0.0, nan], Domain::NonnegativeOrNan));
        assert!(any_bad(&[nan], Domain::Positive));
        assert!(any_bad(&[nan], Domain::Nonnegative));
        assert!(!any_bad(&[-3.0], Domain::Finite));
    }

    #[test]
    fn every_chunk_edge_is_scanned() {
        for k in [0, CHUNK - 1, CHUNK, 2 * CHUNK - 1, 2 * CHUNK, 2 * CHUNK + 6] {
            let mut a = vec![1.0; 2 * CHUNK + 7];
            a[k] = -1.0;
            assert!(any_bad(&a, Domain::Positive), "{k}");
            let mut b = vec![0u8; 2 * CHUNK + 7];
            b[k] = 2;
            assert!(any_nonbool(&b), "{k}");
        }
    }

    #[test]
    fn delist_and_actions_follow_row_major_order() {
        let (t, n) = (3, 2);
        let first = first_delist(&[0, 0, 1, 0, 1, 1], t, n);
        assert_eq!(first, vec![1, 2]);
        let split = [1.0, 2.0, 1.0, 1.0, 1.0, 1.0];
        let a = extract_actions(&split, &[], t, n, false, true).unwrap();
        let index =
            action_index(&a.days, &a.cols, &a.splits, &a.dividends, &first, t, true).unwrap();
        let (p, c) = (index.indptr, index.cols);
        assert_eq!(p, vec![0, 1, 2, 3]);
        assert_eq!(c, vec![1, 0, 1]);
    }

    #[test]
    fn fused_scans_ohlc_and_from_dense_regressions() {
        // Source: P-029 fused scan_close, scan_delist, action_index_checked, validate_ohlc, from_dense.
        let (t, n) = (4, 3);
        let close = [
            f64::NAN,
            10.0,
            f64::NAN,
            f64::NAN,
            11.0,
            5.0,
            2.0,
            12.0,
            6.0,
            3.0,
            13.0,
            7.0,
        ];
        assert_eq!(scan_close(&close, t, n, true).unwrap(), vec![2, 0, 1]);
        let mut bad_close = close;
        bad_close[4] = 0.0;
        assert!(scan_close(&bad_close, t, n, true).is_err());

        let (fd, bad) = scan_delist(&[0, 0, 0, 0, 2, 0, 1, 0, 0, 0, 0, 0], t, n, true);
        assert!(bad);
        assert_eq!(fd, vec![2, 1, 4]);

        // Delist-only fast path matches sorted CSR.
        let index = action_index(&[], &[], &[], &[], &[2, 0, 2], t, true).unwrap();
        let (dp, dc) = (index.indptr, index.cols);
        assert_eq!(dp, vec![0, 1, 1, 3, 3]);
        assert_eq!(dc, vec![1, 0, 2]);

        // Error precedence: split reported before cash_div.
        let bad_s = [0.0, 1.0];
        let bad_d = [-1.0, 0.0];
        assert_eq!(
            extract_actions(&bad_s, &bad_d, 1, 2, false, true).unwrap_err(),
            "split: expected finite positive values"
        );

        // OHLC precedence: open -> high -> low -> low <= open <= high.
        assert!(validate_ohlc(&[10.0, f64::NAN], &[11.0, 12.0], &[9.0, 8.0]).is_ok());
        assert_eq!(
            validate_ohlc(&[0.0], &[-1.0], &[-2.0]).unwrap_err(),
            "open: expected finite positive values or NaN"
        );
        assert_eq!(
            validate_ohlc(&[10.0], &[9.0], &[8.0]).unwrap_err(),
            "open/high/low: expected low <= open <= high"
        );

        // from_dense: all-NaN row skipped even if limits has a bad value; limits keep zero weights.
        let w = [f64::NAN, f64::NAN, f64::NAN, 0.0, 0.5, -0.25];
        let lim = [-5.0, f64::NAN, 9.0, f64::NAN, f64::NAN, 12.0];
        let plan = from_dense(&w, &lim, 3, 2, true).unwrap();
        assert_eq!(plan.days, vec![1, 2]);
        assert_eq!(plan.indptr, vec![0, 1, 3]);
        assert_eq!(plan.cols, vec![0, 0, 1]);
        assert_eq!(plan.weights, vec![0.0, 0.5, -0.25]);
        assert!(plan.limits[0] == 9.0 && plan.limits[1].is_nan() && plan.limits[2] == 12.0);
        assert!(plan.has_negative);
        assert!((plan.max_row_sum - 0.25).abs() < 1e-15);
    }
}
