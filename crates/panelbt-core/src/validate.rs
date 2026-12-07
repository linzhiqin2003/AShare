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

/// Row-major CSR of cells with a split, a dividend or the first delist row.
pub fn action_index(
    split: &[f64],
    dividend: &[f64],
    first: &[i64],
    t: usize,
    n: usize,
) -> (Vec<i64>, Vec<i64>) {
    action_index_checked(split, dividend, first, t, n, false).unwrap()
}

/// Single-pass parallel corporate-action CSR builder, optionally validating
/// `split` (`Positive`) and `dividend` (`Nonnegative`) in the same pass.
pub fn action_index_checked(
    split: &[f64],
    dividend: &[f64],
    first: &[i64],
    t: usize,
    n: usize,
    validate: bool,
) -> Result<(Vec<i64>, Vec<i64>), &'static str> {
    let delisted = first.iter().any(|&d| (d as usize) < t);
    if split.is_empty() && dividend.is_empty() {
        if !delisted {
            return Ok((vec![0; t + 1], Vec::new()));
        }
        // Delist-only fast path: O(N + T) instead of dense scans.
        let mut counts = vec![0usize; t];
        for &d in first {
            if (d as usize) < t {
                counts[d as usize] += 1;
            }
        }
        let mut indptr = Vec::with_capacity(t + 1);
        indptr.push(0i64);
        let mut total = 0usize;
        for &c in &counts {
            total += c;
            indptr.push(total as i64);
        }
        let mut cols = vec![0i64; total];
        let mut cursor: Vec<usize> = indptr[..t].iter().map(|&p| p as usize).collect();
        for (i, &d) in first.iter().enumerate() {
            if (d as usize) < t {
                let pos = cursor[d as usize];
                cols[pos] = i as i64;
                cursor[d as usize] = pos + 1;
            }
        }
        return Ok((indptr, cols));
    }
    let has_split = !split.is_empty();
    let has_div = !dividend.is_empty();
    let mut day_has_delist = vec![false; t];
    if delisted {
        for &d in first {
            if (d as usize) < t {
                day_has_delist[d as usize] = true;
            }
        }
    }
    let block_rows = (t / (rayon::current_num_threads() * 4).max(1)).max((CHUNK / n.max(1)).max(1));
    let n_blocks = t.div_ceil(block_rows);
    let scan_block = |b: usize| -> (bool, bool, Vec<usize>, Vec<i64>) {
        let start_day = b * block_rows;
        let end_day = (start_day + block_rows).min(t);
        let mut counts = Vec::with_capacity(end_day - start_day);
        let mut cols = Vec::new();
        let mut bad_split = false;
        let mut bad_div = false;
        for (day, &has_del) in day_has_delist
            .iter()
            .enumerate()
            .take(end_day)
            .skip(start_day)
        {
            let base = day * n;
            let day_i64 = day as i64;
            let mut cnt = 0usize;
            if has_split && has_div {
                let s_row = &split[base..base + n];
                let d_row = &dividend[base..base + n];
                if !has_del {
                    for i in 0..n {
                        let sv = s_row[i];
                        let dv = d_row[i];
                        if sv != 1.0 || dv != 0.0 {
                            if validate {
                                if !sv.is_finite() || sv <= 0.0 {
                                    bad_split = true;
                                }
                                if !dv.is_finite() || dv < 0.0 {
                                    bad_div = true;
                                }
                            }
                            cols.push(i as i64);
                            cnt += 1;
                        }
                    }
                } else {
                    for i in 0..n {
                        let sv = s_row[i];
                        let dv = d_row[i];
                        let act = sv != 1.0 || dv != 0.0;
                        if act || first[i] == day_i64 {
                            if validate && act {
                                if !sv.is_finite() || sv <= 0.0 {
                                    bad_split = true;
                                }
                                if !dv.is_finite() || dv < 0.0 {
                                    bad_div = true;
                                }
                            }
                            cols.push(i as i64);
                            cnt += 1;
                        }
                    }
                }
            } else if has_split {
                let s_row = &split[base..base + n];
                for (i, &sv) in s_row.iter().enumerate() {
                    if sv != 1.0 {
                        if validate && (!sv.is_finite() || sv <= 0.0) {
                            bad_split = true;
                        }
                        cols.push(i as i64);
                        cnt += 1;
                    } else if has_del && first[i] == day_i64 {
                        cols.push(i as i64);
                        cnt += 1;
                    }
                }
            } else {
                let d_row = &dividend[base..base + n];
                for (i, &dv) in d_row.iter().enumerate() {
                    if dv != 0.0 {
                        if validate && (!dv.is_finite() || dv < 0.0) {
                            bad_div = true;
                        }
                        cols.push(i as i64);
                        cnt += 1;
                    } else if has_del && first[i] == day_i64 {
                        cols.push(i as i64);
                        cnt += 1;
                    }
                }
            }
            counts.push(cnt);
        }
        (bad_split, bad_div, counts, cols)
    };
    let blocks: Vec<_> = if t * n <= SERIAL {
        (0..n_blocks).map(scan_block).collect()
    } else {
        (0..n_blocks).into_par_iter().map(scan_block).collect()
    };
    if validate {
        if blocks.iter().any(|b| b.0) {
            return Err("split: expected finite positive values");
        }
        if blocks.iter().any(|b| b.1) {
            return Err("cash_div: expected finite nonnegative values");
        }
    }
    let total: usize = blocks.iter().map(|b| b.3.len()).sum();
    let mut indptr = Vec::with_capacity(t + 1);
    let mut cols = Vec::with_capacity(total);
    indptr.push(0i64);
    let mut acc = 0usize;
    for (_, _, counts, bcols) in blocks {
        for c in counts {
            acc += c;
            indptr.push(acc as i64);
        }
        cols.extend_from_slice(&bcols);
    }
    Ok((indptr, cols))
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
        let (p, c) = action_index(&split, &[], &first, t, n);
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
        let (dp, dc) = action_index_checked(&[], &[], &[2, 0, 2], t, n, true).unwrap();
        assert_eq!(dp, vec![0, 1, 1, 3, 3]);
        assert_eq!(dc, vec![1, 0, 2]);

        // Error precedence: split reported before cash_div.
        let bad_s = [0.0, 1.0];
        let bad_d = [-1.0, 0.0];
        assert_eq!(
            action_index_checked(&bad_s, &bad_d, &[1, 1], 1, 2, true).unwrap_err(),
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
