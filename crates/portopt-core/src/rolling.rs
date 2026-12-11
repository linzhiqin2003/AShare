//! Checkpoint-compatible, time-ordered descriptor recurrences.
use crate::{pool, risk::pairwise};
use rayon::prelude::*;

const TILE: usize = 64;
const MONTHS: [usize; 3] = [21, 63, 252];

pub struct RollingInput<'a> {
    pub n: usize,
    pub offset: usize,
    pub first: usize,
    pub end: usize,
    pub output_first: usize,
    pub returns: &'a [f64],
    pub cap: &'a [f64],
    pub listed: &'a [bool],
    pub suspended: &'a [bool],
    pub turnover: &'a [f64],
    pub ages: &'a [i32],
    // Platform NumPy log1p for today and both momentum endpoints.
    pub logs: [&'a [f64]; 3],
    pub beta_window: usize,
    pub momentum_skip: usize,
    pub momentum_window: usize,
    pub decay: [f64; 3],
    pub expired: [f64; 3],
    pub min_days: i64,
    pub min_age: i32,
    pub single_precision: [bool; 3], // returns, market cap, turnover
}

impl RollingInput<'_> {
    fn market(&self, market: &mut [f64], valid: &mut [bool]) {
        let n = self.n;
        let mut cap = vec![0.; n];
        let mut values = vec![0.; n];
        let [return32, cap32, _] = self.single_precision;
        let mut scratch = if cap32 { vec![0f32; n] } else { Vec::new() };
        for t in self.first.max(1)..=self.end {
            let row = (t - self.offset) * n;
            for j in 0..n {
                let prev = row - n + j;
                let r = self.returns[row + j];
                let c = self.cap[prev];
                let ok = r.is_finite()
                    && c.is_finite()
                    && c > 0.
                    && self.listed[prev]
                    && !self.suspended[prev]
                    && self.ages[prev] >= self.min_age;
                cap[j] = if ok { c } else { 0. };
                values[j] = if ok { c * r } else { 0. };
            }
            let mut reduce = |x: &[f64], single: bool| {
                if single {
                    for (dst, &v) in scratch.iter_mut().zip(x) {
                        *dst = v as f32;
                    }
                    f64::from(0f32 + pairwise(&scratch))
                } else {
                    0.0 + pairwise(x)
                }
            };
            let total = reduce(&cap, cap32);
            valid[t] = total > 0.;
            let single = return32 && cap32;
            market[t] = if valid[t] {
                precision(reduce(&values, single) / total, single)
            } else {
                0.
            };
        }
    }

    fn ret(&self, t: Option<usize>, j: usize) -> (f64, bool) {
        if let Some(t) = t.filter(|&i| i > 0) {
            let y = self.returns[(t - self.offset) * self.n + j];
            if y.is_finite() {
                return (y, true);
            }
        }
        (0., false)
    }

    fn turn(&self, t: Option<usize>, j: usize) -> (f64, i64) {
        if let Some(t) = t {
            let i = (t - self.offset) * self.n + j;
            let v = self.turnover[i];
            if self.listed[i] && v.is_finite() && v >= 0. {
                return (v, 1);
            }
        }
        (0., 0)
    }
}

// Split each row into disjoint mutable slices once. Workers can update NumPy's
// original row-major checkpoint and output arrays without locks or transposes.
fn tiles<T>(arrays: Vec<&mut [T]>, n: usize) -> Vec<Vec<&mut [T]>> {
    let mut out: Vec<Vec<_>> = (0..n.div_ceil(TILE)).map(|_| Vec::new()).collect();
    for a in arrays {
        for row in a.chunks_exact_mut(n) {
            for (tile, chunk) in out.iter_mut().zip(row.chunks_mut(TILE)) {
                tile.push(chunk);
            }
        }
    }
    out
}

fn update<const M: usize>(
    rows: &mut [&mut [f64]],
    j: usize,
    new: [f64; M],
    old: [f64; M],
    decay: f64,
    expired: f64,
) {
    for k in 0..M {
        rows[k][j] = (rows[k][j] * decay + new[k]) - expired * old[k];
    }
}

fn precision(value: f64, single: bool) -> f64 {
    if single {
        f64::from(value as f32)
    } else {
        value
    }
}

fn market_terms(
    (y, finite): (f64, bool),
    day: Option<usize>,
    market: &[f64],
    valid: &[bool],
    single: bool,
) -> [f64; 6] {
    if let Some(t) = day.filter(|&t| finite && valid[t]) {
        let x = market[t];
        [1., x, y, x * x, y * x, precision(y * y, single)]
    } else {
        [0.; 6]
    }
}
const VOL: usize = 6;
const MOM: usize = 9;
const TURN: usize = 11;
const CMRA: usize = 14;
const PREFIX: usize = 15;
const COUNT_TURN: usize = 3;
const COUNT_CMRA: usize = 6;
const COUNT_PREFIX: usize = 7;
const OUT: usize = PREFIX + 253;
const COUNT_OUT: usize = COUNT_PREFIX + 253;

fn advance(
    p: &RollingInput<'_>,
    market: &[f64],
    valid: &[bool],
    tile: usize,
    mut s: Vec<&mut [f64]>,
    mut c: Vec<&mut [i64]>,
) {
    let width = s[0].len();
    let [return32, _, turn32] = p.single_precision;
    for t in p.first..=p.end {
        let b_old = t.checked_sub(p.beta_window);
        let v_old = t.checked_sub(252);
        let m = t.checked_sub(p.momentum_skip);
        let m_old = m.and_then(|i| i.checked_sub(p.momentum_window));
        let prefix = t % 253;
        for j in 0..width {
            let stock = tile * TILE + j;
            let i = (t - p.first) * p.n + stock;
            let r = p.ret(Some(t), stock);
            let new = market_terms(r, Some(t), market, valid, return32);
            let old = market_terms(p.ret(b_old, stock), b_old, market, valid, return32);
            c[0][j] += new[0] as i64 - old[0] as i64;
            update(&mut s, j, new, old, p.decay[0], p.expired[0]);
            let (old, ok) = p.ret(v_old, stock);
            let (y, observed) = r;
            c[1][j] += i64::from(observed) - i64::from(ok);
            update(
                &mut s[VOL..],
                j,
                [f64::from(observed), y, precision(y * y, return32)],
                [f64::from(ok), old, precision(old * old, return32)],
                p.decay[1],
                p.expired[1],
            );
            let log = p.logs[0][i];
            if observed && log.is_finite() {
                s[CMRA][j] += log;
                c[COUNT_CMRA][j] += 1;
            }
            s[PREFIX + prefix][j] = s[CMRA][j];
            c[COUNT_PREFIX + prefix][j] = c[COUNT_CMRA][j];
            let ok = p.ret(m, stock).1;
            let prev = p.ret(m_old, stock).1;
            let moment = |valid, log| if valid { [1., log] } else { [0., 0.] };
            c[2][j] += i64::from(ok) - i64::from(prev);
            update(
                &mut s[MOM..],
                j,
                moment(ok, p.logs[1][i]),
                moment(prev, p.logs[2][i]),
                p.decay[2],
                p.expired[2],
            );
            let (v, ok) = p.turn(Some(t), stock);
            for (k, &window) in MONTHS.iter().enumerate() {
                let (old, prev) = p.turn(t.checked_sub(window), stock);
                s[TURN + k][j] += precision(v - old, turn32 && t >= window);
                c[COUNT_TURN + k][j] += ok - prev;
            }
            if t < p.output_first {
                continue;
            }
            let out = OUT + (t - p.output_first) * 8;
            let counts = COUNT_OUT + (t - p.output_first) * 3;
            let w = s[0][j].max(1e-30);
            let (mx, my) = (s[1][j] / w, s[2][j] / w);
            let vx = (s[3][j] / w - mx * mx).max(0.);
            let cov = s[4][j] / w - mx * my;
            let beta = if vx > 1e-20 { cov / vx } else { 0. };
            let hsigma = (s[5][j] / w - my * my - beta * cov).max(0.).sqrt();
            let w = s[VOL][j].max(1e-30);
            let dastd = (s[VOL + 2][j] / w - (s[VOL + 1][j] / w).powi(2))
                .max(0.)
                .sqrt();
            let usable = |v, count| if count >= p.min_days { v } else { f64::NAN };
            s[out][j] = usable(beta, c[0][j]);
            s[out + 1][j] = usable(hsigma, c[0][j]);
            s[out + 2][j] = usable(dastd, c[1][j]);
            s[out + 3][j] = usable(s[MOM + 1][j] / s[MOM][j].max(1e-30), c[2][j]);
            s[out + 4][j] =
                if t >= 252 && c[COUNT_CMRA][j] - c[COUNT_PREFIX + (t - 252) % 253][j] == 252 {
                    let mut lo = f64::INFINITY;
                    let mut hi = f64::NEG_INFINITY;
                    for k in 1..=12 {
                        let v = s[PREFIX + (t - k * 21) % 253][j];
                        lo = lo.min(v);
                        hi = hi.max(v);
                    }
                    hi - lo
                } else {
                    f64::NAN
                };
            for k in 0..3 {
                s[out + 5 + k][j] = s[TURN + k][j];
                c[counts + k][j] = c[COUNT_TURN + k][j];
            }
        }
    }
}

pub fn batch(
    p: RollingInput<'_>,
    state: Vec<&mut [f64]>,
    counts: Vec<&mut [i64]>,
    market: &mut [f64],
    valid: &mut [bool],
    threads: usize,
) -> Result<(), String> {
    let n = p.n;
    if n == 0
        || p.end < p.first
        || !(p.first..=p.end + 1).contains(&p.output_first)
        || p.end >= market.len()
        || valid.len() != market.len()
    {
        return Err("Invalid rolling dates or dimensions".into());
    }
    let back = 252
        .max(p.beta_window)
        .max(p.momentum_skip.saturating_add(p.momentum_window));
    if p.offset > p.first.saturating_sub(back) {
        return Err("Insufficient rolling history".into());
    }
    let cells = (p.end + 1 - p.offset) * n;
    if [
        p.returns.len(),
        p.cap.len(),
        p.listed.len(),
        p.suspended.len(),
        p.turnover.len(),
        p.ages.len(),
    ] != [cells; 6]
        || p.logs.iter().any(|a| a.len() != (p.end + 1 - p.first) * n)
    {
        return Err("Invalid rolling input dimensions".into());
    }
    let days = p.end + 1 - p.output_first;
    let f = [6, 3, 2, 3, 1, 253, days * 8];
    let c = [1, 1, 1, 3, 1, 253, days * 3];
    if state.len() != f.len()
        || counts.len() != c.len()
        || state.iter().zip(f).any(|(s, m)| s.len() != m * n)
        || counts.iter().zip(c).any(|(s, m)| s.len() != m * n)
    {
        return Err("Invalid rolling checkpoint or output shape".into());
    }
    let workers = pool(threads)?;
    p.market(market, valid);
    let floats = tiles(state, n);
    let integers = tiles(counts, n);
    workers.install(|| {
        floats
            .into_par_iter()
            .zip(integers)
            .enumerate()
            .for_each(|(i, (s, c))| advance(&p, market, valid, i, s, c))
    });
    Ok(())
}
