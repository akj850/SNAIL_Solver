//! Native closed-system propagation for `snail_solver.zhou_coupler.ZhouCoupler`.
//!
//! Solves  d psi/dt = -i H(t) psi  with
//!     H(t) = sum_n g_n X(t)^n + D,
//!     X(t) = sum_l amp_l e^{-i w_l t} [eta_p(t) | conj eta_p(t) | 1] O_l,
//! which is exactly the operator `ZhouCoupler.expand_terms` expands into
//! QuTiP's list format (cutoff = inf). X(t) is rebuilt on its union sparsity
//! pattern at each RHS call and the polynomial is applied by Horner, so a step
//! costs (max n) sparse mat-vecs instead of one Python callback per term.
//!
//! eta_p(t) is supplied as a uniform table sampled from the Python `_eta_at`
//! and interpolated with an 8-point (degree-7) Lagrange stencil; the Python
//! wrapper verifies the interpolant against `_eta_at` before every use.

use num_complex::Complex64 as C;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

mod zvode;

const STENCIL: usize = 8;

struct Seg {
    t0: f64,
    t1: f64,
    h: f64,
    vals: Vec<C>,
}

/// Piecewise-uniform eta table: segments never straddle an envelope breakpoint,
/// and the Lagrange stencil never leaves its segment.
pub(crate) struct EtaTable {
    segs: Vec<Seg>,
    w: [f64; STENCIL], // barycentric weights for equispaced nodes
}

impl EtaTable {
    fn new(segs: Vec<Seg>) -> Self {
        let mut w = [0.0; STENCIL];
        let mut b = 1.0;
        for j in 0..STENCIL {
            w[j] = if j % 2 == 0 { b } else { -b };
            b = b * ((STENCIL - 1 - j) as f64) / ((j + 1) as f64);
        }
        Self { segs, w }
    }

    #[inline]
    pub(crate) fn at(&self, t: f64) -> C {
        // last segment with t0 <= t (clamped to the first/last)
        let k = match self.segs.binary_search_by(|sg| sg.t0.partial_cmp(&t).unwrap()) {
            Ok(i) => i,
            Err(0) => 0,
            Err(i) => i - 1,
        };
        let sg = &self.segs[k];
        let n = sg.vals.len();
        let s = (t - sg.t0) / sg.h;
        let half = (STENCIL / 2) as isize;
        let i0 = (s.floor() as isize - (half - 1)).clamp(0, n as isize - STENCIL as isize) as usize;
        let mut num = C::new(0.0, 0.0);
        let mut den = 0.0;
        for j in 0..STENCIL {
            let d = s - (i0 + j) as f64;
            if d == 0.0 {
                return sg.vals[i0 + j];
            }
            let c = self.w[j] / d;
            num += sg.vals[i0 + j] * c;
            den += c;
        }
        let _ = sg.t1;
        num / den
    }
}

/// Segments of one tone from flat arrays (only those with seg_tone == p).
fn tone_table(p: i64, seg_tone: &[i64], seg_t0: &[f64], seg_t1: &[f64], seg_off: &[i64],
              vals: &[C]) -> PyResult<EtaTable> {
    let mut segs = Vec::new();
    for k in 0..seg_tone.len() {
        if seg_tone[k] != p { continue; }
        let (o0, o1) = (seg_off[k] as usize, seg_off[k + 1] as usize);
        if o1 - o0 < STENCIL {
            return Err(PyValueError::new_err("eta segment shorter than the stencil"));
        }
        let h = (seg_t1[k] - seg_t0[k]) / ((o1 - o0 - 1) as f64);
        segs.push(Seg { t0: seg_t0[k], t1: seg_t1[k], h, vals: vals[o0..o1].to_vec() });
    }
    segs.sort_by(|a, b| a.t0.partial_cmp(&b.t0).unwrap());
    if segs.is_empty() {
        return Err(PyValueError::new_err("tone without eta segments"));
    }
    Ok(EtaTable::new(segs))
}

pub(crate) struct Model {
    dim: usize,
    ncol: usize,
    // union pattern of X in CSR
    row_ptr: Vec<usize>,
    col_idx: Vec<usize>,
    // per letter: list of (union slot, value)
    letter_slots: Vec<Vec<(usize, C)>>,
    freq: Vec<f64>,
    amp: Vec<f64>,
    tone: Vec<i64>, // -1 = no pump factor
    conj: Vec<bool>,
    g: Vec<f64>, // g[n] multiplies X^n
    diag: Vec<C>,
    pub(crate) etas: Vec<EtaTable>,
    // optional further pump factors per letter (empty = none; used by grouped Hamiltonians
    // whose terms carry eta^n conj(eta)^m with n + m > 1)
    extra: Vec<Vec<(usize, bool)>>,
}

impl Model {
    #[inline]
    fn x_values(&self, t: f64, eta_now: &[C], xv: &mut [C]) {
        for v in xv.iter_mut() {
            *v = C::new(0.0, 0.0);
        }
        for l in 0..self.letter_slots.len() {
            let mut c = C::from_polar(self.amp[l], -self.freq[l] * t);
            if self.tone[l] >= 0 {
                let e = eta_now[self.tone[l] as usize];
                c *= if self.conj[l] { e.conj() } else { e };
            }
            if !self.extra.is_empty() {
                for &(p, cj) in &self.extra[l] {
                    let e = eta_now[p];
                    c *= if cj { e.conj() } else { e };
                }
            }
            for &(slot, v) in &self.letter_slots[l] {
                xv[slot] += c * v;
            }
        }
    }

    /// tmp = X acc for all columns at once (interleaved: index i*ncol + c). Each
    /// column's row sum runs over the same k order as a single-column spmv, so
    /// results are bit-identical to evolving the columns one by one.
    #[inline(always)]
    fn spmv_n<const NC: usize>(&self, xv: &[C], acc: &[C], tmp: &mut [C]) {
        let z = C::new(0.0, 0.0);
        for r in 0..self.dim {
            let mut s = [z; NC];
            for k in self.row_ptr[r]..self.row_ptr[r + 1] {
                let x = xv[k];
                let j = self.col_idx[k] * NC;
                for c in 0..NC {
                    s[c] += x * acc[j + c];
                }
            }
            tmp[r * NC..r * NC + NC].copy_from_slice(&s);
        }
    }

    #[inline(always)]
    fn horner_n<const NC: usize>(&self, y: &[C], dy: &mut [C], w: &mut Work) {
        let (dim, nmax) = (self.dim, self.g.len() - 1);
        let mi = C::new(0.0, -1.0);
        let xv: &[C] = &w.xv;
        let acc: &mut [C] = &mut w.acc[..dim * NC];
        let tmp: &mut [C] = &mut w.tmp[..dim * NC];
        let y = &y[..dim * NC];
        let dy = &mut dy[..dim * NC];
        let diag = &self.diag[..dim];
        let gn = self.g[nmax];
        for i in 0..dim {
            for c in 0..NC {
                acc[i * NC + c] = y[c * dim + i] * gn;
            }
        }
        for n in (0..nmax).rev() {
            self.spmv_n::<NC>(xv, acc, tmp);
            let g = self.g[n];
            for i in 0..dim {
                for c in 0..NC {
                    acc[i * NC + c] = tmp[i * NC + c] + y[c * dim + i] * g;
                }
            }
        }
        for i in 0..dim {
            for c in 0..NC {
                dy[c * dim + i] = mi * (acc[i * NC + c] + diag[i] * y[c * dim + i]);
            }
        }
    }

    fn n_tones(&self) -> usize {
        self.tone.iter().map(|&p| p + 1).max().unwrap_or(0).max(self.etas.len() as i64) as usize
    }

    fn work(&self) -> Work {
        let z = C::new(0.0, 0.0);
        Work {
            xv: vec![z; self.col_idx.len()],
            acc: vec![z; self.dim * self.ncol],
            tmp: vec![z; self.dim * self.ncol],
            eta: vec![z; self.etas.len().max(1)],
        }
    }

    /// dy = -i H(t) y for each column (column-major blocks of length dim).
    fn rhs(&self, t: f64, y: &[C], dy: &mut [C], w: &mut Work) {
        for (p, e) in self.etas.iter().enumerate() {
            w.eta[p] = e.at(t);
        }
        let eta = std::mem::take(&mut w.eta);
        self.rhs_eta(t, &eta, y, dy, w);
        w.eta = eta;
    }

    /// As `rhs`, with eta_p(t) supplied by the caller (exact `_eta_at` values).
    pub(crate) fn rhs_eta(&self, t: f64, eta_now: &[C], y: &[C], dy: &mut [C], w: &mut Work) {
        let mut xv = std::mem::take(&mut w.xv);
        self.x_values(t, eta_now, &mut xv);
        w.xv = xv;
        match self.ncol {
            1 => self.horner_n::<1>(y, dy, w),
            2 => self.horner_n::<2>(y, dy, w),
            3 => self.horner_n::<3>(y, dy, w),
            4 => self.horner_n::<4>(y, dy, w),
            _ => {
                // generic fallback: one column at a time
                let dim = self.dim;
                let mut w1 = Work { xv: std::mem::take(&mut w.xv), acc: vec![C::new(0.0, 0.0); dim],
                                    tmp: vec![C::new(0.0, 0.0); dim], eta: Vec::new() };
                for c in 0..self.ncol {
                    self.horner_n::<1>(&y[c * dim..(c + 1) * dim], &mut dy[c * dim..(c + 1) * dim], &mut w1);
                }
                w.xv = w1.xv;
            }
        }
    }
}

pub(crate) struct Work {
    xv: Vec<C>,
    acc: Vec<C>,
    tmp: Vec<C>,
    eta: Vec<C>,
}

/// Adaptive Dormand-Prince 5(4) (FSAL), Hairer's RMS error norm and step control.
/// Returns (y(t_end), [num_eval, accepted, rejected]).
/// `stops` (sorted, > 0) are times a step must land on exactly (outputs and envelope
/// breakpoints); y is recorded at those with `record[i]`.
fn dopri5(m: &Model, mut y: Vec<C>, stops: &[f64], record: &[bool], rtol: f64, atol: f64,
          n_max: u64) -> Result<(Vec<Vec<C>>, [u64; 3]), String> {
    let t_end = *stops.last().unwrap();
    let mut outs: Vec<Vec<C>> = Vec::new();
    let mut si = 0usize;
    const C2: f64 = 1.0 / 5.0; const C3: f64 = 3.0 / 10.0; const C4: f64 = 4.0 / 5.0; const C5: f64 = 8.0 / 9.0;
    const A21: f64 = 1.0 / 5.0;
    const A31: f64 = 3.0 / 40.0; const A32: f64 = 9.0 / 40.0;
    const A41: f64 = 44.0 / 45.0; const A42: f64 = -56.0 / 15.0; const A43: f64 = 32.0 / 9.0;
    const A51: f64 = 19372.0 / 6561.0; const A52: f64 = -25360.0 / 2187.0; const A53: f64 = 64448.0 / 6561.0; const A54: f64 = -212.0 / 729.0;
    const A61: f64 = 9017.0 / 3168.0; const A62: f64 = -355.0 / 33.0; const A63: f64 = 46732.0 / 5247.0; const A64: f64 = 49.0 / 176.0; const A65: f64 = -5103.0 / 18656.0;
    const A71: f64 = 35.0 / 384.0; const A73: f64 = 500.0 / 1113.0; const A74: f64 = 125.0 / 192.0; const A75: f64 = -2187.0 / 6784.0; const A76: f64 = 11.0 / 84.0;
    const E1: f64 = 71.0 / 57600.0; const E3: f64 = -71.0 / 16695.0; const E4: f64 = 71.0 / 1920.0; const E5: f64 = -17253.0 / 339200.0; const E6: f64 = 22.0 / 525.0; const E7: f64 = -1.0 / 40.0;
    let n = y.len();
    let z = C::new(0.0, 0.0);
    let (mut k1, mut k2, mut k3, mut k4, mut k5, mut k6, mut k7) =
        (vec![z; n], vec![z; n], vec![z; n], vec![z; n], vec![z; n], vec![z; n], vec![z; n]);
    let mut yt = vec![z; n];
    let mut ynew = vec![z; n];
    let mut t = 0.0f64;
    let mut stats = [0u64; 3];
    let mut w = m.work();
    m.rhs(t, &y, &mut k1, &mut w); stats[0] += 1;
    // initial step (Hairer's heuristic, simplified): h = 0.01 * ||y|| / ||f||
    let sc = |yi: f64| atol + rtol * yi.abs();
    let mut d0 = 0.0; let mut d1 = 0.0;
    for i in 0..n {
        d0 += (y[i].re / sc(y[i].re)).powi(2) + (y[i].im / sc(y[i].im)).powi(2);
        d1 += (k1[i].re / sc(y[i].re)).powi(2) + (k1[i].im / sc(y[i].im)).powi(2);
    }
    let mut h = if d0 < 1e-10 || d1 < 1e-10 { 1e-6 } else { 0.01 * (d0 / d1).sqrt() };
    h = h.min(t_end);
    if stops.is_empty() { return Ok((outs, stats)); }
    let mut fac_old: f64 = 1e-4;
    let mut last_rejected = false;
    while si < stops.len() {
        if stats[1] + stats[2] >= n_max { return Err(format!("n_max {n_max} steps exceeded at t={t}")); }
        let target = stops[si];
        let h_free = h;
        let clipped = t + h >= target;
        if clipped { h = target - t; }
        for i in 0..n { yt[i] = y[i] + k1[i] * (h * A21); }
        m.rhs(t + C2 * h, &yt, &mut k2, &mut w);
        for i in 0..n { yt[i] = y[i] + (k1[i] * A31 + k2[i] * A32) * h; }
        m.rhs(t + C3 * h, &yt, &mut k3, &mut w);
        for i in 0..n { yt[i] = y[i] + (k1[i] * A41 + k2[i] * A42 + k3[i] * A43) * h; }
        m.rhs(t + C4 * h, &yt, &mut k4, &mut w);
        for i in 0..n { yt[i] = y[i] + (k1[i] * A51 + k2[i] * A52 + k3[i] * A53 + k4[i] * A54) * h; }
        m.rhs(t + C5 * h, &yt, &mut k5, &mut w);
        for i in 0..n { yt[i] = y[i] + (k1[i] * A61 + k2[i] * A62 + k3[i] * A63 + k4[i] * A64 + k5[i] * A65) * h; }
        m.rhs(t + h, &yt, &mut k6, &mut w);
        for i in 0..n { ynew[i] = y[i] + (k1[i] * A71 + k3[i] * A73 + k4[i] * A74 + k5[i] * A75 + k6[i] * A76) * h; }
        m.rhs(t + h, &ynew, &mut k7, &mut w);
        stats[0] += 6;
        let mut err = 0.0;
        for i in 0..n {
            let e = (k1[i] * E1 + k3[i] * E3 + k4[i] * E4 + k5[i] * E5 + k6[i] * E6 + k7[i] * E7) * h;
            let sr = atol + rtol * y[i].re.abs().max(ynew[i].re.abs());
            let si = atol + rtol * y[i].im.abs().max(ynew[i].im.abs());
            err += (e.re / sr).powi(2) + (e.im / si).powi(2);
        }
        let err = (err / (2 * n) as f64).sqrt();
        if !err.is_finite() { return Err(format!("non-finite error estimate at t={t}")); }
        // PI controller (Hairer: beta = 0.04)
        let fac11 = err.powf(0.2 - 0.04 * 0.75);
        let mut fac = fac11 / fac_old.powf(0.04);
        fac = (1.0 / 10.0f64).max((1.0 / 0.2f64).min(fac / 0.9));
        let hnew = h / fac;
        if err <= 1.0 {
            fac_old = err.max(1e-4);
            t += h;
            std::mem::swap(&mut y, &mut ynew);
            stats[1] += 1;
            h = if last_rejected { hnew.min(h) } else { hnew };
            last_rejected = false;
            if clipped {
                t = target;
                if record[si] { outs.push(y.clone()); }
                si += 1;
                h = hnew.max(h_free);             // a short landing step must not shrink h
                // H may jump at a breakpoint: restart the FSAL derivative there
                m.rhs(t, &y, &mut k1, &mut w); stats[0] += 1;
            } else {
                std::mem::swap(&mut k1, &mut k7);   // FSAL
            }
        } else {
            h /= (1.0 / 0.2f64).min(fac11 / 0.9);
            stats[2] += 1;
            last_rejected = true;
        }
        if h < 1e-14 * t_end.max(1.0) { return Err(format!("step size underflow at t={t}")); }
    }
    Ok((outs, stats))
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
fn build_model(
    dim: usize, ncol: usize,
    l_ptr: &PyReadonlyArray1<i64>, l_row: &PyReadonlyArray1<i64>, l_col: &PyReadonlyArray1<i64>,
    l_val: &PyReadonlyArray1<C>, l_freq: &PyReadonlyArray1<f64>, l_amp: &PyReadonlyArray1<f64>,
    l_tone: &PyReadonlyArray1<i64>, l_conj: &PyReadonlyArray1<bool>, g: &PyReadonlyArray1<f64>,
    diag: &PyReadonlyArray1<C>, n_tone: usize, seg_tone: &PyReadonlyArray1<i64>,
    seg_t0: &PyReadonlyArray1<f64>, seg_t1: &PyReadonlyArray1<f64>, seg_off: &PyReadonlyArray1<i64>,
    eta_vals: &PyReadonlyArray1<C>,
) -> PyResult<Model> {
    let mut m = build_model_static(dim, ncol, l_ptr, l_row, l_col, l_val, l_freq, l_amp,
                                   l_tone, l_conj, g, diag)?;
    let (st, s0, s1, so, sv) = (seg_tone.as_slice()?, seg_t0.as_slice()?, seg_t1.as_slice()?,
                                seg_off.as_slice()?, eta_vals.as_slice()?);
    m.etas = (0..n_tone as i64)
        .map(|p| tone_table(p, st, s0, s1, so, sv))
        .collect::<PyResult<Vec<_>>>()?;
    Ok(m)
}

/// Letters, polynomial and diagonal only (no eta tables).
#[allow(clippy::too_many_arguments)]
fn build_model_static(
    dim: usize, ncol: usize,
    l_ptr: &PyReadonlyArray1<i64>, l_row: &PyReadonlyArray1<i64>, l_col: &PyReadonlyArray1<i64>,
    l_val: &PyReadonlyArray1<C>, l_freq: &PyReadonlyArray1<f64>, l_amp: &PyReadonlyArray1<f64>,
    l_tone: &PyReadonlyArray1<i64>, l_conj: &PyReadonlyArray1<bool>, g: &PyReadonlyArray1<f64>,
    diag: &PyReadonlyArray1<C>,
) -> PyResult<Model> {
    let l_ptr = l_ptr.as_slice()?;
    let (l_row, l_col, l_val) = (l_row.as_slice()?, l_col.as_slice()?, l_val.as_slice()?);
    let nlet = l_ptr.len() - 1;
    // union pattern
    let mut pat: Vec<Vec<usize>> = vec![Vec::new(); dim];
    for k in 0..l_row.len() {
        let (r, c) = (l_row[k] as usize, l_col[k] as usize);
        if r >= dim || c >= dim {
            return Err(PyValueError::new_err("letter index out of range"));
        }
        if !pat[r].contains(&c) {
            pat[r].push(c);
        }
    }
    let mut row_ptr = vec![0usize; dim + 1];
    let mut col_idx = Vec::new();
    for r in 0..dim {
        pat[r].sort_unstable();
        col_idx.extend_from_slice(&pat[r]);
        row_ptr[r + 1] = col_idx.len();
    }
    let slot = |r: usize, c: usize| -> usize {
        row_ptr[r] + col_idx[row_ptr[r]..row_ptr[r + 1]].binary_search(&c).unwrap()
    };
    let mut letter_slots = Vec::with_capacity(nlet);
    for l in 0..nlet {
        let s = (l_ptr[l] as usize..l_ptr[l + 1] as usize)
            .map(|k| (slot(l_row[k] as usize, l_col[k] as usize), l_val[k]))
            .collect();
        letter_slots.push(s);
    }
    if diag.len() != dim {
        return Err(PyValueError::new_err("dimension mismatch"));
    }
    Ok(Model {
        dim,
        ncol,
        row_ptr,
        col_idx,
        letter_slots,
        freq: l_freq.as_slice()?.to_vec(),
        amp: l_amp.as_slice()?.to_vec(),
        tone: l_tone.as_slice()?.to_vec(),
        conj: l_conj.as_slice()?.to_vec(),
        g: g.as_slice()?.to_vec(),
        diag: diag.as_slice()?.to_vec(),
        etas: Vec::new(),
        extra: Vec::new(),
    })
}

/// Evolve the columns of `y0` (dim x k) from t = 0 to `t_end`.
///
/// Letters are given in COO form concatenated: `l_ptr[l]..l_ptr[l+1]` index
/// `l_row/l_col/l_val`. Returns (final states dim x k, [num_eval, accepted, rejected]).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn evolve<'py>(
    py: Python<'py>,
    dim: usize,
    l_ptr: PyReadonlyArray1<i64>,
    l_row: PyReadonlyArray1<i64>,
    l_col: PyReadonlyArray1<i64>,
    l_val: PyReadonlyArray1<C>,
    l_freq: PyReadonlyArray1<f64>,
    l_amp: PyReadonlyArray1<f64>,
    l_tone: PyReadonlyArray1<i64>,
    l_conj: PyReadonlyArray1<bool>,
    g: PyReadonlyArray1<f64>,
    diag: PyReadonlyArray1<C>,
    n_tone: usize,
    seg_tone: PyReadonlyArray1<i64>,
    seg_t0: PyReadonlyArray1<f64>,
    seg_t1: PyReadonlyArray1<f64>,
    seg_off: PyReadonlyArray1<i64>,
    eta_vals: PyReadonlyArray1<C>,
    y0: PyReadonlyArray2<C>,
    stops: PyReadonlyArray1<f64>,
    record: PyReadonlyArray1<bool>,
    rtol: f64,
    atol: f64,
    n_max: u64,
) -> PyResult<(Bound<'py, PyArray2<C>>, Bound<'py, PyArray1<u64>>)> {
    let y0a = y0.as_array();
    let (d0, ncol) = (y0a.nrows(), y0a.ncols());
    if d0 != dim {
        return Err(PyValueError::new_err("dimension mismatch"));
    }
    let model = build_model(dim, ncol, &l_ptr, &l_row, &l_col, &l_val, &l_freq, &l_amp,
                            &l_tone, &l_conj, &g, &diag, n_tone, &seg_tone, &seg_t0, &seg_t1,
                            &seg_off, &eta_vals)?;
    let (stops, record) = (stops.as_slice()?.to_vec(), record.as_slice()?.to_vec());
    if stops.len() != record.len() || stops.windows(2).any(|w| w[1] <= w[0]) || stops.first().map_or(false, |&t| t <= 0.0) {
        return Err(PyValueError::new_err("stops must be strictly increasing and > 0"));
    }
    let mut y = vec![C::new(0.0, 0.0); dim * ncol];
    for c in 0..ncol {
        for i in 0..dim {
            y[c * dim + i] = y0a[[i, c]];
        }
    }
    let (outs, stats) = py
        .allow_threads(|| dopri5(&model, y, &stops, &record, rtol, atol, n_max))
        .map_err(|e| PyValueError::new_err(format!("dopri5 failed: {e}")))?;
    // rows = recorded outputs, each row = column-major (dim x ncol) flattened
    let mut out = numpy::ndarray::Array2::<C>::zeros((outs.len(), dim * ncol));
    for (r, o) in outs.iter().enumerate() {
        for k in 0..dim * ncol {
            out[[r, k]] = o[k];
        }
    }
    let st = stats.to_vec();
    Ok((out.into_pyarray(py), st.into_pyarray(py)))
}

/// Debug: dy = -i H(t) y for one state, using exactly the kernel's model.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn rhs_at<'py>(
    py: Python<'py>, dim: usize,
    l_ptr: PyReadonlyArray1<i64>, l_row: PyReadonlyArray1<i64>, l_col: PyReadonlyArray1<i64>,
    l_val: PyReadonlyArray1<C>, l_freq: PyReadonlyArray1<f64>, l_amp: PyReadonlyArray1<f64>,
    l_tone: PyReadonlyArray1<i64>, l_conj: PyReadonlyArray1<bool>, g: PyReadonlyArray1<f64>,
    diag: PyReadonlyArray1<C>, n_tone: usize, seg_tone: PyReadonlyArray1<i64>,
    seg_t0: PyReadonlyArray1<f64>, seg_t1: PyReadonlyArray1<f64>, seg_off: PyReadonlyArray1<i64>,
    eta_vals: PyReadonlyArray1<C>, t: f64, y: PyReadonlyArray1<C>,
) -> PyResult<Bound<'py, PyArray1<C>>> {
    let m = build_model(dim, 1, &l_ptr, &l_row, &l_col, &l_val, &l_freq, &l_amp,
                        &l_tone, &l_conj, &g, &diag, n_tone, &seg_tone, &seg_t0, &seg_t1,
                        &seg_off, &eta_vals)?;
    let mut dy = vec![C::new(0.0, 0.0); dim];
    let mut w = m.work();
    m.rhs(t, y.as_slice()?, &mut dy, &mut w);
    Ok(dy.into_pyarray(py))
}

/// Evaluate tone `p`'s eta interpolant at `t` (for the Python-side exactness guard).
#[pyfunction]
fn eta_interp<'py>(
    py: Python<'py>, p: i64, seg_tone: PyReadonlyArray1<i64>, seg_t0: PyReadonlyArray1<f64>,
    seg_t1: PyReadonlyArray1<f64>, seg_off: PyReadonlyArray1<i64>, eta_vals: PyReadonlyArray1<C>,
    t: PyReadonlyArray1<f64>,
) -> PyResult<Bound<'py, PyArray1<C>>> {
    let tab = tone_table(p, seg_tone.as_slice()?, seg_t0.as_slice()?, seg_t1.as_slice()?,
                         seg_off.as_slice()?, eta_vals.as_slice()?)?;
    let v: Vec<C> = t.as_slice()?.iter().map(|&x| tab.at(x)).collect();
    Ok(v.into_pyarray(py))
}

/// Reusable RHS  f(t, y, eta) = -i H(t) y  for an external integrator (scipy zvode,
/// i.e. QuTiP's default "adams" method). eta_p(t) is passed in per call, so the
/// Hamiltonian is evaluated with the exact Python `_eta_at` values.
#[pyclass(unsendable)]
struct Rhs {
    m: Model,
    w: std::cell::RefCell<Work>,
}

#[pymethods]
impl Rhs {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        dim: usize, ncol: usize,
        l_ptr: PyReadonlyArray1<i64>, l_row: PyReadonlyArray1<i64>, l_col: PyReadonlyArray1<i64>,
        l_val: PyReadonlyArray1<C>, l_freq: PyReadonlyArray1<f64>, l_amp: PyReadonlyArray1<f64>,
        l_tone: PyReadonlyArray1<i64>, l_conj: PyReadonlyArray1<bool>, g: PyReadonlyArray1<f64>,
        diag: PyReadonlyArray1<C>,
    ) -> PyResult<Self> {
        let m = build_model_static(dim, ncol, &l_ptr, &l_row, &l_col, &l_val, &l_freq, &l_amp,
                                   &l_tone, &l_conj, &g, &diag)?;
        let w = std::cell::RefCell::new(m.work());
        Ok(Self { m, w })
    }

    /// Further pump factors per letter: letter l also multiplies by eta_{tone[k]} (or its
    /// conjugate) for k in ptr[l]..ptr[l+1].
    fn set_extra(&mut self, ptr: PyReadonlyArray1<i64>, tone: PyReadonlyArray1<i64>,
                 conj: PyReadonlyArray1<bool>) -> PyResult<()> {
        let (ptr, tone, conj) = (ptr.as_slice()?, tone.as_slice()?, conj.as_slice()?);
        let nlet = self.m.letter_slots.len();
        if ptr.len() != nlet + 1 || tone.len() != conj.len() {
            return Err(PyValueError::new_err("extra: bad lengths"));
        }
        self.m.extra = (0..nlet).map(|l| (ptr[l] as usize..ptr[l + 1] as usize)
            .map(|k| (tone[k] as usize, conj[k])).collect()).collect();
        Ok(())
    }

    /// dy (length dim*ncol, column-major blocks) at time t.
    fn __call__<'py>(&self, py: Python<'py>, t: f64, y: PyReadonlyArray1<C>,
                     eta: PyReadonlyArray1<C>) -> PyResult<Bound<'py, PyArray1<C>>> {
        let (y, eta) = (y.as_slice()?, eta.as_slice()?);
        if y.len() != self.m.dim * self.m.ncol {
            return Err(PyValueError::new_err("state length mismatch"));
        }
        if self.m.tone.iter().any(|&p| p >= 0 && p as usize >= eta.len()) {
            return Err(PyValueError::new_err("eta: too few tones"));
        }
        let mut dy = vec![C::new(0.0, 0.0); y.len()];
        self.m.rhs_eta(t, eta, y, &mut dy, &mut self.w.borrow_mut());
        Ok(dy.into_pyarray(py))
    }
}

/// SciPy ZVODE (Adams, MF=10) driven from Rust on the `Rhs` model: states at every
/// time of `tlist` (row 0 = y0) and the RHS-evaluation count. `eta_fn(t)` must return
/// the list of eta_p(t) for all tones (the exact Python values).
#[pyfunction]
#[pyo3(signature = (rhs, eta_fn, y0, tlist, rtol, atol, nsteps, order=12, first_step=0.0, max_step=0.0, min_step=0.0, hann=None))]
#[allow(clippy::too_many_arguments)]
fn zvode_evolve<'py>(py: Python<'py>, rhs: PyRef<'py, Rhs>, eta_fn: Bound<'py, PyAny>,
                     y0: PyReadonlyArray1<C>, tlist: PyReadonlyArray1<f64>, rtol: f64, atol: f64,
                     nsteps: i32, order: i32, first_step: f64, max_step: f64, min_step: f64,
                     hann: Option<Vec<(f64, f64, f64, f64, C)>>)
                     -> PyResult<(Bound<'py, PyArray2<C>>, u64)> {
    let hann = hann.map(|v| v.into_iter().map(|(amp, t_g, two_pi, pref, ph)|
        zvode::HannEta { amp, t_g, two_pi, pref, ph }).collect::<Vec<_>>());
    let (y0, tl) = (y0.as_slice()?.to_vec(), tlist.as_slice()?.to_vec());
    if y0.len() != rhs.m.dim * rhs.m.ncol || tl.is_empty() {
        return Err(PyValueError::new_err("bad y0 / tlist"));
    }
    let mut w = rhs.w.borrow_mut();
    let (out, nfev) = zvode::run(&rhs.m, &mut w, Some(&eta_fn), hann, &y0, &tl, rtol, atol, nsteps,
                                 order, first_step, max_step, min_step)?;
    let mut arr = numpy::ndarray::Array2::<C>::zeros((out.len(), y0.len()));
    for (r, o) in out.iter().enumerate() {
        for k in 0..o.len() { arr[[r, k]] = o[k]; }
    }
    Ok((arr.into_pyarray(py), nfev))
}

/// Evaluate the Rust raised-cosine eta (for the Python-side bit-for-bit check).
#[pyfunction]
fn hann_eta<'py>(py: Python<'py>, spec: (f64, f64, f64, f64, C), t: PyReadonlyArray1<f64>)
                 -> PyResult<Bound<'py, PyArray1<C>>> {
    let h = zvode::HannEta { amp: spec.0, t_g: spec.1, two_pi: spec.2, pref: spec.3, ph: spec.4 };
    Ok(t.as_slice()?.iter().map(|&x| h.at(x)).collect::<Vec<_>>().into_pyarray(py))
}

#[pymodule]
fn snail_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(hann_eta, m)?)?;
    m.add_function(wrap_pyfunction!(zvode_evolve, m)?)?;
    m.add_class::<Rhs>()?;
    m.add_function(wrap_pyfunction!(evolve, m)?)?;
    m.add_function(wrap_pyfunction!(eta_interp, m)?)?;
    m.add_function(wrap_pyfunction!(rhs_at, m)?)?;
    Ok(())
}
