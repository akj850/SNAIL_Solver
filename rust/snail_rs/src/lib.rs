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

const STENCIL: usize = 8;

struct EtaTable {
    t0: f64,
    h: f64,
    vals: Vec<C>,
    w: [f64; STENCIL], // barycentric weights for equispaced nodes
}

impl EtaTable {
    fn new(t0: f64, h: f64, vals: Vec<C>) -> Self {
        // w_j = (-1)^j binom(n-1, j) for equispaced nodes
        let mut w = [0.0; STENCIL];
        let mut b = 1.0;
        for j in 0..STENCIL {
            w[j] = if j % 2 == 0 { b } else { -b };
            b = b * ((STENCIL - 1 - j) as f64) / ((j + 1) as f64);
        }
        Self { t0, h, vals, w }
    }

    #[inline]
    fn at(&self, t: f64) -> C {
        let n = self.vals.len();
        let s = (t - self.t0) / self.h;
        let half = (STENCIL / 2) as isize;
        let mut i0 = s.floor() as isize - (half - 1);
        i0 = i0.clamp(0, n as isize - STENCIL as isize);
        let i0 = i0 as usize;
        let mut num = C::new(0.0, 0.0);
        let mut den = 0.0;
        for j in 0..STENCIL {
            let d = s - (i0 + j) as f64;
            if d == 0.0 {
                return self.vals[i0 + j];
            }
            let c = self.w[j] / d;
            num += self.vals[i0 + j] * c;
            den += c;
        }
        num / den
    }
}

struct Model {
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
    etas: Vec<EtaTable>,
}

impl Model {
    #[inline]
    fn x_values(&self, t: f64, xv: &mut [C]) {
        for v in xv.iter_mut() {
            *v = C::new(0.0, 0.0);
        }
        let eta_now: Vec<C> = self.etas.iter().map(|e| e.at(t)).collect();
        for l in 0..self.letter_slots.len() {
            let mut c = C::from_polar(self.amp[l], -self.freq[l] * t);
            if self.tone[l] >= 0 {
                let e = eta_now[self.tone[l] as usize];
                c *= if self.conj[l] { e.conj() } else { e };
            }
            for &(slot, v) in &self.letter_slots[l] {
                xv[slot] += c * v;
            }
        }
    }

    #[inline]
    fn spmv(&self, xv: &[C], x: &[C], out: &mut [C]) {
        for r in 0..self.dim {
            let mut acc = C::new(0.0, 0.0);
            for k in self.row_ptr[r]..self.row_ptr[r + 1] {
                acc += xv[k] * x[self.col_idx[k]];
            }
            out[r] = acc;
        }
    }

    /// dy = -i H(t) y for each column (column-major blocks of length dim).
    fn rhs(&self, t: f64, y: &[C], dy: &mut [C]) {
        let mut xv = vec![C::new(0.0, 0.0); self.col_idx.len()];
        self.x_values(t, &mut xv);
        let nmax = self.g.len() - 1;
        let mut acc = vec![C::new(0.0, 0.0); self.dim];
        let mut tmp = vec![C::new(0.0, 0.0); self.dim];
        let mi = C::new(0.0, -1.0);
        for c in 0..self.ncol {
            let yc = &y[c * self.dim..(c + 1) * self.dim];
            // Horner: acc = g_N y; acc = X acc + g_n y ... down to n = 0
            for i in 0..self.dim {
                acc[i] = yc[i] * self.g[nmax];
            }
            for n in (0..nmax).rev() {
                self.spmv(&xv, &acc, &mut tmp);
                for i in 0..self.dim {
                    acc[i] = tmp[i] + yc[i] * self.g[n];
                }
            }
            let dc = &mut dy[c * self.dim..(c + 1) * self.dim];
            for i in 0..self.dim {
                dc[i] = mi * (acc[i] + self.diag[i] * yc[i]);
            }
        }
    }
}

/// Adaptive Dormand-Prince 5(4) (FSAL), Hairer's RMS error norm and step control.
/// Returns (y(t_end), [num_eval, accepted, rejected]).
fn dopri5(m: &Model, mut y: Vec<C>, t_end: f64, rtol: f64, atol: f64, n_max: u64)
    -> Result<(Vec<C>, [u64; 3]), String> {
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
    m.rhs(t, &y, &mut k1); stats[0] += 1;
    // initial step (Hairer's heuristic, simplified): h = 0.01 * ||y|| / ||f||
    let sc = |yi: f64| atol + rtol * yi.abs();
    let mut d0 = 0.0; let mut d1 = 0.0;
    for i in 0..n {
        d0 += (y[i].re / sc(y[i].re)).powi(2) + (y[i].im / sc(y[i].im)).powi(2);
        d1 += (k1[i].re / sc(y[i].re)).powi(2) + (k1[i].im / sc(y[i].im)).powi(2);
    }
    let mut h = if d0 < 1e-10 || d1 < 1e-10 { 1e-6 } else { 0.01 * (d0 / d1).sqrt() };
    h = h.min(t_end);
    let mut fac_old: f64 = 1e-4;
    let mut last_rejected = false;
    while t < t_end {
        if stats[1] + stats[2] >= n_max { return Err(format!("n_max {n_max} steps exceeded at t={t}")); }
        if t + h >= t_end { h = t_end - t; }
        for i in 0..n { yt[i] = y[i] + k1[i] * (h * A21); }
        m.rhs(t + C2 * h, &yt, &mut k2);
        for i in 0..n { yt[i] = y[i] + (k1[i] * A31 + k2[i] * A32) * h; }
        m.rhs(t + C3 * h, &yt, &mut k3);
        for i in 0..n { yt[i] = y[i] + (k1[i] * A41 + k2[i] * A42 + k3[i] * A43) * h; }
        m.rhs(t + C4 * h, &yt, &mut k4);
        for i in 0..n { yt[i] = y[i] + (k1[i] * A51 + k2[i] * A52 + k3[i] * A53 + k4[i] * A54) * h; }
        m.rhs(t + C5 * h, &yt, &mut k5);
        for i in 0..n { yt[i] = y[i] + (k1[i] * A61 + k2[i] * A62 + k3[i] * A63 + k4[i] * A64 + k5[i] * A65) * h; }
        m.rhs(t + h, &yt, &mut k6);
        for i in 0..n { ynew[i] = y[i] + (k1[i] * A71 + k3[i] * A73 + k4[i] * A74 + k5[i] * A75 + k6[i] * A76) * h; }
        m.rhs(t + h, &ynew, &mut k7);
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
            std::mem::swap(&mut k1, &mut k7);   // FSAL
            stats[1] += 1;
            h = if last_rejected { hnew.min(h) } else { hnew };
            last_rejected = false;
        } else {
            h /= (1.0 / 0.2f64).min(fac11 / 0.9);
            stats[2] += 1;
            last_rejected = true;
        }
        if h < 1e-14 * t_end.max(1.0) { return Err(format!("step size underflow at t={t}")); }
    }
    Ok((y, stats))
}

#[allow(clippy::too_many_arguments)]
fn build_model(
    dim: usize, ncol: usize,
    l_ptr: &PyReadonlyArray1<i64>, l_row: &PyReadonlyArray1<i64>, l_col: &PyReadonlyArray1<i64>,
    l_val: &PyReadonlyArray1<C>, l_freq: &PyReadonlyArray1<f64>, l_amp: &PyReadonlyArray1<f64>,
    l_tone: &PyReadonlyArray1<i64>, l_conj: &PyReadonlyArray1<bool>, g: &PyReadonlyArray1<f64>,
    diag: &PyReadonlyArray1<C>, eta_t0: f64, eta_h: f64, eta: &PyReadonlyArray2<C>,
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
    let eta_arr = eta.as_array();
    let etas = (0..eta_arr.nrows())
        .map(|p| EtaTable::new(eta_t0, eta_h, eta_arr.row(p).to_vec()))
        .collect::<Vec<_>>();
    if etas.iter().any(|e| e.vals.len() < STENCIL) {
        return Err(PyValueError::new_err("eta table shorter than the stencil"));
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
        etas,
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
    eta_t0: f64,
    eta_h: f64,
    eta: PyReadonlyArray2<C>,
    y0: PyReadonlyArray2<C>,
    t_end: f64,
    rtol: f64,
    atol: f64,
    n_max: u32,
) -> PyResult<(Bound<'py, PyArray2<C>>, Bound<'py, PyArray1<u64>>)> {
    let y0a = y0.as_array();
    let (d0, ncol) = (y0a.nrows(), y0a.ncols());
    if d0 != dim {
        return Err(PyValueError::new_err("dimension mismatch"));
    }
    let model = build_model(dim, ncol, &l_ptr, &l_row, &l_col, &l_val, &l_freq, &l_amp,
                            &l_tone, &l_conj, &g, &diag, eta_t0, eta_h, &eta)?;
    let mut y = vec![C::new(0.0, 0.0); dim * ncol];
    for c in 0..ncol {
        for i in 0..dim {
            y[c * dim + i] = y0a[[i, c]];
        }
    }
    let (yc, stats) = py
        .allow_threads(|| dopri5(&model, y, t_end, rtol, atol, n_max as u64))
        .map_err(|e| PyValueError::new_err(format!("dopri5 failed: {e}")))?;
    let mut out = numpy::ndarray::Array2::<C>::zeros((dim, ncol));
    for c in 0..ncol {
        for i in 0..dim {
            out[[i, c]] = yc[c * dim + i];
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
    diag: PyReadonlyArray1<C>, eta_t0: f64, eta_h: f64, eta: PyReadonlyArray2<C>,
    t: f64, y: PyReadonlyArray1<C>,
) -> PyResult<Bound<'py, PyArray1<C>>> {
    let m = build_model(dim, 1, &l_ptr, &l_row, &l_col, &l_val, &l_freq, &l_amp,
                        &l_tone, &l_conj, &g, &diag, eta_t0, eta_h, &eta)?;
    let mut dy = vec![C::new(0.0, 0.0); dim];
    m.rhs(t, y.as_slice()?, &mut dy);
    Ok(dy.into_pyarray(py))
}

/// Evaluate the eta interpolant (for the Python-side exactness guard).
#[pyfunction]
fn eta_interp<'py>(
    py: Python<'py>,
    eta_t0: f64,
    eta_h: f64,
    eta: PyReadonlyArray1<C>,
    t: PyReadonlyArray1<f64>,
) -> PyResult<Bound<'py, PyArray1<C>>> {
    let tab = EtaTable::new(eta_t0, eta_h, eta.as_slice()?.to_vec());
    let v: Vec<C> = t.as_slice()?.iter().map(|&x| tab.at(x)).collect();
    Ok(v.into_pyarray(py))
}

#[pymodule]
fn snail_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(evolve, m)?)?;
    m.add_function(wrap_pyfunction!(eta_interp, m)?)?;
    m.add_function(wrap_pyfunction!(rhs_at, m)?)?;
    Ok(())
}
