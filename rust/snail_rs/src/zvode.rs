//! QuTiP-matched integration: SciPy's own ZVODE (C, vendored verbatim) driven from Rust,
//! exactly as `scipy.integrate.ode("zvode", method="adams")` drives it under QuTiP's
//! `sesolve`, with -i H(t) y from the Rust model. No Python frame per RHS call (except
//! an optional exact `eta` callback).

use crate::{Model, Work};
use num_complex::Complex64 as C;
use pyo3::prelude::*;
use std::os::raw::{c_int, c_void};

type ZvodeF = extern "C" fn(c_int, f64, *mut C, *mut C, *mut C, *mut c_int);

extern "C" {
    fn snail_zvode_new() -> *mut c_void;
    fn snail_zvode_free(s: *mut c_void);
    fn snail_zvode_call(s: *mut c_void, f: ZvodeF, neq: c_int, y: *mut C, t: *mut f64,
                        tout: *mut f64, rtol: *mut f64, atol: *mut f64, itask: *mut c_int,
                        istate: *mut c_int, zwork: *mut C, lzw: c_int, rwork: *mut f64,
                        lrw: c_int, iwork: *mut c_int, liw: c_int, mf: c_int, rpar: *mut C);
}

// BLAS/LAPACK symbols zvode.c references. With MF=10 (Adams, functional iteration --
// QuTiP's setting) only zcopy is reached; the arithmetic is inlined in zvode.c.
#[no_mangle]
pub unsafe extern "C" fn zcopy_(n: *mut c_int, x: *mut C, incx: *mut c_int, y: *mut C, incy: *mut c_int) {
    let (n, ix, iy) = (*n as isize, *incx as isize, *incy as isize);
    if n <= 0 { return; }
    let (mut kx, mut ky) = (if ix < 0 { (1 - n) * ix } else { 0 }, if iy < 0 { (1 - n) * iy } else { 0 });
    for _ in 0..n {
        *y.offset(ky) = *x.offset(kx);
        kx += ix; ky += iy;
    }
}
macro_rules! unreachable_lapack {
    ($($name:ident),*) => {$(
        #[no_mangle]
        pub extern "C" fn $name() { eprintln!(concat!("snail_rs: ", stringify!($name), " called (MF!=10)")); std::process::abort(); }
    )*};
}
unreachable_lapack!(zaxpy_, zscal_, zgetrf_, zgetrs_, zgbtrf_, zgbtrs_);

/// eta_p(t) of a raised-cosine pump without DRAG or chirp, in the exact operation
/// order of `ZhouCoupler._eta_at` / `RaisedCosine.value_at`:
///   ((amp * 0.5) * (1.0 - cos((two_pi * t) / t_g))) * support,  then
///   (prefactor * amplitude) * e^{i phi_p}   (real promoted to complex, as NumPy does).
/// `prefactor` and `e^{i phi_p}` come from Python unchanged; the caller verifies the
/// result bit-for-bit against `_eta` before using it.
#[derive(Clone, Copy)]
pub(crate) struct HannEta { pub amp: f64, pub t_g: f64, pub two_pi: f64, pub pref: f64, pub ph: C }

impl HannEta {
    #[inline]
    pub(crate) fn at(&self, t: f64) -> C {
        let support = if t >= 0.0 && t <= self.t_g { 1.0 } else { 0.0 };
        let amplitude = ((self.amp * 0.5) * (1.0 - ((self.two_pi * t) / self.t_g).cos())) * support;
        let r = self.pref * amplitude;
        C::new(r * self.ph.re - 0.0 * self.ph.im, r * self.ph.im + 0.0 * self.ph.re)
    }
}

pub(crate) struct Ctx<'a, 'py> {
    pub hann: Option<Vec<HannEta>>,
    pub m: &'a Model,
    pub w: &'a mut Work,
    pub eta: Vec<C>,
    pub eta_fn: Option<&'a Bound<'py, PyAny>>,
    pub err: Option<PyErr>,
    pub nfev: u64,
}

extern "C" fn rhs_cb(neq: c_int, t: f64, y: *mut C, ydot: *mut C, rpar: *mut C, _ipar: *mut c_int) {
    let ctx = unsafe { &mut *(rpar as *mut Ctx) };
    let n = neq as usize;
    let (y, dy) = unsafe { (std::slice::from_raw_parts(y, n), std::slice::from_raw_parts_mut(ydot, n)) };
    ctx.nfev += 1;
    if ctx.err.is_some() {
        dy.fill(C::new(f64::NAN, f64::NAN));
        return;
    }
    if let Some(h) = &ctx.hann {
        for (p, e) in h.iter().enumerate() { ctx.eta[p] = e.at(t); }
    } else if let Some(f) = ctx.eta_fn {
        // exact eta_p(t) from Python (ZhouCoupler._eta for every tone), as QuTiP's coefficients
        match f.call1((t,)).and_then(|r| r.extract::<Vec<C>>()) {
            Ok(v) => { let k = ctx.eta.len(); ctx.eta.copy_from_slice(&v[..k]); }
            Err(e) => { ctx.err = Some(e); dy.fill(C::new(f64::NAN, f64::NAN)); return; }
        }
    } else {
        for (p, e) in ctx.m.etas.iter().enumerate() { ctx.eta[p] = e.at(t); }
    }
    let eta = std::mem::take(&mut ctx.eta);
    ctx.m.rhs_eta(t, &eta, y, dy, ctx.w);
    ctx.eta = eta;
}

/// Integrate y' = -i H(t) y from tlist[0] through every later time in `tlist`, exactly as
/// SciPy's `ode.integrate(t)` loop does (itask=1, istate 1 then 2). Returns the states at
/// tlist (first row = y0), the RHS count and the final istate.
pub(crate) fn run(m: &Model, w: &mut Work, eta_fn: Option<&Bound<'_, PyAny>>,
                  hann: Option<Vec<HannEta>>, y0: &[C],
                  tlist: &[f64], rtol: f64, atol: f64, nsteps: i32, order: i32,
                  first_step: f64, max_step: f64, min_step: f64)
                  -> Result<(Vec<Vec<C>>, u64), PyErr> {
    let n = y0.len();
    let lzw = 15 * n; let lrw = 20 + n; let liw = 30;      // SciPy's sizes for mf=10
    let mut zwork = vec![C::new(0.0, 0.0); lzw];
    let mut rwork = vec![0.0f64; lrw];
    rwork[4] = first_step; rwork[5] = max_step; rwork[6] = min_step;
    let mut iwork = vec![0 as c_int; liw];
    iwork[4] = order; iwork[5] = nsteps; iwork[6] = 2;
    let (mut rtol, mut atol) = (rtol, atol);
    let mut ctx = Ctx { hann, m, w, eta: vec![C::new(0.0, 0.0); m.n_tones().max(1)], eta_fn, err: None, nfev: 0 };
    let state = unsafe { snail_zvode_new() };
    let mut y = y0.to_vec();
    let mut t = tlist[0];
    let mut istate: c_int = 1;
    let mut out = vec![y.clone()];
    let mut result = Ok(());
    for &tt in &tlist[1..] {
        if tt != t {
            let mut tout = tt;
            let mut itask: c_int = 1;
            unsafe {
                snail_zvode_call(state, rhs_cb, n as c_int, y.as_mut_ptr(), &mut t, &mut tout,
                                 &mut rtol, &mut atol, &mut itask, &mut istate, zwork.as_mut_ptr(),
                                 lzw as c_int, rwork.as_mut_ptr(), lrw as c_int, iwork.as_mut_ptr(),
                                 liw as c_int, 10, &mut ctx as *mut Ctx as *mut C);
            }
            if let Some(e) = ctx.err.take() { result = Err(e); break; }
            if istate < 0 {
                result = Err(pyo3::exceptions::PyRuntimeError::new_err(format!(
                    "zvode failed: istate={istate} at t={t} (target {tt})")));
                break;
            }
            istate = 2;
        }
        out.push(y.clone());
    }
    unsafe { snail_zvode_free(state) };
    result.map(|_| (out, ctx.nfev))
}
