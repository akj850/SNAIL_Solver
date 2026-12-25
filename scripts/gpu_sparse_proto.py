"""Prototype: the Rust kernel's sparse method in JAX, vmapped over pump offsets on the GPU.
Per trajectory: adaptive Dormand-Prince 5(4), steps land on envelope breakpoints, 4 columns.
Validates the 4x4 propagator against snail_rs (Rust) at sample offsets, then times batches."""
import os, sys, time, numpy as np
os.environ["SNAIL_ENGINE"] = "rust"
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import jax, jax.numpy as jnp
from jax import lax
jax.config.update("jax_enable_x64", True)
from snail_solver.device_utils import load_device, build_coupler
from snail_solver.subharmonic_gate_scan import scan_config
from snail_solver.subharmonic_convergence import config_at_wp
from snail_solver.tune_up import nominal_t_g, fixed_eta_amp_scale
from snail_solver import rust_engine as RE

run = "results/calibrated/calib_kf_eta1p3_16lvl_1MHz_2026-12-22"
cfg = scan_config(load_device(f"{run}/devices/6Gate4.7SNAIL_kerrfree.json"), max_drag_channels=0, envelope_m=3)
cfg = config_at_wp(cfg, 1.636, branch="above", levels=16)
t_g = nominal_t_g(cfg, 1.3); amp = fixed_eta_amp_scale(cfg, t_g, 1.3)
cpl, wp, eta = build_coupler(cfg, t_g, amp, 0.0)
dim = cpl.dim; idx = cpl._subspace_indices(0, 1)
pk = RE._static_pack(cpl); es = RE._eta_segments(cpl, t_g)
print(f"dim {dim} t_g {t_g:.2f} ns  {jax.devices()}  letters {len(pk['l_freq'])}", flush=True)

# --- union sparsity pattern; letter values scattered into it --------------------
nlet = len(pk["l_freq"]); ptr = pk["l_ptr"]
pairs = sorted(set(zip(pk["l_row"].tolist(), pk["l_col"].tolist())))
slot = {p: i for i, p in enumerate(pairs)}; nnz = len(pairs)
rows = np.array([p[0] for p in pairs]); cols = np.array([p[1] for p in pairs])
L = np.zeros((nlet, nnz), complex)
for l in range(nlet):
    for k in range(ptr[l], ptr[l + 1]):
        L[l, slot[(pk["l_row"][k], pk["l_col"][k])]] += pk["l_val"][k]
sign = np.where(pk["l_tone"] < 0, 0.0, np.where(pk["l_conj"], -1.0, 1.0))   # d freq / d omega_p
g = pk["g"]; nmax = len(g) - 1; diag = pk["diag"]
print(f"union nnz {nnz} (dense would be {dim*dim})", flush=True)

# --- eta: piecewise 8-point Lagrange, same as the Rust table --------------------
assert es["n_tone"] == 1
s_t0, s_t1, off = es["seg_t0"], es["seg_t1"], es["seg_off"]
ns = np.diff(off); nseg = len(ns); W = int(ns.max())
tab = np.zeros((nseg, W), complex)
for k in range(nseg): tab[k, :ns[k]] = es["eta_vals"][off[k]:off[k + 1]]
s_h = (s_t1 - s_t0) / (ns - 1)
w8 = np.array([(-1) ** j * float(np.math.comb(7, j)) if hasattr(np, "math") else 0 for j in range(8)])
from math import comb
w8 = np.array([(-1) ** j * comb(7, j) for j in range(8)], float)
J = dict(L=jnp.asarray(L), rows=jnp.asarray(rows), cols=jnp.asarray(cols), freq=jnp.asarray(pk["l_freq"]),
         amp=jnp.asarray(pk["l_amp"]), tone=jnp.asarray(pk["l_tone"]), conj=jnp.asarray(pk["l_conj"]),
         sign=jnp.asarray(sign), g=jnp.asarray(g), diag=jnp.asarray(diag), tab=jnp.asarray(tab),
         s_t0=jnp.asarray(s_t0), s_h=jnp.asarray(s_h), ns=jnp.asarray(ns), w8=jnp.asarray(w8))

def eta_at(t):
    k = jnp.clip(jnp.searchsorted(J["s_t0"], t, side="right") - 1, 0, nseg - 1)
    s = (t - J["s_t0"][k]) / J["s_h"][k]
    i0 = jnp.clip(jnp.floor(s).astype(int) - 3, 0, J["ns"][k] - 8)
    v = lax.dynamic_slice(J["tab"][k], (i0,), (8,))
    d = s - (i0 + jnp.arange(8))
    hit = d == 0
    c = J["w8"] / jnp.where(hit, 1.0, d)
    interp = jnp.sum(c * v) / jnp.sum(c)
    return jnp.where(jnp.any(hit), jnp.sum(jnp.where(hit, v, 0)), interp)

def rhs(t, Y, dw):
    e = eta_at(t)
    pump = jnp.where(J["tone"] < 0, 1.0 + 0j, jnp.where(J["conj"], jnp.conj(e), e))
    coef = J["amp"] * jnp.exp(-1j * (J["freq"] + J["sign"] * dw) * t) * pump
    xv = coef @ J["L"]
    def X(Z):
        return jax.ops.segment_sum(xv[:, None] * Z[J["cols"]], J["rows"], num_segments=dim)
    acc = J["g"][nmax] * Y
    for n in range(nmax - 1, -1, -1):
        acc = X(acc) + J["g"][n] * Y
    return -1j * (acc + J["diag"][:, None] * Y)

# Dormand-Prince 5(4) tableau (same as the Rust kernel)
A = [[1/5], [3/40, 9/40], [44/45, -56/15, 32/9], [19372/6561, -25360/2187, 64448/6561, -212/729],
     [9017/3168, -355/33, 46732/5247, 49/176, -5103/18656]]
C = [1/5, 3/10, 4/5, 8/9, 1.0]
B5 = [35/384, 0, 500/1113, 125/192, -2187/6784, 11/84]
E = [71/57600, 0, -71/16695, 71/1920, -17253/339200, 22/525, -1/40]
bps = sorted({b for tone in cpl._pump_tones for b in RE.tone_breakpoints(tone) if 0 < b < t_g} | {t_g})
STOPS = jnp.asarray(bps); NSTOP = len(bps)

def solve_one(dw, rtol=1e-8, atol=1e-10):
    Y0 = jnp.zeros((dim, 4), complex).at[jnp.asarray(idx), jnp.arange(4)].set(1.0)
    k1 = rhs(0.0, Y0, dw)
    st = dict(t=0.0, h=1e-3, Y=Y0, k1=k1, fo=1e-4, si=0, nacc=0, nrej=0, lastrej=False)
    def cond(s): return s["si"] < NSTOP
    def body(s):
        t, Y, k1 = s["t"], s["Y"], s["k1"]
        target = STOPS[s["si"]]
        clipped = t + s["h"] >= target
        h = jnp.where(clipped, target - t, s["h"])
        ks = [k1]
        for i in range(5):
            Yi = Y + h * sum(a * kk for a, kk in zip(A[i], ks))
            ks.append(rhs(t + C[i] * h, Yi, dw))
        Yn = Y + h * sum(b * kk for b, kk in zip(B5, ks))
        k7 = rhs(t + h, Yn, dw); ks.append(k7)
        err_v = h * sum(e * kk for e, kk in zip(E, ks))
        def comp(z): return jnp.concatenate([z.real.ravel(), z.imag.ravel()])
        sc = atol + rtol * jnp.maximum(jnp.abs(comp(Y)), jnp.abs(comp(Yn)))
        err = jnp.sqrt(jnp.mean((comp(err_v) / sc) ** 2))
        fac11 = err ** (0.2 - 0.04 * 0.75)
        fac = jnp.clip(fac11 / s["fo"] ** 0.04 / 0.9, 1 / 10, 1 / 0.2)
        hnew = h / fac
        acc = err <= 1.0
        h_acc = jnp.where(s["lastrej"], jnp.minimum(hnew, h), hnew)
        h_acc = jnp.where(clipped, jnp.maximum(h_acc, s["h"]), h_acc)
        k1_land = rhs(target, Yn, dw)            # FSAL restart after landing (computed always; cheap enough)
        new_k1 = jnp.where(acc, jnp.where(clipped, k1_land, k7), k1)
        return dict(t=jnp.where(acc, jnp.where(clipped, target, t + h), t),
                    h=jnp.where(acc, h_acc, h / jnp.minimum(1 / 0.2, fac11 / 0.9)),
                    Y=jnp.where(acc, Yn, Y), k1=new_k1,
                    fo=jnp.where(acc, jnp.maximum(err, 1e-4), s["fo"]),
                    si=s["si"] + jnp.where(acc & clipped, 1, 0),
                    nacc=s["nacc"] + acc.astype(int), nrej=s["nrej"] + (~acc).astype(int),
                    lastrej=~acc)
    out = lax.while_loop(cond, body, st)
    return out["Y"][jnp.asarray(idx), :], out["nacc"], out["nrej"]

solve_batch = jax.jit(jax.vmap(solve_one))
offs_MHz = np.linspace(-4, 4, 164)
dW = 2 * np.pi * offs_MHz * 1e-3
ref = [0, 82, 163]
Uref = {}
for i in ref:
    c, _, _ = build_coupler(cfg, t_g, amp, offs_MHz[i] * 1e-3)
    Uref[i] = c.propagator_columns(0, 1, t_g)
for B in [int(b) for b in (sys.argv[1] if len(sys.argv) > 1 else "1,41,164,656").split(",")]:
    sel = np.round(np.linspace(0, 163, B)).astype(int) if B > 1 else np.array([82])
    sel = np.resize(sel, B)
    x = jnp.asarray(dW[sel])
    t0 = time.perf_counter(); U, na, nr = solve_batch(x); U.block_until_ready(); t_first = time.perf_counter() - t0
    t0 = time.perf_counter(); U, na, nr = solve_batch(x); U.block_until_ready(); t_run = time.perf_counter() - t0
    U = np.asarray(U)
    errs = [np.max(np.abs(U[k] - Uref[i])) for k, i in enumerate(sel) if i in Uref]
    print(f"sparse-jax f64 B={B:4d}: {t_run:8.2f} s ({t_run/B:7.3f} s/point; first {t_first:.1f} s)  "
          f"steps {int(np.mean(na))} rej {int(np.mean(nr))}  max|U-U_rust| {max(errs) if errs else float('nan'):.1e}", flush=True)
