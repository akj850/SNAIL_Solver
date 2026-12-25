"""QuTiP sesolve vs SNAIL_ENGINE=rust-zvode (same zvode, Rust RHS) vs rust (DP5).

usage: python scripts/validate_rust_zvode.py <device.json> [atol rtol]
"""
import os, sys, time, numpy as np
os.environ.pop("SNAIL_ENGINE", None)
from snail_solver.device_utils import load_device, build_coupler
from snail_solver.tune_up import nominal_t_g, fixed_eta_amp_scale
from snail_solver import rust_engine as re_

cfg = load_device(sys.argv[1]); cfg["coupler_levels"] = 16
atol, rtol = (float(sys.argv[2]), float(sys.argv[3])) if len(sys.argv) > 3 else (1e-10, 1e-8)
t_g = nominal_t_g(cfg, 1.3); amp = fixed_eta_amp_scale(cfg, t_g, 1.3)
cpl, wp, eta = build_coupler(cfg, t_g, amp, 0.0)
start = cpl.fock_index([1, 0, 0]); tgt = cpl.fock_index([0, 1, 0])
print(f"dim {cpl.dim}  t_g {t_g:.4f} ns  atol {atol:g} rtol {rtol:g}", flush=True)

# 1) RHS: Rust vs QuTiP's own QobjEvo (the -i H(t) psi sesolve integrates)
import qutip as qt
H = cpl.to_qutip_hamiltonian()
rhs = re_._rhs_object(cpl)
rng = np.random.default_rng(0)
worst = 0.0
for t in rng.uniform(0, t_g, 20):
    y = rng.normal(size=cpl.dim) + 1j * rng.normal(size=cpl.dim); y /= np.linalg.norm(y)
    ref = -1j * (H(t).full() @ y)
    e = np.array([cpl._eta(tn, t) for tn in cpl._pump_tones] or [0j])
    got = np.asarray(rhs(t, y, e))
    worst = max(worst, np.max(np.abs(got - ref)) / np.max(np.abs(ref)))
print(f"RHS  max rel |rust - qutip| over 20 random (t, psi): {worst:.2e}", flush=True)

# 2) full solve, identical tlist / options
os.environ.pop("SNAIL_ENGINE", None)
t0 = time.perf_counter(); q = cpl.evolve_state([1, 0, 0], t_g, atol=atol, rtol=rtol); tq = time.perf_counter() - t0
print(f"qutip       {tq:8.2f} s  P01={abs(q[tgt])**2:.15f}", flush=True)
os.environ["SNAIL_ENGINE"] = "rust-zvode"
t0 = time.perf_counter(); z = cpl.evolve_state([1, 0, 0], t_g, atol=atol, rtol=rtol); tz = time.perf_counter() - t0
_, st = re_.evolve_zvode(cpl, start, np.linspace(0, t_g, int(np.clip(np.ceil(t_g / 5), 1, 4000)) + 1),
                         atol=atol, rtol=rtol)
print(f"rust-zvode  {tz:8.2f} s  P01={abs(z[tgt])**2:.15f}  ||z-q||={np.linalg.norm(z-q):.2e}  "
      f"nfev={st['nfev']}  {tq/tz:.1f}x", flush=True)
os.environ["SNAIL_ENGINE"] = "rust"
t0 = time.perf_counter(); r = cpl.evolve_state([1, 0, 0], t_g, atol=atol, rtol=rtol); tr = time.perf_counter() - t0
print(f"rust (DP5)  {tr:8.2f} s  P01={abs(r[tgt])**2:.15f}  ||r-q||={np.linalg.norm(r-q):.2e}  {tq/tr:.1f}x", flush=True)
