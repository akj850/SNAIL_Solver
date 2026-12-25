"""Tolerance-convergence study: QuTiP sesolve vs Rust DP5 on the full time-dependent
Hamiltonian. If the engines differ only numerically, both converge to the same
state as the tolerances tighten.

usage: python scripts/convergence_qutip_vs_rust.py <device.json>
"""
import os, sys, time, numpy as np
os.environ.pop("SNAIL_ENGINE", None)
from snail_solver.device_utils import load_device, build_coupler
from snail_solver.tune_up import nominal_t_g, fixed_eta_amp_scale
from snail_solver import rust_engine as re_

cfg = load_device(sys.argv[1]); cfg["coupler_levels"] = 16
TOLS = [(1e-8, 1e-6), (1e-10, 1e-8), (1e-12, 1e-10), (1e-13, 1e-11)]
POINTS = [(1.3, 0.0), (0.78, -0.004), (1.3, 0.003)]          # (|eta|, pump offset GHz)
print(f"{'eta':>5s} {'off':>7s} {'atol':>6s} {'rtol':>6s}   {'|q - q_tight|':>13s} "
      f"{'|r - r_tight|':>13s} {'|r - q|':>10s}   t_qutip  t_rust", flush=True)
for e, off in POINTS:
    t_g = nominal_t_g(cfg, e); amp = fixed_eta_amp_scale(cfg, t_g, e)
    cpl, wp, eta = build_coupler(cfg, t_g, amp, off)
    start = cpl.fock_index([1, 0, 0])
    Q, R, TQ, TR = [], [], [], []
    for atol, rtol in TOLS:
        t0 = time.perf_counter()
        Q.append(cpl.evolve_state([1, 0, 0], t_g, atol=atol, rtol=rtol, nsteps=50_000_000))
        TQ.append(time.perf_counter() - t0); t0 = time.perf_counter()
        R.append(re_.evolve_columns(cpl, [start], t_g, atol=atol, rtol=rtol)[0][:, 0])
        TR.append(time.perf_counter() - t0)
    for i, (atol, rtol) in enumerate(TOLS):
        print(f"{e:5.2f} {off:+7.3f} {atol:6.0e} {rtol:6.0e}   {np.linalg.norm(Q[i]-Q[-1]):13.2e} "
              f"{np.linalg.norm(R[i]-R[-1]):13.2e} {np.linalg.norm(R[i]-Q[i]):10.2e}   "
              f"{TQ[i]:7.1f} {TR[i]:7.2f}", flush=True)
