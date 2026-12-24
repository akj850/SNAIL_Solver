import sys, time, numpy as np
from snail_solver.device_utils import load_device, build_coupler
from snail_solver.tune_up import nominal_t_g, fixed_eta_amp_scale
from snail_solver import rust_engine as re_
cfg = load_device(sys.argv[1]); cfg["coupler_levels"] = 16
t_g = nominal_t_g(cfg, 1.3); amp = fixed_eta_amp_scale(cfg, t_g, 1.3)
cpl, wp, eta = build_coupler(cfg, t_g, amp, 0.0)
start = cpl.fock_index([1, 0, 0]); tgt = cpl.fock_index([0, 1, 0])
res = {}
for name, tol in [("default", (1e-10, 1e-8)), ("tight", (1e-13, 1e-11))]:
    t = time.perf_counter(); r, st = re_.evolve_columns(cpl, [start], t_g, atol=tol[0], rtol=tol[1]); tr = time.perf_counter() - t
    print(f"rust  {name:7s} {tr:7.3f} s  evals={st[0]} steps={st[1]} rej={st[2]}  P={abs(r[tgt,0])**2:.12f}", flush=True)
    t = time.perf_counter(); q = cpl.evolve_state([1, 0, 0], t_g, atol=tol[0], rtol=tol[1], nsteps=50_000_000); tq = time.perf_counter() - t
    print(f"qutip {name:7s} {tq:7.3f} s  P={abs(q[tgt])**2:.12f}  ||psi_rust-psi_qutip||={np.linalg.norm(r[:,0]-q):.2e}  speedup {tq/tr:.0f}x", flush=True)
    res[name] = (r[:, 0], q)
print(f"rust  default vs tight: {np.linalg.norm(res['default'][0]-res['tight'][0]):.2e}")
print(f"qutip default vs tight: {np.linalg.norm(res['default'][1]-res['tight'][1]):.2e}")
print(f"tight rust vs tight qutip: {np.linalg.norm(res['tight'][0]-res['tight'][1]):.2e}")
idx = cpl._subspace_indices(0, 1)
t = time.perf_counter(); U, st = re_.evolve_columns(cpl, idx, t_g); tr = time.perf_counter() - t
F, L = cpl._iswap_fidelity_from_U(U[np.ix_(idx, range(4))], True)
print(f"rust propagator_columns (4 kets) {tr:.3f} s  F={F:.10f} leak={L:.2e}")
