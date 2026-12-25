import sys, time, numpy as np
from snail_solver.device_utils import load_device, build_coupler
from snail_solver.tune_up import nominal_t_g, fixed_eta_amp_scale
from snail_solver import rust_engine as re_
cfg = load_device(sys.argv[1]); cfg["coupler_levels"] = 16
for e, off in [(1.3, 0.0), (0.78, -0.004), (1.3, 0.003)]:
    t_g = nominal_t_g(cfg, e); amp = fixed_eta_amp_scale(cfg, t_g, e)
    cpl, wp, eta = build_coupler(cfg, t_g, amp, off); re_._PACK["cpl"] = None
    start = cpl.fock_index([1, 0, 0])
    tl = np.linspace(0, t_g, int(np.ceil(t_g / 5)) + 1)
    for atol, rtol in [(1e-10, 1e-8), (1e-13, 1e-11)]:
        t0 = time.perf_counter(); a, sa = re_.evolve_zvode_scipy(cpl, start, tl, atol=atol, rtol=rtol); ta = time.perf_counter() - t0
        t0 = time.perf_counter(); b, sb = re_.evolve_zvode(cpl, start, tl, atol=atol, rtol=rtol); tb = time.perf_counter() - t0
        print(f"eta {e} off {off:+.3f} tol {rtol:.0e}: scipy-driven {ta:6.2f} s  rust-driven {tb:6.2f} s  "
              f"({ta/tb:.2f}x)  nfev {sa['nfev']}/{sb['nfev']}  bit-identical {np.array_equal(a, b)}  "
              f"max|diff| {np.max(np.abs(a-b)):.1e}", flush=True)
