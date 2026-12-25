import os, sys, time, numpy as np
from snail_solver.device_utils import load_device
from snail_solver.tune_up import nominal_t_g
from snail_solver import rust_engine as re_
from snail_solver import find_stark_resonance as FSR
cfg = load_device(sys.argv[1]); cfg["coupler_levels"] = 16
for e, off in [(1.3, 0.0), (0.78, -0.004), (0.26, 0.002)]:
    t_g = nominal_t_g(cfg, e)
    cpl, wp = FSR.build_chevron_coupler(cfg, e, off, t_g, shape="gate", t_g_ns=t_g)
    re_._PACK["cpl"] = None
    start = cpl.fock_index([0, 1, 0]); tl = np.linspace(0, t_g, 161)
    t0 = time.perf_counter(); a, sa = re_.evolve_zvode_scipy(cpl, start, tl); ta = time.perf_counter() - t0
    os.environ["SNAIL_ZVODE_PY_ETA"] = "1"
    t0 = time.perf_counter(); b, sb = re_.evolve_zvode(cpl, start, tl); tb = time.perf_counter() - t0
    del os.environ["SNAIL_ZVODE_PY_ETA"]
    re_.evolve_zvode(cpl, start, tl)            # first call pays the eta check
    t0 = time.perf_counter(); c, sc = re_.evolve_zvode(cpl, start, tl); tc = time.perf_counter() - t0
    print(f"|eta| {e} off {off:+.3f}: scipy+py-eta {ta:6.2f} s | rust+py-eta {tb:6.2f} s | "
          f"rust+rust-eta {tc:6.2f} s  ({ta/tc:.1f}x)  nfev {sa['nfev']}/{sb['nfev']}/{sc['nfev']}  "
          f"identical {np.array_equal(a, b) and np.array_equal(a, c)}", flush=True)
