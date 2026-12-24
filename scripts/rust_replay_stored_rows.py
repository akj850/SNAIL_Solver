"""Replay stored Rabi rows of a finished column with SNAIL_ENGINE=rust; compare rasters."""
import os, sys, time, json, numpy as np
os.environ["SNAIL_ENGINE"] = "rust"
from snail_solver.device_utils import load_device
from snail_solver.subharmonic_gate_scan import scan_config
from snail_solver.subharmonic_convergence import config_at_wp
from snail_solver.tune_up import nominal_t_g
from snail_solver import find_stark_resonance as FSR
run = sys.argv[1]; col = sys.argv[2]; rows = [int(r) for r in sys.argv[3].split(",")]; jobs = int(sys.argv[4])
j = json.load(open(f"{run}/passA_fine/columns/{col}.json"))
z = np.load(f"{run}/passA_fine/columns/{col}_rabi.npz", allow_pickle=True)
cfg = scan_config(load_device(f"{run}/devices/6Gate4.7SNAIL_kerrfree.json"),
                  max_drag_channels=int(j["max_drag_channels"]), envelope_m=int(j["envelope_m"]))
cfg = config_at_wp(cfg, j["w_p_GHz"], branch=j["branch"], levels=int(j["coupler_levels"]))
for r in rows:
    p = f"chevrons/{r:05d}/"
    e = float(z[p + "eta"]); offs = z[p + "offsets_GHz"]; win = float(z[p + "window_ns"]); tt = z[p + "times_ns"]
    t_g = nominal_t_g(cfg, e)
    t = time.perf_counter()
    ch = FSR.scan(cfg, t_g, 1.0, offs, win, len(tt), n_jobs=jobs, shape="gate", eta_op=e, keep_full_channels=True)
    dt = time.perf_counter() - t
    d = {k: float(np.max(np.abs(np.asarray(ch[k], float) - z[p + k]))) for k in ("P01", "P_leak")}
    dm = float(np.max(np.abs(np.asarray(ch["resonance_metric"], float) - z[p + "metric"])))
    print(f"{col} row {r:2d} eta={e:.3f} win={win:.2f}/{t_g:.2f} ns  {len(offs)}x{len(tt)}  rust {dt:6.1f} s ({jobs} jobs)  "
          f"max|d| P01 {d['P01']:.1e} P_leak {d['P_leak']:.1e} metric {dm:.1e}", flush=True)
