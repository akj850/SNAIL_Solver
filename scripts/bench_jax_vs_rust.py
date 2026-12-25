import os, sys, time, json, numpy as np
os.environ["SNAIL_ENGINE"] = "rust"
import jax; jax.config.update("jax_enable_x64", True)
from snail_solver.device_utils import load_device, build_coupler
from snail_solver.subharmonic_gate_scan import scan_config
from snail_solver.subharmonic_convergence import config_at_wp
from snail_solver.tune_up import nominal_t_g, fixed_eta_amp_scale
from snail_solver import jax_engine as JE
run = "results/calibrated/calib_kf_eta1p3_16lvl_1MHz_2026-12-22"
cfg = scan_config(load_device(f"{run}/devices/6Gate4.7SNAIL_kerrfree.json"), max_drag_channels=0, envelope_m=3)
cfg = config_at_wp(cfg, 1.636, branch="above", levels=16)
t_g = nominal_t_g(cfg, 1.3); amp = fixed_eta_amp_scale(cfg, t_g, 1.3)
cpl, wp, eta = build_coupler(cfg, t_g, amp, 0.0)
print(f"dim {cpl.dim}  t_g {t_g:.2f} ns  jax devices {jax.devices()}", flush=True)
offs_MHz = np.linspace(-4, 4, 164)
# Rust reference propagators at a few offsets
ref_idx = [0, 41, 82, 123, 163]; Uref = {}
t = time.perf_counter()
for i in ref_idx:
    c, _, _ = build_coupler(cfg, t_g, amp, offs_MHz[i] * 1e-3)
    Uref[i] = c.propagator_columns(0, 1, t_g)
rust_per = (time.perf_counter() - t) / len(ref_idx)
print(f"rust propagator_columns: {rust_per:.2f} s/point (1 core)", flush=True)
for prec in ("f64", "f32"):
    eng = JE.build_engine(cpl, precision=prec)
    base = np.asarray(eng.omega_vec0); n_modes = cpl.n_modes
    for cr in (0.3, 0.1):
        for B in (1, 41, 164):
            sel = np.round(np.linspace(0, 163, B)).astype(int) if B > 1 else np.array([82])
            ob = np.tile(base, (B, 1)); ob[:, n_modes] = base[n_modes] + 2 * np.pi * offs_MHz[sel] * 1e-3
            f = lambda: np.asarray(JE.propagator_columns_batched(eng, t_g, omega_batch=ob, carrier_resolution=cr))
            t = time.perf_counter(); U = f(); t_first = time.perf_counter() - t
            t = time.perf_counter(); U = f(); t_run = time.perf_counter() - t
            errs = [np.max(np.abs(U[k] - Uref[i])) for k, i in enumerate(sel) if i in Uref]
            print(f"jax {prec} cr={cr} B={B:3d}: {t_run:7.2f} s run ({t_run/B:6.3f} s/point; first call {t_first:.1f} s)  max|U-U_rust| {max(errs) if errs else float('nan'):.1e}", flush=True)
