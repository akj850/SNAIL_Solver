"""Batched GPU Rabi trajectories vs the Rust engine, trajectory by trajectory.

usage: SNAIL_ENGINE=rust python scripts/check_gpu_rabi.py <device.json> [n_rows] [n_offsets]
Builds Rabi-table trajectories exactly as rabi_shift_table does (rows spread over
|eta| = 0.2..1.0 x 1.3, offsets over each row's span), solves them as one GPU batch,
and compares states and population channels with rust_engine.evolve per trajectory.
"""
import os, sys, time, numpy as np
os.environ["SNAIL_ENGINE"] = "rust"
from snail_solver.device_utils import load_device
from snail_solver.subharmonic_gate_scan import scan_config
from snail_solver.subharmonic_convergence import config_at_wp
from snail_solver.tune_up import nominal_t_g
from snail_solver import find_stark_resonance as FSR, gpu_rabi, rust_engine as RE

def main():
    dev = sys.argv[1]
    n_rows = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    n_off = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    stride = int(sys.argv[4]) if len(sys.argv) > 4 else 1      # check every stride-th vs Rust
    cfg = scan_config(load_device(dev), max_drag_channels=0, envelope_m=3)
    cfg = config_at_wp(cfg, 1.636, branch="above", levels=16)
    solver = {"atol": 1e-10, "rtol": 1e-8, "nsteps": 500000}
    args = []
    for e in np.linspace(0.2, 1.0, n_rows) * 1.3:
        tg = nominal_t_g(cfg, float(e))
        span = 2.0 * 3.0 * (1e3 / (2.0 * tg))                        # ~ rabi_shift_table's default
        offs = np.linspace(-span / 2, span / 2, n_off) * 1e-3
        a, _, _, _ = FSR._scan_args(cfg, tg, 1.0, offs, tg, 161, solver, None, "gate", None,
                                    None, 1, None, float(e))
        args.extend(a)
    t0 = time.perf_counter()
    got = gpu_rabi.prefetch(args, n_jobs=int(os.environ.get('JOBS', '8')))
    t_gpu = time.perf_counter() - t0
    import pickle
    worst_s = worst_p = 0.0; t_cpu = 0.0
    for a in args[::stride]:
        config, eta_op, wp_offset, times, solv, spec, build_kw = a
        cpl, _ = FSR.build_chevron_coupler(config, eta_op, wp_offset, float(times[-1]), spec_abs_GHz=spec, **build_kw)
        init = [0] * cpl.n_modes; init[1] = 1; tgt = [0] * cpl.n_modes; tgt[0] = 1
        RE._PACK["cpl"] = None
        t0 = time.perf_counter()
        ref_states = cpl.evolve_trajectory(init, times, **solv)
        t_cpu += time.perf_counter() - t0
        ref = FSR.population_channels(cpl, ref_states, init, tgt)
        g = got[pickle.dumps(a)]
        worst_p = max(worst_p, float(np.max(np.abs(g - ref))))
    n_chk = len(args[::stride])
    print(f"{len(args)} trajectories: GPU batch {t_gpu:.1f} s; {n_chk} checked vs Rust (1 core, "
          f"{t_cpu / n_chk:.2f} s/trajectory -> {t_cpu / n_chk * len(args):.0f} core-s for all); "
          f"max |population channel diff| {worst_p:.2e}")


if __name__ == "__main__":
    main()
