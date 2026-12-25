"""Tabulate every shadow (Rust) column against Warren's stored QuTiP column."""
import glob, json, os, sys
root = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/snail")
ref = f"{root}/results/calibrated/calib_kf_eta1p3_16lvl_1MHz_2026-12-22/passA_fine/columns"
keys = ["infidelity_coherent", "infidelity_total", "delta_F", "n_coupler"]
print(f"{'column':12s} {'1-Fcoh warren':>14s} {'1-Fcoh rust':>13s} {'max rel d':>9s}  tg/tg0 W / R      ok W/R  time W / R")
bad = 0
for f in sorted(glob.glob(f"{root}/results/shadow/*/columns/col_*.json")):
    b = json.load(open(f)); name = os.path.basename(f)
    try:
        a = json.load(open(f"{ref}/{name}"))
    except FileNotFoundError:
        continue
    rel = max(abs(a[k] - b[k]) / max(abs(a[k]), 1e-12) for k in keys if a.get(k) is not None and b.get(k) is not None)
    same_tg = a.get("t_g_over_t_g0") == b.get("t_g_over_t_g0")
    flag = "" if (same_tg and a["ok"] == b["ok"] and rel < 1e-3) else "  <-- CHECK"
    bad += bool(flag)
    print(f"{name[4:-5]:12s} {a['infidelity_coherent']:14.6e} {b['infidelity_coherent']:13.6e} {rel:9.1e}  "
          f"{a['t_g_over_t_g0']:.4f} / {b['t_g_over_t_g0']:.4f}  {a['ok']!s:5s}/{b['ok']!s:5s} {a['seconds']/3600:5.1f}h / {b['seconds']/60:4.1f}m{flag}")
print(f"{bad} column(s) flagged")
