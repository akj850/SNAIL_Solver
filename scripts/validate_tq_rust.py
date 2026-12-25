"""Rust (TransmonQuarticCoupler groups + SciPy ZVODE) vs QuTiP, and vs stored 3-qubit GPU rows.

    validate_tq_rust.py check DEVICE.json WP SPEC          one point: RHS and 4-column solve vs QuTiP
    validate_tq_rust.py spot  OUT.jsonl N DATA_DIR...       N random stored rows (leak_sweep_3q*_gpu.py,
                                                           engine "jax", CF4 cr 0.3) recomputed:
                                                           same prepare / rows_from, Rust evolution
Env JOBS = worker processes (default 8); TQ_RTOL/TQ_ATOL (1e-8/1e-10); TQ_SEED; TQ_PICK. Rows are rebuilt from each jsonl's sibling device.json.
"""
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def check(device, wp, spec, eta=2.0, levels=16):
    import qutip as qt
    import leak_sweep_3q_gpu as Q
    from snail_solver import rust_tq
    p = Q.prepare(device, wp, eta, levels, spec)
    cpl, t_g = p["cpl"], p["t_g"]
    print(f"dim {cpl.dim} dims {cpl.dims} t_g {t_g:.4f} groups {cpl.expand_terms_symbolic()['n_terms']}",
          flush=True)
    H = cpl.to_qutip_hamiltonian()
    rng = np.random.default_rng(0)
    worst = 0.0
    for t in rng.uniform(0, t_g, 10):
        y = rng.normal(size=cpl.dim) + 1j * rng.normal(size=cpl.dim)
        ref = -1j * (H(t).full() @ y)
        got = rust_tq.rhs_at(cpl, t, y)
        worst = max(worst, np.max(np.abs(got - ref)) / np.max(np.abs(ref)))
    print(f"RHS max rel |rust - qutip| over 10 random (t, psi): {worst:.1e}", flush=True)
    n_out = int(np.clip(np.ceil(t_g / 5.0), 1, 4000)) + 1
    tlist = np.linspace(0, t_g, n_out)
    t0 = time.time()
    Psi, tm, nm, st = rust_tq.evolve_block(cpl, p["D"], t_g)
    tr = time.time() - t0
    dims = [list(cpl.dims), [1] * cpl.n_modes]
    t0 = time.time()
    ref = np.stack([qt.sesolve(H, qt.Qobj(p["D"][:, c], dims=dims), tlist,
                               options={"atol": 1e-10, "rtol": 1e-8, "nsteps": 500000})
                    .states[-1].full().ravel() for c in range(4)], axis=1)
    tq = time.time() - t0
    print(f"4 columns: rust-zvode {tr:.1f} s, qutip {tq:.1f} s ({tq / tr:.0f}x); "
          f"max |Psi_rust - Psi_qutip| = {np.max(np.abs(Psi - ref)):.1e}", flush=True)


def _load_rows(dirs):
    rows = []
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "**", "s*of*.jsonl"), recursive=True)):
            dev = os.path.join(os.path.dirname(f), "device.json")
            if not os.path.exists(dev):
                continue
            for k, line in enumerate(open(f)):
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if "leak" in r and r.get("engine") == "jax" and "spec_GHz" in r:
                    rows.append((dev, f, k, r))
    return rows


def _one(job):
    dev, f, k, r = job
    import leak_sweep_3q_gpu as Q
    from snail_solver import rust_tq
    t0 = time.time()
    p = Q.prepare(dev, r["w_p_GHz"], r["eta"], r["levels"], r["spec_GHz"])
    Psi, tm, nm, st = rust_tq.evolve_block(p["cpl"], p["D"], p["t_g"],
                                           rtol=float(os.environ.get("TQ_RTOL", "1e-8")),
                                           atol=float(os.environ.get("TQ_ATOL", "1e-10")))
    sec = time.time() - t0
    new = Q.rows_from([p], Psi[None], np.array([tm]), np.array([nm]), 0, r["eta"], r["levels"],
                      r["gate"], sec)[0]
    new["engine"], new["nfev"] = "rust-zvode", st["nfev"]
    return {"file": f, "line": k, "stored": r, "rust": new, "seconds": sec}


def spot(out, n, dirs):
    from concurrent.futures import ProcessPoolExecutor
    rows = _load_rows(dirs)
    if os.environ.get("TQ_PICK"):                  # "file:line,file:line" (suffix match)
        want = [w.rsplit(":", 1) for w in os.environ["TQ_PICK"].split(",")]
        pick = [r for r in rows if any(r[1].endswith(f) and r[2] == int(k) for f, k in want)]
    else:
        rng = np.random.default_rng(int(os.environ.get("TQ_SEED", "12345")))
        pick = [rows[i] for i in sorted(rng.choice(len(rows), size=min(n, len(rows)),
                                                   replace=False))]
    print(f"{len(rows)} stored GPU rows; checking {len(pick)}", flush=True)
    jobs = int(os.environ.get("JOBS", "8"))
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=jobs) as ex, open(out, "a") as fh:
        for i, res in enumerate(ex.map(_one, pick)):
            fh.write(json.dumps(res) + "\n")
            fh.flush()
            s, g = res["stored"], res["rust"]
            if (i + 1) % 10 == 0 or i + 1 == len(pick):
                print(f"[{i + 1}/{len(pick)}] {time.time() - t0:.0f} s; last: F {s['F_avg']:.6f} vs "
                      f"{g['F_avg']:.6f}, leak {s['leak']:.3e} vs {g['leak']:.3e}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    if sys.argv[1] == "check":
        check(sys.argv[2], float(sys.argv[3]), float(sys.argv[4]))
    else:
        spot(sys.argv[2], int(sys.argv[3]), sys.argv[4:])
