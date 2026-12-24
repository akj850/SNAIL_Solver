#!/usr/bin/env python
"""GPU leakage sweep on the scqubits-transmon coupler
(snail_solver.scqubits_coupler.ScqubitsTransmonCoupler).

Same jobs file, sharding, skip logic and output rows as scripts/leak_sweep_gpu.py. This script
imports that module and replaces only its ``prepare`` and ``run_batch``; the module file
itself is not modified. The device file is the usual leak_sweep wrapper,
{"device": {...}, "branch": ...}, and its device block must contain a "scqubits" section:

    "scqubits": {
        "coupling": "fixed_g",                   # fixed_g (default) | lambda (see below)
        "drive_gauge": "flux",                   # transmon direct drive: flux (default) | charge
        "exchange_MHz": {"0": g_a, "1": g_b},    # optional: exchange g_i at the nominal
                                                 #   qubit freqs; default lam_i |w_s - w_i|
        "transmon_spec": "dressed",              # qubit numbers are dressed (default) | bare
        "snail_in_fit": false,                   # TQ's convention (default) | full static fit
        "ng": 0.0, "ncut": 31
    },
    "g5_GHz": 0.0, "g6_GHz": 0.0                 # optional higher SNAIL orders

The transmons are FIXED-FREQUENCY; only the SNAIL is flux-tunable, and its flux is held constant
(w_s, g_n static). A w_p strip moves qubit B (config_at_wp), so each point is a separate device
with its own fabricated qubit B. Couplings are FIXED-g by default (the same coupling capacitance
in every design).

Transmon levels come from the device's "qubit_levels". Use >= 5: the pump drives the transmons
hard through the coupling capacitors, and 3 levels are off by O(1) (snail_solver.scqubits_coupler,
"Transmon levels"). The exchange coupling
g_i = <1_i 0_s|H_c|0_i 1_s> is set at the device file's NOMINAL qubit frequencies, by
"exchange_MHz" or by default g_i = lam_i |w_s - w_i| (the device's lambda = g / Delta). That
fixes the capacitive coefficient of n_i P_s, and the bare coupler frequency is solved so the
dressed coupler sits at coupler_freq_GHz there. At every w_p point (a different qubit B design) only the transmons are solved; the coefficient
is held, so the exact lambda_i follows.

"coupling": "lambda" instead holds lambda_i = lam_a / lam_b (|<0~|Phi_S|1~_i>|) and the dressed
coupler frequency at EVERY point and solves g_i per point, as a design sweep (each w_p a device
built for that lambda). t_g is then the same as in the fixed-lambda TQ runs. The model's own lambda_i then sets
nominal_t_g and the iSWAP normalization (build_coupler). The gate stays calibrated while t_g
changes along the strip.

Batching with per-point t_g and operator values
-----------------------------------------------
leak_sweep_gpu's runner bakes ONE engine (operator values, t_g, pulse spec) into the compiled
scan. Here every point has its own transmon fit, so its own operator values, and its own t_g.
The batch shares only the term STRUCTURE (carrier rows, pump powers, sparsity; their union is
taken). Values are a batched input, scattered into H(t) with the engine's own term coefficients.

t_g is handled by time rescaling. Each point runs the same number of steps over its own
[0, t_g]. Its envelope is evaluated from one canonical spec on tau = t / t_g in [0, 1], and its
carriers at the physical time. That is exact only for self-similar pulses (eta(t) a function of
t/t_g): the sin^3 and raised-cosine envelopes without chirp or DRAG. ``check_self_similar``
verifies it numerically for every point against the coupler's own eta(t) and refuses
otherwise.

    .venv/bin/python scripts/leak_sweep_scq_gpu.py --jobs JOBS.json --shard 0/1 --batch 32
"""
import copy
import hashlib
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import leak_sweep_gpu as G          # noqa: E402  (done_points, main; prepare/run_batch replaced)

TWO_PI = 2.0 * np.pi


def scq_settings(dev):
    s = dict(dev.get("scqubits") or {})
    if not dev.get("scqubits"):
        raise ValueError("device has no 'scqubits' section: not a scqubits-coupler device")
    coupling = str(s.get("coupling", "fixed_g"))
    if coupling not in ("fixed_g", "lambda"):
        raise ValueError(f"scqubits.coupling must be 'fixed_g' or 'lambda', got {coupling!r}")
    gauge = str(s.get("drive_gauge", "flux"))
    if gauge not in ("flux", "charge"):
        raise ValueError(f"scqubits.drive_gauge must be 'flux' or 'charge', got {gauge!r}")
    return {"coupling": coupling, "drive_gauge": gauge,
            "transmon_spec": str(s.get("transmon_spec", "dressed")),
            "snail_in_fit": bool(s.get("snail_in_fit", False)),
            "ng": float(s.get("ng", 0.0)), "ncut": int(s.get("ncut", 31)),
            # dressed-alpha fit falls back to bare alpha where the dressed |2> is not
            # identifiable or would need an unphysical bare alpha (ScqubitsTransmonCoupler.calibrated)
            "alpha_fallback": bool(s.get("alpha_fallback", True)),
            "exchange_GHz": ({int(k): 1e-3 * float(v) for k, v in s["exchange_MHz"].items()}
                             if s.get("exchange_MHz") else None)}


def snail_orders(dev):
    """{n: g_n} in GHz: g3, g4 and any g5_GHz, g6_GHz, ... keys of the device."""
    out = {}
    for key, val in dev.items():
        if key.startswith("g") and key.endswith("_GHz") and key[1:-4].isdigit():
            n = int(key[1:-4])
            if n >= 3 and float(val) != 0.0:
                out[n] = float(val)
    return out


def model_at(dev, cfg, opts):
    """The calibrated (pump-free) coupler at this configuration (fixed g or fixed lambda)."""
    from snail_solver.scqubits_coupler import ScqubitsTransmonCoupler, reference_couplings
    lq, lc = int(cfg["qubit_levels"]), int(cfg["coupler_levels"])
    dims = [lq, lq, lc]
    g_n = snail_orders(dev)
    aq = float(dev["anharm_qubit_GHz"])
    here = {k: {"f01_GHz": float(f), "alpha_GHz": aq}
            for k, f in enumerate(cfg["qubit_freqs_GHz"])}
    if opts["coupling"] == "lambda":
        return ScqubitsTransmonCoupler.calibrated(
            here, float(cfg["coupler_freq_GHz"]),
            {0: float(dev["lam_a"]), 1: float(dev["lam_b"])}, g_n, dims,
            transmon_spec=opts["transmon_spec"], snail_in_fit=opts["snail_in_fit"],
            ng=opts["ng"], ncut=opts["ncut"], drive_gauge=opts["drive_gauge"],
            alpha_fallback=opts["alpha_fallback"])
    nominal = {k: {"f01_GHz": float(f), "alpha_GHz": aq}
               for k, f in enumerate(dev["qubit_freqs_GHz"])}
    w_s = float(dev["coupler_freq_GHz"])
    exch = opts["exchange_GHz"] or {
        k: lam * abs(w_s - nominal[k]["f01_GHz"])
        for k, lam in ((0, float(dev["lam_a"])), (1, float(dev["lam_b"])))}
    g, ws = reference_couplings(nominal, w_s, {}, g_n, dims,
                                transmon_spec=opts["transmon_spec"],
                                snail_in_fit=opts["snail_in_fit"], ng=opts["ng"],
                                ncut=opts["ncut"], exchange_GHz=exch)
    return ScqubitsTransmonCoupler.calibrated(
        here, float(cfg["coupler_freq_GHz"]), {}, g_n, dims,
        transmon_spec=opts["transmon_spec"], snail_in_fit=opts["snail_in_fit"],
        ng=opts["ng"], ncut=opts["ncut"], fixed_couplings_GHz=g, fixed_coupler_GHz=ws,
        drive_gauge=opts["drive_gauge"], alpha_fallback=opts["alpha_fallback"])


def prepare(device_path, wp, eta, levels, chirp=None):
    """leak_sweep_gpu.prepare for the scqubits coupler (module docstring)."""
    import leak_sweep as L
    L.DEVICE = device_path
    from snail_solver.device_utils import build_coupler
    from snail_solver.subharmonic_convergence import config_at_wp
    from snail_solver.tune_up import nominal_t_g
    dev, branch = L.device()
    opts = scq_settings(dev)
    chirp = [float(c) for c in (chirp or [])]
    if any(c != 0.0 for c in chirp):
        raise NotImplementedError("chirped pulses are not self-similar in t/t_g, which the "
                                  "per-point-t_g batching needs (module docstring)")
    cfg = config_at_wp(dev, wp, branch=branch, levels=levels, chirp_coeffs_GHz=chirp)
    if int(cfg["qubit_levels"]) < 5:
        import warnings
        warnings.warn(f"qubit_levels = {cfg['qubit_levels']} < 5: the pumped transmons are not "
                      f"converged (scqubits_coupler docstring, 'Transmon levels')", stacklevel=2)
    model = model_at(dev, cfg, opts)
    lam = model.dressed_observables(alpha_optional=True)["lambda"]   # only |0>, |1_i> needed
    cfg = dict(cfg, lam_a=float(lam[0]), lam_b=float(lam[1]))   # the model's own lambda
    t_g = float(nominal_t_g(cfg, eta))
    cpl, w_p, pk = build_coupler(cfg, t_g, 1.0, 0.0, None, None, chirp_coeffs_GHz=chirp)
    model.set_pump(list(cpl._pump_tones))
    lin = np.real(np.diag(sum(model.omega[m] * (model.ad_ops[m] @ model.a_ops[m])
                              for m in range(model.n_modes))))
    D = L.dressed_comp(model, model.static_hamiltonian())
    from snail_solver.scq_translate import transmon_spectrum
    g_ex = {}
    for k in model.transmon_modes:
        _, n = transmon_spectrum(model.transmons[k]["f01_GHz"], model.transmons[k]["alpha_GHz"],
                                 model.dims[k], ng=model.ng, ncut=model.ncut)
        g_ex[str(k)] = round(1e3 * model.couplings_GHz[k] * abs(n[0, 1]), 6)
    return dict(cpl=model, t_g=t_g, pk=float(pk), lin=lin, D=D, wp=wp,
                coupling=opts["coupling"], g_exchange_MHz=g_ex,
                alpha_spec={str(k): v for k, v in model.targets["alpha_spec"].items()},
                lam=(float(lam[0]), float(lam[1])),
                g_n={int(n): float(g) for n, g in model.g_n_GHz.items()})


# --------------------------------------------------------------------------- batching
def canonical_spec(spec):
    """The pulse spec on tau = t / t_g in [0, 1] (t_g -> 1, rise and modulation rescaled)."""
    out = copy.deepcopy(spec)
    for st in out["tones"]:
        tg = float(st["t_g"])
        st["t_g"] = 1.0
        if st.get("shape_t_rise"):
            st["shape_t_rise"] = float(st["shape_t_rise"]) / tg
        st["freqs"] = np.asarray(st["freqs"], dtype=float) * tg
    return out


def check_self_similar(prep, spec_c, n=97):
    """The coupler's own eta(t) must equal the canonical eta(t / t_g), every tone."""
    from snail_solver import jax_engine as J
    q, t_g = prep["cpl"], prep["t_g"]
    params = J.pulse_params(q)
    tau = np.linspace(0.0, 1.0, n)
    for p in range(len(q._pump_tones)):
        tone = q._pump_tones[p]
        if tone.chirp is not None and np.any(np.asarray(tone.chirp.coeffs_GHz) != 0.0):
            raise NotImplementedError("chirped tone: not self-similar")
        ref = np.asarray(q.eta(p, tau * t_g), dtype=complex)
        got = np.asarray(J.eta_at(spec_c, params, tau, p, np), dtype=complex)
        err = float(np.max(np.abs(ref - got)))
        if err > 1e-10 * max(1.0, float(np.max(np.abs(ref)))):
            raise NotImplementedError(f"pulse is not self-similar in t/t_g (|d eta| = "
                                      f"{err:.3g}); the per-point-t_g batching cannot run it")


def union_structure(engs):
    """Union of the batch's (term, row, col) entries; per-point values zero-filled."""
    tkeys, ent = {}, {}
    for e in engs:
        for j in range(e.n_terms):
            k = (tuple(e.M[j]), tuple(e.n_pos[j]), tuple(e.n_neg[j]))
            tkeys.setdefault(k, len(tkeys))
    for e in engs:
        tk = [tkeys[(tuple(e.M[j]), tuple(e.n_pos[j]), tuple(e.n_neg[j]))]
              for j in range(e.n_terms)]
        for t, r, c in zip(e.term, e.row, e.col):
            ent.setdefault((tk[t], int(r), int(c)), len(ent))
    keys = sorted(tkeys, key=tkeys.get)
    M = np.array([k[0] for k in keys], dtype=np.int64)
    npos = np.array([k[1] for k in keys], dtype=np.int64)
    nneg = np.array([k[2] for k in keys], dtype=np.int64)
    trc = np.array(sorted(ent, key=ent.get), dtype=np.int64)
    vals = np.zeros((len(engs), len(ent)), dtype=complex)
    for b, e in enumerate(engs):
        tk = [tkeys[(tuple(e.M[j]), tuple(e.n_pos[j]), tuple(e.n_neg[j]))]
              for j in range(e.n_terms)]
        for t, r, c, v in zip(e.term, e.row, e.col, e.val):
            vals[b, ent[(tk[t], int(r), int(c))]] += v
    return M, npos, nneg, trc[:, 0], trc[:, 1], trc[:, 2], vals


def make_runner(spec_c, M, npos, nneg, term, row, col, dim, n_seg, steps_per_seg, order, sq,
                occ_c, top):
    import jax
    import jax.numpy as jnp
    from snail_solver import jax_engine as J
    n_steps = n_seg * steps_per_seg
    M_j = jnp.asarray(M, dtype=float)
    npos_j, nneg_j = jnp.asarray(npos), jnp.asarray(nneg)
    term_j, row_j, col_j = jnp.asarray(term), jnp.asarray(row), jnp.asarray(col)
    occ_c, top = jnp.asarray(occ_c, dtype=float), jnp.asarray(top, dtype=float)
    n_tones = spec_c["n_tones"]

    def one(omega, params, Psi0, val, t_g):
        dt = t_g / n_steps

        def H_at(t):
            c = jnp.exp(-1j * (M_j @ omega) * t)
            for p in range(n_tones):
                e = J.eta_at(spec_c, params, t / t_g, p, jnp)
                c = c * e ** npos_j[:, p] * jnp.conj(e) ** nneg_j[:, p]
            return jnp.zeros((dim, dim), dtype=jnp.complex128).at[row_j, col_j].add(
                c[term_j] * val)

        def step(Psi, t0):
            H1 = H_at(t0 + J._CF4_NODES[0] * dt)
            H2 = H_at(t0 + J._CF4_NODES[1] * dt)
            for w1, w2 in J._CF4_W:
                Psi = J._expm_taylor(-1j * (w1 * H1 + w2 * H2) * dt, order, sq, jnp) @ Psi
            return Psi, None

        def seg(carry, s):
            Psi, tm, nm = carry
            ts = (s * steps_per_seg + jnp.arange(steps_per_seg)) * dt
            Psi, _ = jax.lax.scan(step, Psi, ts)
            Pp = jnp.abs(Psi) ** 2
            return (Psi, jnp.maximum(tm, jnp.max(top @ Pp)),
                    jnp.maximum(nm, jnp.max(occ_c @ Pp))), None

        (Psi, tm, nm), _ = jax.lax.scan(seg, (Psi0, 0.0, 0.0), jnp.arange(n_seg))
        return Psi, tm, nm

    return jax.jit(jax.vmap(one))


def _round_up(x, m):
    return int(-(-int(x) // m) * m)


def run_batch(preps, eta, levels, cr):
    """leak_sweep_gpu.run_batch with per-point operator values and t_g (module docstring)."""
    import jax
    import jax.numpy as jnp
    from snail_solver import jax_engine as J
    from snail_solver.zhou_coupler import ZhouCoupler
    engs = [J.build_engine(p["cpl"]) for p in preps]
    spec_c = canonical_spec(engs[0].spec)
    for p, e in zip(preps, engs):
        if canonical_spec(e.spec)["n_tones"] != spec_c["n_tones"]:
            raise ValueError("the batch mixes pulse structures")
        check_self_similar(p, spec_c)
    M, npos, nneg, term, row, col, vals = union_structure(engs)
    dim = int(engs[0].dim)
    omegas = np.stack([p["cpl"].frequency_vector() for p in preps])
    t_gs = np.array([p["t_g"] for p in preps], dtype=float)

    # one step count for the batch: every point resolves its fastest carrier
    n_steps = max(int(np.ceil(tg * float(np.abs(M @ om).max()) / cr))
                  for tg, om in zip(t_gs, omegas))
    n_seg = _round_up(int(np.clip(np.ceil(t_gs.max() / 5.0), 1, 4000)), 8)
    steps_per_seg = _round_up(-(-n_steps // n_seg), 64)    # quantized: fewer recompiles
    N = n_seg * steps_per_seg
    # Taylor squarings from a real ||H dt|| bound (as Engine.step_plan), worst point
    quanta = (npos + nneg).sum(axis=1)
    eta_max = 1.25 * max(max(e.peak_eta() for e in engs), 1e-12)
    h_dt = 0.0
    for b in range(len(preps)):
        acc = np.zeros((len(M), dim))
        np.add.at(acc, (term, row), np.abs(vals[b]))
        h_dt = max(h_dt, float((acc.max(axis=1) * eta_max ** quanta).sum()) * t_gs[b] / N)
    order, sq = 12, int(max(0, np.ceil(np.log2(max(h_dt, 1e-12) / 0.5))))

    dims = list(preps[0]["cpl"].dims)
    occ_c = np.array([np.unravel_index(i, dims)[2] for i in range(dim)])
    top = (occ_c == dims[2] - 1).astype(float)
    fp = hashlib.sha1(b"".join(np.ascontiguousarray(a).tobytes()
                               for a in (M, npos, nneg, term, row, col))).hexdigest()
    sfp = hashlib.sha1(repr(spec_c).encode()).hexdigest()
    key = (fp, sfp, dim, n_seg, steps_per_seg, order, sq, len(preps))
    if run_batch.cache.get("key") != key:
        run_batch.cache = {"key": key, "f": make_runner(spec_c, M, npos, nneg, term, row, col,
                                                         dim, n_seg, steps_per_seg, order, sq,
                                                         occ_c, top)}
    f = run_batch.cache["f"]
    pp = [J._to_jax(J.pulse_params(p["cpl"])) for p in preps]
    params = jax.tree_util.tree_map(lambda *x: jnp.stack(x), *pp)
    Psi0 = jnp.asarray(np.stack([p["D"] for p in preps]))
    t0 = time.time()
    Psi, tm, nm = f(jnp.asarray(omegas), params, Psi0, jnp.asarray(vals), jnp.asarray(t_gs))
    Psi, tm, nm = np.asarray(Psi), np.asarray(tm), np.asarray(nm)
    sec = (time.time() - t0) / len(preps)
    rows = []
    for k, p in enumerate(preps):
        U = p["D"].conj().T @ (np.exp(-1j * p["lin"] * p["t_g"])[:, None] * Psi[k])
        leak_in = [float(1.0 - np.sum(np.abs(U[:, c]) ** 2)) for c in range(4)]
        F, leak = ZhouCoupler._iswap_fidelity_from_U(U, True)
        rows.append({"w_p_GHz": round(p["wp"], 6), "eta": eta, "levels": levels,
                     "eta_peak": round(p["pk"], 5), "t_g_ns": round(p["t_g"], 4),
                     "leak": leak, "leak_in": leak_in, "transfer": float(abs(U[2, 1]) ** 2),
                     "F_avg": F, "top_max": float(tm[k]), "n_c_max": float(nm[k]),
                     "U_re": U.real.round(8).tolist(), "U_im": U.imag.round(8).tolist(),
                     "seconds": round(sec, 2), "engine": "jax-scq", "jax_steps": N,
                     "coupler": "scqubits",
                     "coupling": p["coupling"], "drive_gauge": p["cpl"].drive_gauge,
                     "transmon_levels": int(p["cpl"].dims[0]), "g_exchange_MHz": p["g_exchange_MHz"],
                     "alpha_spec": p["alpha_spec"],
                     "lam_a": round(p["lam"][0], 7),
                     "lam_b": round(p["lam"][1], 7),
                     "g_n_MHz": {str(n): 1e3 * g for n, g in sorted(p["g_n"].items())}})
    return rows


run_batch.cache = {}


if __name__ == "__main__":
    G.prepare = prepare          # leak_sweep_gpu.main looks these up as module globals
    G.run_batch = run_batch
    G.main()
