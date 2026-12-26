"""Native (Rust) closed-system solver for :class:`ZhouCoupler` (``SNAIL_ENGINE=rust``).

Same equation as the QuTiP path (``_sesolve_final`` / ``evolve_trajectory`` /
``propagator_columns``):

    d psi/dt = -i H(t) psi,   H(t) = sum_n g_n X(t)^n + sum_i (alpha_i/2) n_i(n_i-1),

with X(t) built from ``_flux_letters()`` -- the very letters ``expand_terms`` multiplies
out for QuTiP. Instead of ~231 list-format terms with a Python callback each, the
kernel (``rust/snail_rs``) rebuilds the sparse X(t) per RHS call and applies the
polynomial by Horner, integrating with adaptive Dormand-Prince 5(4) at the caller's
atol/rtol. Steps land exactly on output times and on envelope breakpoints.

eta_p(t) stays the Python ``_eta_at`` (envelope, chirp, recursive DRAG untouched): it
is sampled on piecewise-uniform grids split at the envelope breakpoints (0, t_g, ramp
edges) and interpolated (8-point Lagrange) in Rust. Before each solve the interpolant
is checked against ``_eta_at`` at EVERY grid-interval midpoint (the worst case);
segments above ``ETA_TOL`` are refined, and a solve that cannot meet it raises.
"""
from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import os

import numpy as np

ETA_STEP_NS = 0.02        # initial table spacing; refined per segment as needed
ETA_TOL = 1e-10           # max |interp - exact| / max|eta|
EDGE_EPS = 1e-12          # ns: nodes on a breakpoint take the one-sided limit
N_MAX_STEPS = 50_000_000

_PACK: Dict[str, Any] = {"cpl": None, "pack": None}


_TRIPLETS: Dict[int, Tuple[Any, np.ndarray, np.ndarray, np.ndarray]] = {}


def _triplets(op: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(rows, cols, values) of the nonzeros of a dense operator. Read-only operators
    are the shared structure operators of ZhouCoupler._structure_ops: their nonzeros
    are found once and reused (the entry keeps the array alive, so its id is stable).
    Same np.nonzero order and values as computing them fresh."""
    if not op.flags.writeable:
        hit = _TRIPLETS.get(id(op))
        if hit is not None and hit[0] is op:
            return hit[1], hit[2], hit[3]
    r, c = np.nonzero(op)
    v = op[r, c]
    if not op.flags.writeable:
        if len(_TRIPLETS) > 256:
            _TRIPLETS.clear()
        _TRIPLETS[id(op)] = (op, r, c, v)
    return r, c, v


def _static_pack(cpl) -> Dict[str, Any]:
    """Letters, g_n and the anharmonic diagonal (time- and pulse-independent)."""
    ptr, rows, cols, vals = [0], [], [], []
    freq, amp, tone, conj = [], [], [], []
    for op, signed_freq, a, pump_key in cpl._flux_letters():
        op = np.asarray(op)
        r, c, v = _triplets(op)
        rows.append(r); cols.append(c); vals.append(v)
        ptr.append(ptr[-1] + len(r))
        freq.append(float(signed_freq)); amp.append(float(a))
        if pump_key is None:
            tone.append(-1); conj.append(False)
        else:
            tone.append(int(pump_key[0])); conj.append(bool(pump_key[1]))
    nmax = max(cpl.g_n) if cpl.g_n else 0
    g = np.zeros(int(nmax) + 1)
    for n, gn in cpl.g_n.items():
        g[int(n)] += float(gn)
    dim = int(cpl.dim)
    diag = np.zeros(dim, dtype=complex)
    if np.any(cpl.anharm):
        A = np.asarray(cpl._anharm_op)
        if np.count_nonzero(A - np.diag(np.diag(A))):
            raise ValueError("rust engine: anharmonic operator is not diagonal")
        diag = np.diag(A).astype(complex).copy()
    return dict(dim=dim,
                l_ptr=np.asarray(ptr, dtype=np.int64),
                l_row=np.concatenate(rows).astype(np.int64),
                l_col=np.concatenate(cols).astype(np.int64),
                l_val=np.concatenate(vals).astype(complex),
                l_freq=np.asarray(freq), l_amp=np.asarray(amp),
                l_tone=np.asarray(tone, dtype=np.int64),
                l_conj=np.asarray(conj, dtype=bool),
                g=g, diag=diag)


def _pack(cpl) -> Dict[str, Any]:
    # letters depend on the pump tones' frequencies: rebuild per coupler object
    if _PACK["cpl"] is not cpl:
        _PACK["cpl"], _PACK["pack"] = cpl, _static_pack(cpl)
    return _PACK["pack"]


def tone_breakpoints(tone) -> List[float]:
    """Times where eta_p(t) may be non-smooth: 0, t_g and the ramp edges."""
    env = tone.envelope
    tg = float(env.t_g)
    pts = {0.0, tg}
    tr = getattr(env, "t_rise", None)
    if tr is not None:
        pts.update({float(tr), tg - float(tr)})
    chirp = getattr(tone, "chirp", None)
    if chirp is not None and getattr(chirp, "t_g", None) is not None:
        pts.update({0.0, float(chirp.t_g)})
    return sorted(pts)


def _eta_segments(cpl, t_end: float) -> Dict[str, np.ndarray]:
    """Piecewise-uniform eta tables for every tone on [0, t_end], guard-verified."""
    import snail_rs
    seg_tone, seg_t0, seg_t1, chunks = [], [], [], []
    for p, tone in enumerate(cpl._pump_tones):
        cuts = sorted({0.0, float(t_end)} | {b for b in tone_breakpoints(tone)
                                             if 0.0 < b < t_end})
        scale = None
        for a, b in zip(cuts[:-1], cuts[1:]):
            step = ETA_STEP_NS
            while True:
                n = max(int(np.ceil((b - a) / step)), 7) + 1
                grid = np.linspace(a, b, n)
                nodes = grid.copy()
                nodes[0] = a + EDGE_EPS; nodes[-1] = b - EDGE_EPS   # one-sided limits
                vals = np.broadcast_to(cpl._eta_at(tone, nodes, np), nodes.shape).astype(complex)
                if scale is None:
                    probe = np.linspace(0.0, t_end, 4001)
                    scale = max(float(np.max(np.abs(cpl._eta_at(tone, probe, np)))), 1e-300)
                mids = 0.5 * (grid[1:] + grid[:-1])
                exact = np.broadcast_to(cpl._eta_at(tone, mids, np), mids.shape)
                one = dict(seg_tone=np.zeros(1, np.int64), seg_t0=np.array([a]),
                           seg_t1=np.array([b]), seg_off=np.array([0, n], np.int64),
                           eta_vals=np.ascontiguousarray(vals))
                approx = snail_rs.eta_interp(0, one["seg_tone"], one["seg_t0"], one["seg_t1"],
                                             one["seg_off"], one["eta_vals"], mids)
                worst = float(np.max(np.abs(approx - exact))) / scale
                if worst <= ETA_TOL:
                    break
                if step < 1e-4:
                    raise RuntimeError(
                        f"rust engine: eta interpolation error {worst:.2e} > {ETA_TOL:.0e} "
                        f"on [{a:.4f}, {b:.4f}] ns even at step {step:.1e} ns "
                        "(an unlisted envelope breakpoint?) -- use the QuTiP path")
                step /= 4.0
            seg_tone.append(p); seg_t0.append(a); seg_t1.append(b); chunks.append(vals)
    off = np.concatenate([[0], np.cumsum([len(c) for c in chunks])]).astype(np.int64)
    return dict(n_tone=len(cpl._pump_tones),
                seg_tone=np.asarray(seg_tone, np.int64), seg_t0=np.asarray(seg_t0, float),
                seg_t1=np.asarray(seg_t1, float), seg_off=off,
                eta_vals=(np.ascontiguousarray(np.concatenate(chunks)) if chunks
                          else np.zeros(0, complex)))


def evolve(cpl, starts: Sequence[int], times: Sequence[float], *, atol: float = 1e-10,
           rtol: float = 1e-8, **_ignored: Any) -> Tuple[np.ndarray, np.ndarray]:
    """States at each of `times` (sorted, from 0) for the Fock kets `starts`:
    shape (len(times), dim, len(starts)); plus [num_eval, accepted, rejected]."""
    import snail_rs
    times = np.asarray(times, dtype=float)
    if times.ndim != 1 or times.size == 0 or times[0] < 0 or np.any(np.diff(times) <= 0):
        raise ValueError("times must be strictly increasing and start >= 0")
    pk = _pack(cpl)
    dim, k = pk["dim"], len(starts)
    t_end = float(times[-1])
    eta = _eta_segments(cpl, t_end)
    bps = [b for tone in cpl._pump_tones for b in tone_breakpoints(tone) if 0.0 < b < t_end]
    stops = np.array(sorted(set(times[times > 0].tolist()) | set(bps)), dtype=float)
    record = np.isin(stops, times)
    y0 = np.zeros((dim, k), dtype=complex)
    for c, s in enumerate(starts):
        y0[int(s), c] = 1.0
    out, stats = snail_rs.evolve(dim, pk["l_ptr"], pk["l_row"], pk["l_col"], pk["l_val"],
                                 pk["l_freq"], pk["l_amp"], pk["l_tone"], pk["l_conj"],
                                 pk["g"], pk["diag"], eta["n_tone"], eta["seg_tone"],
                                 eta["seg_t0"], eta["seg_t1"], eta["seg_off"],
                                 eta["eta_vals"], y0, stops, record, float(rtol),
                                 float(atol), N_MAX_STEPS)
    states = np.asarray(out).reshape(-1, k, dim).transpose(0, 2, 1)   # (n_out, dim, k)
    if times[0] == 0.0:
        states = np.concatenate([y0[None], states], axis=0)
    return states, np.asarray(stats)


def evolve_columns(cpl, starts: Sequence[int], t_g: float, **solver: Any):
    """Final states (dim, len(starts)) at t_g, plus solver stats."""
    states, stats = evolve(cpl, starts, [float(t_g)], **solver)
    return states[-1], stats


# ---------------------------------------------------------------------------
# QuTiP-matched mode (SNAIL_ENGINE=rust-zvode)
#
# Same integrator as QuTiP 5's default sesolve ("adams" = scipy zvode, Adams
# order 12), driven exactly as qutip.solver.integrator.scipy_integrator does it:
# set_initial_value at tlist[0], then ode.integrate(t) for every later output
# time, outputs normalised (QuTiP's normalize_output=True). Only the right-hand
# side differs: -i H(t) psi is computed in Rust from the same letters, with
# eta_p(t) taken from the same `ZhouCoupler._eta` call QuTiP's coefficients
# use. What remains is floating-point summation order inside H(t) psi.
# ---------------------------------------------------------------------------

_ZVODE_DEFAULTS = dict(order=12, first_step=0, max_step=0, min_step=0)


def _rhs_object(cpl):
    import snail_rs
    pk = _pack(cpl)
    if pk.get("rhs") is None:
        pk["rhs"] = snail_rs.Rhs(pk["dim"], 1, pk["l_ptr"], pk["l_row"], pk["l_col"],
                                 pk["l_val"], pk["l_freq"], pk["l_amp"], pk["l_tone"],
                                 pk["l_conj"], pk["g"], pk["diag"])
    return pk["rhs"]


def evolve_zvode_scipy(cpl, start: int, tlist: Sequence[float], *, atol: float = 1e-10,
                 rtol: float = 1e-8, nsteps: int = 500000, **_ignored: Any
                 ) -> Tuple[np.ndarray, Dict[str, int]]:
    """States (len(tlist), dim) of Fock ket `start`, QuTiP-sesolve-matched; plus
    {"nfev": RHS calls}. tlist[0] is the initial time (QuTiP convention)."""
    from scipy.integrate import ode
    tlist = np.asarray(tlist, dtype=float)
    rhs = _rhs_object(cpl)
    tones = list(cpl._pump_tones)
    eta = np.zeros(max(len(tones), 1), dtype=complex)
    nfev = [0]
    eta_fn = cpl._eta                     # the call QuTiP's coefficients make

    if len(tones) == 1:
        tone0 = tones[0]

        def f(t, y):
            nfev[0] += 1
            eta[0] = eta_fn(tone0, t)
            return rhs(t, y, eta)
    else:
        def f(t, y):
            nfev[0] += 1
            for p, tone in enumerate(tones):
                eta[p] = eta_fn(tone, t)
            return rhs(t, y, eta)

    dim = int(_pack(cpl)["dim"])
    y0 = np.zeros(dim, dtype=complex)
    y0[int(start)] = 1.0
    solver = ode(f)
    solver.set_integrator("zvode", method="adams", atol=atol, rtol=rtol,
                          nsteps=int(nsteps), **_ZVODE_DEFAULTS)
    solver.set_initial_value(y0, tlist[0])
    out = [y0.copy()]
    for t in tlist[1:]:
        if t != solver.t:
            solver.integrate(t)
        if not solver.successful():
            raise RuntimeError(f"zvode failed (istate {solver._integrator.istate}) at t={t}")
        out.append(np.array(solver.y, dtype=complex))
    states = np.array(out)
    states /= np.linalg.norm(states, axis=1, keepdims=True)      # normalize_output
    return states, {"nfev": nfev[0]}


_HANN_CHECKED: Dict[Any, bool] = {}


def _hann_specs(cpl, tones, t_end: float):
    """Rust-side eta for raised-cosine tones without DRAG or chirp (the Rabi stage), or
    None to call ``ZhouCoupler._eta`` from Python. Used ONLY if the Rust values equal
    ``_eta`` bit-for-bit at every check point (edges, interior, beyond the pulse)."""
    import snail_rs
    from snail_solver.envelope import RaisedCosine, TWO_PI as ENV_TWO_PI
    from snail_solver.zhou_coupler import TWO_PI
    if os.environ.get("SNAIL_ZVODE_PY_ETA"):
        return None
    specs = []
    for tone in tones:
        env = tone.envelope
        if (type(env) is not RaisedCosine or tone.chirp is not None or tone.is_legacy_drag
                or tone.drag_channels_resolved()):
            return None
        omega_p = tone.w_p_GHz * TWO_PI
        omega_s = cpl.omega[cpl.coupler_index]
        prefactor = 1.0 if tone.is_eta else (2 * omega_p / (omega_p ** 2 - omega_s ** 2))
        ph = complex(np.exp(1j * tone.phi_p))
        specs.append((float(env.amp), float(env.t_g), float(ENV_TWO_PI), float(prefactor), ph))
    for tone, spec in zip(tones, specs):
        key = (id(cpl), id(tone), spec, t_end)
        if key in _HANN_CHECKED:
            if not _HANN_CHECKED[key]:
                return None
            continue
        tg = spec[1]
        rng = np.random.default_rng(1)
        ts = np.concatenate([np.linspace(-0.5, max(t_end, tg) + 0.5, 20001),
                             rng.uniform(0.0, max(t_end, tg), 20000),
                             [0.0, tg, np.nextafter(0.0, 1), np.nextafter(tg, 0),
                              np.nextafter(tg, 2 * tg), -0.0]])
        want = np.array([cpl._eta(tone, float(t)) for t in ts])
        got = np.asarray(snail_rs.hann_eta(spec, ts))
        ok = bool(np.array_equal(want.view(np.uint64), got.view(np.uint64)))
        _HANN_CHECKED[key] = ok
        if not ok:
            return None
    return specs


def evolve_zvode(cpl, start: int, tlist: Sequence[float], *, atol: float = 1e-10,
                 rtol: float = 1e-8, nsteps: int = 500000, **_ignored: Any
                 ) -> Tuple[np.ndarray, Dict[str, int]]:
    """As :func:`evolve_zvode_scipy`, with SciPy's ZVODE C code (vendored verbatim in
    snail_rs) driven from Rust: same integrator, options, call sequence and exact
    eta values, without a Python frame per right-hand-side evaluation."""
    import snail_rs
    tlist = np.asarray(tlist, dtype=float)
    rhs = _rhs_object(cpl)
    tones = list(cpl._pump_tones)
    eta_fn = cpl._eta
    if len(tones) == 1:
        tone0 = tones[0]

        def etas(t):
            return (eta_fn(tone0, t),)
    else:
        def etas(t):
            return [eta_fn(tone, t) for tone in tones] or [0j]
    dim = int(_pack(cpl)["dim"])
    y0 = np.zeros(dim, dtype=complex)
    y0[int(start)] = 1.0
    hann = _hann_specs(cpl, tones, float(tlist[-1]))
    states, nfev = snail_rs.zvode_evolve(rhs, etas, y0, tlist, float(rtol), float(atol),
                                         int(nsteps), hann=hann, **_ZVODE_DEFAULTS)
    states = np.array(states)
    states /= np.linalg.norm(states, axis=1, keepdims=True)      # normalize_output
    return states, {"nfev": int(nfev)}


def zvode_final(cpl, start: int, t_g: float, **solver: Any) -> np.ndarray:
    """ZhouCoupler._sesolve_final equivalent: same ~5 ns output grid, final state."""
    n_out = int(np.clip(np.ceil(t_g / 5.0), 1, 4000)) + 1
    states, _ = evolve_zvode(cpl, start, np.linspace(0.0, t_g, n_out), **solver)
    return states[-1]
