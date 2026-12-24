"""Native (Rust) closed-system solver for :class:`ZhouCoupler` -- ``--engine rust``.

Same equation as ``ZhouCoupler._sesolve_final`` / ``propagator_columns``:

    d psi/dt = -i H(t) psi,   H(t) = sum_n g_n X(t)^n + sum_i (alpha_i/2) n_i(n_i-1),

with X(t) built from ``_flux_letters()`` -- the very letters ``expand_terms`` multiplies
out for QuTiP. Instead of 231 list-format terms with one Python callback each, the
kernel (``rust/snail_rs``) rebuilds the sparse X(t) per RHS call and applies the
polynomial by Horner, integrating with adaptive DOP853 at the caller's atol/rtol.

eta_p(t) stays the Python ``_eta_at`` (envelope, chirp, recursive DRAG untouched): it
is sampled on a uniform grid and interpolated (8-point Lagrange) in Rust. Before each
solve the interpolant is checked against ``_eta_at`` at random times; a mismatch above
``ETA_TOL`` (relative to max |eta|) raises instead of returning a wrong state.
"""
from __future__ import annotations

from typing import Any, Dict, Sequence, Tuple

import numpy as np

ETA_STEP_NS = 0.02        # eta table spacing; refined automatically if the guard fails
ETA_TOL = 1e-10           # max |interp - exact| / max|eta|
N_GUARD = 512             # random check points per solve
N_MAX_STEPS = 50_000_000

_PACK_CACHE: Dict[int, Tuple[Any, Dict[str, Any]]] = {}


def _static_pack(cpl) -> Dict[str, Any]:
    """Letters, g_n and the anharmonic diagonal (time- and pulse-independent)."""
    letters = cpl._flux_letters()
    ptr, rows, cols, vals = [0], [], [], []
    freq, amp, tone, conj = [], [], [], []
    for op, signed_freq, a, pump_key in letters:
        r, c = np.nonzero(op)
        rows.append(r); cols.append(c); vals.append(np.asarray(op)[r, c])
        ptr.append(ptr[-1] + len(r))
        freq.append(float(signed_freq)); amp.append(float(a))
        if pump_key is None:
            tone.append(-1); conj.append(False)
        else:
            tone.append(int(pump_key[0])); conj.append(bool(pump_key[1]))
    nmax = max(cpl.g_n) if cpl.g_n else 0
    g = np.zeros(nmax + 1)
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


def _eta_table(cpl, t_g: float, step: float, rng: np.random.Generator):
    """Uniform eta tables for every tone on [0, t_g], verified against `_eta_at`."""
    import snail_rs
    tones = list(cpl._pump_tones)
    if not tones:
        return 0.0, 1.0, np.zeros((0, 8), dtype=complex)
    while True:
        n = max(int(np.ceil(t_g / step)), 8) + 1
        grid = np.linspace(0.0, t_g, n)
        h = grid[1] - grid[0]
        tab = np.array([np.broadcast_to(cpl._eta_at(tone, grid, np), grid.shape)
                        for tone in tones], dtype=complex)
        probe = np.sort(rng.uniform(0.0, t_g, N_GUARD))
        worst = 0.0
        for p, tone in enumerate(tones):
            exact = np.array([complex(cpl._eta_at(tone, float(t), np)) for t in probe])
            approx = snail_rs.eta_interp(0.0, h, tab[p], probe)
            scale = max(np.max(np.abs(tab[p])), 1e-300)
            worst = max(worst, float(np.max(np.abs(approx - exact)) / scale))
        if worst <= ETA_TOL:
            return 0.0, h, np.ascontiguousarray(tab)
        if step < 1e-4:
            raise RuntimeError(f"rust engine: eta interpolation error {worst:.2e} "
                               f"> {ETA_TOL:.0e} even at step {step} ns (non-smooth "
                               "envelope?) -- use the QuTiP path")
        step /= 4.0


def evolve_columns(cpl, starts: Sequence[int], t_g: float, *, atol: float = 1e-10,
                   rtol: float = 1e-8, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Final states, shape (dim, len(starts)), of the Fock kets `starts` at `t_g`;
    plus DOP853 stats [num_eval, accepted, rejected]."""
    import snail_rs
    key = id(cpl)
    hit = _PACK_CACHE.get(key)
    if hit is None or hit[0] is not cpl:
        _PACK_CACHE.clear()
        hit = (cpl, _static_pack(cpl))
        _PACK_CACHE[key] = hit
    pk = hit[1]
    t0, h, tab = _eta_table(cpl, float(t_g), ETA_STEP_NS, np.random.default_rng(seed))
    y0 = np.zeros((pk["dim"], len(starts)), dtype=complex)
    for c, s in enumerate(starts):
        y0[int(s), c] = 1.0
    out, stats = snail_rs.evolve(pk["dim"], pk["l_ptr"], pk["l_row"], pk["l_col"],
                                 pk["l_val"], pk["l_freq"], pk["l_amp"], pk["l_tone"],
                                 pk["l_conj"], pk["g"], pk["diag"], t0, h, tab, y0,
                                 float(t_g), float(rtol), float(atol), N_MAX_STEPS)
    return np.asarray(out), np.asarray(stats)
