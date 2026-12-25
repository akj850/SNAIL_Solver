"""Rust engine for TransmonQuarticCoupler (and any coupler exposing ``expand_terms_symbolic``).

H(t) = sum_j e^{-i (M_j . w) t} prod_p eta_p^{n_pos} conj(eta_p)^{n_neg} O_j -- the very groups
``TransmonQuarticCoupler.to_qutip_hamiltonian`` hands QuTiP -- applied in Rust, integrated by
SciPy's own ZVODE (Adams, the method QuTiP's sesolve uses), with eta_p(t) taken from
``cpl.eta`` exactly as QuTiP's coefficient functions take it.

``evolve_block`` reproduces what ``scripts/leak_sweep_3q_gpu.evolve`` returns (final states of
the dressed block, top_max, n_c_max on the leak_sweep output grid), so its rows can be built by
the same ``rows_from``.
"""
from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np


def _rhs(cpl) -> Any:
    import snail_rs
    sym = cpl.expand_terms_symbolic()
    fv = cpl.frequency_vector()
    nj, dim = int(sym["n_terms"]), int(sym["dim"])
    order = np.argsort(sym["term"], kind="stable")
    term = sym["term"][order]
    l_ptr = np.searchsorted(term, np.arange(nj + 1)).astype(np.int64)
    l_row = sym["row"][order].astype(np.int64)
    l_col = sym["col"][order].astype(np.int64)
    l_val = sym["val"][order].astype(complex)
    l_freq = (sym["M"] @ fv).astype(float)
    l_amp = np.ones(nj)
    l_tone = np.full(nj, -1, np.int64)
    l_conj = np.zeros(nj, bool)
    e_ptr, e_tone, e_conj = [0], [], []
    for j, sig in enumerate(sym["signatures"]):
        sig = list(sig)
        if sig:
            l_tone[j], l_conj[j] = sig[0][0], bool(sig[0][1])
        for tone, cj in sig[1:]:
            e_tone.append(int(tone)); e_conj.append(bool(cj))
        e_ptr.append(len(e_tone))
    # H = X^1: polynomial g = [0, 1], no separate diagonal (H_anh is zero by construction)
    if np.any(np.asarray(getattr(cpl, "_anharm_op", 0.0)) != 0):
        raise ValueError("coupler has a nonzero _anharm_op; not supported here")
    rhs = snail_rs.Rhs(dim, 1, l_ptr, l_row, l_col, l_val, l_freq, l_amp, l_tone, l_conj,
                       np.array([0.0, 1.0]), np.zeros(dim, complex))
    rhs.set_extra(np.asarray(e_ptr, np.int64), np.asarray(e_tone, np.int64),
                  np.asarray(e_conj, bool))
    return rhs


def rhs_at(cpl, t: float, y: np.ndarray) -> np.ndarray:
    """-i H(t) y from the Rust kernel (for checks against QuTiP)."""
    rhs = _rhs(cpl)
    e = np.array([complex(cpl.eta(p, t)) for p in range(len(cpl._pump_tones))] or [0j])
    return np.asarray(rhs(float(t), np.ascontiguousarray(y, complex), e))


def evolve_block(cpl, D: np.ndarray, t_g: float, rtol: float = 1e-8, atol: float = 1e-10,
                 nsteps: int = 500000) -> Tuple[np.ndarray, float, float, Dict[str, Any]]:
    """Evolve each column of D (dim, k) from 0 to t_g; returns (Psi (dim, k), top_max,
    n_c_max, stats). top_max / n_c_max are maxima over leak_sweep's output grid
    (ceil(t_g/5)+1 points) and over columns, as leak_sweep_gpu's runner computes them."""
    import snail_rs
    rhs = _rhs(cpl)
    nt = len(cpl._pump_tones)

    def eta_fn(t):
        return [complex(cpl.eta(p, t)) for p in range(nt)] or [0j]

    n_out = int(np.clip(np.ceil(t_g / 5.0), 1, 4000)) + 1
    tlist = np.linspace(0.0, t_g, n_out)
    dims = list(cpl.dims)
    occ_c = np.array([np.unravel_index(i, dims)[cpl.coupler_index]
                      for i in range(int(np.prod(dims)))], float)
    top = (occ_c == dims[cpl.coupler_index] - 1).astype(float)
    Psi = np.zeros_like(D, dtype=complex)
    tm = nm = -np.inf
    nfev = 0
    for c in range(D.shape[1]):
        st, nf = snail_rs.zvode_evolve(rhs, eta_fn, np.ascontiguousarray(D[:, c], complex),
                                       tlist, rtol, atol, nsteps)
        st = np.asarray(st)
        P = np.abs(st) ** 2
        tm, nm = max(tm, float(np.max(P @ top))), max(nm, float(np.max(P @ occ_c)))
        Psi[:, c] = st[-1]
        nfev += int(nf)
    return Psi, tm, nm, {"nfev": nfev}
