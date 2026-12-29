"""Spectator-aware gate scores: the iSWAP on (a, b) with spectators NOT in |0>.

`score_gate` scores the pair with every spectator parked in |0>, so a spectator's
dispersive (ZZ) pull on the pair and the pair's pull on the spectators never show.
This module evolves the FULL computational subspace -- all 2^n basis states of the
pair plus spectators, coupler in |0> -- once, and derives every spectator-state
score from that one projected propagator. The model is closed-system and coherent,
so no score here needs its own solve; none includes T1/T2.

Qubit order in the 2^n basis: a, b, then the spectators in mode order, `a` most
significant (the same convention as `ZhouCoupler._subspace_indices`).

Scores (all leakage-aware; leakage out of the 2^n subspace counts as loss):

* ``F_plus``      pair average gate fidelity, every spectator in |+> (product).
* ``F_ghz``       state fidelity of U on (|0..0> + |1..1>)/sqrt2 across pair and
  spectators (n = 3, 4, 5 qubits) vs the unchanged ideal output, virtual Z on all.
* ``spec_coherence_plus``  per-spectator retained coherence 2|rho_01| after the gate,
  pair maximally mixed, spectators starting in |+>^k (1 = no coherent dephasing).
* ``F_spec0`` / ``F_spec1`` / ``F_mixed``  the pair with spectators in |0..0>, |1..1>,
  or maximally mixed.
* ``F_module``    average gate fidelity of U vs iSWAP (x) I over all 2^n states, with
  free virtual Z fitted on every qubit; ``leak_module`` its leakage.

The pair channel for spectator state sigma = sum_s p_s |s><s| (or a pure |s>) has
Kraus operators K_{j,s} = sqrt(p_s) (I (x) <j|) U (I (x) |s>), j over spectator basis
states. Its leakage-aware average fidelity generalises Pedersen's formula:
F = (sum Tr K^dag K + sum |Tr V^dag Z K|^2) / (d (d + 1)), d = 4, with the pair's
virtual Z (Z) fitted to maximise sum |Tr V^dag Z K|^2.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np

_ISWAP = np.array([[1, 0, 0, 0], [0, 0, 1j, 0], [0, 1j, 0, 0], [0, 0, 0, 1]],
                  dtype=complex)


# ---------------------------------------------------------------------------
# The propagator
# ---------------------------------------------------------------------------
def module_indices(cpl, a: int, b: int, spec_modes: Sequence[int]) -> List[int]:
    """Flat Fock indices of the 2^n computational states (a, b, spectators...),
    every other mode (the coupler) in |0>; `a` is the most significant bit."""
    qubits = [int(a), int(b)] + [int(m) for m in spec_modes]
    n = len(qubits)
    out = []
    for k in range(2 ** n):
        occ = [0] * cpl.n_modes
        for pos, mode in enumerate(qubits):
            occ[mode] = (k >> (n - 1 - pos)) & 1
        out.append(cpl.fock_index(occ))
    return out


def module_propagator(cpl, a: int, b: int, spec_modes: Sequence[int], t_g: float,
                      atol: float = 1e-10, rtol: float = 1e-8,
                      nsteps: int = 500000) -> np.ndarray:
    """2^n x 2^n projection of the realised propagator onto the computational
    subspace of the pair plus spectators. Same engine dispatch as
    `ZhouCoupler.propagator_columns`; the 4 spectator-|0> columns of the result are
    the columns `propagator_columns` evolves."""
    from snail_solver import zhou_coupler as Z
    idx = module_indices(cpl, a, b, spec_modes)
    D = len(idx)
    if Z._rust_engine_on():
        # One column per call (its own step control, so the result does not depend on
        # the thread count), spread over threads: snail_rs releases the GIL while it
        # integrates. SNAIL_MODULE_THREADS caps the threads [min(2^n, 8)].
        import os
        from concurrent.futures import ThreadPoolExecutor
        from snail_solver import rust_engine
        n_thr = int(os.environ.get("SNAIL_MODULE_THREADS", "0")) or min(D, 8)

        def one(start):
            finals, _ = rust_engine.evolve_columns(cpl, [start], t_g, atol=atol, rtol=rtol)
            return finals[idx, 0]

        rust_engine._pack(cpl)                 # build the shared pack once, not per thread
        with ThreadPoolExecutor(max_workers=max(1, min(n_thr, D))) as ex:
            cols = list(ex.map(one, idx))
        return np.ascontiguousarray(np.stack(cols, axis=1))
    U = np.zeros((D, D), dtype=complex)
    if Z._rust_zvode_on():
        from snail_solver import rust_engine
        for col, start in enumerate(idx):
            psi = rust_engine.zvode_final(cpl, start, t_g, atol=atol, rtol=rtol,
                                          nsteps=nsteps)
            U[:, col] = psi[idx]
        return U
    H = cpl.to_qutip_hamiltonian()
    options = cpl._qutip_options(atol, rtol, nsteps)
    for col, start in enumerate(idx):
        U[:, col] = cpl._sesolve_final(H, start, t_g, options)[idx]
    return U


# ---------------------------------------------------------------------------
# Virtual-Z fit: maximise sum_j |sum_k z_k C[j, k]|^2 over per-qubit phases
# ---------------------------------------------------------------------------
def _bits(n: int) -> np.ndarray:
    """(2^n, n) 0/1 table, column q = bit of qubit q (qubit 0 most significant)."""
    k = np.arange(2 ** n)[:, None]
    return ((k >> (n - 1 - np.arange(n))[None, :]) & 1).astype(float)


def _fit_phases(C: np.ndarray, n: int, n_starts: int = 32) -> float:
    """max over phi in R^n of sum_j |sum_k exp(i phi . bits_k) C[j, k]|^2.

    Coordinate ascent is exact per qubit: with A_j / B_j the parts of row j whose
    bit q is 0 / 1, sum_j |A_j + e^{i phi} B_j|^2 peaks at phi = -arg sum_j B_j A_j*.
    Deterministic multi-start (phi = 0, then a fixed-seed set) guards against a
    local maximum; the best value is returned."""
    C = np.atleast_2d(C)
    bits = _bits(n)
    rng = np.random.default_rng(12345)
    starts = [np.zeros(n)] + [rng.uniform(0, 2 * np.pi, n) for _ in range(n_starts - 1)]

    def merit(phi):
        z = np.exp(1j * bits @ phi)
        return float(np.sum(np.abs(C @ z) ** 2))

    best = -np.inf
    for phi in starts:
        phi = phi.copy()
        prev = -np.inf
        for _ in range(200):
            for q in range(n):
                z = np.exp(1j * bits @ phi)
                on = bits[:, q] == 1
                zq = z.copy(); zq[on] *= np.exp(-1j * phi[q])   # strip qubit q's phase
                A = C[:, ~on] @ zq[~on]
                B = C[:, on] @ zq[on]
                s = np.sum(B * np.conj(A))
                if abs(s) > 0:
                    phi[q] = -np.angle(s)
            m = merit(phi)
            if m - prev < 1e-15 * max(1.0, m):
                break
            prev = m
        best = max(best, merit(phi))
    return best


# ---------------------------------------------------------------------------
# Scores from the propagator
# ---------------------------------------------------------------------------
def _pair_kraus(U: np.ndarray, n_spec: int, spec_state: np.ndarray) -> List[np.ndarray]:
    """K_j = (I (x) <j|) U (I (x) |spec_state>) on the pair, j over spectator basis."""
    S = 2 ** n_spec
    U4 = U.reshape(4, S, 4, S)                    # (pair out, spec out, pair in, spec in)
    M = np.einsum("ajbs,s->ajb", U4, spec_state)  # (pair out, spec out j, pair in)
    return [M[:, j, :] for j in range(S)]


def _kraus_fidelity(kraus: Sequence[np.ndarray], weights: Optional[Sequence[float]] = None,
                    fit_virtual_z: bool = True) -> float:
    """Leakage-aware average fidelity of the pair channel {sqrt(w) K} vs iSWAP."""
    d = 4
    w = np.ones(len(kraus)) if weights is None else np.asarray(weights, float)
    tr_kk = float(sum(wi * np.real(np.trace(K.conj().T @ K)) for wi, K in zip(w, kraus)))
    C = np.array([np.sqrt(wi) * np.diag(K @ _ISWAP.conj().T) for wi, K in zip(w, kraus)])
    if fit_virtual_z:
        overlap = _fit_phases(C, 2)
    else:
        overlap = float(np.sum(np.abs(C.sum(axis=1)) ** 2))
    return (tr_kk + overlap) / (d * (d + 1))


def module_metrics(U: np.ndarray, n_spec: int, fit_virtual_z: bool = True) -> Dict[str, Any]:
    """All spectator-state scores from the 2^n projected propagator `U`."""
    S = 2 ** n_spec
    D = 4 * S
    assert U.shape == (D, D), (U.shape, D)
    e0 = np.zeros(S, complex); e0[0] = 1.0
    e1 = np.zeros(S, complex); e1[-1] = 1.0
    plus = np.full(S, 1.0 / np.sqrt(S), complex)         # |+>^k (product)

    out: Dict[str, Any] = {"n_spectators": int(n_spec)}
    out["F_plus"] = _kraus_fidelity(_pair_kraus(U, n_spec, plus), fit_virtual_z=fit_virtual_z)
    out["F_spec0"] = _kraus_fidelity(_pair_kraus(U, n_spec, e0), fit_virtual_z=fit_virtual_z)
    out["F_spec1"] = _kraus_fidelity(_pair_kraus(U, n_spec, e1), fit_virtual_z=fit_virtual_z)
    kr, wt = [], []
    for s in range(S):
        es = np.zeros(S, complex); es[s] = 1.0
        kr += _pair_kraus(U, n_spec, es); wt += [1.0 / S] * S
    out["F_mixed"] = _kraus_fidelity(kr, wt, fit_virtual_z=fit_virtual_z)

    # full module: U vs iSWAP (x) I_S, virtual Z on all n qubits
    V = np.kron(_ISWAP, np.eye(S))
    tr_uu = float(np.real(np.trace(U.conj().T @ U)))
    c = np.diag(U @ V.conj().T)[None, :]
    overlap = (_fit_phases(c, 2 + n_spec) if fit_virtual_z
               else float(np.abs(c.sum()) ** 2))
    out["F_module"] = (tr_uu + overlap) / (D * (D + 1))
    out["leak_module"] = 1.0 - tr_uu / D

    # GHZ: (|0..0> + |1..1>)/sqrt2 over pair + spectators; iSWAP (x) I leaves it
    # unchanged, so the target is the input. Virtual Z on all qubits (only the sum of
    # the phases acts on it): F = max |<ghz| Z U |ghz>|^2 = (|U00+U0D| + |UD0+UDD|)^2/4.
    ghz = np.zeros(D, complex); ghz[0] = ghz[-1] = 1.0 / np.sqrt(2.0)
    psi = U @ ghz
    c_ghz = (np.conj(ghz) * psi)[None, :]
    out["F_ghz"] = (_fit_phases(c_ghz, 2 + n_spec) if fit_virtual_z
                    else float(np.abs(c_ghz.sum()) ** 2))

    # spectator coherence: pair maximally mixed, spectators |+>^k
    rho = [np.zeros((2, 2), complex) for _ in range(n_spec)]
    for p in range(4):
        psi0 = np.zeros(4, complex); psi0[p] = 1.0
        psi = (U @ np.kron(psi0, plus)).reshape(4, *([2] * n_spec))
        for m in range(n_spec):
            psi_m = np.moveaxis(psi, 1 + m, 0).reshape(2, -1)
            rho[m] += 0.25 * (psi_m @ psi_m.conj().T)
    coh = [float(2.0 * abs(r[0, 1])) for r in rho]
    out["spec_coherence_plus"] = coh
    out["spec_coherence_plus_min"] = float(min(coh)) if coh else None
    return out


def score_module(cpl, t_g: float, n_spec: int, fit_virtual_z: bool = True,
                 **solver: Any) -> Dict[str, Any]:
    """Evolve the 2^n subspace of a built coupler (modes: a=0, b=1, coupler=2,
    spectators 3..) and return `module_metrics`."""
    spec_modes = list(range(3, 3 + int(n_spec)))
    U = module_propagator(cpl, 0, 1, spec_modes, t_g, **solver)
    return module_metrics(U, int(n_spec), fit_virtual_z=fit_virtual_z)
