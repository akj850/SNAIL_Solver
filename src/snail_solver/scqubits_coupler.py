r"""
scqubits_coupler.py
===================

Transmons from scqubits, capacitively coupled to a polynomial SNAIL coupler, written in the
BARE basis (no normal-mode expansion):

.. math::

    H = \sum_i H_{T,i} \;+\; \omega_s s^\dagger s \;+\; \sum_n g_n \Phi_S^n
        \;+\; \sum_i g_i\, \hat n_i \otimes \hat P_s \;+\; \varepsilon(t) \hat P_s

* H_T,i is a scqubits ``Transmon`` (full cosine potential, exact eigenstates), built from its
  f01 and alpha by :mod:`snail_solver.scq_translate`. n_i is its Cooper-pair number operator
  in that eigenbasis (exact matrix elements, every band, no RWA).
* The coupler is a harmonic mode s with flux Phi_S = s + s^dag and charge
  P_s = -i (s - s^dag), both in zero-point units. The SNAIL nonlinearity is the polynomial
  sum_n g_n Phi_S^n for any orders (3, 4, 5, 6, ...).
* The coupling is the physical charge-charge g_i n_i P_s of a capacitively coupled device.

Why the bare basis
------------------
In normal-mode coordinates (TransmonQuarticCoupler) a hybridized qubit mode is not exactly a
periodic transmon, since a fraction ~lambda^2 of its inductive energy sits in the SNAIL. Its
level-dependent hybridization appears only perturbatively, and a drive on the SNAIL node also
drives the qubit normal modes, which that model drops. Here transmon, coupler and coupling are
each exact. Level-dependent hybridization, the counter-rotating terms and every multi-wave
process come out of the dynamics.

The microwave drive: an exact displacement frame
------------------------------------------------
The pump is a charge drive eps(t) P_s on the SNAIL node. Write s -> s + alpha(t), where alpha
solves the classical equation of the LINEAR coupler, d(alpha)/dt = -i w_s alpha + eps(t).
That removes the drive from the linear part exactly and leaves the displacement in every
other place s appears:

    Phi_S -> Phi_S + x(t),        x(t) = eta(t) e^{-i w_p t} + c.c.
    P_s   -> P_s   + p(t),        p(t) = -i (w_s / w_p) (eta(t) e^{-i w_p t} - c.c.)

eta is the flux-displacement envelope of the tone, the same eta every other coupler in this
package uses. dp/dt = -w_s x is exact for the linear coupler even with the drive on. Integrating
once gives w_s / w_p, with corrections of relative size |d eta/dt| / (w_p |eta|): ~1/(w_p t_rise)
from the envelope and delta(t)/w_p under a chirp.

Direct drive of the transmons (``drive_gauge``)
-----------------------------------------------
The displacement leaves g_i p(t) n_i, an offset-charge sweep of each transmon: n_g(t) =
-g_i p(t) / (8 E_C). At low w_p it is huge (p/x = w_s/w_p, ~80 at w_p = 60 MHz), but a transmon
screens slow offset charge. A truncated eigenbasis cannot represent that screening, so it needs
ever more levels as w_p falls. The phase transformation U = exp(-i c_i(t) phi_i), with
c_i = -g_i p(t) / (8 E_C,i), removes the sweep exactly and leaves

    + (g_i w_s / 8 E_C,i) x(t) phi_i      [from i dU/dt U^dag; uses dp/dt = -w_s x]
    + g_i c_i(t) P_s                      [classical drive on the coupler: the transmons'
                                           capacitive loading, since their charge follows n_g]

so the transmon sees a phase drive with no 1/w_p. The second term is dropped. Physically, that
chooses the microwave amplitude so that the SNAIL's ACTUAL flux displacement, loading
included, is x(t) = eta e^{-i w_p t} + c.c. (any classical drive on P_s can be absorbed into the
source amplitude with x, and so p = -w_s int x, held fixed). That is the meaning eta should have:
the displacement the SNAIL mixes with and the gate is calibrated on. The source amplitude that
produces it is not needed. Verified numerically: with the loading term kept, the flux and charge
gauges agree as transmon levels are added (8e-4 at 11 levels, w_p = 2 GHz). Without it they
differ by a few % in effective eta. phi_jk = -8 i E_C n_jk / (E_j - E_k) comes from
[H_T, phi] = -8 i E_C n. The only approximation is H_T(n_g) = H_T(0), i.e. the transmon's charge
dispersion (~1e-11 GHz at EJ/EC ~ 130). U = 1 at t = 0 and t_g, where eta = 0, so propagators
are the same in both gauges. ``drive_gauge="flux"`` (default) uses this form. ``"charge"`` keeps
g_i p(t) n_i: there eta is the displacement of the coupler without the transmons' loading, and the
offset-charge sweep needs many transmon levels (it had not converged at 11 levels at
w_p = 0.5 GHz). It is kept only as the cross-check.

Transmon levels: the pump drives each transmon hard through its coupling capacitor (about 0.7 GHz
on the 0-1 element at |eta| = 2), so 3 levels are NOT enough. At |eta| = 2 on the Kerr-free
device, 5 levels agree with 7 to 1e-2 (w_p 1.95) and 2e-3 (w_p 0.5); 3 levels were off by O(1).

Frame and bookkeeping
---------------------
The engine format (``jax_engine.build_engine``) is H(t) = sum_j e^{-i (M_j . w) t}
prod_p eta_p^{n_pos} conj(eta_p)^{n_neg} O_j with integer carrier rows M_j. That format is
kept exactly, as follows:

* Each transmon uses the frame w_T,i * (level label), with w_T,i = E_1 - E_0. The remainder
  diag(E_j - E_0 - j w_T,i) is a static zero-carrier term. This is exact because both are
  diagonal in the eigenbasis.
* An element |j><k| of n_i rotates with integer carrier (k - j) on mode i, so n_i is split
  into bands.
* The coupler uses the frame w_s s^dag s. Its powers Phi_S^n are formed in a coupler space
  padded by ceil(n_max / 2) levels and then projected back, which makes every kept matrix
  element exact.
* Transmon operators enter only linearly, so they need no padding. The only transmon
  approximation is level truncation.

Calibration
-----------
:meth:`ScqubitsTransmonCoupler.calibrated` turns device numbers into bare parameters by a
non-perturbative root find on the static Hamiltonian. Each transmon's dressed 0->1 frequency
and anharmonicity are always targets. The couplings are set in one of three ways:

* **Fixed g** (``fixed_couplings_GHz`` and ``fixed_coupler_GHz``): the coupling capacitances and
  the bare coupler frequency are held, and only the transmons are solved. The transmons are
  fixed-frequency: a sweep that moves a qubit frequency is a set of devices, each with a
  different fabricated qubit and the same coupling. lambda_i and the dressed coupler frequency
  follow.
* **Exchange reference** (:func:`reference_couplings` with ``exchange_GHz``): solves those
  fixed values once, from the exchange couplings g_i = <1_i 0_s|H_c|0_i 1_s> (the g of
  lambda = g / Delta) and the dressed coupler frequency at a reference configuration, usually
  the device file's nominal qubit frequencies.
* **Lambda targets** (``lambdas``): g_i and w_s are solved so that |<0~| Phi_S |1~_i>| =
  lambda_i and the dressed coupler frequency hold at this configuration. This matches a
  fixed-lambda model (ZhouCoupler / TransmonQuarticCoupler) point by point. Holding lambda
  while a qubit moves far from the coupler needs an unphysically large g: on the Kerr-free
  strip, 0.5-1 GHz for qubit B, with bare EJ/EC down to 11.

``snail_in_fit=False`` (default) fits with the g_n terms off and then adds them. That is
TransmonQuarticCoupler's ``renormalize="transmon"`` convention, made exact: transmon effects are
calibrated out, SNAIL shifts stay on top. ``snail_in_fit=True`` fits the full static H, so the
device numbers are the measured frequencies with everything included.
``transmon_spec="bare"`` takes the transmon numbers as the uncoupled transmons.

Interface
---------
The attributes :mod:`snail_solver.jax_engine` and the leak runners read are ``dims``,
``dim``, ``n_modes``, ``coupler_index``, ``omega``, ``a_ops``/``ad_ops``, ``_anharm_op``,
``_pump_tones``, ``set_pump``, ``eta``, ``frequency_vector``, ``expand_terms_symbolic``,
``_subspace_indices``, ``fock_index`` and ``decode_index``. ``a_ops`` are label ladders, so
a^dag a is the level label (the frame number operator). ``hamiltonian_matrix(t)`` is the
literal dense evaluation (the test oracle); ``static_hamiltonian()`` is the lab-frame,
pump-free H.
"""
from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp

from snail_solver.scq_translate import transmon_spectrum

TWO_PI = 2.0 * np.pi


@dataclass
class _Letter:
    """One factor of a product: weight * op * e^{-i (carrier . w) t} [* eta or conj(eta)]."""
    op: Any                                   # matrix on the (padded) coupler space
    carrier: np.ndarray                       # integer row over [w_0 .. w_{n-1}, w_p0 ..]
    weight: complex
    pump: Optional[Tuple[int, bool]] = None   # (tone, conjugated)


def _ladder(d: int) -> np.ndarray:
    return np.diag(np.sqrt(np.arange(1, d, dtype=float)), 1).astype(complex)


def _embed(op: Any, mode: int, dims: Sequence[int]) -> sp.csr_matrix:
    out = sp.identity(1, dtype=complex, format="csr")
    for k, d in enumerate(dims):
        out = sp.kron(out, sp.csr_matrix(op) if k == mode
                      else sp.identity(d, dtype=complex, format="csr"), format="csr")
    return out


def _embed2(op_i: Any, i: int, op_c: Any, c: int, dims: Sequence[int]) -> sp.csr_matrix:
    """op_i on mode i (x) op_c on mode c, identity elsewhere."""
    out = sp.identity(1, dtype=complex, format="csr")
    for k, d in enumerate(dims):
        f = (sp.csr_matrix(op_i) if k == i else sp.csr_matrix(op_c) if k == c
             else sp.identity(d, dtype=complex, format="csr"))
        out = sp.kron(out, f, format="csr")
    return out


def _bands(op: np.ndarray, tol: float) -> Dict[int, np.ndarray]:
    """Split op into bands m = k - j (element (j, k)); drop bands below tol."""
    d = op.shape[0]
    out = {}
    for m in range(-(d - 1), d):
        band = np.zeros_like(op)
        for j in range(d):
            k = j + m
            if 0 <= k < d:
                band[j, k] = op[j, k]
        if np.max(np.abs(band)) > tol:
            out[m] = band
    return out


def _grouped_power(letters: Sequence[_Letter], power: int, n_freq: int,
                   dim: int) -> Dict[Tuple, np.ndarray]:
    """(sum of letters)^power, grouped by (carrier, pump signature).

    Multiplies one factor at a time and merges equal keys after every step. The number of
    distinct keys stays small even for power 6, where expanding every product of letters
    would mean len(letters)^power matrix products.
    """
    groups: Dict[Tuple, np.ndarray] = {(tuple([0] * n_freq), ()): np.eye(dim, dtype=complex)}
    for _ in range(power):
        new: Dict[Tuple, np.ndarray] = {}
        for (carrier, sig), op in groups.items():
            for L in letters:
                key = (tuple(int(a + b) for a, b in zip(carrier, L.carrier)),
                       tuple(sorted(sig + ((L.pump,) if L.pump is not None else ()))))
                contrib = L.weight * (op @ L.op)
                if key in new:
                    new[key] = new[key] + contrib
                else:
                    new[key] = contrib
        groups = new
    return groups


class ScqubitsTransmonCoupler:
    """Bare-basis scqubits transmons + polynomial SNAIL coupler (see module docstring).

    Parameters
    ----------
    transmons : dict[int, dict]
        For every non-coupler mode: ``{"f01_GHz": ..., "alpha_GHz": ...}`` of the BARE
        (uncoupled) transmon.
    coupler_freq_GHz : float
        Bare coupler frequency w_s.
    couplings_GHz : dict[int, float]
        g_i of each transmon's n_i P_s coupling.
    g_n_GHz : dict[int, float]
        SNAIL polynomial {n: g_n}, any orders >= 3.
    levels : sequence of int
        Kept levels per mode (transmon eigenstates / coupler Fock states).
    coupler_index : int, default 2
    ng, ncut : transmon offset charge and charge cutoff (passed to scqubits).
    drive_gauge : {"flux", "charge"}, default "flux"
        How the pump's direct drive of each transmon is written (module docstring, "Direct
        drive"). Both are exact in the complete transmon space. "flux" converges in a few
        levels at any w_p; "charge" is kept as the cross-check.
    targets : dict, optional
        Calibration record shown by ``describe()`` (filled by :meth:`calibrated`).
    """

    def __init__(self, transmons: Dict[int, Dict[str, float]], coupler_freq_GHz: float,
                 couplings_GHz: Dict[int, float], g_n_GHz: Dict[int, float],
                 levels: Sequence[int], coupler_index: int = 2, ng: float = 0.0,
                 ncut: int = 31, targets: Optional[Dict[str, Any]] = None,
                 drive_gauge: str = "flux") -> None:
        if drive_gauge not in ("flux", "charge"):
            raise ValueError("drive_gauge must be 'flux' or 'charge'")
        self.drive_gauge = drive_gauge
        self.dims = [int(d) for d in levels]
        self.n_modes = len(self.dims)
        self.dim = int(np.prod(self.dims))
        self.coupler_index = c = int(coupler_index)
        self.transmon_modes = [k for k in range(self.n_modes) if k != c]
        if sorted(int(k) for k in transmons) != self.transmon_modes:
            raise ValueError(f"transmons must name every non-coupler mode "
                             f"{self.transmon_modes}, got {sorted(transmons)}")
        self.transmons = {int(k): {"f01_GHz": float(v["f01_GHz"]),
                                   "alpha_GHz": float(v["alpha_GHz"])}
                          for k, v in transmons.items()}
        self.couplings_GHz = {int(k): float(couplings_GHz.get(k, 0.0))
                              for k in self.transmon_modes}
        self.g_n_GHz = {int(n): float(g) for n, g in g_n_GHz.items() if float(g) != 0.0}
        if any(n < 3 for n in self.g_n_GHz):
            raise ValueError("g_n must have n >= 3 (the quadratic part is w_s s^dag s)")
        self.ng, self.ncut = float(ng), int(ncut)
        self.coupler_freq_GHz = float(coupler_freq_GHz)
        self.targets = dict(targets or {})
        # transmons calibrated with their bare alpha held (alpha_fallback): their dressed |2>
        # is not a calibration target and need not be identifiable
        self.bare_alpha_modes = tuple(int(k) for k, v in
                                      (self.targets.get("alpha_spec") or {}).items()
                                      if v == "bare")

        # transmon spectra (exact, scqubits) in kept levels
        self._E: Dict[int, np.ndarray] = {}
        self._n: Dict[int, np.ndarray] = {}
        self._phi: Dict[int, np.ndarray] = {}
        self._EC: Dict[int, float] = {}
        for k in self.transmon_modes:
            if self.dims[k] < 2:
                raise ValueError("a transmon needs at least 2 levels")
            E, n = transmon_spectrum(self.transmons[k]["f01_GHz"],
                                     self.transmons[k]["alpha_GHz"], self.dims[k],
                                     ng=self.ng, ncut=self.ncut)
            self._E[k] = E * TWO_PI                          # rad/ns, E_0 = 0
            self._n[k] = np.asarray(n)
            from snail_solver.scq_translate import transmon_EJ_EC
            _EJ, EC = transmon_EJ_EC(self.transmons[k]["f01_GHz"],
                                     self.transmons[k]["alpha_GHz"], ng=self.ng,
                                     ncut=self.ncut)
            self._EC[k] = EC * TWO_PI                        # rad/ns
            # phase matrix from [H_T, phi] = -8 i E_C n:  phi_jk = -8 i E_C n_jk / (E_j - E_k);
            # phi_jj = 0 (parity at ng = 0)
            dE = E[:, None] - E[None, :]
            with np.errstate(divide="ignore", invalid="ignore"):
                ph = np.where(np.eye(len(E), dtype=bool), 0.0,
                              -8j * EC * np.asarray(n) / np.where(dE == 0, 1.0, dE))
            self._phi[k] = 0.5 * (ph + ph.conj().T)

        self.omega = np.zeros(self.n_modes)
        for k in self.transmon_modes:
            self.omega[k] = self._E[k][1]                    # w_T = E_1 - E_0
        self.omega[c] = self.coupler_freq_GHz * TWO_PI

        self.n_max = max(self.g_n_GHz) if self.g_n_GHz else 0
        self.pad = -(-self.n_max // 2)                       # ceil(n_max / 2)
        self.a_ops = [_embed(_ladder(d), k, self.dims).toarray()
                      for k, d in enumerate(self.dims)]
        self.ad_ops = [a.conj().T for a in self.a_ops]
        self.identity = np.eye(self.dim, dtype=complex)
        self._anharm_op = np.zeros((self.dim, self.dim), dtype=complex)
        self._pump_tones: List[Any] = []
        self._groups: Optional[Dict[str, Dict]] = None

    # ------------------------------------------------------------------ indexing
    def fock_index(self, occ: Sequence[int]) -> int:
        idx = 0
        for n, d in zip(occ, self.dims):
            if not 0 <= int(n) < d:
                raise ValueError("occupation out of range")
            idx = idx * d + int(n)
        return idx

    def decode_index(self, index: int) -> List[int]:
        return [int(x) for x in np.unravel_index(int(index), self.dims)]

    def _subspace_indices(self, a: int, b: int) -> List[int]:
        out = []
        for na, nb in ((0, 0), (0, 1), (1, 0), (1, 1)):
            occ = [0] * self.n_modes
            occ[a], occ[b] = na, nb
            out.append(self.fock_index(occ))
        return out

    # ------------------------------------------------------------------ pump
    def set_pump(self, tones) -> None:
        tones = list(tones) if isinstance(tones, (list, tuple)) else [tones]
        for t in tones:
            if t.drag_channels_resolved() or t.is_legacy_drag:
                raise NotImplementedError("DRAG pulses are not implemented here")
        self._pump_tones = tones
        self._groups = None

    def eta(self, tone_index: int, t: Any, xp: Any = np) -> Any:
        """eta_p(t) = prefactor * envelope(t) * e^{-i chirp phase(t)} * e^{i phi_p}.

        The prefactor is 1 for an eta-valued envelope, else 2 w_p / (w_p^2 - w_s^2) with the
        bare w_s, the same expression `jax_engine.pulse_spec` uses."""
        tone = self._pump_tones[tone_index]
        w_p, w_s = tone.w_p_GHz * TWO_PI, self.omega[self.coupler_index]
        pref = 1.0 if tone.is_eta else 2 * w_p / (w_p ** 2 - w_s ** 2)
        a = tone.envelope.value_at(t, xp)
        if tone.chirp is not None:
            a = a * xp.exp(-1j * tone.chirp.phase(t, xp))
        return pref * a * xp.exp(1j * tone.phi_p)

    def charge_flux_ratio(self, tone_index: int) -> float:
        """p/x = w_s / w_p of the displacement frame (module docstring)."""
        return float(self.omega[self.coupler_index]
                     / (self._pump_tones[tone_index].w_p_GHz * TWO_PI))

    def flux_drive_coefficient(self, k: int) -> float:
        """g_k w_s / (8 E_C,k) (rad/ns): the flux-gauge direct drive is this * x(t) * phi_k."""
        return float(self.couplings_GHz[k] * TWO_PI * self.omega[self.coupler_index]
                     / (8.0 * self._EC[k]))

    # ------------------------------------------------------------------ the expansion
    def _n_freq(self) -> int:
        return self.n_modes + len(self._pump_tones)

    def _coupler_letters(self, d: int, charge: bool, pump: bool = True) -> List[_Letter]:
        """Letters of Phi_S (charge=False) or P_s (charge=True) on a d-level coupler,
        displacement included unless pump=False."""
        c, nf = self.coupler_index, self._n_freq()
        s = _ladder(d)
        row = np.zeros(nf, dtype=np.int64)
        row[c] = 1
        ws, wd = ((-1j, 1j) if charge else (1.0, 1.0))
        out = [_Letter(s, row, ws), _Letter(s.conj().T.copy(), -row, wd)]
        eye = np.eye(d, dtype=complex)
        for p in range(len(self._pump_tones) if pump else 0):
            prow = np.zeros(nf, dtype=np.int64)
            prow[self.n_modes + p] = 1
            r = self.charge_flux_ratio(p) if charge else 1.0
            out.append(_Letter(eye, prow, ws * r, (p, False)))     # eta e^{-i w_p t}
            out.append(_Letter(eye, -prow, wd * r, (p, True)))     # eta* e^{+i w_p t}
        return out

    def term_groups(self) -> Dict[str, Dict[Tuple, sp.csr_matrix]]:
        """{term label: {(carrier, pump signature): kept-space operator}} for every term."""
        if self._groups is not None:
            return self._groups
        c, nf, dims = self.coupler_index, self._n_freq(), self.dims
        dc = dims[c]
        zero = tuple([0] * nf)
        out: Dict[str, Dict] = {}

        # transmon remainder: diag(E_j - j w_T), static
        for k in self.transmon_modes:
            r = self._E[k] - np.arange(dims[k]) * self.omega[k]
            if np.max(np.abs(r)) > 0.0:
                out[f"T{k} remainder"] = {(zero, ()): _embed(np.diag(r).astype(complex),
                                                             k, dims)}

        # SNAIL: g_n (Phi_S + x)^n, formed on the padded coupler, projected
        dp = dc + self.pad
        letters = self._coupler_letters(dp, charge=False)
        for n in sorted(self.g_n_GHz):
            g = self.g_n_GHz[n] * TWO_PI
            groups = {}
            for key, op in _grouped_power(letters, n, nf, dp).items():
                op = g * op[:dc, :dc]
                op[np.abs(op) < 1e-13 * abs(g)] = 0.0
                if np.any(op):
                    groups[key] = _embed(op, c, dims)
            out[f"g{n} Phi_S^{n}"] = groups

        # coupling: g_i n_i (x) P_s, plus g_i n_i p(t) in the charge gauge
        pletters = self._coupler_letters(dc, charge=True,
                                         pump=(self.drive_gauge == "charge"))
        for k in self.transmon_modes:
            g = self.couplings_GHz[k] * TWO_PI
            if g == 0.0:
                continue
            groups = {}
            for m, band in _bands(self._n[k], 1e-12 * np.max(np.abs(self._n[k]))).items():
                for L in pletters:
                    carrier = np.array(L.carrier)
                    carrier[k] += m
                    key = (tuple(int(v) for v in carrier),
                           ((L.pump,) if L.pump is not None else ()))
                    op = _embed2(band, k, (g * L.weight) * L.op, c, dims)
                    groups[key] = groups[key] + op if key in groups else op
            out[f"g{k} n_{k} P_s"] = groups

        # flux gauge: the direct drive is (g_k w_s / 8 E_C,k) x(t) phi_k
        if self.drive_gauge == "flux":
            eye_c = np.eye(dc, dtype=complex)
            for k in self.transmon_modes:
                coef = self.flux_drive_coefficient(k)
                if coef == 0.0:
                    continue
                groups = {}
                bands = _bands(self._phi[k], 1e-12 * np.max(np.abs(self._phi[k])))
                for m, band in bands.items():
                    for p in range(len(self._pump_tones)):
                        for sign, conj in ((1, False), (-1, True)):
                            carrier = np.zeros(nf, dtype=np.int64)
                            carrier[k] = m
                            carrier[self.n_modes + p] = sign
                            key = (tuple(int(v) for v in carrier), ((p, conj),))
                            op = _embed2(coef * band, k, eye_c, c, dims)
                            groups[key] = groups[key] + op if key in groups else op
                out[f"drive {k}: x phi_{k}"] = groups
        self._groups = out
        return out

    def frequency_vector(self) -> np.ndarray:
        """[w_0 .. w_{n-1}, w_p0 ..] (rad/ns), paired with the integer carrier rows."""
        return np.concatenate([self.omega, [t.w_p_GHz * TWO_PI for t in self._pump_tones]])

    def expand_terms_symbolic(self) -> Dict[str, Any]:
        """Every group of every term as jax_engine's COO stack (TransmonQuarticCoupler's
        format): H(t) = sum_j e^{-i (M_j . w) t} prod_p eta_p^{n_pos} conj(eta_p)^{n_neg} O_j."""
        nt = len(self._pump_tones)
        M, npos, nneg, sigs, labels = [], [], [], [], []
        term, row, col, val = [], [], [], []
        j = 0
        for label, groups in self.term_groups().items():
            for (carrier, sig), op in groups.items():
                coo = op.tocoo()
                M.append(np.asarray(carrier, dtype=np.int64))
                p = np.zeros(nt, dtype=np.int64)
                q = np.zeros(nt, dtype=np.int64)
                for tone, conj in sig:
                    (q if conj else p)[tone] += 1
                npos.append(p)
                nneg.append(q)
                sigs.append(sig)
                labels.append(label)
                term.append(np.full(coo.nnz, j, dtype=np.int64))
                row.append(coo.row.astype(np.int64))
                col.append(coo.col.astype(np.int64))
                val.append(coo.data.astype(complex))
                j += 1
        return {"M": np.array(M, dtype=np.int64).reshape(j, self.n_modes + nt),
                "n_pos": np.array(npos, dtype=np.int64).reshape(j, nt),
                "n_neg": np.array(nneg, dtype=np.int64).reshape(j, nt),
                "term": np.concatenate(term), "row": np.concatenate(row),
                "col": np.concatenate(col), "val": np.concatenate(val), "dim": self.dim,
                "n_terms": j, "n_tones": nt, "signatures": sigs, "labels": labels}

    # ------------------------------------------------------------------ views of H
    def static_hamiltonian(self) -> np.ndarray:
        """Lab frame, no pump: sum_k w_k N_k + every pump-free group with its carrier dropped.
        Equals sum_i diag(E_j) + w_s N_s + sum_n g_n Phi_S^n + sum_i g_i n_i P_s."""
        H = sum(self.omega[k] * (self.ad_ops[k] @ self.a_ops[k]) for k in range(self.n_modes))
        for groups in self.term_groups().values():
            for (_, sig), op in groups.items():
                if not sig:
                    H = H + op.toarray()
        return np.asarray(H, dtype=complex)

    def hamiltonian_matrix(self, t: float) -> np.ndarray:
        """H(t) in the frame, dense and literal, straight from the definitions (no grouping):
        the reference the grouped expansion is tested against."""
        c, dims = self.coupler_index, self.dims
        dc, dp = dims[c], dims[c] + self.pad
        x = sum(self.eta(p, t) * np.exp(-1j * tone.w_p_GHz * TWO_PI * t)
                for p, tone in enumerate(self._pump_tones)) if self._pump_tones else 0.0
        s_t = _ladder(dp) * np.exp(-1j * self.omega[c] * t)
        Phi = s_t + s_t.conj().T + (x + np.conj(x)) * np.eye(dp)
        H = np.zeros((self.dim, self.dim), dtype=complex)
        for n, g in self.g_n_GHz.items():
            Pn = np.linalg.matrix_power(Phi, n)[:dc, :dc]
            H = H + g * TWO_PI * _embed(Pn, c, dims).toarray()
        sc = _ladder(dc) * np.exp(-1j * self.omega[c] * t)
        P_s = -1j * (sc - sc.conj().T)
        p_t, x_t = 0.0, 0.0
        for p, tone in enumerate(self._pump_tones):
            z = self.eta(p, t) * np.exp(-1j * tone.w_p_GHz * TWO_PI * t)
            p_t = p_t + self.charge_flux_ratio(p) * (-1j) * (z - np.conj(z))
            x_t = x_t + z + np.conj(z)
        P_tot = P_s + (p_t if self.drive_gauge == "charge" else 0.0) * np.eye(dc)
        for k in self.transmon_modes:
            dk = dims[k]
            lab = np.arange(dk)
            r = self._E[k] - lab * self.omega[k]
            H = H + _embed(np.diag(r).astype(complex), k, dims).toarray()
            # |j><k| -> e^{+i w_T (j - k) t} |j><k| in the label frame
            ph = np.exp(1j * self.omega[k] * (lab[:, None] - lab[None, :]) * t)
            n_t = self._n[k] * ph
            g = self.couplings_GHz[k] * TWO_PI
            H = H + g * _embed2(n_t, k, P_tot, c, dims).toarray()
            if self.drive_gauge == "flux":
                H = H + (self.flux_drive_coefficient(k) * x_t
                         * _embed(self._phi[k] * ph, k, dims).toarray())
        return H

    def to_qutip_hamiltonian(self) -> Any:
        """QuTiP QobjEvo [[O_j, c_j(t)], ...] over the same groups."""
        import qutip as qt
        fv = self.frequency_vector()
        dims = [self.dims, self.dims]
        H: List[Any] = []
        cache: Dict[int, Tuple[float, complex]] = {}

        def eta_of(tone: int, t: float) -> complex:
            hit = cache.get(tone)
            if hit is None or hit[0] != t:
                hit = cache[tone] = (t, complex(self.eta(tone, t)))
            return hit[1]
        for groups in self.term_groups().values():
            for (carrier, sig), op in groups.items():
                Om = float(np.asarray(carrier) @ fv)
                q = qt.Qobj(op, dims=dims)
                if not sig and abs(Om) < 1e-12:
                    H.append(q)
                    continue

                def coeff(t, Om=Om, sig=sig, **kw):
                    v = complex(np.exp(-1j * Om * t))
                    for tone, conj in sig:
                        e = eta_of(tone, t)
                        v *= e.conjugate() if conj else e
                    return v
                H.append([q, coeff])
        return qt.QobjEvo(H)

    def propagator_columns(self, a: int, b: int, t_g: float, atol: float = 1e-10,
                           rtol: float = 1e-8, nsteps: int = 500000) -> np.ndarray:
        """4x4 block on |00>, |01>, |10>, |11> of (a, b) by QuTiP sesolve (the reference)."""
        import qutip as qt
        H = self.to_qutip_hamiltonian()
        idx = self._subspace_indices(a, b)
        U = np.zeros((4, 4), dtype=complex)
        opts = {"atol": atol, "rtol": rtol, "nsteps": nsteps}
        for col, i in enumerate(idx):
            psi = qt.basis(self.dims, self.decode_index(i))
            out = qt.sesolve(H, psi, [0.0, t_g], options=opts).states[-1].full().ravel()
            U[:, col] = out[idx]
        return U

    # ------------------------------------------------------------------ dressed observables
    def dressed_observables(self, H: Optional[np.ndarray] = None,
                            alpha_optional: bool = False) -> Dict[str, Any]:
        """Dressed 0->1 frequencies and anharmonicities (GHz) and lambda_i = |<0~|Phi_S|1~_i>|
        of a static Hamiltonian (default: this coupler's).

        alpha_optional: report a transmon's alpha only where its dressed |2> is identifiable,
        instead of raising. For callers that need only f01 / lambda (|0> and |1_i>): with the
        SNAIL terms on top of a snail_in_fit=False calibration, |2_i> can hybridise 50/50 with
        |1_i 1_s> although the fit itself (SNAIL off) identified it."""
        opt = tuple(self.transmon_modes) if alpha_optional else self.bare_alpha_modes
        return _dressed_observables(self.static_hamiltonian() if H is None else H,
                                    self.dims, self.coupler_index, self.transmon_modes,
                                    optional_alpha=opt)

    def describe(self) -> str:
        c = self.coupler_index
        L = ["H = sum_i H_T,i + w_s s+s + " + " + ".join(
            f"g{n} Phi_S^{n}" for n in sorted(self.g_n_GHz)) + " + sum_i g_i n_i P_s",
            f"  coupler: w_s = {self.coupler_freq_GHz:.6f} GHz (bare), {self.dims[c]} levels "
            f"(+{self.pad} pad)"]
        for n in sorted(self.g_n_GHz):
            L.append(f"  g{n} = {1e3 * self.g_n_GHz[n]:+.6g} MHz")
        for k in self.transmon_modes:
            t = self.transmons[k]
            from snail_solver.scq_translate import transmon_EJ_EC
            EJ, EC = transmon_EJ_EC(t["f01_GHz"], t["alpha_GHz"], self.ng, self.ncut)
            L.append(f"  transmon {k}: f01 = {t['f01_GHz']:.6f} GHz, alpha = "
                     f"{1e3 * t['alpha_GHz']:+.4f} MHz (bare) -> EJ = {EJ:.5f}, EC = "
                     f"{EC:.6f} GHz (EJ/EC = {EJ / EC:.1f}), {self.dims[k]} levels; "
                     f"g = {1e3 * self.couplings_GHz[k]:+.4f} MHz")
        for t in self._pump_tones:
            L.append(f"  pump w_p = {t.w_p_GHz:.6f} GHz, charge/flux displacement "
                     f"w_s/w_p = {self.omega[c] / (t.w_p_GHz * TWO_PI):.5f}, direct drive "
                     f"in the {self.drive_gauge} gauge")
        if self.targets:
            L.append(f"  calibrated to: {self.targets}")
        return "\n".join(L)

    # ------------------------------------------------------------------ construction
    @classmethod
    def calibrated(cls, dressed: Dict[int, Dict[str, float]], coupler_freq_GHz: float,
                   lambdas: Dict[int, float], g_n_GHz: Dict[int, float],
                   levels: Sequence[int], coupler_index: int = 2,
                   transmon_spec: str = "dressed", snail_in_fit: bool = False,
                   ng: float = 0.0, ncut: int = 31,
                   fixed_couplings_GHz: Optional[Dict[int, float]] = None,
                   fixed_coupler_GHz: Optional[float] = None,
                   drive_gauge: str = "flux",
                   alpha_fallback: bool = False) -> "ScqubitsTransmonCoupler":
        """Solve the bare parameters from the device's dressed numbers (module docstring).

        alpha_fallback (transmon_spec="dressed"): if the full dressed fit fails -- a
        transmon's dressed |2> is not identifiable (|02>-|11> collision, a transmon on the
        coupler) or holding the dressed alpha needs an unphysical bare alpha -- retry holding
        the alpha of transmon 1, then 0, then both at its BARE value (fixed E_J/E_C), fitting
        only their dressed f01. ``targets["alpha_spec"]`` records which spec each transmon got.

        dressed : {mode: {"f01_GHz", "alpha_GHz"}} per transmon (dressed if
            transmon_spec="dressed", else bare); coupler_freq_GHz is the dressed coupler
            0->1 frequency; lambdas : {mode: lambda_i}.
        fixed_couplings_GHz, fixed_coupler_GHz : fixed-g mode. The physical g_i and the bare
            coupler frequency are given (see :func:`reference_couplings`). Only the transmons
            are solved, and lambda_i and the dressed coupler frequency follow; the
            coupler_freq_GHz and lambdas arguments are then not targets.
        """
        fixed = fixed_couplings_GHz is not None
        T = sorted(int(k) for k in dressed)
        tries = [()]
        if alpha_fallback and transmon_spec == "dressed":
            tries += [(k,) for k in reversed(T)] + [tuple(T)]
        for i, ba in enumerate(tries):
            try:
                bare = _calibrate(dressed, float(coupler_freq_GHz), lambdas, g_n_GHz,
                                  list(levels), int(coupler_index), transmon_spec,
                                  bool(snail_in_fit), float(ng), int(ncut),
                                  fixed_couplings=fixed_couplings_GHz,
                                  fixed_coupler_GHz=fixed_coupler_GHz, bare_alpha=ba)
                break
            except (RuntimeError, ValueError):
                if i == len(tries) - 1:
                    raise
        alpha_spec = {int(k): ("bare" if (k in ba or transmon_spec == "bare") else "dressed")
                      for k in T}
        targets = {"mode": "fixed_g" if fixed else "lambda",
                   "transmon_spec": transmon_spec, "snail_in_fit": bool(snail_in_fit),
                   "alpha_spec": alpha_spec,
                   "transmons": {int(k): dict(v) for k, v in dressed.items()}}
        if not fixed:
            targets.update({"coupler_freq_GHz": float(coupler_freq_GHz),
                            "lambdas": {int(k): float(v) for k, v in lambdas.items()}})
        return cls(bare["transmons"], bare["coupler_freq_GHz"], bare["couplings_GHz"],
                   g_n_GHz, levels, coupler_index=coupler_index, ng=ng, ncut=ncut,
                   targets=targets, drive_gauge=drive_gauge)

    @classmethod
    def from_zhou(cls, cpl, g_n_GHz: Optional[Dict[int, float]] = None,
                  transmons: Optional[Dict[int, Dict[str, float]]] = None,
                  transmon_spec: str = "dressed", snail_in_fit: bool = False,
                  ng: float = 0.0, ncut: int = 31,
                  fixed_couplings_GHz: Optional[Dict[int, float]] = None,
                  fixed_coupler_GHz: Optional[float] = None,
                  drive_gauge: str = "flux") -> "ScqubitsTransmonCoupler":
        """Build from a configured ZhouCoupler (e.g. ``device_utils.build_coupler``): its mode
        frequencies, anharmonicities, participations (lambda), g_n, levels and pump tones.

        g_n_GHz adds or overrides SNAIL orders ({5: g5, 6: g6}). transmons overrides the
        per-mode {"f01_GHz", "alpha_GHz"}; by default they are the ZhouCoupler's frequency
        and anharmonicity of that mode. fixed_couplings_GHz / fixed_coupler_GHz select
        fixed-g mode (:meth:`calibrated`); the ZhouCoupler's lambdas are then not targets.
        """
        c = cpl.coupler_index
        g_n = {int(n): float(g) / TWO_PI for n, g in cpl.g_n.items()}
        g_n.update({int(n): float(g) for n, g in (g_n_GHz or {}).items()})
        spec = {}
        for k in range(cpl.n_modes):
            if k == c:
                continue
            if transmons and k in transmons:
                spec[k] = dict(transmons[k])
                continue
            if cpl.anharm[k] == 0.0:
                raise ValueError(f"mode {k} has zero anharmonicity: not a transmon")
            spec[k] = {"f01_GHz": float(cpl.omega[k] / TWO_PI),
                       "alpha_GHz": float(cpl.anharm[k] / TWO_PI)}
        lambdas = {k: float(cpl.participation[k]) for k in spec}
        new = cls.calibrated(spec, float(cpl.omega[c] / TWO_PI), lambdas, g_n,
                             list(cpl.dims), coupler_index=c, transmon_spec=transmon_spec,
                             snail_in_fit=snail_in_fit, ng=ng, ncut=ncut,
                             fixed_couplings_GHz=fixed_couplings_GHz,
                             fixed_coupler_GHz=fixed_coupler_GHz, drive_gauge=drive_gauge)
        new.set_pump(list(cpl._pump_tones))
        return new


# ============================================================================================
# Static Hamiltonian, dressed observables and the calibration solve
# ============================================================================================
def _static_H(transmons, coupler_freq_GHz, couplings_GHz, g_n_GHz, dims, c, ng, ncut):
    """Lab-frame pump-free H (rad/ns) assembled directly, independent of the class's groups."""
    D = int(np.prod(dims))
    H = np.zeros((D, D), dtype=complex)
    dc = dims[c]
    s = _ladder(dc)
    H += coupler_freq_GHz * TWO_PI * _embed(s.conj().T @ s, c, dims).toarray()
    if g_n_GHz:
        pad = -(-max(g_n_GHz) // 2)
        sp_ = _ladder(dc + pad)
        X = sp_ + sp_.conj().T
        for n, g in g_n_GHz.items():
            if g != 0.0:
                H += g * TWO_PI * _embed(np.linalg.matrix_power(X, n)[:dc, :dc], c,
                                         dims).toarray()
    P = -1j * (s - s.conj().T)
    for k, t in transmons.items():
        E, n = transmon_spectrum(t["f01_GHz"], t["alpha_GHz"], dims[k], ng=ng, ncut=ncut)
        H += _embed(np.diag(E * TWO_PI).astype(complex), k, dims).toarray()
        g = couplings_GHz.get(k, 0.0) * TWO_PI
        if g != 0.0:
            H += g * _embed2(n, k, P, c, dims).toarray()
    return H


def _dressed_observables(H, dims, c, transmon_modes, optional_alpha=()) -> Dict[str, Any]:
    """Dressed energies by maximum overlap with bare states; f01, alpha (GHz), lambda_i.

    A transmon's |2> must be identifiable (weight >= 0.5) unless it is in optional_alpha
    (its alpha is then reported only when identifiable), like the coupler's."""
    vals, vecs = np.linalg.eigh(H)
    n_modes = len(dims)

    def idx(occ):
        i = 0
        for n, d in zip(occ, dims):
            i = i * d + n
        return i

    used: Dict[int, Tuple] = {}

    def dressed(occ):
        b = idx(occ)
        w = np.abs(vecs[b, :]) ** 2
        k = int(np.argmax(w))
        if w[k] < 0.5:
            raise RuntimeError(f"bare state {occ} is not identifiable: largest dressed "
                               f"weight {w[k]:.3f} < 0.5 (strong hybridization)")
        if k in used and used[k] != tuple(occ):
            raise RuntimeError(f"bare states {used[k]} and {tuple(occ)} map to the same "
                               f"dressed state")
        used[k] = tuple(occ)
        return k

    zero = [0] * n_modes
    k0 = dressed(zero)
    E0 = vals[k0]
    out = {"f01_GHz": {}, "alpha_GHz": {}, "lambda": {}}
    dc = dims[c]
    s = _ladder(dc)
    Phi = _embed(s + s.conj().T, c, dims).toarray()
    for k in list(transmon_modes) + [c]:
        o1 = list(zero)
        o1[k] = 1
        k1 = dressed(o1)
        out["f01_GHz"][k] = float((vals[k1] - E0) / TWO_PI)
        if dims[k] >= 3:
            o2 = list(zero)
            o2[k] = 2
            try:
                k2 = dressed(o2)
            except RuntimeError:
                if k != c and k not in optional_alpha:
                    raise              # a transmon's |2> is a calibration target
                k2 = None              # the coupler's is only reported: skip if ambiguous
            if k2 is not None:
                out["alpha_GHz"][k] = float((vals[k2] - 2 * vals[k1] + E0) / TWO_PI)
        if k != c:
            out["lambda"][k] = float(abs(vecs[:, k0].conj() @ Phi @ vecs[:, k1]))
    return out


def _calibrate(spec, coupler_target, lambdas, g_n_GHz, dims, c, transmon_spec,
               snail_in_fit, ng, ncut, fixed_couplings=None,
               fixed_coupler_GHz=None, exchange_GHz=None, bare_alpha=(),
               tol=1e-6) -> Dict[str, Any]:
    """Root-find the bare parameters against the dressed targets.

    bare_alpha: transmons (dressed spec) whose alpha is held at its spec value as the BARE
    anharmonicity; only their dressed f01 is a target (alpha_fallback in :meth:`calibrated`).
    tol: largest accepted residual (GHz for frequencies, absolute for lambda).

    lambda mode (fixed_couplings None): unknowns (f01_i, alpha_i,) g_i, w_s; targets
    (dressed f01_i, alpha_i,) lambda_i and the dressed coupler frequency.
    fixed-g mode: g_i and the bare w_s are given; unknowns are only the transmons' bare
    (f01_i, alpha_i), targets their dressed values (nothing to solve for
    transmon_spec="bare"). lambda_i and the dressed coupler frequency then follow.
    exchange mode (exchange_GHz given): the qubit-coupler exchange couplings
    g_i = <1_i 0_s| H_c |0_i 1_s> = coefficient_i |n_01,i| (bare transmon) are given; unknowns
    (f01_i, alpha_i,) w_s, targets (dressed f01_i, alpha_i,) and the dressed coupler frequency.
    """
    from scipy.optimize import root
    if transmon_spec not in ("dressed", "bare"):
        raise ValueError("transmon_spec must be 'dressed' or 'bare'")
    T = sorted(int(k) for k in spec)
    dressed_spec = transmon_spec == "dressed"
    if dressed_spec and any(dims[k] < 3 for k in T):
        raise ValueError("transmon_spec='dressed' needs >= 3 levels per transmon (alpha)")
    fixed = fixed_couplings is not None
    exch = exchange_GHz is not None
    if fixed and exch:
        raise ValueError("give fixed couplings or exchange couplings, not both")
    if fixed and fixed_coupler_GHz is None:
        raise ValueError("fixed couplings need the bare coupler frequency too")
    g_fit = dict(g_n_GHz) if snail_in_fit else {}

    bare_alpha = tuple(int(k) for k in bare_alpha)

    def unpack(x):
        i = 0
        tr, gs = {}, {}
        for k in T:
            if dressed_spec and k in bare_alpha:
                tr[k] = {"f01_GHz": x[i], "alpha_GHz": float(spec[k]["alpha_GHz"])}
                i += 1
            elif dressed_spec:
                tr[k] = {"f01_GHz": x[i], "alpha_GHz": x[i + 1]}
                i += 2
            else:
                tr[k] = dict(spec[k])
            if fixed:
                gs[k] = float(fixed_couplings.get(k, 0.0))
            elif exch:
                _, n = transmon_spectrum(tr[k]["f01_GHz"], tr[k]["alpha_GHz"], dims[k],
                                         ng=ng, ncut=ncut)
                gs[k] = float(exchange_GHz.get(k, 0.0)) / abs(n[0, 1])
            else:
                gs[k] = x[i]
                i += 1
        return tr, gs, (float(fixed_coupler_GHz) if fixed else x[i])

    def resid(x):
        tr, gs, ws = unpack(x)
        obs = _dressed_observables(_static_H(tr, ws, gs, g_fit, dims, c, ng, ncut),
                                   dims, c, T, optional_alpha=bare_alpha)
        r = []
        for k in T:
            if dressed_spec and k in bare_alpha:
                r.append(obs["f01_GHz"][k] - spec[k]["f01_GHz"])
            elif dressed_spec:
                r += [obs["f01_GHz"][k] - spec[k]["f01_GHz"],
                      obs["alpha_GHz"][k] - spec[k]["alpha_GHz"]]
            if not fixed and not exch:
                r.append(obs["lambda"][k] - abs(float(lambdas.get(k, 0.0))))
        if not fixed:
            r.append(obs["f01_GHz"][c] - coupler_target)
        return np.asarray(r)

    # seed: bare = dressed; g from the rotating-wave estimate lambda |Delta| / |n_01|
    x0 = []
    for k in T:
        if dressed_spec and k in bare_alpha:
            x0.append(spec[k]["f01_GHz"])
        elif dressed_spec:
            x0 += [spec[k]["f01_GHz"], spec[k]["alpha_GHz"]]
        if not fixed and not exch:
            _, n = transmon_spectrum(spec[k]["f01_GHz"], spec[k]["alpha_GHz"], dims[k],
                                     ng=ng, ncut=ncut)
            lam = abs(float(lambdas.get(k, 0.0)))
            x0.append(lam * abs(spec[k]["f01_GHz"] - coupler_target) / abs(n[0, 1]))
    if not fixed:
        x0.append(coupler_target)
    import warnings
    err = 0.0
    x = np.asarray(x0, dtype=float)
    if x.size:
        with warnings.catch_warnings():         # trial points warn; the answer is checked below
            warnings.simplefilter("ignore")
            sol = root(resid, x, method="hybr", options={"xtol": 1e-14})
            err = float(np.max(np.abs(resid(sol.x))))
        if not err <= tol:
            raise RuntimeError(f"calibration did not converge: residual {err:.3g} "
                               f"({sol.message})")
        x = sol.x
    tr, gs, ws = unpack(x)
    if not fixed and not exch:
        for k in T:     # a lambda target met with g ~ 0 is a degenerate-eigenvector artifact
            if abs(float(lambdas.get(k, 0.0))) > 0 and abs(gs[k]) < 1e-5:
                raise RuntimeError(f"transmon {k}: lambda target met only with |g| = "
                                   f"{abs(gs[k]):.2g} GHz (dressed transmon and coupler "
                                   f"targets degenerate): spurious solution")
    return {"transmons": {k: {kk: float(vv) for kk, vv in v.items()} for k, v in tr.items()},
            "couplings_GHz": {k: float(v) for k, v in gs.items()},
            "coupler_freq_GHz": float(ws), "residual": err}


@functools.lru_cache(maxsize=256)
def _reference_cached(key):
    (spec, coupler, lambdas, g_n, dims, c, transmon_spec, snail_in_fit, ng, ncut, exch) = key
    return _calibrate({k: dict(v) for k, v in spec}, coupler, dict(lambdas), dict(g_n),
                      list(dims), c, transmon_spec, snail_in_fit, ng, ncut,
                      exchange_GHz=(dict(exch) if exch is not None else None))


def reference_couplings(nominal: Dict[int, Dict[str, float]], coupler_freq_GHz: float,
                        lambdas: Dict[int, float], g_n_GHz: Dict[int, float],
                        levels: Sequence[int], coupler_index: int = 2,
                        transmon_spec: str = "dressed", snail_in_fit: bool = False,
                        ng: float = 0.0, ncut: int = 31,
                        exchange_GHz: Optional[Dict[int, float]] = None
                        ) -> Tuple[Dict[int, float], float]:
    """The device's physical coupling coefficients (of n_i P_s) and bare coupler frequency
    (GHz), solved once (cached) at a reference configuration, normally the device file's
    nominal qubit frequencies. They are then held fixed while the qubits are re-tuned
    (fixed-g mode).

    exchange_GHz given: the exchange couplings g_i = <1_i 0_s|H_c|0_i 1_s> at the reference
    (the g of lambda = g / Delta); the coupler frequency is solved to the dressed target.
    Otherwise (lambda mode) lambda_i = |<0~|Phi_S|1~_i>| are the targets.
    """
    key = (tuple(sorted((int(k), tuple(sorted(v.items()))) for k, v in nominal.items())),
           float(coupler_freq_GHz), tuple(sorted((int(k), float(v)) for k, v in lambdas.items())),
           tuple(sorted((int(n), float(g)) for n, g in g_n_GHz.items())),
           tuple(int(d) for d in levels), int(coupler_index), transmon_spec, bool(snail_in_fit),
           float(ng), int(ncut),
           (tuple(sorted((int(k), float(v)) for k, v in exchange_GHz.items()))
            if exchange_GHz is not None else None))
    out = _reference_cached(key)
    return dict(out["couplings_GHz"]), float(out["coupler_freq_GHz"])
