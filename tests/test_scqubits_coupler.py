"""scq_translate (f01, alpha -> scqubits Transmon) and ScqubitsTransmonCoupler."""
import json
import os
import sys
import warnings

import numpy as np
import pytest

pytest.importorskip("scqubits")

from snail_solver import scq_translate as T                       # noqa: E402
from snail_solver.scqubits_coupler import (TWO_PI, ScqubitsTransmonCoupler,  # noqa: E402
                                           _ladder, _static_H, reference_couplings)
from snail_solver.zhou_coupler import ConstantPulse, PumpTone      # noqa: E402

warnings.filterwarnings("ignore", message="EJ/EC")


# ------------------------------------------------------------------ translation layer
@pytest.mark.parametrize("f01,alpha", [(3.5, -0.12), (5.2, -0.25), (4.1, -0.18)])
def test_translation_round_trip(f01, alpha):
    t = T.make_transmon(f01, alpha, levels=4)
    E = t.eigenvals(evals_count=3)
    assert abs((E[1] - E[0]) - f01) < 1e-10
    assert abs((E[2] - E[1]) - (E[1] - E[0]) - alpha) < 1e-10
    s = T.transmon_summary(t)
    assert abs(s["f01_GHz"] - f01) < 1e-10 and abs(s["alpha_GHz"] - alpha) < 1e-10


def test_translation_matches_asymptotics_at_large_EJ_EC():
    EJ, EC = T.transmon_EJ_EC(6.0, -0.05)                  # EJ/EC ~ 1000
    assert EJ / EC > 500
    assert abs(EC - 0.05) / 0.05 < 0.02                    # alpha ~ -EC
    assert abs(np.sqrt(8 * EJ * EC) - EC - 6.0) < 0.01     # f01 ~ sqrt(8 EJ EC) - EC


def test_translation_validation_and_warnings():
    with pytest.raises(ValueError):
        T.transmon_EJ_EC(4.0, +0.1)
    with pytest.raises(ValueError):
        T.transmon_EJ_EC(0.3, -0.2)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        T.transmon_EJ_EC(1.2, -0.3)
    assert any("EJ/EC" in str(x.message) for x in w)


def test_spectrum_is_cached_readonly_and_phase_fixed():
    E1, n1 = T.transmon_spectrum(3.5, -0.12, 5)
    E2, n2 = T.transmon_spectrum(3.5, -0.12, 5)
    assert n1 is n2 and not n1.flags.writeable
    assert np.all(np.real(np.diag(n1, 1)) > 0)
    assert np.allclose(n1, n1.conj().T)
    assert np.max(np.abs(n1[0, 2])) < 1e-10 and np.max(np.abs(n1[1, 3])) < 1e-10  # parity
    assert E1[0] == 0.0 and abs(E1[1] - 3.5) < 1e-10


# ------------------------------------------------------------------ coupler
DIMS = [3, 3, 4]


def coupler(g_n=None, w_p=1.9, amp=1.3, levels=DIMS, gauge="flux"):
    q = ScqubitsTransmonCoupler(
        {0: {"f01_GHz": 3.5, "alpha_GHz": -0.12}, 1: {"f01_GHz": 5.4, "alpha_GHz": -0.15}},
        4.7, {0: 0.09, 1: 0.07}, g_n if g_n is not None else {3: 0.06, 4: 0.0035, 5: 2e-4,
                                                               6: 3e-5},
        levels, drive_gauge=gauge)
    q.set_pump(PumpTone(w_p_GHz=w_p, envelope=ConstantPulse(amp=amp, t_g=20.0), is_eta=True))
    return q


def grouped_H(q, t):
    S = q.expand_terms_symbolic()
    c = np.exp(-1j * (S["M"] @ q.frequency_vector()) * t)
    for p in range(S["n_tones"]):
        e = q.eta(p, t)
        c = c * e ** S["n_pos"][:, p] * np.conj(e) ** S["n_neg"][:, p]
    H = np.zeros((q.dim, q.dim), complex)
    np.add.at(H, (S["row"], S["col"]), c[S["term"]] * S["val"])
    return H


@pytest.mark.parametrize("t", [0.0, 3.7, 11.2])
@pytest.mark.parametrize("gauge", ["flux", "charge"])
def test_grouped_and_qutip_equal_the_literal_formula(t, gauge):
    q = coupler(gauge=gauge)
    L = q.hamiltonian_matrix(t)
    scale = np.abs(L).max()
    assert np.abs(grouped_H(q, t) - L).max() < 1e-12 * scale
    assert np.abs(L - L.conj().T).max() < 1e-12 * scale
    Hq = q.to_qutip_hamiltonian()(t).full()
    assert np.abs(Hq - L).max() < 1e-12 * scale


def test_static_hamiltonian_matches_independent_assembly():
    q = coupler()
    ref = _static_H(q.transmons, q.coupler_freq_GHz, q.couplings_GHz, q.g_n_GHz, q.dims, 2,
                    0.0, 31)
    assert np.abs(q.static_hamiltonian() - ref).max() < 1e-10


def test_padding_makes_kept_coupler_powers_exact():
    q = coupler()
    d, n = q.dims[2], 6
    for pad, more in ((q.pad, q.pad + 4),):
        def kept(p):
            s = _ladder(d + p)
            return np.linalg.matrix_power(s + s.conj().T, n)[:d, :d]
        assert np.allclose(kept(pad), kept(more), atol=1e-12)


def test_direct_drive_is_charge_displacement():
    """The pump's c-number part of the coupling is g_i p(t) n_i with
    p = -i (w_s / w_p)(eta e^{-i w_p t} - c.c.)."""
    q = coupler(g_n={}, gauge="charge")
    t = 4.3
    H_on = q.hamiltonian_matrix(t)
    tones = q._pump_tones
    q._pump_tones = []
    H_off = q.hamiltonian_matrix(t)
    q._pump_tones = tones
    z = q.eta(0, t) * np.exp(-1j * 1.9 * TWO_PI * t)
    p = (4.7 / 1.9) * (-1j) * (z - np.conj(z))
    assert abs(q.charge_flux_ratio(0) - 4.7 / 1.9) < 1e-12
    from snail_solver.scqubits_coupler import _embed
    expect = np.zeros_like(H_on)
    for k in (0, 1):
        lab = np.arange(3)
        ph = np.exp(1j * q.omega[k] * (lab[:, None] - lab[None, :]) * t)
        expect += q.couplings_GHz[k] * TWO_PI * p * _embed(q._n[k] * ph, k, q.dims).toarray()
    assert np.abs((H_on - H_off) - expect).max() < 1e-10


def test_flux_gauge_drive_is_phase_drive():
    """Flux gauge: the pump's transmon term is (g_k w_s / 8 E_C,k) x(t) phi_k, phi from
    [H_T, phi] = -8 i E_C n."""
    q = coupler(g_n={})
    t = 4.3
    H_on = q.hamiltonian_matrix(t)
    tones = q._pump_tones
    q._pump_tones = []
    H_off = q.hamiltonian_matrix(t)
    q._pump_tones = tones
    z = q.eta(0, t) * np.exp(-1j * 1.9 * TWO_PI * t)
    from snail_solver.scqubits_coupler import _embed
    expect = np.zeros_like(H_on)
    for k in (0, 1):
        E = q._E[k] / TWO_PI
        EC = q._EC[k] / TWO_PI
        phi = -8j * EC * q._n[k] / np.where(np.eye(3, dtype=bool), 1.0,
                                             E[:, None] - E[None, :])
        np.fill_diagonal(phi, 0.0)
        lab = np.arange(3)
        ph = np.exp(1j * q.omega[k] * (lab[:, None] - lab[None, :]) * t)
        coef = q.couplings_GHz[k] * TWO_PI * q.omega[2] / (8 * q._EC[k])
        expect += coef * (z + np.conj(z)) * _embed(phi * ph, k, q.dims).toarray()
    assert np.abs((H_on - H_off) - expect).max() < 1e-10


def _sine_coupler(gauge, L, wp, lc=3):
    from snail_solver.envelope import SinePowerRamp
    q = ScqubitsTransmonCoupler(
        {0: {"f01_GHz": 3.5, "alpha_GHz": -0.12}, 1: {"f01_GHz": 5.4, "alpha_GHz": -0.15}},
        4.7, {0: 0.09, 1: 0.07}, {3: 0.06}, [L, L, lc], drive_gauge=gauge)
    q.set_pump(PumpTone(w_p_GHz=wp, envelope=SinePowerRamp(amp=2.0, t_g=20.0, m=3,
                                                            t_rise=10.0), is_eta=True))
    return q


def _add_loading(q):
    """Restore the term the flux gauge drops: sum_k g_k c_k(t) P_s, c_k = -g_k p / (8 E_C,k)."""
    from snail_solver.scqubits_coupler import _embed
    zeta = -sum((q.couplings_GHz[k] * TWO_PI) ** 2 / (8 * q._EC[k]) for k in q.transmon_modes)
    r, dc, grp = q.charge_flux_ratio(0), q.dims[2], {}
    for Ls in q._coupler_letters(dc, charge=True, pump=False):
        for sign, conj, w in ((1, False, -1j * r), (-1, True, 1j * r)):
            car = np.array(Ls.carrier)
            car[q.n_modes] += sign
            key = (tuple(int(v) for v in car), ((0, conj),))
            op = _embed(zeta * w * Ls.weight * Ls.op, 2, q.dims)
            grp[key] = grp[key] + op if key in grp else op
    q.term_groups()["loading"] = grp
    return q


def _dphase(Ua, Ub):
    z = np.trace(Ub.conj().T @ Ua)
    return np.abs(Ua * np.exp(-1j * np.angle(z)) - Ub).max()


def test_flux_and_charge_gauges_agree_with_loading_restored():
    """The two gauges are the same physics: with the loading term put back, the charge gauge
    converges to the flux gauge as transmon levels are added (w_p = 2 GHz, |eta| = 2)."""
    ref = _add_loading(_sine_coupler("flux", 9, 2.0)).propagator_columns(0, 1, 20.0)
    ch = _sine_coupler("charge", 9, 2.0).propagator_columns(0, 1, 20.0)
    assert _dphase(ch, ref) < 5e-3
    plain = _sine_coupler("flux", 9, 2.0).propagator_columns(0, 1, 20.0)
    assert _dphase(plain, ref) > 1e-2       # the loading term is a real (effective-eta) change


def test_flux_gauge_converges_in_transmon_levels_at_low_wp():
    U7 = _sine_coupler("flux", 7, 0.5).propagator_columns(0, 1, 20.0)
    U9 = _sine_coupler("flux", 9, 0.5).propagator_columns(0, 1, 20.0)
    U3 = _sine_coupler("flux", 3, 0.5).propagator_columns(0, 1, 20.0)
    assert _dphase(U7, U9) < 1e-5
    assert _dphase(U3, U9) > 1e-2           # 3 levels are not enough under this drive


def test_drag_is_refused():
    q = coupler()
    tone = PumpTone(w_p_GHz=1.9, envelope=ConstantPulse(amp=1.0, t_g=20.0), is_eta=True,
                    drag=True, delta_drag_GHz=0.3)
    with pytest.raises(NotImplementedError):
        q.set_pump(tone)


# ------------------------------------------------------------------ calibration
DRESSED = {0: {"f01_GHz": 3.5, "alpha_GHz": -0.12}, 1: {"f01_GHz": 5.45, "alpha_GHz": -0.12}}


def test_lambda_calibration_reproduces_targets():
    q = ScqubitsTransmonCoupler.calibrated(DRESSED, 4.7, {0: 0.1, 1: 0.1}, {3: 0.06}, DIMS)
    obs = _static_obs(q, with_snail=False)
    for k in (0, 1):
        assert abs(obs["f01_GHz"][k] - DRESSED[k]["f01_GHz"]) < 1e-9
        assert abs(obs["alpha_GHz"][k] - DRESSED[k]["alpha_GHz"]) < 1e-9
        assert abs(obs["lambda"][k] - 0.1) < 1e-9
    assert abs(obs["f01_GHz"][2] - 4.7) < 1e-9


def _static_obs(q, with_snail):
    from snail_solver.scqubits_coupler import _dressed_observables
    H = _static_H(q.transmons, q.coupler_freq_GHz, q.couplings_GHz,
                  q.g_n_GHz if with_snail else {}, q.dims, 2, 0.0, 31)
    return _dressed_observables(H, q.dims, 2, [0, 1])


def test_exchange_reference_then_fixed_g_retune():
    exch = {0: 0.12, 1: 0.10}
    nominal = {0: {"f01_GHz": 3.5, "alpha_GHz": -0.12}, 1: {"f01_GHz": 3.7, "alpha_GHz": -0.12}}
    g, ws = reference_couplings(nominal, 4.7, {}, {3: 0.06}, DIMS, exchange_GHz=exch)
    ref = ScqubitsTransmonCoupler.calibrated(nominal, 4.7, {}, {3: 0.06}, DIMS,
                                             fixed_couplings_GHz=g, fixed_coupler_GHz=ws)
    # the exchange element of the BARE coupling is the given g
    H = _static_H(ref.transmons, ws, g, {}, DIMS, 2, 0.0, 31)
    for k, other in ((0, [1, 0, 0]), (1, [0, 1, 0])):
        assert abs(abs(H[ref.fock_index(other), ref.fock_index([0, 0, 1])]) / TWO_PI
                   - exch[k]) < 1e-9
    assert abs(_static_obs(ref, False)["f01_GHz"][2] - 4.7) < 1e-9
    # retune qubit B with the coefficient held: targets met, lambda follows g / Delta
    q = ScqubitsTransmonCoupler.calibrated(DRESSED, 4.7, {}, {3: 0.06}, DIMS,
                                           fixed_couplings_GHz=g, fixed_coupler_GHz=ws)
    obs = _static_obs(q, False)
    for k in (0, 1):
        assert abs(obs["f01_GHz"][k] - DRESSED[k]["f01_GHz"]) < 1e-9
        assert abs(obs["alpha_GHz"][k] - DRESSED[k]["alpha_GHz"]) < 1e-9
    assert q.couplings_GHz == g
    assert obs["lambda"][1] > _static_obs(ref, False)["lambda"][1]     # closer to the coupler



def test_alpha_fallback_at_the_02_11_collision():
    """Qubit B at w_a + |alpha| (|02> ~ |11>): its dressed |2> is ~50/50, the dressed-alpha
    fit fails; the fallback holds B's bare alpha, fits its dressed f01 and records it."""
    dims = [5, 5, 8]
    spec = {0: {"f01_GHz": 3.5, "alpha_GHz": -0.12}, 1: {"f01_GHz": 3.62, "alpha_GHz": -0.12}}
    with pytest.raises(RuntimeError):
        ScqubitsTransmonCoupler.calibrated(spec, 4.7, {0: 0.1, 1: 0.1}, {}, dims)
    q = ScqubitsTransmonCoupler.calibrated(spec, 4.7, {0: 0.1, 1: 0.1}, {}, dims,
                                           alpha_fallback=True)
    assert q.targets["alpha_spec"] == {0: "dressed", 1: "bare"}
    assert q.transmons[1]["alpha_GHz"] == -0.12                 # bare, as given
    obs = q.dressed_observables()                                # |2_B> optional now
    assert abs(obs["f01_GHz"][1] - 3.62) < 1e-6
    assert abs(obs["lambda"][1] - 0.1) < 1e-6


def test_lambda_readback_survives_snail_hybridised_two_state():
    """Fit with the SNAIL off identifies |2_B>; with g3/g4 added, |0,2,0> is a 50/50 hybrid with
    |0,1,1> (kf_g4_scan_scq_lam g4 4.60 MHz, w_p 1.35, qubit B 4.85). Reading lambda back must
    not need B's alpha (the runner's prepare failed there, 2026-12-22)."""
    dims = [5, 5, 16]
    spec = {0: {"f01_GHz": 3.5, "alpha_GHz": -0.12}, 1: {"f01_GHz": 4.85, "alpha_GHz": -0.12}}
    q = ScqubitsTransmonCoupler.calibrated(spec, 4.7, {0: 0.1, 1: 0.1},
                                           {3: 0.060, 4: 0.0046}, dims, alpha_fallback=True)
    with pytest.raises(RuntimeError, match=r"\[0, 2, 0\]"):
        q.dressed_observables()
    obs = q.dressed_observables(alpha_optional=True)
    assert 1 not in obs["alpha_GHz"]
    assert abs(obs["lambda"][0] - 0.1) < 0.01 and abs(obs["lambda"][1] - 0.1) < 0.01


def test_degenerate_lambda_target_is_rejected():
    """Dressed qubit and coupler targets at the same frequency: lambda = 0.1 is not reachable;
    a g ~ 0 'solution' (arbitrary degenerate eigenvectors) must not be accepted."""
    spec = {0: {"f01_GHz": 3.5, "alpha_GHz": -0.12}, 1: {"f01_GHz": 4.7, "alpha_GHz": -0.12}}
    with pytest.raises(RuntimeError):
        ScqubitsTransmonCoupler.calibrated(spec, 4.7, {0: 0.1, 1: 0.1}, {}, [5, 5, 8],
                                           alpha_fallback=True)

# ------------------------------------------------------------------ engine and runner
def test_jax_engine_matches_qutip_propagator():
    pytest.importorskip("jax")
    import jax
    jax.config.update("jax_enable_x64", True)
    from snail_solver import jax_engine as J
    q = coupler(amp=0.6)
    eng = J.build_engine(q)
    U_j = np.asarray(J.propagator_columns(eng, 6.0, carrier_resolution=0.05))
    U_q = q.propagator_columns(0, 1, 6.0, atol=1e-11, rtol=1e-9)
    assert np.abs(U_j - U_q).max() < 1e-5


CR, TOL = 0.1, 2e-5


def test_scq_runner_batch_matches_qutip(tmp_path):
    """leak_sweep_scq_gpu: per-point values + time-rescaled t_g against plain QuTiP."""
    pytest.importorskip("jax")
    import jax
    jax.config.update("jax_enable_x64", True)
    import qutip as qt
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
    import leak_sweep_scq_gpu as R
    from snail_solver.zhou_coupler import ZhouCoupler
    dev = {"qubit_freqs_GHz": [3.5, 3.7], "qubit_levels": 3, "lam_a": 0.1, "lam_b": 0.1,
           "coupler_freq_GHz": 4.7, "coupler_levels": 3, "g3_GHz": 0.06, "g4_GHz": 0.00354,
           "g5_GHz": 0.0002, "anchor": 1, "anharm_qubit_GHz": -0.12,
           "anharm_spec_GHz": -0.12, "min_detuning_GHz": 0.05, "envelope": "sine_power",
           "scqubits": {}}
    dev["scqubits"] = {"transmon_spec": "dressed"}
    path = tmp_path / "device.json"
    json.dump({"device": dev, "branch": "above"}, open(path, "w"))
    preps = [R.prepare(str(path), w, 6.0, 3) for w in (1.95, 2.05)]
    assert preps[0]["t_g"] != preps[1]["t_g"]
    rows = R.run_batch(preps, 6.0, 3, CR)
    for p, r in zip(preps, rows):
        q = p["cpl"]
        H = q.to_qutip_hamiltonian()
        Psi = np.stack([qt.sesolve(H, qt.Qobj(p["D"][:, c], dims=[q.dims, [1, 1, 1]]),
                                   [0, p["t_g"]], options={"atol": 1e-11, "rtol": 1e-9,
                                                          "nsteps": 10 ** 7}
                                   ).states[-1].full().ravel() for c in range(4)], 1)
        U = p["D"].conj().T @ (np.exp(-1j * p["lin"] * p["t_g"])[:, None] * Psi)
        Uj = np.array(r["U_re"]) + 1j * np.array(r["U_im"])
        assert np.abs(Uj - U).max() < TOL
        F, _ = ZhouCoupler._iswap_fidelity_from_U(U, True)
        assert abs(F - r["F_avg"]) < TOL
        assert r["g_n_MHz"]["5"] == pytest.approx(0.2)


def test_runner_lambda_mode_holds_lambda_and_varies_g(tmp_path):
    """scqubits.coupling = "lambda": lambda_i = lam_i at every point, g solved per point."""
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
    import leak_sweep_scq_gpu as R
    from snail_solver.subharmonic_convergence import config_at_wp
    from snail_solver.tune_up import nominal_t_g
    dev = {"qubit_freqs_GHz": [3.5, 3.7], "qubit_levels": 3, "lam_a": 0.1, "lam_b": 0.1,
           "coupler_freq_GHz": 4.7, "coupler_levels": 4, "g3_GHz": 0.06, "g4_GHz": 0.00354,
           "anchor": 1, "anharm_qubit_GHz": -0.12, "anharm_spec_GHz": -0.12,
           "min_detuning_GHz": 0.05, "envelope": "sine_power",
           "scqubits": {"coupling": "lambda"}}
    path = tmp_path / "device.json"
    json.dump({"device": dev, "branch": "above"}, open(path, "w"))
    gb = []
    for w in (1.6, 2.4):
        p = R.prepare(str(path), w, 2.0, 4)
        assert p["coupling"] == "lambda"
        # snail_in_fit=False: lambda = 0.1 without the SNAIL terms; their own dressing of the
        # coupler moves it by < 1% once they are added
        assert p["lam"] == pytest.approx((0.1, 0.1), rel=1e-2)
        q = p["cpl"]
        from snail_solver.scqubits_coupler import _dressed_observables
        bare_obs = _dressed_observables(_static_H(q.transmons, q.coupler_freq_GHz,
                                                  q.couplings_GHz, {}, q.dims, 2, 0.0, 31),
                                        q.dims, 2, [0, 1])
        assert bare_obs["lambda"][0] == pytest.approx(0.1, abs=1e-9)
        assert bare_obs["lambda"][1] == pytest.approx(0.1, abs=1e-9)
        gb.append(p["g_exchange_MHz"]["1"])
        cfg = config_at_wp(dev, w, branch="above", levels=4)
        assert p["t_g"] == pytest.approx(nominal_t_g(cfg, 2.0), rel=2e-2)
    assert gb[1] > 1.5 * gb[0]                     # qubit B moves away: g grows with Delta
    # snail_in_fit=True: lambda = 0.1 exactly on the full static Hamiltonian
    dev["scqubits"]["snail_in_fit"] = True
    json.dump({"device": dev, "branch": "above"}, open(path, "w"))
    p = R.prepare(str(path), 2.0, 2.0, 4)
    assert p["lam"] == pytest.approx((0.1, 0.1), abs=1e-9)
