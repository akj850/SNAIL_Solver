"""module_score: spectator-aware scores from a 2^n projected propagator (pure numpy)."""
import numpy as np
import pytest

from snail_solver.module_score import _ISWAP, _fit_phases, module_metrics
from snail_solver.zhou_coupler import ZhouCoupler


def _local_z(n, rng):
    bits = (np.arange(2 ** n)[:, None] >> (n - 1 - np.arange(n))) & 1
    return np.diag(np.exp(1j * bits @ rng.uniform(0, 2 * np.pi, n)))


def test_no_spectators_matches_pair_score():
    rng = np.random.default_rng(0)
    for _ in range(5):
        H = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        w, v = np.linalg.eigh(0.05 * (H + H.conj().T))
        U = 0.995 * _ISWAP @ np.diag(np.exp(1j * rng.uniform(0, 6.3, 4))) \
            @ (v @ np.diag(np.exp(1j * w)) @ v.conj().T)
        F0, _ = ZhouCoupler._iswap_fidelity_from_U(U, True)
        m = module_metrics(U, 0)
        assert m["F_module"] == pytest.approx(F0, abs=1e-12)
        assert m["F_plus"] == pytest.approx(F0, abs=1e-12)


@pytest.mark.parametrize("k", [1, 2, 3])
def test_ideal_gate_with_free_z_scores_one(k):
    U = _local_z(2 + k, np.random.default_rng(k)) @ np.kron(_ISWAP, np.eye(2 ** k))
    m = module_metrics(U, k)
    for key in ("F_plus", "F_spec0", "F_spec1", "F_mixed", "F_module", "F_ghz"):
        assert m[key] == pytest.approx(1.0, abs=1e-12), key
    assert np.allclose(m["spec_coherence_plus"], 1.0, atol=1e-12)


@pytest.mark.parametrize("th", [0.05, 0.2])
def test_zz_shows_only_in_superpositions(th):
    zb = np.kron(np.kron(np.eye(2), np.diag([1, -1])), np.eye(2)).diagonal()
    zs = np.kron(np.eye(4), np.diag([1, -1])).diagonal()
    U = np.diag(np.exp(-1j * th * zb * zs)) @ np.kron(_ISWAP, np.eye(2))
    m = module_metrics(U, 1)
    assert m["F_spec0"] == pytest.approx(1.0, abs=1e-12)
    assert m["F_spec1"] == pytest.approx(1.0, abs=1e-12)
    assert m["F_plus"] < 1.0 - 1e-4
    assert m["spec_coherence_plus"][0] == pytest.approx(abs(np.cos(2 * th)), abs=1e-12)
    assert m["F_ghz"] == pytest.approx(1.0, abs=1e-12)      # parity phase: free Z absorbs it


def test_ghz_counts_loss():
    m = module_metrics(0.9 * np.kron(_ISWAP, np.eye(2)), 1)
    assert m["F_ghz"] == pytest.approx(0.81, abs=1e-12)


def test_phase_fit_matches_grid():
    C = np.random.default_rng(3).normal(size=(3, 4)) + 1j * np.random.default_rng(4).normal(size=(3, 4))
    g = np.linspace(0, 2 * np.pi, 361)
    best = max(np.sum(np.abs(C @ np.exp(1j * np.array([0, b, a, a + b]))) ** 2)
               for a in g for b in g)
    assert _fit_phases(C, 2) >= best - 1e-9
