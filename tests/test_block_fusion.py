"""Fused simulation must match dense, step-by-step evolution."""
import numpy as np
import pytest

from qregime import simulate as S

N = 4
PAULIS = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]


def dense(m, qubits):
    """``m`` on ``qubits`` (first one least significant) as a full matrix."""
    out = np.zeros((2 ** N, 2 ** N), dtype=complex)
    rest = [q for q in range(N) if q not in qubits]
    for i in range(2 ** N):
        for j in range(2 ** N):
            if all((i >> q & 1) == (j >> q & 1) for q in rest):
                a = sum((i >> q & 1) << k for k, q in enumerate(qubits))
                b = sum((j >> q & 1) << k for k, q in enumerate(qubits))
                out[i, j] = m[a, b]
    return out


def random_steps(rng, count):
    steps = []
    for _ in range(count):
        k = int(rng.integers(1, 3))
        qubits = tuple(int(q) for q in rng.permutation(N)[:k])
        z = rng.normal(size=(2 ** k, 2 ** k)) + 1j * rng.normal(size=(2 ** k, 2 ** k))
        steps.append((qubits, np.linalg.qr(z)[0]))
    return steps


@pytest.mark.parametrize("max_qubits", [2, 3, 5])
def test_cluster_keeps_every_step_and_the_order_on_each_qubit(max_qubits):
    rng = np.random.default_rng(1)
    qubits = [tuple(int(q) for q in rng.permutation(8)[:rng.integers(1, 3)]) for _ in range(200)]
    blocks = S.cluster(qubits, max_qubits)
    flat = [i for _, indices in blocks for i in indices]
    assert sorted(flat) == list(range(200))
    assert all(len(qs) <= max_qubits for qs, _ in blocks)
    for q in range(8):
        on_q = [i for i in flat if q in qubits[i]]
        assert on_q == sorted(on_q)


@pytest.mark.parametrize("block", [2, 3])
def test_density_matrix_matches_dense_evolution(block, monkeypatch):
    monkeypatch.setattr(S.DensityMatrix, "BLOCK_QUBITS", block)
    rng = np.random.default_rng(2)
    dm = S.DensityMatrix(N)
    rho = np.zeros((2 ** N, 2 ** N), dtype=complex)
    rho[0, 0] = 1
    for qubits, m in random_steps(rng, 40):
        (dm.apply_1q if len(qubits) == 1 else dm.apply_2q)(m, *qubits)
        u = dense(m, qubits)
        rho = u @ rho @ u.conj().T
        # depolarizing = uniform mixture over all Paulis with probability lam
        dm.depolarize(qubits, 0.03)
        strings = ([np.kron(b, a) for a in PAULIS for b in PAULIS] if len(qubits) == 2 else PAULIS)
        mixed = sum(dense(p, qubits) @ rho @ dense(p, qubits).conj().T for p in strings)
        rho = 0.97 * rho + 0.03 * mixed / len(strings)
        q = qubits[0]
        dm.relax(q, 0.1, t1=2.0, t2=1.5)
        a, coh = np.exp(-0.1 / 2.0), np.exp(-0.1 / 1.5)
        lower = dense(np.array([[0, 1], [0, 0]]), (q,))
        p0, p1 = dense(np.diag([1, 0]), (q,)), dense(np.diag([0, 1]), (q,))
        rho = (p0 @ rho @ p0 + a * p1 @ rho @ p1 + (1 - a) * lower @ rho @ lower.T
               + coh * (p0 @ rho @ p1 + p1 @ rho @ p0))
    assert np.allclose(dm.probabilities(), np.diag(rho).real, atol=1e-12)
    assert np.allclose(dm.probabilities(), np.diag(rho).real, atol=1e-12)   # reading is repeatable


@pytest.mark.parametrize("checkpoint_bytes", [2 ** 28, 0])
def test_fused_trajectories_match_dense_evolution(checkpoint_bytes, monkeypatch):
    monkeypatch.setattr(S.FusedTrajectories, "BLOCK_QUBITS", 3)
    rng = np.random.default_rng(3)
    steps = []
    for qubits, m in random_steps(rng, 40):
        steps += [(qubits, m), (qubits, None)]
    engine = S.FusedTrajectories(N, steps, checkpoint_bytes)
    for n_errors in (0, 1, 4):
        chosen = rng.choice(40, size=n_errors, replace=False) * 2 + 1
        errors = {int(i): [int(k) for k in rng.integers(0, 4, size=len(steps[i][0]))] for i in chosen}
        psi = np.zeros(2 ** N, dtype=complex)
        psi[0] = 1
        for i, (qubits, m) in enumerate(steps):
            if m is not None:
                psi = dense(m, qubits) @ psi
            for q, k in zip(qubits, errors.get(i, ())):
                psi = dense(PAULIS[k], (q,)) @ psi
        assert np.allclose(engine.run(errors), np.abs(psi) ** 2, atol=1e-12)
