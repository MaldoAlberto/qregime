"""
Checks NUMERICALLY (same methodology as the check of RZZ through
teleportation) the "measurement-based uncomputation" identity for an AND
ancilla (a.k.a. CCX/Toffoli), published by Gidney (2018, "Halving the cost of
quantum addition", Quantum 2, 74,
https://quantum-journal.org/papers/q-2018-06-18-74/) and Jones (2013,
Phys. Rev. A 87, 022328).

Statement to check: if an ancilla t was prepared as t = a AND b through
CCX(a,b,t) (with a,b in an arbitrary state, possibly in superposition and
entangled with the rest of the circuit), then:

    H(t) ; measure t in the Z basis -> result m ; if m==1: apply CZ(a,b)

returns the ancilla EXACTLY to |0> and leaves (a,b) intact -- WITHOUT using any
T gate in the "uncomputation" step (H, measurement and classically controlled
CZ are all Clifford operations). This replaces the full inverse Toffoli (which
costs the same T gates as the direct Toffoli) with a step of T-count = 0.

Gidney's optimal "4T" circuit for COMPUTING the AND is not rebuilt here (it
risks reproducing incorrectly a diagram that could not be extracted from the
PDF as text) -- Qiskit's standard Toffoli (already verified by the library
itself) is used for the computation, and it is checked that ONLY the
uncomputation step can be replaced by the measurement trick. The relative
T-count saving (uncomputation goes from costing ~the same as the computation to
costing 0) is the same mechanism the paper reports, even without using its
optimal computation circuit.
"""

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector, Operator, partial_trace, state_fidelity

np.random.seed(0)


def random_2q_state():
    v = np.random.randn(4) + 1j * np.random.randn(4)
    v /= np.linalg.norm(v)
    return v


def test_and_uncompute_identity(trials=20):
    all_ok = True
    for trial in range(trials):
        psi_ab = random_2q_state()

        # --- build |a,b> (qubits 0,1) + ancilla t (qubit 2) = |0>, and
        # compute t = a AND b with a REAL Toffoli (not reinvented)
        qc = QuantumCircuit(3)
        qc.initialize(psi_ab, [0, 1])
        qc.ccx(0, 1, 2)
        state_after_compute = Statevector.from_instruction(qc)

        # reference state: a,b should never change through the full
        # computation+uncomputation process, so the "target" is psi_ab
        # as is, in the (a,b) subspace, tracing out t
        rho_ab_reference = partial_trace(state_after_compute, [2])
        # (this should already give exactly the product state
        # rho(a,b) = |psi_ab><psi_ab| entangled with t; what matters is
        # the FULL state after uncomputation, not only the marginal)

        # --- uncomputation through measurement: H(t), measure in the Z basis
        # (two branches), apply classically controlled CZ(a,b) if the result is 1
        for outcome in [0, 1]:
            qc2 = qc.copy()
            qc2.h(2)
            # project the ancilla onto |outcome> after the Hadamard (simulates
            # the deterministic measurement of that branch) and renormalize
            sv = Statevector.from_instruction(qc2)
            proj = np.zeros((8, 8))
            for basis_idx in range(8):
                bits = [(basis_idx >> k) & 1 for k in range(3)]
                if bits[2] == outcome:  # qubit 2 = t, least significant bit? check the order
                    proj[basis_idx, basis_idx] = 1
            projected = proj @ sv.data
            norm = np.linalg.norm(projected)
            if norm < 1e-12:
                continue  # branch with probability ~0, does not contribute to the check
            projected /= norm
            branch_state = Statevector(projected, dims=(2, 2, 2))

            # classical correction: the measurement leaves the ancilla in
            # |outcome> DETERMINISTICALLY (this branch was post-selected), so
            # the actual hardware "reset" step (classically controlled reset)
            # is modeled by applying X to the ancilla if outcome==1 (to return
            # it to |0>), PLUS the actual phase correction of the trick:
            # CZ(a,b) if outcome==1
            qc_correction = QuantumCircuit(3)
            if outcome == 1:
                qc_correction.x(2)   # classical reset of the ancilla to |0>
                qc_correction.cz(0, 1)  # actual phase correction of the trick
            corrected = branch_state.evolve(qc_correction)

            # the ancilla (qubit 2) should end EXACTLY in |0>, and (a,b)
            # should end EXACTLY in psi_ab (the original state, without any
            # residual phase/entanglement)
            rho_t = partial_trace(corrected, [0, 1])
            target_ancilla = Statevector([1, 0])
            fid_ancilla = state_fidelity(rho_t, target_ancilla)

            rho_ab = partial_trace(corrected, [2])
            target_ab = Statevector(psi_ab)
            fid_ab = state_fidelity(rho_ab, target_ab)

            ok = np.isclose(fid_ancilla, 1.0, atol=1e-8) and np.isclose(fid_ab, 1.0, atol=1e-8)
            if not ok:
                all_ok = False
                print(f"  trial {trial} outcome={outcome}: FAILS "
                      f"(fid_ancilla={fid_ancilla:.6f}, fid_ab={fid_ab:.6f})")

    return all_ok


if __name__ == "__main__":
    print("Checking the measurement-based uncomputation identity of AND/Toffoli "
          f"(Gidney 2018 / Jones 2013) with {20} random states of (a,b)...")
    ok = test_and_uncompute_identity(trials=20)
    print(f"\nResult: {'ALL cases correct (exact fidelity=1)' if ok else 'FAILED in some case'}")
