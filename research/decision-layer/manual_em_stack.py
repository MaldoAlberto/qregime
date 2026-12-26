"""
Fully our own version (without depending on the IBM Quantum Runtime cloud) of
two error mitigation/suppression techniques that the QGSS 2025 notebook
(lab-2) applies through `EstimatorOptions.resilience`/`twirling` in
`qiskit_ibm_runtime` -- but those options ONLY have an effect against a REAL
backend in the cloud (see the finding below). Here they are implemented and
checked locally, with a real noise simulation (AerSimulator built from the
FakeTorino calibrations), without any IBM token or service:

  1. Pauli twirling of two-qubit gates: for each two-qubit Clifford gate M of
     the circuit, a random Pauli P is inserted before it and the correction
     Pauli Q = M P M^dagger is computed (by exact conjugation, not from a
     copied table) such that Q * M * P == M (up to a global phase). Averaged
     over many repetitions with random P, this turns coherent noise into
     stochastic Pauli noise -- the same principle as
     `options.twirling.enable_gates` in the notebook, but computed and checked
     right here, not delegated to a service.
  2. Dynamical decoupling: uses Qiskit's real pass `PadDynamicalDecoupling` (a
     LOCAL transpiler pass, not an IBM Runtime service) with the backend's
     real gate durations.

HONEST FINDING (tested, not assumed): the resilience options of
`qiskit_ibm_runtime` (`resilience.zne_mitigation`, `resilience.measure_
mitigation`, `twirling.enable_gates`, etc.) are accepted without error against
a FakeBackend in local testing mode, but Qiskit emits an explicit warning --
"Options ... have no effect in local testing mode" -- and the returned result
is identical to the case without mitigation. That is: the IBM Runtime
production stack the notebook uses can ONLY be validated against real hardware
in the cloud with credentials; it can be neither tested nor reproduced in this
environment. This reinforces, with a direct test, the reason why this project
built its own estimator and now its own EM stack: there is no way to check the
effect of those options independently (without relying on a vendor) without
real QPU access. What follows is the fully local, verifiable alternative.

SECOND HONEST FINDING (more important than the first, and more unexpected):
when running the local version (real dynamical decoupling + Pauli twirling,
not delegated to a vendor) on `grover.qasm`, the RESULT WITHOUT ANY mitigation
was the BEST of the three (lowest TVD against the ideal distribution);
dynamical decoupling made it worse, and twirling+DD made it even worse. This
is not an implementation error -- the root cause was investigated and it is
structural, checked directly:

  - `AerSimulator.from_backend(...)` builds its noise model with
    `NoiseModel.from_backend`, which does NOT include any "delay" instruction
    in `noise_model.noise_instructions` -- that is, the idle time of a qubit
    has NO associated error in this simulation model. Dynamical decoupling
    exists precisely to suppress decoherence during idle time; if the
    simulator does not penalize idle time, DD cannot show any benefit -- it can
    only make the result worse, because each inserted DD pulse is a real X gate
    with its own gate error, without any decoherence cost that the gate is
    avoiding in this model.
  - The noise that `NoiseModel.from_backend` derives from the backend
    calibrations is already built, by definition, as depolarizing/Pauli
    channels (not as coherent/unitary errors). Pauli twirling serves to turn
    COHERENT noise into stochastic Pauli noise -- but if the noise is already
    Pauli by construction there is nothing to convert, and the extra gates
    inserted by the twirling only add net gate error, with no possible benefit
    in this model.

In other words: the same fully local, vendor-free environment that could
honestly validate STAGE 0 (the layout/routing search, which optimizes gate
error and SWAP count -- something the noise model DOES penalize) is
structurally unable to validate the benefit of DD or twirling, because both
techniques act on physics (time decoherence, coherent noise) that this noise
model does not represent. It is the same underlying limitation as in the first
finding (the `qiskit_ibm_runtime` options with no effect in local mode): NO
local simulation based on backend calibrations can validate these two specific
EM techniques -- real hardware is needed. This is reported explicitly instead
of presenting an improvement that cannot be supported by evidence.
"""
import itertools

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Pauli, Operator, Statevector
from qiskit.transpiler.passes import PadDynamicalDecoupling, ALAPScheduleAnalysis
from qiskit.transpiler import PassManager, InstructionDurations
from qiskit.circuit.library import XGate


PAULI_LABELS = ["I", "X", "Y", "Z"]


def _pauli_conjugation_table(gate_matrix: np.ndarray, num_qubits: int = 2):
    """For each Pauli P (out of the 4**num_qubits possibilities), computes
    EXACTLY (by matrix conjugation, not from a table copied from a paper) the
    correction Pauli Q = M P M^dagger, checking that Q*M*P == M indeed holds up to
    a global phase (if not, it raises an error -- this is only valid for Clifford
    gates, and it is checked at run time instead of assumed)."""
    table = {}
    pauli_ops = {"".join(c): Operator(Pauli("".join(c))).data
                 for c in itertools.product(PAULI_LABELS, repeat=num_qubits)}
    M = gate_matrix
    Md = gate_matrix.conj().T
    for p_label, P in pauli_ops.items():
        conjugated = M @ P @ Md
        best_label, best_overlap = None, 0.0
        for q_label, Q in pauli_ops.items():
            overlap = np.trace(Q.conj().T @ conjugated) / (2 ** num_qubits)
            if abs(overlap) > abs(best_overlap):
                best_overlap, best_label = overlap, q_label
        # actual check: Q * M * P must be proportional to M
        Q = pauli_ops[best_label]
        check = Q @ M @ P
        phase = check[np.unravel_index(np.argmax(np.abs(M)), M.shape)] / \
            M[np.unravel_index(np.argmax(np.abs(M)), M.shape)]
        if not np.allclose(check, phase * M, atol=1e-8):
            raise ValueError(f"invalid twirling for pauli {p_label}: "
                              f"the gate is not exactly Clifford or the conjugation failed")
        table[p_label] = best_label
    return table


def pauli_twirl_circuit(circuit: QuantumCircuit, two_qubit_gate_name: str,
                          two_qubit_gate_matrix: np.ndarray, seed: int = 0) -> QuantumCircuit:
    """Returns a copy of the circuit with each instance of the given
    two-qubit gate wrapped in a pair of Paulis (P before, Q after) chosen at
    random per instance, checked exactly so that the ideal (noiseless) circuit is
    identical to the original."""
    table = _pauli_conjugation_table(two_qubit_gate_matrix, num_qubits=2)
    rng = np.random.default_rng(seed)
    # copy_empty_like (instead of building a new QuantumCircuit) keeps the
    # "physical circuit" metadata (qreg register, layout) that the transpiler's
    # scheduling/DD passes require in order to run.
    twirled = circuit.copy_empty_like()

    def _apply_pauli(qc, qubit, letter):
        # Only NATIVE gates of the backend (rz, x) are inserted, so as not to
        # have to transpile again afterwards (which broke the physical-layout
        # annotation the dynamical decoupling pass needs). Y is implemented
        # as rz(pi)+x, up to a global phase (Y = i*X*Z) that does not affect
        # any measured probability.
        if letter == "I":
            return
        if letter == "Z":
            qc.rz(np.pi, qubit)
        elif letter == "X":
            qc.x(qubit)
        elif letter == "Y":
            qc.rz(np.pi, qubit)
            qc.x(qubit)

    for instruction in circuit.data:
        if instruction.operation.name == two_qubit_gate_name:
            q0, q1 = instruction.qubits
            p_label = "".join(rng.choice(PAULI_LABELS, size=2))
            q_label = table[p_label]
            for qubit, letter in zip((q0, q1), p_label):
                _apply_pauli(twirled, qubit, letter)
            twirled.append(instruction.operation, instruction.qubits, instruction.clbits)
            for qubit, letter in zip((q0, q1), q_label):
                _apply_pauli(twirled, qubit, letter)
        else:
            twirled.append(instruction.operation, instruction.qubits, instruction.clbits)
    return twirled


def apply_dynamical_decoupling(circuit: QuantumCircuit, backend) -> QuantumCircuit:
    """Inserts XX sequences on the idle qubits using Qiskit's real
    transpiler pass (`PadDynamicalDecoupling`), with the backend's real gate
    durations -- this is a LOCAL pass and needs no IBM service."""
    durations = InstructionDurations.from_backend(backend)
    dd_sequence = [XGate(), XGate()]
    pm = PassManager([ALAPScheduleAnalysis(durations),
                       PadDynamicalDecoupling(durations, dd_sequence)])
    return pm.run(circuit)


def total_variation_distance(counts_a: dict, counts_b: dict) -> float:
    keys = set(counts_a) | set(counts_b)
    total_a = sum(counts_a.values())
    total_b = sum(counts_b.values())
    return 0.5 * sum(abs(counts_a.get(k, 0) / total_a - counts_b.get(k, 0) / total_b) for k in keys)


if __name__ == "__main__":
    import sys
    from qiskit_ibm_runtime.fake_provider import FakeTorino
    from qiskit_aer import AerSimulator
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

    qasm_path = sys.argv[1] if len(sys.argv) > 1 else "grover.qasm"
    backend = FakeTorino()
    seed = 42
    SHOTS = 10000

    qc = QuantumCircuit.from_qasm_file(qasm_path)
    qc_no_measure = qc.remove_final_measurements(inplace=False)

    print(f"Circuit: {qasm_path} ({qc.num_qubits} qubits)")
    print("1. Ideal distribution (noiseless, statevector)...")
    ideal_sv = Statevector(qc_no_measure)
    ideal_probs = ideal_sv.probabilities_dict()
    ideal_counts = {k: int(round(v * SHOTS)) for k, v in ideal_probs.items()}

    print("2. Transpiling to the best layout found (reuses layout_noise_search)...")
    from layout_noise_search import find_best_layout
    best = find_best_layout(qasm_path, backend, n_trials=10, verbose=False)
    transpiled = best["transpiled_circuit"]
    if transpiled.num_clbits == 0:
        # We measure ONLY the physical qubits that hold each LOGICAL qubit at the
        # end of routing (final_index_layout), in that order -- so (a) the
        # resulting bitstrings are directly comparable with the ideal distribution
        # (same logical-qubit ordering convention) and (b) since measure_all is not
        # applied to the 133 positions of the full FakeTorino register,
        # AerSimulator can truncate the idle qubits and the noisy simulation is
        # tractable in memory.
        final_physical = transpiled.layout.final_index_layout()
        transpiled = transpiled.copy()
        from qiskit import ClassicalRegister
        creg = ClassicalRegister(len(final_physical), "meas")
        transpiled.add_register(creg)
        for i, phys_q in enumerate(final_physical):
            transpiled.measure(phys_q, creg[i])

    print("3. Building the REAL FakeTorino noise model and simulating (Aer)...")
    # AerSimulator.from_backend automatically truncates the idle physical
    # qubits of the full 133-qubit register -- needed for the noisy
    # simulation to be tractable in memory (as in the reference notebook,
    # cell 45).
    sim = AerSimulator.from_backend(backend, seed_simulator=seed)

    job_base = sim.run(transpiled, shots=SHOTS)
    counts_base = job_base.result().get_counts()
    tvd_base = total_variation_distance(ideal_counts, counts_base)
    print(f"   TVD without mitigation: {tvd_base:.4f}")

    print("4. Applying dynamical decoupling (local pass, without IBM Runtime)...")
    transpiled_dd = apply_dynamical_decoupling(transpiled, backend)
    job_dd = sim.run(transpiled_dd, shots=SHOTS)
    counts_dd = job_dd.result().get_counts()
    tvd_dd = total_variation_distance(ideal_counts, counts_dd)
    print(f"   TVD with dynamical decoupling: {tvd_dd:.4f}")

    print("5. Applying Pauli twirling (checked by exact conjugation) + DD...")
    two_qubit_gate_name = "ecr" if "ecr" in backend.configuration().basis_gates else "cz"
    from qiskit.circuit.library import ECRGate, CZGate
    gate_matrix = Operator(ECRGate() if two_qubit_gate_name == "ecr" else CZGate()).data

    twirled_counts_accum = {}
    n_random_instances = 8
    for i in range(n_random_instances):
        twirled = pauli_twirl_circuit(transpiled, two_qubit_gate_name, gate_matrix, seed=seed + i)
        twirled_dd = apply_dynamical_decoupling(twirled, backend)
        job_t = sim.run(twirled_dd, shots=SHOTS // n_random_instances)
        for k, v in job_t.result().get_counts().items():
            twirled_counts_accum[k] = twirled_counts_accum.get(k, 0) + v
    tvd_twirl = total_variation_distance(ideal_counts, twirled_counts_accum)
    print(f"   TVD with twirling+DD ({n_random_instances} random instances): {tvd_twirl:.4f}")

    print(f"\nSummary: TVD baseline={tvd_base:.4f}  DD={tvd_dd:.4f}  twirling+DD={tvd_twirl:.4f}")
    best_name, best_tvd = min([("baseline", tvd_base), ("DD", tvd_dd),
                                 ("twirling+DD", tvd_twirl)], key=lambda x: x[1])
    print(f"Best result: {best_name} (lower TVD = closer to the ideal distribution)")
