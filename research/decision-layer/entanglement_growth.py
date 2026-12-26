"""
entanglement_growth.py -- a direct answer to the weak point found when
comparing against Tindall et al. 2023: our own resource estimators (Azure's
and ours) reason ONLY about qubits, depth and T-count, without ever asking
whether the circuit has classically exploitable structure (tree-like
correlations / low bond dimension, which is EXACTLY what Tindall exploited
against IBM's heavy-hex circuit through belief propagation).

This script implements the SIMPLEST honest version of that question that can
be computed with what we already have (without installing a new tensor-network
library): the exact BIPARTITE ENTANGLEMENT ENTROPY (von Neumann, in bits)
across a cut that splits the circuit into two halves of qubits, measured as a
FUNCTION OF CIRCUIT DEPTH (not only at the end).

INTERPRETATION (standard in the tensor-network literature, not invented here):
if the entropy GROWS linearly with depth until it saturates near the
theoretical maximum (n_small bits, "volume law"), the circuit is a genuinely
hard candidate for classical simulation through MPS/tensor networks of bounded
bond dimension. If the entropy STALLS well below the maximum (or grows only
logarithmically), the circuit may be classically simulable with a modest bond
dimension, however many qubits or gates it declares -- exactly the mechanism
Tindall exploited in the circuit of Kim et al. 2023 (heavy-hex, tree-like
correlations).

DECLARED LIMITATION: the bipartition used here is the simplest possible (first
half of the qubit indices vs second half, in QASM register order) -- not
necessarily the cut that minimizes the real bond dimension (a cut informed by
the geometry of the interaction graph could give a lower entropy and be more
representative of the real difficulty of tree-like compression). It is
declared as a FIRST APPROXIMATION, not as an optimal measure of "classical
compressibility" -- building that exact version (the real bond dimension of an
optimized MPS, as Tindall does) would need a tensor-network library that this
project does not have installed.
"""
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector, partial_trace, entropy


def entanglement_growth(qasm_path: str, num_checkpoints: int = 12, verbose: bool = True) -> dict:
    qc = QuantumCircuit.from_qasm_file(qasm_path)
    n = qc.num_qubits
    n_a = n // 2  # first half of the qubits (simple bipartition, declared above)
    max_entropy_bits = min(n_a, n - n_a)

    instructions = qc.data
    total = len(instructions)
    checkpoints = sorted(set(
        max(1, int(total * f)) for f in np.linspace(1 / num_checkpoints, 1.0, num_checkpoints)
    ))

    results = []
    for k in checkpoints:
        sub = QuantumCircuit(n)
        for instr in instructions[:k]:
            sub.append(instr.operation, instr.qubits, instr.clbits)
        sv = Statevector.from_instruction(sub)
        rho_a = partial_trace(sv, list(range(n_a, n)))
        s_bits = float(entropy(rho_a, base=2))
        frac = s_bits / max_entropy_bits if max_entropy_bits else 0.0
        results.append({"instructions_applied": k, "fraction_of_circuit": k / total,
                         "entropy_bits": s_bits, "fraction_of_max_entropy": frac})
        if verbose:
            print(f"  {k:5d}/{total} instructions ({k/total*100:5.1f}%):  "
                  f"S={s_bits:.3f} bits  ({frac*100:.1f}% of the theoretical maximum {max_entropy_bits} bits)")

    return {"qasm_path": qasm_path, "num_qubits": n, "bipartition": f"{n_a} | {n - n_a}",
            "max_entropy_bits": max_entropy_bits, "growth": results,
            "final_fraction_of_max": results[-1]["fraction_of_max_entropy"] if results else None}


if __name__ == "__main__":
    circuits = [
        "shor_like_sequential.qasm", "adder8.qasm", "grover.qasm",
        "qft10.qasm", "random_circuit8.qasm", "kicked_ising_analog_16q_deep.qasm",
    ]
    summary = {}
    for c in circuits:
        print(f"\n=== {c} ===")
        r = entanglement_growth(c)
        summary[c] = r["final_fraction_of_max"]

    print("\n\nSummary -- fraction of the theoretical maximum entropy reached at the end of the circuit:")
    for c, frac in sorted(summary.items(), key=lambda kv: -kv[1]):
        verdict = "volume law (hard to compress)" if frac > 0.85 else \
            ("intermediate" if frac > 0.5 else "below the maximum (candidate for tree-like compression)")
        print(f"  {c:40s} {frac*100:5.1f}%  -> {verdict}")
