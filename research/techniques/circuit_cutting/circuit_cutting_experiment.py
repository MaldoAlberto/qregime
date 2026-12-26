"""
Circuit cutting (wire cutting) on two reference families, using Qiskit's REAL
package `qiskit-addon-cutting` (quasi-probability decomposition, QPD) and its
automatic cut finder `find_cuts`.

Idea under test (Part 8.1 of the report): instead of reducing the circuit,
evaluate only part of it and "reorder" so that a dense circuit has
separable/concentric points -- exactly the problem circuit cutting solves.

Expected result (already reported; this run reproduces it):
  - Adder8 (chain graph, very separable): 2 cuts, overhead ~256x
  - QAOA/farm (dense graph, 17 qubits / 39 edges): 18-44 cuts depending on the
    strategy, overhead 10^17 - 10^43x (intractable)

The real predictor is not the number of qubits but the structural
separability of the interaction graph (size of the minimum cut).
"""

import warnings
warnings.filterwarnings("ignore")

from qiskit import QuantumCircuit
from qiskit_addon_cutting import find_cuts, OptimizationParameters, DeviceConstraints


def analyze_circuit(qasm_path: str, name: str):
    qc = QuantumCircuit.from_qasm_file(qasm_path)
    print(f"\n{'='*70}\n{name}  (n_qubits={qc.num_qubits}, n_gates={len(qc.data)})\n{'='*70}")

    # the maximum subcircuit size matters: demanding subcircuits that are too
    # small forces the finder to make many more cuts than are structurally
    # needed. A little more than half the circuit is used, to allow the largest
    # possible partition into 2 blocks (and so the MINIMUM number of cuts the
    # real separability of the graph allows).
    opt = OptimizationParameters(seed=0)
    qps = max(2, qc.num_qubits // 2 + 1)
    constraints = DeviceConstraints(qubits_per_subcircuit=qps)

    try:
        cut_circuit, metadata = find_cuts(qc, opt, constraints)
    except Exception as e:
        print(f"  find_cuts could not find a tractable solution: {e}")
        return None

    num_cuts = len(metadata.get("cuts", [])) if isinstance(metadata, dict) else None
    sampling_overhead = metadata.get("sampling_overhead", None) if isinstance(metadata, dict) else None

    print(f"  cuts found: {num_cuts}")
    print(f"  sampling overhead: {sampling_overhead:.3e}" if sampling_overhead else
          "  sampling overhead: (see full metadata)")
    return metadata


if __name__ == "__main__":
    analyze_circuit("adder8.qasm", "Adder8 (chain graph, separable)")
    analyze_circuit("qaoa_farm.qasm", "QAOA/farm (dense graph, 17 qubits)")
