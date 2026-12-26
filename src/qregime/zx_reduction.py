"""
Stage 2 of the pipeline: circuit reduction with ZX-calculus.

Converts the circuit to a ZX-diagram, applies the rewrite rules of
`full_reduce` (spider fusion, pivoting, identity removal, etc.) and extracts
an equivalent circuit. The T-count of the extracted circuit is the metric
that really matters for estimating the FTQC cost -- not the "as compiled"
T-count of the original circuit.
"""

import pyzx as zx

from ._qasm import load_pyzx
from .hypergraph import CircuitHypergraph, resource_report


def zx_reduce(circuit: zx.Circuit) -> zx.Circuit:
    """Reduce the circuit with ZX-calculus and return the extracted circuit."""
    g = circuit.to_graph()
    zx.full_reduce(g)
    g.normalize()
    reduced = zx.extract_circuit(g.copy())
    return reduced.to_basic_gates()


def compare_before_after(circuit: zx.Circuit):
    """
    Reduce the circuit with ZX-calculus and compare resource metrics
    before/after.

    IMPORTANT: the "before" circuit is first normalized with
    `to_basic_gates()`. Without this step, a circuit that uses generic
    u(theta,phi,lambda) gates (like those Qiskit produces when synthesizing
    a QFT) reports T-count = 0 -- not because it has no non-Clifford
    content, but because the T counter looks for explicit T gates and does
    not see non-Clifford phases hidden inside a generic u() gate. Comparing
    a circuit with composite gates against one already decomposed into
    elementary gates (which is what the post-ZX extraction produces) compares
    two gate bases; it is not a valid "before vs after" comparison.
    """
    normalized_before = circuit.to_basic_gates()
    before = resource_report(normalized_before)
    reduced = zx_reduce(circuit)
    after = resource_report(reduced)
    return before, after, reduced


def print_comparison(before: dict, after: dict):
    keys = ["num_qubits", "num_gates", "total_depth", "two_qubit_depth",
            "two_qubit_count", "tcount"]
    print(f"{'metric':20s} {'before':>10s} {'after ZX':>12s} {'delta':>10s}")
    for k in keys:
        b, a = before[k], after[k]
        delta = a - b
        print(f"{k:20s} {b:10d} {a:12d} {delta:+10d}")


if __name__ == "__main__":
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "test_circuit.qasm"
    circuit = load_pyzx(path)

    print(f"Reducing {path} with ZX-calculus...")
    before, after, reduced_circuit = compare_before_after(circuit)
    print()
    print_comparison(before, after)
