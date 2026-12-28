"""
Stage 1 of the pipeline: QASM circuit -> hypergraph -> resource metrics.

Hypergraph representation: qubits are nodes, and each gate is a hyperedge
connecting the subset of qubits it acts on (size 1 for one-qubit gates, 2 for
CNOT/CZ, 3+ for Toffoli, etc.). This is more general than a simple
interaction graph and preserves the order in time in which gates are applied
(needed to compute depth).
"""

import pyzx as zx
import networkx as nx

from ._qasm import load_pyzx


def gate_qubits(gate):
    """Extract the set of qubits a pyzx gate acts on."""
    qubits = []
    for attr in ("target", "control", "ctrl1", "ctrl2"):
        if hasattr(gate, attr):
            qubits.append(getattr(gate, attr))
    return sorted(set(qubits))


class CircuitHypergraph:
    """
    Hypergraph of a quantum circuit.

    - nodes: qubits (0..n-1)
    - hyperedges: ordered list of {qubits, gate_type, index}
    """

    def __init__(self, circuit: zx.Circuit):
        self.circuit = circuit
        self.num_qubits = circuit.qubits
        self.hyperedges = []
        for i, gate in enumerate(circuit.gates):
            qs = gate_qubits(gate)
            self.hyperedges.append({
                "qubits": qs,
                "gate_type": type(gate).__name__,
                "is_two_qubit": len(qs) == 2,
                "index": i,
            })

    def interaction_graph(self) -> nx.Graph:
        """
        Collapse the hypergraph to a simple weighted graph: one edge for each
        pair of qubits that interact through a two-qubit gate, with weight =
        number of times they interact. This is the "logical" graph that feeds
        the layout stage (the same structure used with Ising Hamiltonians,
        but coming from a real circuit instead of an optimization problem).
        """
        g = nx.Graph()
        g.add_nodes_from(range(self.num_qubits))
        for he in self.hyperedges:
            if he["is_two_qubit"]:
                u, v = he["qubits"]
                if g.has_edge(u, v):
                    g[u][v]["weight"] += 1
                else:
                    g.add_edge(u, v, weight=1)
        return g

    def compute_depth_metrics(self):
        """
        Compute the total depth and the two-qubit-gate depth by layering:
        each gate is scheduled in layer
        max(current_layer_of_its_qubits) + 1.
        """
        last_layer = [0] * self.num_qubits
        last_layer_2q = [0] * self.num_qubits
        total_depth = 0
        two_qubit_depth = 0

        for he in self.hyperedges:
            qs = he["qubits"]
            if not qs:
                continue
            layer = max(last_layer[q] for q in qs) + 1
            for q in qs:
                last_layer[q] = layer
            total_depth = max(total_depth, layer)

            if he["is_two_qubit"]:
                layer2 = max(last_layer_2q[q] for q in qs) + 1
                for q in qs:
                    last_layer_2q[q] = layer2
                two_qubit_depth = max(two_qubit_depth, layer2)

        return total_depth, two_qubit_depth


def load_qasm_circuit(path: str) -> zx.Circuit:
    return load_pyzx(path)


def resource_report(circuit: zx.Circuit, hypergraph: "CircuitHypergraph" = None) -> dict:
    """Resource-metric profile: depth, gates, T-count.

    ``hypergraph``: a :class:`CircuitHypergraph` already built from this same
    ``circuit``, to avoid building it twice."""
    hg = hypergraph if hypergraph is not None else CircuitHypergraph(circuit)
    total_depth, two_qubit_depth = hg.compute_depth_metrics()
    stats = circuit.stats_dict()

    return {
        "num_qubits": circuit.qubits,
        "num_gates": len(circuit.gates),
        "total_depth": total_depth,
        "two_qubit_depth": two_qubit_depth,
        "two_qubit_count": circuit.twoqubitcount(),
        "tcount": circuit.tcount(),
        "clifford_count": stats.get("clifford", None),
        "hadamard_count": stats.get("had", None),
    }


if __name__ == "__main__":
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "test_circuit.qasm"
    circuit = load_qasm_circuit(path)
    hg = CircuitHypergraph(circuit)

    print(f"Circuit: {path}")
    print(f"Hyperedges (gates): {len(hg.hyperedges)}")
    ig = hg.interaction_graph()
    print(f"Interaction graph: {ig.number_of_nodes()} qubits, "
          f"{ig.number_of_edges()} interacting pairs")

    report = resource_report(circuit)
    print("\nResource metrics:")
    for k, v in report.items():
        print(f"  {k}: {v}")
